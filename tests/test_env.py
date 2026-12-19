"""Tests for the multi-agent RCRS environment.

Covers: obs/state dims fixed across curriculum phases with different team
sizes, the team-reward formula, the same-target coordination penalty
(including the REFILL exclusion), hierarchical action resolution (nearest
burning building + REFILL fallback), and reset determinism.
"""

import numpy as np
import pytest

from rcrs_marl.envs.rcrs_env import (
    CurriculumPhase,
    EnvConfig,
    RCRSMultiAgentEnv,
    RewardWeights,
)
from rcrs_marl.sim.surrogate import SurrogateConfig


def _small_sim(n_agents=2, **kw):
    d = dict(
        n_buildings=24,
        n_agents=n_agents,
        n_refuges=1,
        n_initial_fires=2,
        max_steps=40,
        spread_prob=0.0,  # deterministic dynamics for reward tests
        growth_rate=0.0,  # no growth either -> fieryness only changes via agents
    )
    d.update(kw)
    return SurrogateConfig(**d)


def _env(n_agents=2, **kw):
    cfg = EnvConfig(base_sim=_small_sim(n_agents, **kw), curriculum=[])
    return RCRSMultiAgentEnv(cfg)


# ------------------------------------------------------------------ #
# Observation / state shapes
# ------------------------------------------------------------------ #


def test_obs_and_state_dims_constant_across_phases():
    """obs_dim/state_dim must not change when the curriculum changes the
    team size (2 -> 3 -> 4 agents); the actor input dim is fixed."""
    cfg = EnvConfig(
        base_sim=_small_sim(2),
        curriculum=[
            CurriculumPhase(until_steps=0, n_buildings=24, n_agents=2,
                            n_initial_fires=2, max_steps=40),
            CurriculumPhase(until_steps=100, n_buildings=30, n_agents=3,
                            n_initial_fires=3, max_steps=40),
            CurriculumPhase(until_steps=200, n_buildings=36, n_agents=4,
                            n_initial_fires=4, max_steps=40),
        ],
    )
    env = RCRSMultiAgentEnv(cfg)
    dims = set()
    for phase in range(3):
        env.set_phase(phase)
        obs = env.reset(seed=7)
        assert env.n_agents == phase + 2
        for i in range(env.n_agents):
            assert obs[i].shape == (env.obs_dim,)
            assert obs[i].dtype == np.float32
        assert env.global_state().shape == (env.state_dim,)
        dims.add((env.obs_dim, env.state_dim))
    assert len(dims) == 1, f"dims changed across phases: {dims}"


def test_reset_determinism():
    env = _env()
    o1 = env.reset(seed=42)
    o2 = env.reset(seed=42)
    for i in range(env.n_agents):
        np.testing.assert_array_equal(o1[i], o2[i])
    o3 = env.reset(seed=43)
    assert not np.allclose(o1[0], o3[0])


# ------------------------------------------------------------------ #
# Rewards
# ------------------------------------------------------------------ #


def test_team_reward_formula():
    """team = w_f * (fieryness destroyed) + w_e * newly_extinguished - step."""
    env = _env()
    env.reset(seed=123)
    before = float(env._state.fieryness.sum())
    refill = env.n_actions - 1
    _, _, _, info = env.step({i: refill for i in range(env.n_agents)})
    after = float(env._state.fieryness.sum())
    w = env.cfg.rewards
    expected = (
        w.fieryness_reduction * (before - after)
        + w.extinguish_bonus * info["newly_extinguished"]
        - w.step_penalty
    )
    assert info["team_reward"] == pytest.approx(expected)


def _single_fire_env(seed=1):
    """One burning building, agents parked far away (no extinguish in range)."""
    env = _env()
    env.reset(seed=seed)
    s = env._state
    s.fieryness[:] = 0.0
    s.ever_burned[:] = False
    # burn the building farthest from the corner where we park the agents
    d = np.linalg.norm(s.building_pos - np.array([0.05, 0.05]), axis=1)
    b = int(np.argmax(d))
    s.fieryness[b] = 0.8
    s.ever_burned[b] = True
    s.agent_pos[:] = np.array([0.05, 0.05])
    s.agent_water[:] = 1.0
    return env, b


def test_same_target_penalty_applies():
    """All agents on the same fire -> dup = A-1, penalty = w * (A-1)."""
    env, b = _single_fire_env()
    A = env.n_agents
    assert env._resolve_action(0, 0) == b  # sanity: action 0 -> the fire
    _, rewards, _, info = env.step({i: 0 for i in range(A)})
    assert info["same_target_dup"] == A - 1
    w = env.cfg.rewards
    # no agent in extinguish range -> extinguish contribution is 0, so the
    # only per-agent term beyond team reward is the coordination penalty
    for i in range(A):
        assert rewards[i] == pytest.approx(
            info["team_reward"] - w.same_target_penalty * (A - 1)
        )


def test_same_target_penalty_excludes_refill():
    """Two agents both REFILLing is necessary, not wasteful -> no penalty."""
    env, _ = _single_fire_env()
    refill = env.n_actions - 1
    _, rewards, _, info = env.step(
        {i: refill for i in range(env.n_agents)}
    )
    assert info["same_target_dup"] == 0
    for i in range(env.n_agents):
        assert rewards[i] == pytest.approx(info["team_reward"])


def test_penalty_difference_is_exact():
    """Same dynamics, only the targeting differs -> reward gap == penalty."""
    env, b = _single_fire_env()
    A = env.n_agents
    w = env.cfg.rewards
    _, rewards_dup, _, info_dup = env.step({i: 0 for i in range(A)})
    env, _ = _single_fire_env()  # identical reset
    acts = {0: 0, 1: env.n_actions - 1}  # agent 0 on fire, agent 1 refills
    _, rewards_split, _, info_split = env.step(acts)
    assert info_dup["same_target_dup"] == A - 1
    assert info_split["same_target_dup"] == 0
    # team reward identical (no agent in extinguish range in either case)
    assert info_dup["team_reward"] == pytest.approx(info_split["team_reward"])
    assert rewards_dup[0] - rewards_split[0] == pytest.approx(
        -w.same_target_penalty * (A - 1)
    )


# ------------------------------------------------------------------ #
# Action resolution
# ------------------------------------------------------------------ #


def test_action_resolves_to_nearest_burning_building():
    env, b = _single_fire_env()
    for i in range(env.n_agents):
        assert env._resolve_action(i, 0) == b


def test_action_falls_back_to_refill_when_no_fires():
    env = _env()
    env.reset(seed=3)
    env._state.fieryness[:] = 0.0
    for i in range(env.n_agents):
        for a in range(env.n_actions - 1):
            assert env._resolve_action(i, a) == RCRSMultiAgentEnv.REFILL


def test_refill_action_resolves_to_refill():
    env = _env()
    env.reset(seed=3)
    refill = env.n_actions - 1
    for i in range(env.n_agents):
        assert env._resolve_action(i, refill) == RCRSMultiAgentEnv.REFILL
