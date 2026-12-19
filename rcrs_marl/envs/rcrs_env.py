"""Multi-agent RCRS firefighting environment.

Wraps a :class:`~rcrs_marl.sim.sim_adapter.SimAdapter` backend (numpy
surrogate by default) and exposes the task the way the original project
*should* have:

* **Dict observations per agent** — own position/water, a one-hot agent
  identity (symmetry breaking so the shared policy *can* learn to split
  up), the *k* nearest burning buildings (relative position + fieryness,
  zero-padded), and a global fieryness summary. Fixed-size, no giant flat
  vectors.
* **Hierarchical action space** — the policy outputs one discrete choice
  from ``n_targets + 1`` options: target one of the ``n_targets`` nearest
  burning buildings, or ``REFILL`` (drive to the nearest refuge). Low-level
  driving is greedy straight-line motion inside the sim — the original made
  the policy choose among ~1000 raw building IDs, forcing it to learn
  pathfinding it didn't need.
* **Team reward** — shared across agents: fieryness reduction + per-building
  extinguish bonus − step penalty, plus a small per-agent shaping term for
  its own extinguish contribution (a light touch of credit assignment), minus
  a small coordination penalty when multiple agents target the same burning
  building on the same step (REFILL excluded).
* **Curriculum** — ``set_phase()`` swaps sim knobs (map size, fires,
  agents, spread) as training progresses; configured in ``configs/env.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rcrs_marl.sim.sim_adapter import SimAdapter, SimState
from rcrs_marl.sim.surrogate import SurrogateCity, SurrogateConfig


@dataclass
class RewardWeights:
    fieryness_reduction: float = 2.0
    extinguish_bonus: float = 1.0
    step_penalty: float = 0.01
    shaping_weight: float = 0.25
    same_target_penalty: float = 0.1  # coordination shaping (see step())


@dataclass
class CurriculumPhase:
    """One curriculum stage; activated once total env steps >= ``until_steps``."""

    until_steps: int
    n_buildings: int = 60
    n_agents: int = 3
    n_initial_fires: int = 4
    spread_prob: float = 0.08
    max_steps: int = 200


@dataclass
class EnvConfig:
    n_targets: int = 8          # policy-visible nearest burning buildings
    k_nearest_obs: int = 8      # burning buildings included in each obs
    agent_id_dim: int = 4       # one-hot agent-ID slots in obs; fixed across
                                # curriculum phases so the actor input dim
                                # never changes (unused slots stay zero)
    rewards: RewardWeights = field(default_factory=RewardWeights)
    base_sim: SurrogateConfig = field(default_factory=SurrogateConfig)
    curriculum: list[CurriculumPhase] = field(default_factory=list)

    @property
    def n_actions(self) -> int:
        return self.n_targets + 1  # +1 == REFILL

    @property
    def obs_dim(self) -> int:
        # [x, y, water] + onehot(agent_id) + k*(dx, dy, fieryness)
        # + [total_f, n_burning, saved_frac]
        return 3 + self.agent_id_dim + 3 * self.k_nearest_obs + 3

    def sim_config_for_phase(self, phase: int) -> SurrogateConfig:
        cfg = self.base_sim
        if self.curriculum:
            p = self.curriculum[min(phase, len(self.curriculum) - 1)]
            cfg = SurrogateConfig(
                n_buildings=p.n_buildings,
                n_agents=p.n_agents,
                n_initial_fires=p.n_initial_fires,
                spread_prob=p.spread_prob,
                max_steps=p.max_steps,
                n_refuges=cfg.n_refuges,
                spread_radius=cfg.spread_radius,
                growth_rate=cfg.growth_rate,
                ignite_threshold=cfg.ignite_threshold,
                agent_speed=cfg.agent_speed,
                extinguish_range=cfg.extinguish_range,
                extinguish_power=cfg.extinguish_power,
                water_capacity=cfg.water_capacity,
                water_per_step=cfg.water_per_step,
                refill_range=cfg.refill_range,
            )
        return cfg


class RCRSMultiAgentEnv:
    """Dict-obs / dict-action multi-agent env (PettingZoo-style API)."""

    REFILL = -1  # internal target id; policy action n_targets maps to this

    def __init__(self, config: EnvConfig, backend: SimAdapter | None = None) -> None:
        self.cfg = config
        self._backend_factory = backend
        self._phase = 0
        self._backend: SimAdapter | None = None
        self._state: SimState | None = None
        self._rng = np.random.default_rng(0)
        self._action_buildings: list[int] = []  # per-agent resolved building idx
        self._ep_steps = 0

    # ------------------------------------------------------------------ #
    # Config / curriculum
    # ------------------------------------------------------------------ #
    def set_phase(self, phase: int) -> None:
        self._phase = phase

    @property
    def n_agents(self) -> int:
        return self.cfg.sim_config_for_phase(self._phase).n_agents

    @property
    def n_actions(self) -> int:
        return self.cfg.n_actions

    @property
    def obs_dim(self) -> int:
        return self.cfg.obs_dim

    def _make_backend(self) -> SimAdapter:
        if self._backend_factory is not None:
            return self._backend_factory
        from rcrs_marl.sim.sim_adapter import SurrogateAdapter

        sim_cfg = self.cfg.sim_config_for_phase(self._phase)

        class _Factory:
            config = sim_cfg

        return SurrogateAdapter(_Factory())

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def reset(self, seed: int | None = None) -> dict[int, np.ndarray]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._backend = self._make_backend()
        self._state = self._backend.reset(self._rng)
        self._ep_steps = 0
        return self._observe_all()

    def step(
        self, actions: dict[int, int]
    ) -> tuple[dict[int, np.ndarray], dict[int, float], dict[int, bool], dict[str, Any]]:
        assert self._state is not None, "call reset() first"
        w = self.cfg.rewards
        s = self._state
        total_before = float(s.fieryness.sum())

        targets = np.array([self._resolve_action(i, actions[i]) for i in range(self.n_agents)])
        # Coordination shaping: penalize redundant targeting. If d agents
        # (beyond the first) choose the same burning building on the same
        # step, every agent's reward is reduced by same_target_penalty * d.
        # REFILL (-1) is excluded — concurrent refills are necessary, not
        # wasteful. Small by design: it breaks ties toward splitting up
        # without dominating the team reward.
        fire_targets = targets[targets >= 0]
        dup = (
            int(len(fire_targets) - len(np.unique(fire_targets)))
            if len(fire_targets)
            else 0
        )
        coord_penalty = w.same_target_penalty * dup
        self._state, info = self._backend.step(targets)
        s2 = self._state
        self._ep_steps += 1

        # Team reward: fieryness destroyed + extinguish bonuses − time pressure.
        team = (
            w.fieryness_reduction * (total_before - float(s2.fieryness.sum()))
            + w.extinguish_bonus * info.newly_extinguished
            - w.step_penalty
        )
        rewards = {
            i: team + w.shaping_weight * float(info.extinguished_by_agent[i]) - coord_penalty
            for i in range(self.n_agents)
        }
        done = self._ep_steps >= s2.max_steps or not (s2.fieryness > 0).any()
        # Terminate early with a bonus when the city is saved.
        if not (s2.fieryness > 0).any():
            bonus = w.extinguish_bonus * 2.0
            rewards = {i: r + bonus for i, r in rewards.items()}

        infos: dict[str, Any] = {
            "team_reward": team,
            "total_fieryness": float(s2.fieryness.sum()),
            "n_burning": int((s2.fieryness > 0).sum()),
            "n_saved": int((~s2.ever_burned).sum()),
            "n_buildings": len(s2.fieryness),
            "newly_extinguished": info.newly_extinguished,
            "episode_steps": self._ep_steps,
            "same_target_dup": dup,
        }
        dones = {i: done for i in range(self.n_agents)}
        return self._observe_all(), rewards, dones, infos

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _resolve_action(self, agent: int, action: int) -> int:
        """Map a policy action to a sim target (building idx or REFILL=-1)."""
        s = self._state
        if action >= self.cfg.n_targets:
            return self.REFILL
        idx, _ = self._nearest_burning_cached(agent)
        b = int(idx[action]) if action < len(idx) and idx[action] != -1 else -1
        return b if b != -1 else self.REFILL

    def _nearest_burning_cached(self, agent: int) -> tuple[np.ndarray, np.ndarray]:
        s = self._state
        burning = np.flatnonzero(s.fieryness > 0)
        if burning.size == 0:
            return np.full(self.cfg.n_targets, -1), np.full(self.cfg.n_targets, np.inf)
        d = np.linalg.norm(s.building_pos[burning] - s.agent_pos[agent], axis=1)
        order = np.argsort(d, kind="stable")[: self.cfg.n_targets]
        idx = np.full(self.cfg.n_targets, -1)
        dist = np.full(self.cfg.n_targets, np.inf)
        idx[: len(order)] = burning[order]
        dist[: len(order)] = d[order]
        return idx, dist

    def _observe_all(self) -> dict[int, np.ndarray]:
        return {i: self._observe(i) for i in range(self.n_agents)}

    def _observe(self, agent: int) -> np.ndarray:
        s = self._state
        k = self.cfg.k_nearest_obs
        aid = self.cfg.agent_id_dim
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[0:2] = s.agent_pos[agent]
        obs[2] = s.agent_water[agent]
        # Symmetry breaking: one-hot agent identity. With a shared policy,
        # two collocated agents would otherwise see identical observations
        # and can never learn to split up.
        if 0 <= agent < aid:
            obs[3 + agent] = 1.0
        idx, _ = self._nearest_burning_cached(agent)
        base = 3 + aid
        for j in range(k):
            b = int(idx[j]) if j < len(idx) else -1
            if b == -1:
                continue
            obs[base + 3 * j : base + 3 * j + 2] = s.building_pos[b] - s.agent_pos[agent]
            obs[base + 3 * j + 2] = s.fieryness[b]
        g = base + 3 * k
        n = len(s.fieryness)
        obs[g] = s.fieryness.sum() / n
        obs[g + 1] = (s.fieryness > 0).sum() / n
        obs[g + 2] = (~s.ever_burned).sum() / n
        return obs

    def global_state(self) -> np.ndarray:
        """Centralized-critic input: global summary + mean-pooled agent obs.

        Fixed-size w.r.t. agent count (permutation-invariant), so the critic
        keeps working when the curriculum changes the team size.
        """
        s = self._state
        n = len(s.fieryness)
        summary = np.array(
            [
                s.fieryness.sum() / n,
                (s.fieryness > 0).sum() / n,
                (~s.ever_burned).sum() / n,
                s.agent_water.mean(),
                s.agent_pos[:, 0].mean(),
                s.agent_pos[:, 1].mean(),
            ],
            dtype=np.float32,
        )
        mean_obs = np.mean(
            np.stack([self._observe(i) for i in range(self.n_agents)]), axis=0
        )
        return np.concatenate([summary, mean_obs]).astype(np.float32)

    @property
    def state_dim(self) -> int:
        return 6 + self.obs_dim
