"""Tests for the clean-room MAPPO implementation.

Covers: GAE correctness against hand-computed values, episode-boundary
bootstrapping, RolloutBuffer shapes, the explicit-n_agents value()
contract (regression test for the old _last_n_agents side-effect hack),
and a smoke test that one update() step runs end-to-end.
"""

import numpy as np
import pytest
import torch

from rcrs_marl.algos.mappo import MAPPO, MAPPOConfig, RolloutBuffer

GAMMA = 0.99
LAM = 0.95
GL = GAMMA * LAM  # 0.9405


def _buf(T=3, B=1, A=1, obs_dim=4, state_dim=3):
    return RolloutBuffer(T, B, A, obs_dim, state_dim)


def _fill(buf, rewards, values, dones, last_v=0.5):
    buf.rewards[:] = torch.tensor(rewards, dtype=torch.float32).reshape(buf.T, buf.B, buf.A)
    buf.values[:] = torch.tensor(values, dtype=torch.float32).reshape(buf.T, buf.B, buf.A)
    buf.dones[:] = torch.tensor(dones, dtype=torch.float32).reshape(buf.T, buf.B, buf.A)
    return torch.full((buf.B, buf.A), last_v)


def test_gae_matches_hand_computation():
    """T=3, r=1, V=0.5 everywhere, no dones.

    delta = 1 + 0.99*0.5 - 0.5 = 0.995 at every step.
    gae_2 = 0.995
    gae_1 = 0.995 + 0.9405*0.995 = 1.9307975
    gae_0 = 0.995 + 0.9405*1.9307975 = 2.81091504875
    """
    buf = _buf()
    last_v = _fill(buf, [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0])
    buf.compute_returns(last_v, GAMMA, LAM)
    adv = buf.advantages.numpy().ravel()
    np.testing.assert_allclose(
        adv, [2.81091504875, 1.9307975, 0.995], rtol=1e-6
    )
    # returns = advantages + values
    np.testing.assert_allclose(
        buf.returns.numpy().ravel(), adv + 0.5, rtol=1e-9
    )


def test_gae_episode_boundary_no_bootstrap_leak():
    """A done at t=1 must zero the bootstrap into t=1's advantage.

    t=2: delta=0.995 -> adv=0.995 (unchanged)
    t=1: done -> delta = 1 + 0 - 0.5 = 0.5, gae resets -> adv=0.5
    t=0: delta=0.995, gae = 0.995 + 0.9405*0.5 = 1.46525
    """
    buf = _buf()
    last_v = _fill(buf, [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [0.0, 1.0, 0.0])
    buf.compute_returns(last_v, GAMMA, LAM)
    adv = buf.advantages.numpy().ravel()
    np.testing.assert_allclose(adv, [1.46525, 0.5, 0.995], rtol=1e-6)


def test_gae_vectorized_over_batch_and_agents():
    """GAE is computed independently per (env, agent)."""
    buf = _buf(T=2, B=2, A=2)
    last_v = _fill(
        buf,
        rewards=[1.0] * 8,
        values=[0.5] * 8,
        dones=[0.0] * 8,
    )
    buf.compute_returns(last_v, GAMMA, LAM)
    # t=1: 0.995 ; t=0: 0.995 + 0.9405*0.995
    expected = np.array([1.9307975, 0.995])
    for b in range(2):
        for a in range(2):
            np.testing.assert_allclose(
                buf.advantages.numpy()[:, b, a], expected, rtol=1e-6
            )


def test_rollout_buffer_shapes():
    T, B, A, OD, SD = 4, 2, 3, 10, 6
    buf = RolloutBuffer(T, B, A, OD, SD)
    assert buf.obs.shape == (T, B, A, OD)
    assert buf.state.shape == (T, B, SD)
    assert buf.actions.shape == (T, B, A)
    assert buf.actions.dtype == torch.long
    assert buf.logprobs.shape == (T, B, A)
    assert buf.rewards.shape == (T, B, A)
    assert buf.dones.shape == (T, B, A)
    assert buf.values.shape == (T, B, A)


def _tiny_mappo():
    return MAPPO(obs_dim=10, state_dim=6, n_actions=5, config=MAPPOConfig())


def test_value_takes_explicit_n_agents():
    """value(state, n_agents) broadcasts correctly for any team size."""
    m = _tiny_mappo()
    v3 = m.value(torch.randn(2, 6), n_agents=3)
    assert v3.shape == (2, 3)
    v4 = m.value(torch.randn(2, 6), n_agents=4)
    assert v4.shape == (2, 4)
    # broadcast: every agent gets the same critic value
    assert torch.allclose(v3[:, 0], v3[:, 1])


def test_value_callable_without_act():
    """Regression test: value() must not depend on act() having run first.

    The old implementation read self._last_n_agents, set only as a side
    effect of act() -> AttributeError if value() was called first.
    """
    m = _tiny_mappo()
    assert not hasattr(m, "_last_n_agents")
    v = m.value(torch.randn(1, 6), n_agents=2)  # must not raise
    assert v.shape == (1, 2)


def test_act_shapes():
    m = _tiny_mappo()
    a, lp = m.act(torch.randn(2, 3, 10), deterministic=True)
    assert a.shape == (2, 3)
    assert lp.shape == (2, 3)
    assert a.min() >= 0 and a.max() < 5


def test_update_runs_one_step():
    """One PPO update on a tiny random buffer: shapes + stat keys."""
    torch.manual_seed(0)
    m = _tiny_mappo()
    T, B, A = 8, 2, 2
    buf = RolloutBuffer(T, B, A, 10, 6)
    buf.obs[:] = torch.randn(T, B, A, 10)
    buf.state[:] = torch.randn(T, B, 6)
    buf.actions[:] = torch.randint(0, 5, (T, B, A))
    buf.logprobs[:] = torch.randn(T, B, A)
    buf.rewards[:] = torch.randn(T, B, A)
    buf.dones[:] = torch.zeros(T, B, A)
    buf.values[:] = torch.randn(T, B, A)
    stats = m.update(buf, last_values=torch.zeros(B, A))
    assert set(stats) == {"policy_loss", "value_loss", "entropy", "clip_frac"}
    assert all(np.isfinite(v) for v in stats.values())


def test_save_load_roundtrip(tmp_path):
    m = _tiny_mappo()
    p = tmp_path / "ckpt.pt"
    m.save(str(p))
    m2 = _tiny_mappo()
    m2.load(str(p))
    for p1, p2 in zip(m.actor.parameters(), m2.actor.parameters()):
        assert torch.equal(p1, p2)
