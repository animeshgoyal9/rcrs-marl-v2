"""Synchronous batched vector env.

Runs N env copies in-process (no IPC): the numpy surrogate is fast enough
that batching in one process beats multiprocessing overhead for our map
sizes. Auto-resets finished envs and surfaces per-episode stats.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rcrs_marl.envs.rcrs_env import EnvConfig, RCRSMultiAgentEnv


class VecEnv:
    def __init__(self, config: EnvConfig, n_envs: int, base_seed: int = 0) -> None:
        self.config = config
        self.n_envs = n_envs
        self.envs = [RCRSMultiAgentEnv(config) for _ in range(n_envs)]
        self._seeds = [base_seed + i * 10_000 for i in range(n_envs)]
        self._ep_count = 0

    @property
    def n_agents(self) -> int:
        return self.envs[0].n_agents

    def set_phase(self, phase: int) -> None:
        for e in self.envs:
            e.set_phase(phase)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """-> (obs (B,A,obs_dim), state (B,state_dim))."""
        obss, states = [], []
        for e, s in zip(self.envs, self._seeds):
            d = e.reset(seed=s)
            obss.append(np.stack([d[i] for i in range(e.n_agents)]))
            states.append(e.global_state())
        return np.stack(obss), np.stack(states)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """actions: (B,A) ints -> obs, state, rewards (B,A), dones (B,A), infos."""
        B, A = actions.shape
        obss, states, rews, dns, infos = [], [], [], [], []
        for b, e in enumerate(self.envs):
            ad = {i: int(actions[b, i]) for i in range(A)}
            o, r, d, info = e.step(ad)
            if all(d.values()):
                info = dict(info)
                info["episode_done"] = True
                self._seeds[b] += 1  # fresh layout next episode
                self._ep_count += 1
                o = e.reset(seed=self._seeds[b])
            obss.append(np.stack([o[i] for i in range(e.n_agents)]))
            states.append(e.global_state())
            rews.append([r[i] for i in range(e.n_agents)])
            dns.append([float(d[i]) for i in range(e.n_agents)])
            infos.append(info)
        return (
            np.stack(obss).astype(np.float32),
            np.stack(states).astype(np.float32),
            np.array(rews, dtype=np.float32),
            np.array(dns, dtype=np.float32),
            infos,
        )
