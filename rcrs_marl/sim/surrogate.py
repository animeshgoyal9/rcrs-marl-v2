"""Fast numpy surrogate of the RoboCup Rescue fire dynamics.

Captures the essential dynamics of the Java RCRS simulator without the
JVM/gRPC overhead:

* city of N buildings with 2-D positions and a continuous fieryness in [0, 1]
  (0 = safe; > ``ignite_threshold`` counts as burning)
* fire ignition, per-step growth, and spread to nearby buildings
* fire-brigade agents with position, water tank, movement speed
* extinguish action that consumes water and reduces fieryness in range
* refuge points where agents refill water
* fixed episode horizon (``max_steps``)

The whole step is vectorized numpy and runs at ~7,300 steps/s on CPU for
the configured map sizes (measured; vs ~5 steps/s for the original
Java-sim-over-gRPC loop, which also rebooted the simulator per episode).

The surrogate is intentionally *pessimistic*: fire spreads aggressively and
water is limited, so policies that work here transfer the right
coordination biases (split up, prioritize, refill proactively).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SurrogateConfig:
    n_buildings: int = 60
    n_agents: int = 3
    n_refuges: int = 2
    n_initial_fires: int = 4
    max_steps: int = 200
    spread_radius: float = 0.18
    spread_prob: float = 0.08
    growth_rate: float = 0.05
    ignite_threshold: float = 0.15
    agent_speed: float = 0.05
    extinguish_range: float = 0.12
    extinguish_power: float = 0.30
    water_capacity: float = 1.0
    water_per_step: float = 0.06
    refill_range: float = 0.10


@dataclass
class StepInfo:
    """Per-step diagnostics returned by :meth:`SurrogateCity.step`."""

    fieryness_before: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fieryness_after: np.ndarray = field(default_factory=lambda: np.zeros(0))
    extinguished_by_agent: np.ndarray = field(default_factory=lambda: np.zeros(0))
    newly_ignited: int = 0
    newly_extinguished: int = 0


def pick_spread_fires(
    rng: np.random.Generator, positions: np.ndarray, k: int
) -> np.ndarray:
    """Farthest-point selection: ``k`` buildings maximizing pairwise distance.

    Initial fires are spread across the map so agents must split up to cover
    them — training sees the coordination problem we actually test, instead
    of fires that can cluster in one corner.
    """
    n = len(positions)
    k = min(k, n)
    if k <= 0:
        return np.zeros(0, dtype=int)
    first = int(rng.integers(n))
    chosen = [first]
    dmin = np.linalg.norm(positions - positions[first], axis=1)
    dmin[first] = -1.0
    for _ in range(1, k):
        nxt = int(np.argmax(dmin))
        chosen.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(positions - positions[nxt], axis=1))
        dmin[nxt] = -1.0
    return np.array(chosen, dtype=int)


class SurrogateCity:
    """Vectorized numpy fire-spread + fire-brigade simulator.

    Parameters
    ----------
    config:
        Tuning knobs for the dynamics (see :class:`SurrogateConfig`).
    rng:
        ``np.random.Generator`` used for layout *and* dynamics. Pass a
        freshly seeded generator per episode for reproducibility.
    """

    def __init__(self, config: SurrogateConfig, rng: np.random.Generator) -> None:
        self.cfg = config
        self.rng = rng
        self.n = config.n_buildings
        self.a = config.n_agents
        self.t = 0
        # Layout (fixed for the episode).
        self.building_pos = self.rng.uniform(0.05, 0.95, size=(self.n, 2)).astype(np.float64)
        self.refuge_pos = self.rng.uniform(0.1, 0.9, size=(config.n_refuges, 2)).astype(np.float64)
        # Dynamic state.
        self.fieryness = np.zeros(self.n, dtype=np.float64)
        self.ever_burned = np.zeros(self.n, dtype=bool)
        self.agent_pos = self.rng.uniform(0.1, 0.9, size=(self.a, 2)).astype(np.float64)
        self.agent_water = np.ones(self.a, dtype=np.float64) * config.water_capacity
        # Precompute neighbor lists for spread (static per layout).
        self._compute_neighbors()
        # Ignite initial fires, spread out so agents must coordinate.
        idx = pick_spread_fires(self.rng, self.building_pos, config.n_initial_fires)
        self._ignite_fires(idx)

    def _compute_neighbors(self) -> None:
        d = np.linalg.norm(
            self.building_pos[:, None, :] - self.building_pos[None, :, :], axis=-1
        )
        self._neighbors = [
            np.flatnonzero((d[i] < self.cfg.spread_radius) & (d[i] > 0))
            for i in range(self.n)
        ]

    def _ignite_fires(self, idx: np.ndarray) -> None:
        self.fieryness[idx] = self.rng.uniform(0.3, 0.6, size=len(idx))
        self.ever_burned[idx] = True

    # ------------------------------------------------------------------ #
    # Core dynamics
    # ------------------------------------------------------------------ #
    def step(self, targets: np.ndarray) -> StepInfo:
        """Advance one timestep.

        Parameters
        ----------
        targets:
            Integer array of shape ``(n_agents,)``. ``targets[i] >= 0`` is a
            building index the agent drives toward; ``targets[i] == -1``
            sends the agent to its nearest refuge to refill water.

        Returns
        -------
        StepInfo with before/after fieryness and per-agent extinguish credit.
        """
        cfg = self.cfg
        info = StepInfo(fieryness_before=self.fieryness.copy())
        burning_before = self.fieryness > cfg.ignite_threshold

        # 1) Move agents toward their targets (greedy straight-line driving;
        #    low-level routing needs no learning).
        dest = np.empty((self.a, 2))
        for i, tgt in enumerate(targets):
            if int(tgt) == -1:
                j = int(np.argmin(np.linalg.norm(self.refuge_pos - self.agent_pos[i], axis=1)))
                dest[i] = self.refuge_pos[j]
            else:
                dest[i] = self.building_pos[int(tgt) % self.n]
        delta = dest - self.agent_pos
        dist = np.linalg.norm(delta, axis=1, keepdims=True)
        step_len = np.minimum(dist, cfg.agent_speed)
        self.agent_pos += np.where(dist > 1e-9, delta / np.maximum(dist, 1e-9) * step_len, 0.0)

        # 2) Extinguish: agents in range of a burning building spray water.
        info.extinguished_by_agent = np.zeros(self.a)
        burning = self.fieryness > cfg.ignite_threshold
        if burning.any():
            d_ab = np.linalg.norm(
                self.agent_pos[:, None, :] - self.building_pos[None, :, :], axis=-1
            )  # (A, N)
            in_range = (d_ab < cfg.extinguish_range) & burning[None, :] & (self.agent_water > 0)[:, None]
            # Each agent sprays its nearest in-range burning building.
            for i in range(self.a):
                cand = np.flatnonzero(in_range[i])
                if cand.size == 0:
                    continue
                b = cand[int(np.argmin(d_ab[i, cand]))]
                spray = cfg.extinguish_power * (0.4 + 0.6 * self.agent_water[i] / cfg.water_capacity)
                spray = min(spray, self.fieryness[b])
                self.fieryness[b] -= spray
                self.agent_water[i] = max(0.0, self.agent_water[i] - cfg.water_per_step)
                info.extinguished_by_agent[i] = spray

        # 3) Refill water at refuges.
        d_ar = np.linalg.norm(
            self.agent_pos[:, None, :] - self.refuge_pos[None, :, :], axis=-1
        )
        self.agent_water[d_ar.min(axis=1) < cfg.refill_range] = cfg.water_capacity

        # 4) Fire growth + spread.
        burning = self.fieryness > 0.0
        self.fieryness[burning] = np.minimum(1.0, self.fieryness[burning] + cfg.growth_rate)
        ignitable = ~self.ever_burned
        newly = np.zeros(self.n, dtype=bool)
        for i in np.flatnonzero(self.fieryness > cfg.ignite_threshold):
            for j in self._neighbors[i]:
                if ignitable[j] and self.rng.random() < cfg.spread_prob:
                    newly[j] = True
        if newly.any():
            self.fieryness[newly] = cfg.ignite_threshold + 0.05
            self.ever_burned[newly] = True
            ignitable[newly] = False

        burning_after = self.fieryness > cfg.ignite_threshold
        info.fieryness_after = self.fieryness.copy()
        info.newly_ignited = int((~burning_before & burning_after).sum())
        info.newly_extinguished = int((burning_before & ~burning_after).sum())
        self.t += 1
        return info

    # ------------------------------------------------------------------ #
    # Queries used by the env / evaluation
    # ------------------------------------------------------------------ #
    @property
    def burning(self) -> np.ndarray:
        return self.fieryness > self.cfg.ignite_threshold

    @property
    def done(self) -> bool:
        return self.t >= self.cfg.max_steps or not self.burning.any()

    @property
    def total_fieryness(self) -> float:
        return float(self.fieryness.sum())

    @property
    def n_burning(self) -> int:
        return int(self.burning.sum())

    @property
    def n_saved(self) -> int:
        """Buildings that never caught fire."""
        return int((~self.ever_burned).sum())

    def nearest_burning(self, pos: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (indices, distances) of the k nearest burning buildings."""
        b = np.flatnonzero(self.burning)
        if b.size == 0:
            return np.full(k, -1), np.full(k, np.inf)
        d = np.linalg.norm(self.building_pos[b] - pos, axis=1)
        order = np.argsort(d, kind="stable")[:k]
        idx = np.full(k, -1)
        dist = np.full(k, np.inf)
        idx[: len(order)] = b[order]
        dist[: len(order)] = d[order]
        return idx, dist
