"""Run the surrogate fire dynamics on a REAL RoboCup Rescue GML map.

:class:`GmlCity` reuses every line of :class:`SurrogateCity` dynamics
(movement, extinguishing, refills, growth, spread) but places buildings,
refuges, agents and initial fires at their true positions from a parsed
GML map instead of a random scatter. Coordinates are normalized to the
[0, 1] square via the map bounding box, so observations stay in the same
distribution the policy was trained on and the trained checkpoint runs
zero-shot.

:class:`GmlAdapter` exposes the city through the :class:`SimAdapter`
protocol, additionally carrying building/road geometry in the snapshot
for the viewer-style renderer.
"""

from __future__ import annotations

import numpy as np

from rcrs_marl.sim.sim_adapter import SimAdapter, SimState, SimStepInfo
from rcrs_marl.sim.surrogate import SurrogateCity, SurrogateConfig, pick_spread_fires
from rcrs_marl.sim.gml_loader import GmlMap


def tune_spread_radius(centroids: np.ndarray, k: int = 3) -> float:
    """Pick a spread radius giving ~k neighbors per building on average.

    Uses the median distance to the k-th nearest neighbor, so fire spread
    behaves comparably to the random training layouts regardless of the
    map's building density.
    """
    d = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    kth = np.sort(d, axis=1)[:, k - 1]
    return float(np.median(kth))


class GmlCity(SurrogateCity):
    """Surrogate dynamics on real GML geometry (normalized to [0, 1])."""

    def __init__(
        self,
        config: SurrogateConfig,
        rng: np.random.Generator,
        gml: GmlMap,
    ) -> None:
        self.cfg = config
        self.rng = rng
        self.gml = gml
        self.n = gml.n_buildings
        self.a = config.n_agents
        self.t = 0

        # Layout from the real map (already normalized to [0, 1]).
        self.building_pos = gml.centroids.astype(np.float64)
        if gml.refuge_ids:
            self.refuge_pos = np.array(
                [gml.centroids[gml.id_to_idx[r]] for r in gml.refuge_ids[: config.n_refuges]],
                dtype=np.float64,
            )
        else:  # fallback: random buildings as refuges
            idx = rng.choice(self.n, size=config.n_refuges, replace=False)
            self.refuge_pos = gml.centroids[idx].astype(np.float64)

        # Dynamic state.
        self.fieryness = np.zeros(self.n, dtype=np.float64)
        self.ever_burned = np.zeros(self.n, dtype=bool)
        # Fire brigades start at their scenario buildings (+ small jitter),
        # exactly like the original simulator.
        starts = []
        bids = gml.brigade_ids or gml.refuge_ids
        for i in range(self.a):
            b = bids[i % len(bids)] if bids else None
            p = gml.centroids[gml.id_to_idx[b]] if b else rng.uniform(0.1, 0.9, 2)
            starts.append(p + rng.normal(0, 0.01, 2))
        self.agent_pos = np.clip(np.array(starts, dtype=np.float64), 0.0, 1.0)
        self.agent_water = np.ones(self.a, dtype=np.float64) * config.water_capacity

        self._compute_neighbors()
        # Ignite the scenario's initial fires (faithful to the original).
        if gml.fire_ids:
            idx = np.array([gml.id_to_idx[f] for f in gml.fire_ids], dtype=int)
        else:
            idx = pick_spread_fires(rng, self.building_pos, config.n_initial_fires)
        self._ignite_fires(idx)


class GmlAdapter:
    """Expose :class:`GmlCity` as a :class:`SimAdapter` (+ map geometry)."""

    def __init__(self, gml: GmlMap, config: SurrogateConfig) -> None:
        config = SurrogateConfig(**{**config.__dict__, "n_buildings": gml.n_buildings})
        self._gml = gml
        self._config = config
        self._city: GmlCity | None = None

    @property
    def n_buildings(self) -> int:
        return self._gml.n_buildings

    @property
    def n_agents(self) -> int:
        return self._config.n_agents

    def reset(self, rng: np.random.Generator) -> SimState:
        self._city = GmlCity(self._config, rng, self._gml)
        return self._snapshot()

    def step(self, targets: np.ndarray) -> tuple[SimState, SimStepInfo]:
        raw = self._city.step(targets)
        info = SimStepInfo(
            fieryness_before=raw.fieryness_before,
            fieryness_after=raw.fieryness_after,
            extinguished_by_agent=raw.extinguished_by_agent,
            newly_ignited=raw.newly_ignited,
            newly_extinguished=raw.newly_extinguished,
        )
        return self._snapshot(), info

    def _snapshot(self) -> SimState:
        c = self._city
        polys = np.empty(len(self._gml.building_polys), dtype=object)
        polys[:] = self._gml.building_polys
        rpolys = np.empty(len(self._gml.road_polys), dtype=object)
        rpolys[:] = self._gml.road_polys
        return SimState(
            building_pos=c.building_pos,
            fieryness=c.fieryness,
            ever_burned=c.ever_burned,
            agent_pos=c.agent_pos,
            agent_water=c.agent_water / c.cfg.water_capacity,
            refuge_pos=c.refuge_pos,
            t=c.t,
            max_steps=c.cfg.max_steps,
            building_polys=polys,
            road_polys=rpolys,
            road_lines=self._gml.road_lines,
            map_name=self._gml.name,
        )
