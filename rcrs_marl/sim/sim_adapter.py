"""Backend-agnostic simulator interface.

The original 2020 project talked to the Java RoboCup Rescue simulator over
gRPC (ports 20001/20002/20003 for building info / rewards / agent info) and
— critically — rebooted the whole simulator on every ``env.step()`` and
every ``reset()`` (~5 steps/sec, plus 11–14 s resets).

This module defines a :class:`SimAdapter` protocol with the *same*
``reset``/``step`` surface the env needs, so the numpy surrogate and the
real Java sim are interchangeable. :class:`JavaSimAdapter` documents exactly
how to wire the real sim back in; it is intentionally *not* implemented
here (it needs the compiled ``rcrs-server-master`` + ``rcrs-adf-sample``
JVM processes from the original repo).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

# Ports used by the original project's gRPC bridge (kept for compatibility).
BUILDING_PORT = 20001
REWARD_PORT = 20002
AGENT_PORT = 20003


@dataclass
class SimState:
    """Normalized snapshot every backend must provide each step."""

    building_pos: np.ndarray      # (N, 2) in [0, 1]
    fieryness: np.ndarray         # (N,) in [0, 1]
    ever_burned: np.ndarray       # (N,) bool
    agent_pos: np.ndarray         # (A, 2) in [0, 1]
    agent_water: np.ndarray       # (A,) in [0, 1] fraction of capacity
    refuge_pos: np.ndarray        # (R, 2) in [0, 1]
    t: int                        # elapsed timesteps
    max_steps: int
    # Optional real-map geometry (present for GML-backed cities only).
    building_polys: "np.ndarray | None" = None  # object array of (P, 2) polys
    road_polys: "np.ndarray | None" = None      # object array of (P, 2) polys
    road_lines: "np.ndarray | None" = None      # (L, 2, 2) road-graph segments
    map_name: str = ""


@dataclass
class SimStepInfo:
    fieryness_before: np.ndarray
    fieryness_after: np.ndarray
    extinguished_by_agent: np.ndarray  # (A,) fieryness removed per agent
    newly_ignited: int
    newly_extinguished: int


class SimAdapter(Protocol):
    """Minimal contract between the MARL env and any simulator backend."""

    n_buildings: int
    n_agents: int

    def reset(self, rng: np.random.Generator) -> SimState: ...
    def step(self, targets: np.ndarray) -> tuple[SimState, SimStepInfo]: ...
    # targets[i]: building index >= 0, or -1 == "go refill at nearest refuge"


class SurrogateAdapter:
    """Thin wrapper exposing :class:`SurrogateCity` as a :class:`SimAdapter`."""

    def __init__(self, city_factory) -> None:
        self._factory = city_factory
        self._city = None

    @property
    def n_buildings(self) -> int:
        return self._factory.config.n_buildings

    @property
    def n_agents(self) -> int:
        return self._factory.config.n_agents

    def reset(self, rng: np.random.Generator) -> SimState:
        from rcrs_marl.sim.surrogate import SurrogateCity

        self._city = SurrogateCity(self._factory.config, rng)
        return self._snapshot()

    def step(self, targets: np.ndarray) -> tuple[SimState, SimStepInfo]:
        from rcrs_marl.sim.surrogate import StepInfo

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
        return SimState(
            building_pos=c.building_pos,
            fieryness=c.fieryness,
            ever_burned=c.ever_burned,
            agent_pos=c.agent_pos,
            agent_water=c.agent_water / c.cfg.water_capacity,
            refuge_pos=c.refuge_pos,
            t=c.t,
            max_steps=c.cfg.max_steps,
        )


class JavaSimAdapter:
    """How to plug the REAL Java RCRS simulator back in.

    The original repo (``~/workspace/github/animeshgoyal9/
    RoboCup_Rescue_Simulator_Gym_Integration``) already contains everything
    needed: the Gradle-built ``rcrs-server-master``, the ``rcrs-adf-sample``
    agent client, and the protobuf/gRPC bridge
    (``PyRCRSClient`` / ``JavaRCRSServer`` / ``ProtoBuilder``).

    To implement this class you would:

    1. Start the sim ONCE as a persistent service (do NOT reboot per step —
       that was the original's fatal performance bug). Keep one JVM alive
       and issue scenario resets through the kernel's ``--reset`` path.
    2. In ``reset(rng)``: load a scenario whose ignition buildings are drawn
       from ``rng`` (edit the scenario config before launch, or use the
       kernel's precompute hooks), then query building/agent/refuge state.
    3. In ``step(targets)``: send one ``Action(agent_id, building_id)`` per
       agent over the agent-port stub (use the refuge's building id for
       ``targets[i] == -1``), advance the kernel exactly ONE timestep
       (the original let the sim free-run behind sleeps — replace with a
       deterministic single-step call), then query the building/agent stubs.
    4. Normalize coordinates to [0, 1] using the map bounds, map the Java
       fieryness enum (0–8) to [0, 1] via ``fieryness / 8``.

    Expected throughput after fixing the reboot-per-step bug: the Java kernel
    itself steps in milliseconds; the gRPC round-trip dominates, so ~50–200
    steps/sec is realistic — 10–40x the original, enough for real training.
    """

    def __init__(self, *args, **kwargs) -> None:  # pragma: no cover
        raise NotImplementedError(
            "JavaSimAdapter is documentation, not code: it requires the compiled "
            "JVM artifacts from the original repository. See the docstring."
        )
