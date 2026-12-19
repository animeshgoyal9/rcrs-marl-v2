"""Build typed config objects from loaded YAML dicts."""

from __future__ import annotations

from typing import Any

from rcrs_marl.algos.mappo import MAPPOConfig
from rcrs_marl.envs.rcrs_env import CurriculumPhase, EnvConfig, RewardWeights
from rcrs_marl.sim.surrogate import SurrogateConfig


def build_env_config(d: dict[str, Any]) -> EnvConfig:
    sim_keys = {f for f in SurrogateConfig.__dataclass_fields__}
    sim = SurrogateConfig(**{k: v for k, v in d.get("sim", {}).items() if k in sim_keys})
    rew_keys = {f for f in RewardWeights.__dataclass_fields__}
    rew = RewardWeights(**{k: v for k, v in d.get("rewards", {}).items() if k in rew_keys})
    phases = [CurriculumPhase(**p) for p in d.get("curriculum", [])]
    return EnvConfig(
        n_targets=d.get("n_targets", 8),
        k_nearest_obs=d.get("k_nearest_obs", 8),
        agent_id_dim=d.get("agent_id_dim", 4),
        rewards=rew,
        base_sim=sim,
        curriculum=phases,
    )


def build_algo_config(d: dict[str, Any]) -> MAPPOConfig:
    keys = {f for f in MAPPOConfig.__dataclass_fields__}
    return MAPPOConfig(**{k: v for k, v in d.items() if k in keys})
