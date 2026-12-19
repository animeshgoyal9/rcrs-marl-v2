"""Environment package."""

from rcrs_marl.envs.rcrs_env import (
    RCRSMultiAgentEnv,
    EnvConfig,
    RewardWeights,
    CurriculumPhase,
)

__all__ = ["RCRSMultiAgentEnv", "EnvConfig", "RewardWeights", "CurriculumPhase"]
