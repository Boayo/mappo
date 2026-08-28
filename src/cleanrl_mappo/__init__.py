"""CleanRL MAPPO public compatibility exports."""

from .core.config import AgentSpec, MAPPOConfig
from .core.networks import MAPPOPolicyValueNet
from .integrations.protocol import ContinuousMultiAgentEnvBackend, SceneMetadata
from .integrations.registry import make_env_backend, register_env_backend, unregister_env_backend
from .integrations.macad.adapter import MACADAdapter, TJunctionAdapter

__all__ = [
    "AgentSpec",
    "ContinuousMultiAgentEnvBackend",
    "MAPPOConfig",
    "MACADAdapter",
    "SceneMetadata",
    "TJunctionAdapter",
    "MAPPOPolicyValueNet",
    "make_env_backend",
    "register_env_backend",
    "unregister_env_backend",
]
