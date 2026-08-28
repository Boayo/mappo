"""Environment integrations for CleanRL MAPPO."""

from .protocol import BackendStepResult, ContinuousMultiAgentEnvBackend, SceneMetadata
from .registry import (
    clear_env_backend_registry,
    list_registered_env_backends,
    make_env_backend,
    register_env_backend,
    register_env_backends,
    unregister_env_backend,
)

__all__ = [
    "BackendStepResult",
    "ContinuousMultiAgentEnvBackend",
    "SceneMetadata",
    "clear_env_backend_registry",
    "list_registered_env_backends",
    "make_env_backend",
    "register_env_backend",
    "register_env_backends",
    "unregister_env_backend",
]
