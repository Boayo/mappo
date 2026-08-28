from __future__ import annotations

from typing import Callable, Dict, Iterable, List

from ..core.config import MAPPOConfig
from ..scene_presets import SCENE_PRESETS
from .protocol import ContinuousMultiAgentEnvBackend

EnvBackendFactory = Callable[[MAPPOConfig], ContinuousMultiAgentEnvBackend]

_ENV_BACKEND_FACTORIES: Dict[str, EnvBackendFactory] = {}


def _legacy_macad_backend_factory(config: MAPPOConfig) -> ContinuousMultiAgentEnvBackend:
    from .macad.backend import LegacyMACADBackend

    return LegacyMACADBackend.from_config(config)


def register_env_backend(
    env_id: str,
    factory: EnvBackendFactory,
    *,
    replace: bool = True,
) -> None:
    key = str(env_id)
    if not replace and key in _ENV_BACKEND_FACTORIES:
        raise ValueError(f"Environment backend already registered for env_id={key!r}")
    _ENV_BACKEND_FACTORIES[key] = factory


def unregister_env_backend(env_id: str) -> None:
    _ENV_BACKEND_FACTORIES.pop(str(env_id), None)


def clear_env_backend_registry() -> None:
    _ENV_BACKEND_FACTORIES.clear()
    _register_builtin_legacy_backends()


def list_registered_env_backends() -> List[str]:
    return sorted(_ENV_BACKEND_FACTORIES)


def register_env_backends(
    env_ids: Iterable[str],
    factory: EnvBackendFactory,
    *,
    replace: bool = True,
) -> None:
    for env_id in env_ids:
        register_env_backend(env_id, factory, replace=replace)


def make_env_backend(config: MAPPOConfig) -> ContinuousMultiAgentEnvBackend:
    factory = _ENV_BACKEND_FACTORIES.get(str(config.env_id), _legacy_macad_backend_factory)
    return factory(config)


def _register_builtin_legacy_backends() -> None:
    register_env_backends(
        (preset.env_id for preset in SCENE_PRESETS.values()),
        _legacy_macad_backend_factory,
    )


_register_builtin_legacy_backends()
