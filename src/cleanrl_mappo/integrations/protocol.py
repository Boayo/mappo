from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

try:
    from typing import Protocol
except ImportError:  # pragma: no cover - py37 fallback
    from typing_extensions import Protocol

from ..core.config import AgentSpec


@dataclass(frozen=True)
class SceneMetadata:
    env_id: str
    ego_agent_id: str
    controlled_agents: Tuple[str, ...]
    agent_specs: Tuple[AgentSpec, ...]
    all_actor_ids: Tuple[str, ...]
    fixed_delta_seconds: float
    max_episode_steps: int
    frame_stack: int = 1
    discrete_actions: bool = False
    uses_image_obs: Optional[bool] = None


@dataclass(frozen=True)
class BackendStepResult:
    observations: Dict[str, Any]
    rewards: Dict[str, float]
    dones: Dict[str, bool]
    infos: Dict[str, Dict[str, Any]]


class ContinuousMultiAgentEnvBackend(Protocol):
    env_id: str
    raw_env: Any

    def scene_metadata(self) -> SceneMetadata:
        ...

    def actor_configs(self) -> Dict[str, Dict[str, Any]]:
        ...

    def reset(self) -> Dict[str, Any]:
        ...

    def step(self, action_dict: Dict[str, Any]) -> BackendStepResult:
        ...

    def current_measurements(self) -> Dict[str, Dict[str, Any]]:
        ...

    def current_planner_refs(
        self,
        controlled_agents: Sequence[str],
        lookahead_steps: int,
    ) -> Dict[str, Dict[str, Any]]:
        ...

    def force_full_reset(self) -> None:
        ...

    def apply_npc_reward_version(
        self,
        reward_version: str,
        *,
        ego_agent_id: str,
        controlled_agents: Sequence[str],
    ) -> None:
        ...

    def apply_frame_stack(self, frame_stack: int) -> None:
        ...

    def set_interceptor_enabled(self, enabled: bool) -> None:
        ...

    def set_route_follower_control_enabled(
        self,
        enabled: bool,
        *,
        ego_agent_id: str,
        controlled_agents: Sequence[str],
        steer_residual_span: float = 0.0,
        forward_residual_span: float = 0.0,
        use_forward_residual: bool = False,
        brake_guard_enabled: bool = True,
        brake_guard_threshold: float = 0.2,
        execution_mode: str = "behavior_residual",
        behavior_agent_behavior: str = "normal",
        target_speed_mps_by_actor: Optional[Mapping[str, float]] = None,
        target_speed_residual_span_mps: float = 0.0,
    ) -> None:
        ...

    def close(self) -> None:
        ...
