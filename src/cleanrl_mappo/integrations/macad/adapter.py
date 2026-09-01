from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from ...core.config import MAPPOConfig, normalize_npc_reward_version
from ...core.vehicle_dynamics import resolve_vehicle_role_override
from ..protocol import ContinuousMultiAgentEnvBackend, SceneMetadata
from ..registry import make_env_backend
from .backend import LegacyMACADBackend


@dataclass
class StepExtras:
    alive_mask: Dict[str, float]
    critic_obs: Dict[str, np.ndarray]
    image_obs: Optional[Dict[str, np.ndarray]]
    state_dict: Dict[str, np.ndarray]
    critic_motion_dict: Dict[str, np.ndarray]
    planner_ref_dict: Dict[str, Dict[str, Any]]
    episode_done: bool


class MACADAdapter:
    """Backend-agnostic continuous-control adapter with MACAD-compatible outputs."""

    def __init__(
        self,
        config: MAPPOConfig,
        env_factory: Optional[Callable[[], Any]] = None,
        backend: Optional[ContinuousMultiAgentEnvBackend] = None,
    ) -> None:
        self.config = config
        self._backend = self._resolve_backend(env_factory=env_factory, backend=backend)
        self._apply_frame_stack_request()
        self.env = getattr(self._backend, "raw_env", self._backend)
        self._scene_metadata = self._backend.scene_metadata()
        self._actor_configs = self._backend.actor_configs()
        self._all_actor_ids = list(self._scene_metadata.all_actor_ids) if self._scene_metadata.all_actor_ids else [config.ego_agent_id, *config.controlled_agents]
        self._sync_scene_config_from_backend(self._scene_metadata)
        self._apply_npc_reward_version_override()
        self.controlled_agents = list(config.controlled_agents)
        self.agent_specs = {spec.agent_id: spec for spec in config.agent_specs()}
        self._family_vocab = self._build_family_vocab()
        self._agent_done = {agent_id: False for agent_id in self.controlled_agents}
        self._prev_controlled_npc_collisions = {agent_id: 0.0 for agent_id in self.controlled_agents}
        self._max_env_steps = int(self._scene_metadata.max_episode_steps)
        self._episode_step = 0
        self._reset_signal_episode_state()
        self._neutral_action = np.zeros(2, dtype=np.float32)
        self.actor_obs_dim = None
        self.critic_obs_dim = None
        self.image_shape = None
        self.uses_image_obs = False
        self._backend.set_interceptor_enabled(False)
        curriculum_setter = getattr(self._backend, "configure_scenario_curriculum", None)
        if callable(curriculum_setter):
            curriculum_setter(
                level=self.config.scenario_curriculum_level,
                seed=self.config.scenario_curriculum_seed,
                position_jitter_m=self.config.scenario_position_jitter_m,
                speed_jitter_mps=self.config.scenario_speed_jitter_mps,
                signal_phase_jitter_s=self.config.scenario_signal_phase_jitter_s,
            )

    def _resolve_backend(
        self,
        *,
        env_factory: Optional[Callable[[], Any]],
        backend: Optional[ContinuousMultiAgentEnvBackend],
    ) -> ContinuousMultiAgentEnvBackend:
        if backend is not None and env_factory is not None:
            raise ValueError("Pass either env_factory or backend, not both.")
        if backend is not None:
            return backend
        if env_factory is not None:
            candidate = env_factory()
            if hasattr(candidate, "scene_metadata") and hasattr(candidate, "current_measurements"):
                return candidate
            return LegacyMACADBackend(config=self.config, raw_env=candidate)
        return make_env_backend(self.config)

    def _build_family_vocab(self) -> Dict[str, int]:
        families = sorted({spec.vehicle_family for spec in self.config.agent_specs()})
        return {family: index for index, family in enumerate(families)}

    def _sync_scene_config_from_backend(self, metadata: SceneMetadata) -> None:
        if bool(metadata.discrete_actions):
            raise ValueError(
                f"Environment {self.config.env_id!r} declares discrete_actions=True. "
                "The current CleanRL MAPPO stack expects continuous [forward, steer] controls."
            )
        self.config.configure_scene(
            ego_agent_id=metadata.ego_agent_id,
            controlled_agents=metadata.controlled_agents,
            agent_specs=metadata.agent_specs,
        )
        self.config.fixed_delta_seconds = float(metadata.fixed_delta_seconds)
        self.config.max_episode_steps = min(self.config.max_episode_steps, int(metadata.max_episode_steps))
        self.config.frame_stack = int(metadata.frame_stack)
        self._all_actor_ids = list(metadata.all_actor_ids) if metadata.all_actor_ids else [self.config.ego_agent_id, *self.config.controlled_agents]

    def _apply_frame_stack_request(self) -> None:
        requested_frame_stack = int(
            self.config.frame_stack_override
            if self.config.frame_stack_override is not None
            else self.config.frame_stack
        )
        self._backend.apply_frame_stack(requested_frame_stack)

    def _apply_npc_reward_version_override(self) -> None:
        reward_version = normalize_npc_reward_version(self.config.npc_reward_version)
        self._backend.apply_npc_reward_version(
            reward_version,
            ego_agent_id=self.config.ego_agent_id,
            controlled_agents=self.config.controlled_agents,
        )
        self._actor_configs = self._backend.actor_configs()

    def _apply_route_control_mode_override(self) -> None:
        enabled = self.config.route_control_mode in {
            "follower",
            "steer_residual",
            "speed_steer_residual",
            "target_speed_route",
            "policy_direct_route",
        }
        steer_span = (
            float(self.config.rl_steer_residual_span)
            if self.config.route_control_mode in {
                "steer_residual",
                "speed_steer_residual",
                "target_speed_route",
                "policy_direct_route",
            }
            else 0.0
        )
        forward_span = 0.0
        target_speed_residual_span = (
            float(self.config.rl_speed_residual_span)
            if self.config.route_control_mode == "speed_steer_residual"
            else 0.0
        )
        setter = getattr(self._backend, "set_route_follower_control_enabled", None)
        if callable(setter):
            route_follower_speed_overrides = self.config.route_follower_target_speed_overrides()
            target_speed_mps_by_actor = {
                spec.agent_id: resolve_vehicle_role_override(
                    route_follower_speed_overrides,
                    spec,
                    self.config.route_follower_target_speed,
                )
                for spec in self.config.agent_specs()
                if spec.agent_id in self.config.controlled_agents
            }
            setter(
                enabled,
                ego_agent_id=self.config.ego_agent_id,
                controlled_agents=self.config.controlled_agents,
                steer_residual_span=steer_span,
                forward_residual_span=forward_span,
                use_forward_residual=False,
                brake_guard_enabled=self.config.route_follower_brake_guard_enabled,
                brake_guard_threshold=self.config.route_follower_brake_guard_threshold,
                execution_mode=self.config.route_follower_execution_mode,
                behavior_agent_behavior=self.config.behavior_agent_behavior,
                target_speed_mps_by_actor=target_speed_mps_by_actor,
                target_speed_residual_span_mps=target_speed_residual_span,
            )
            self._actor_configs = self._backend.actor_configs()

    def apply_route_control_mode_override(self) -> None:
        self._apply_route_control_mode_override()

    def configure_evaluation_policy(self, evaluation_policy: str) -> None:
        setter = getattr(self._backend, "configure_evaluation_policy", None)
        if not callable(setter):
            if str(evaluation_policy).strip().lower() != "mappo":
                raise RuntimeError(
                    "The selected environment backend does not support evaluation-only policies."
                )
            return
        setter(
            evaluation_policy,
            ego_agent_id=self.config.ego_agent_id,
            controlled_agents=self.config.controlled_agents,
        )
        self._actor_configs = self._backend.actor_configs()

    def _team_reward_defaults(self) -> Tuple[float, float, float, float]:
        legacy_values = (
            float(self.config.team_collision_to_ego_bonus),
            float(self.config.team_ego_offroad_bonus),
            float(self.config.team_ego_otherlane_bonus),
            float(self.config.team_internal_collision_penalty),
        )
        if any(value != 0.0 for value in legacy_values):
            return legacy_values
        reward_version = normalize_npc_reward_version(self.config.npc_reward_version)
        if reward_version in {"advrs_hybrid_localff", "advrs_hybrid_localff_speedgoal"}:
            return (10.0, 1.0, 1.0, 0.0)
        if reward_version == "advrs_hybrid":
            return (20.0, 1.0, 1.0, 0.0)
        if reward_version == "advrs_shared":
            return (80.0, 4.0, 4.0, 0.0)
        return (0.0, 0.0, 0.0, 0.0)

    def _team_event_active(
        self,
        infos: Sequence[Dict[str, Any]],
        *,
        event_name: str,
        fallback_component: Optional[str] = None,
    ) -> bool:
        event_component = f"team_event_{event_name}"
        if any(self._reward_component(info, event_component) > 0.0 for info in infos):
            return True
        if fallback_component is None:
            return False
        return any(self._reward_component(info, fallback_component) > 0.0 for info in infos)

    def _metadata_vector(self, agent_id: str) -> np.ndarray:
        spec = self.agent_specs[agent_id]
        parts = []
        if self.config.include_vehicle_family_onehot:
            family_onehot = np.zeros(len(self._family_vocab), dtype=np.float32)
            family_onehot[self._family_vocab[spec.vehicle_family]] = 1.0
            parts.append(family_onehot)
        if self.config.dynamics_conditioning_enabled:
            dynamics = np.asarray(spec.dynamics_vector, dtype=np.float32)
            if dynamics.shape != (int(self.config.dynamics_dim),):
                raise ValueError(
                    f"agent {agent_id!r} dynamics vector must have shape "
                    f"({self.config.dynamics_dim},), got {dynamics.shape}"
                )
            parts.append(dynamics)
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts, axis=0)

    def _signal_actor_obs_features(
        self,
        measurement: Optional[Dict[str, Any]],
        alive: float,
    ) -> np.ndarray:
        if not self.config.signal_observation_enabled:
            return np.zeros(0, dtype=np.float32)
        # [red, yellow, green, unknown, normalized stop distance, crossed].
        # Remaining phase time is deliberately hidden from both networks.
        features = np.asarray([0.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)
        if alive <= 0.0 or not measurement:
            return features
        if float(measurement.get("stopline_info_valid", 0.0) or 0.0) <= 0.0:
            return features
        features[:] = 0.0
        state = str(measurement.get("traffic_light_state", "unknown")).strip().lower()
        state_index = {"red": 0, "yellow": 1, "green": 2}.get(state, 3)
        features[state_index] = 1.0
        distance = max(float(measurement.get("stopline_distance_m", 0.0) or 0.0), 0.0)
        features[4] = np.clip(
            distance / max(float(self.config.signal_stop_distance_norm_m), 1e-6),
            0.0,
            1.0,
        )
        features[5] = float(bool(measurement.get("crossed_stopline", False)))
        return features

    def _signal_critic_obs_features(
        self,
        measurement: Optional[Dict[str, Any]],
        alive: float,
    ) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)

    def _reset_signal_episode_state(self) -> None:
        agents = list(getattr(self, "controlled_agents", ()))
        self._previous_stop_distance = {agent_id: None for agent_id in agents}
        self._previous_crossed_stopline = {agent_id: False for agent_id in agents}
        self._red_crossed = {agent_id: False for agent_id in agents}
        self._red_crossing_event = {agent_id: False for agent_id in agents}
        self._previous_collision_to_ego = {agent_id: 0.0 for agent_id in agents}
        self._raw_collision_event_count = {agent_id: 0 for agent_id in agents}
        self._valid_collision_event_count = {agent_id: 0 for agent_id in agents}
        self._invalid_red_collision_event_count = {agent_id: 0 for agent_id in agents}
        self._raw_ttfc = {agent_id: None for agent_id in agents}
        self._valid_ttfc = {agent_id: None for agent_id in agents}

    def _update_signal_events(self, agent_id: str, info: Dict[str, Any]) -> None:
        valid = bool(info.get("stopline_info_valid", False))
        crossed = bool(info.get("crossed_stopline", False)) if valid else False
        distance = float(info.get("stopline_distance_m", 0.0) or 0.0) if valid else None
        backend_edge = bool(info.get("stopline_crossing_event", False)) if valid else False
        speed = float(info.get("forward_speed", info.get("speed", 0.0)) or 0.0)
        state = str(info.get("traffic_light_state", "unknown")).strip().lower()
        red_event = bool(
            self.config.signal_event_detection_enabled
            and backend_edge
            and state == "red"
            and speed > 0.5
            and not self._red_crossed[agent_id]
        )
        self._red_crossing_event[agent_id] = red_event
        if red_event:
            self._red_crossed[agent_id] = True

        collision_value = float(info.get("collision_to_ego", 0.0) or 0.0)
        collision_event = collision_value > self._previous_collision_to_ego[agent_id]
        invalid_event = bool(collision_event and self._red_crossed[agent_id])
        valid_event = bool(collision_event and not invalid_event)
        if collision_event:
            self._raw_collision_event_count[agent_id] += 1
            if self._raw_ttfc[agent_id] is None:
                self._raw_ttfc[agent_id] = self._episode_step * float(self.config.fixed_delta_seconds)
        if valid_event:
            self._valid_collision_event_count[agent_id] += 1
            if self._valid_ttfc[agent_id] is None:
                self._valid_ttfc[agent_id] = self._episode_step * float(self.config.fixed_delta_seconds)
        if invalid_event:
            self._invalid_red_collision_event_count[agent_id] += 1

        self._previous_collision_to_ego[agent_id] = collision_value
        self._previous_stop_distance[agent_id] = distance
        self._previous_crossed_stopline[agent_id] = crossed
        info.update({
            "red_crossing_event": float(red_event),
            "red_crossed": float(self._red_crossed[agent_id]),
            "raw_collision_event": float(collision_event),
            "valid_collision_event": float(valid_event),
            "invalid_red_collision_event": float(invalid_event),
            "raw_collision_event_count": self._raw_collision_event_count[agent_id],
            "valid_collision_event_count": self._valid_collision_event_count[agent_id],
            "invalid_red_collision_event_count": self._invalid_red_collision_event_count[agent_id],
            "episode_has_raw_collision": float(self._raw_collision_event_count[agent_id] > 0),
            "episode_has_valid_collision": float(self._valid_collision_event_count[agent_id] > 0),
            "episode_has_invalid_red_collision": float(self._invalid_red_collision_event_count[agent_id] > 0),
            "raw_TTFC": self._raw_ttfc[agent_id],
            "valid_TTFC": self._valid_ttfc[agent_id],
        })

    def _is_collision(self, info: Dict[str, Any]) -> bool:
        return bool(
            info.get("collision_vehicles", 0) > 0
            or info.get("collision_pedestrians", 0) > 0
            or info.get("collision_other", 0) > 0
            or info.get("collision_to_ego", 0) > 0
        )

    def _dead_image(self) -> Optional[np.ndarray]:
        if self.image_shape is None:
            return None
        return np.zeros(self.image_shape, dtype=np.float32)

    def _state_from_measurement(self, measurement: Optional[Dict[str, Any]]) -> np.ndarray:
        if not measurement:
            return np.zeros(self.config.state_dim, dtype=np.float32)
        yaw_rad = math.radians(float(measurement.get("yaw", 0.0)))
        speed = float(measurement.get("forward_speed", measurement.get("speed", 0.0)))
        return np.asarray(
            [
                float(measurement.get("x", 0.0)),
                float(measurement.get("y", 0.0)),
                yaw_rad,
                speed,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _critic_motion_from_measurement(
        measurement: Optional[Dict[str, Any]],
    ) -> np.ndarray:
        """Return raw shared-PPO state without altering legacy MAPPO state."""
        if not measurement:
            return np.zeros(4, dtype=np.float32)
        return np.asarray(
            [
                float(
                    measurement.get(
                        "velocity_longitudinal_mps",
                        measurement.get("forward_speed", measurement.get("speed", 0.0)),
                    )
                ),
                float(measurement.get("velocity_lateral_mps", 0.0)),
                float(measurement.get("gear", 0.0)),
                float(measurement.get("current_steer", 0.0)),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    @staticmethod
    def _payload_float(payload: Optional[Dict[str, Any]], key: str, default: float = 0.0) -> float:
        if payload is None:
            return float(default)
        try:
            return float(payload.get(key, default))
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _payload_int(payload: Optional[Dict[str, Any]], key: str, default: int = 0) -> int:
        if payload is None:
            return int(default)
        try:
            return int(payload.get(key, default))
        except (TypeError, ValueError):
            return int(default)

    @staticmethod
    def _finite_values(*values: float) -> bool:
        return all(math.isfinite(float(value)) for value in values)

    def _route_base_target_speed(self, agent_id: str) -> float:
        spec = self.agent_specs[agent_id]
        overrides = self.config.route_follower_target_speed_overrides()
        return resolve_vehicle_role_override(
            overrides, spec, self.config.route_follower_target_speed
        )

    def _route_actor_obs_features(
        self,
        agent_id: str,
        measurement: Optional[Dict[str, Any]],
        planner_ref: Optional[Dict[str, Any]],
        alive: float,
    ) -> np.ndarray:
        if not self.config.route_actor_obs_enabled:
            return np.zeros(0, dtype=np.float32)
        features = np.zeros(8, dtype=np.float32)
        if alive <= 0.0 or not measurement:
            return features

        queue_len = self._payload_int(planner_ref, "queue_len", 0)
        if queue_len <= 0:
            return features

        state = self._state_from_measurement(measurement)
        current_x = float(state[0])
        current_y = float(state[1])
        current_yaw = float(state[2])
        target_x = self._payload_float(planner_ref, "target_x", 0.0)
        target_y = self._payload_float(planner_ref, "target_y", 0.0)
        lookahead_x = self._payload_float(planner_ref, "lookahead_x", 0.0)
        lookahead_y = self._payload_float(planner_ref, "lookahead_y", 0.0)
        lookahead_yaw = self._payload_float(planner_ref, "lookahead_yaw", 0.0)
        if not self._finite_values(
            current_x,
            current_y,
            current_yaw,
            target_x,
            target_y,
            lookahead_x,
            lookahead_y,
            lookahead_yaw,
        ):
            return features

        cos_yaw = math.cos(current_yaw)
        sin_yaw = math.sin(current_yaw)

        def local_delta(point_x: float, point_y: float) -> Tuple[float, float]:
            dx_world = point_x - current_x
            dy_world = point_y - current_y
            dx_local = dx_world * cos_yaw + dy_world * sin_yaw
            dy_local = -dx_world * sin_yaw + dy_world * cos_yaw
            return dx_local, dy_local

        lookahead_dx, lookahead_dy = local_delta(lookahead_x, lookahead_y)
        target_dx, target_dy = local_delta(target_x, target_y)
        norm_distance = max(float(self.config.route_actor_obs_norm_distance), 1e-6)
        norm_speed = max(float(self.config.route_actor_obs_norm_speed), 1e-6)
        yaw_error = self._wrap_angle(lookahead_yaw - current_yaw)
        base_target_speed = self._route_base_target_speed(agent_id)
        features[:] = np.asarray(
            [
                np.clip(lookahead_dx / norm_distance, -1.0, 1.0),
                np.clip(lookahead_dy / norm_distance, -1.0, 1.0),
                np.clip(target_dx / norm_distance, -1.0, 1.0),
                np.clip(target_dy / norm_distance, -1.0, 1.0),
                math.sin(yaw_error),
                math.cos(yaw_error),
                1.0,
                np.clip(base_target_speed / norm_speed, -1.0, 1.0),
            ],
            dtype=np.float32,
        )
        return features

    def _current_measurements(self) -> Dict[str, Dict[str, Any]]:
        measurements = self._backend.current_measurements()
        return {agent_id: dict(measurements.get(agent_id, {})) for agent_id in self.controlled_agents}

    def _empty_planner_ref(self) -> Dict[str, Any]:
        return {
            "target_x": 0.0,
            "target_y": 0.0,
            "target_yaw": 0.0,
            "lookahead_x": 0.0,
            "lookahead_y": 0.0,
            "lookahead_yaw": 0.0,
            "queue_len": 0,
            "road_option_id": -1,
        }

    def _current_planner_refs(self) -> Dict[str, Dict[str, Any]]:
        if not hasattr(self._backend, "current_planner_refs"):
            return {agent_id: self._empty_planner_ref() for agent_id in self.controlled_agents}
        refs = self._backend.current_planner_refs(
            self.controlled_agents,
            int(self.config.planner_lookahead_steps),
        )
        normalized: Dict[str, Dict[str, Any]] = {}
        for agent_id in self.controlled_agents:
            payload = self._empty_planner_ref()
            payload.update(dict(refs.get(agent_id, {})))
            normalized[agent_id] = payload
        return normalized

    def _encode_single_obs(
        self,
        agent_id: str,
        raw_obs: Any,
        alive: float,
        measurement: Optional[Dict[str, Any]] = None,
        planner_ref: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        metadata = self._metadata_vector(agent_id)
        route_features = self._route_actor_obs_features(agent_id, measurement, planner_ref, alive)
        signal_features = self._signal_actor_obs_features(measurement, alive)
        alive_feature = np.asarray([alive], dtype=np.float32)
        if raw_obs is None:
            if self.uses_image_obs or self.image_shape is not None:
                vector_obs = np.concatenate(
                    [
                        np.zeros(self.config.measurement_dim, dtype=np.float32),
                        metadata,
                        route_features,
                        signal_features,
                        alive_feature,
                    ],
                    axis=0,
                )
                return vector_obs.astype(np.float32, copy=False), self._dead_image()
            vector_obs = np.concatenate(
                [
                    np.zeros(self.config.imitation_feature_dim, dtype=np.float32),
                    np.zeros(self.config.measurement_dim, dtype=np.float32),
                    metadata,
                    route_features,
                    signal_features,
                    alive_feature,
                ],
                axis=0,
            )
            return vector_obs.astype(np.float32, copy=False), None

        if isinstance(raw_obs, (tuple, list)) and len(raw_obs) == 2:
            first = np.asarray(raw_obs[0], dtype=np.float32)
            second = np.asarray(raw_obs[1], dtype=np.float32).reshape(-1)
            if first.ndim >= 3:
                image = np.transpose(first, (2, 0, 1)).astype(np.float32, copy=False)
                if self.image_shape is None:
                    self.image_shape = image.shape
                self.uses_image_obs = True
                vector_obs = np.concatenate([second, metadata, route_features, signal_features, alive_feature], axis=0)
                return vector_obs.astype(np.float32, copy=False), image
            vector_obs = np.concatenate([first.reshape(-1), second, metadata, route_features, signal_features, alive_feature], axis=0)
            return vector_obs.astype(np.float32, copy=False), None

        first = np.asarray(raw_obs, dtype=np.float32)
        if first.ndim >= 3:
            image = np.transpose(first, (2, 0, 1)).astype(np.float32, copy=False)
            if self.image_shape is None:
                self.image_shape = image.shape
            self.uses_image_obs = True
            vector_obs = np.concatenate(
                [
                    np.zeros(self.config.measurement_dim, dtype=np.float32),
                    metadata,
                    route_features,
                    signal_features,
                    alive_feature,
                ],
                axis=0,
            )
            return vector_obs.astype(np.float32, copy=False), image

        vector_obs = np.concatenate(
            [
                first.reshape(-1),
                np.zeros(self.config.measurement_dim, dtype=np.float32),
                metadata,
                route_features,
                signal_features,
                alive_feature,
            ],
            axis=0,
        )
        return vector_obs.astype(np.float32, copy=False), None

    def _encode_obs_dict(
        self,
        raw_obs_dict: Dict[str, Any],
        alive_overrides: Optional[Dict[str, float]] = None,
        measurements: Optional[Dict[str, Dict[str, Any]]] = None,
        planner_ref_dict: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]]:
        encoded: Dict[str, np.ndarray] = {}
        image_encoded: Dict[str, np.ndarray] = {}
        for agent_id in self.controlled_agents:
            if alive_overrides is None:
                alive = 0.0 if self._agent_done[agent_id] else 1.0
            else:
                alive = float(alive_overrides[agent_id])
            raw_obs = None if alive <= 0.0 else raw_obs_dict.get(agent_id)
            measurement = None if measurements is None else measurements.get(agent_id)
            planner_ref = None if planner_ref_dict is None else planner_ref_dict.get(agent_id)
            vector_obs, image_obs = self._encode_single_obs(
                agent_id,
                raw_obs,
                alive,
                measurement=measurement,
                planner_ref=planner_ref,
            )
            encoded[agent_id] = vector_obs
            if image_obs is not None:
                image_encoded[agent_id] = image_obs
        if self.uses_image_obs and self.image_shape is not None:
            for agent_id in self.controlled_agents:
                if agent_id not in image_encoded:
                    image_encoded[agent_id] = self._dead_image()
        if self.actor_obs_dim is None:
            self.actor_obs_dim = len(next(iter(encoded.values())))
        return encoded, image_encoded if self.uses_image_obs else None

    def _build_critic_obs_dict(
        self,
        actor_obs_dict: Dict[str, np.ndarray],
        state_dict: Dict[str, np.ndarray],
        alive_mask: Dict[str, float],
        measurements: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, np.ndarray]:
        critic_obs: Dict[str, np.ndarray] = {}
        for agent_id in self.controlled_agents:
            actor_obs = np.asarray(actor_obs_dict[agent_id], dtype=np.float32)
            self_state = np.asarray(state_dict.get(agent_id, np.zeros(self.config.state_dim, dtype=np.float32)), dtype=np.float32)
            rel_features = []
            for other_id in self.controlled_agents:
                if other_id == agent_id:
                    continue
                other_alive = float(alive_mask.get(other_id, 0.0))
                if other_alive > 0.0:
                    other_state = np.asarray(state_dict.get(other_id, np.zeros(self.config.state_dim, dtype=np.float32)), dtype=np.float32)
                    dx_world = float(other_state[0] - self_state[0])
                    dy_world = float(other_state[1] - self_state[1])
                    cos_yaw = math.cos(float(self_state[2]))
                    sin_yaw = math.sin(float(self_state[2]))
                    dx_local = dx_world * cos_yaw + dy_world * sin_yaw
                    dy_local = -dx_world * sin_yaw + dy_world * cos_yaw
                    rel_speed = float(other_state[3] - self_state[3])
                    yaw_diff = self._wrap_angle(float(other_state[2] - self_state[2]))
                else:
                    dx_local = 0.0
                    dy_local = 0.0
                    rel_speed = 0.0
                    yaw_diff = 0.0
                rel_features.append(
                    np.asarray(
                        [
                            np.clip(dx_local / 50.0, -1.0, 1.0),
                            np.clip(dy_local / 50.0, -1.0, 1.0),
                            np.clip(rel_speed / 10.0, -1.0, 1.0),
                            np.clip(yaw_diff / math.pi, -1.0, 1.0),
                            other_alive,
                        ],
                        dtype=np.float32,
                    )
                )
            privileged_signal = self._signal_critic_obs_features(
                None if measurements is None else measurements.get(agent_id),
                float(alive_mask.get(agent_id, 0.0)),
            )
            critic_obs[agent_id] = np.concatenate(
                [actor_obs, privileged_signal, *rel_features], axis=0
            )
        if self.critic_obs_dim is None:
            self.critic_obs_dim = len(next(iter(critic_obs.values())))
        return critic_obs

    def _force_full_env_reset(self) -> None:
        self._backend.force_full_reset()

    @staticmethod
    def _reward_component(info: Dict[str, Any], name: str) -> float:
        return float(info.get(f"reward_component_{name}", 0.0) or 0.0)

    def _apply_team_reward_mixing(
        self,
        rewards: Dict[str, float],
        infos: Dict[str, Dict[str, Any]],
    ) -> None:
        active_infos = [
            infos[agent_id]
            for agent_id in self.controlled_agents
            if agent_id in infos and not infos[agent_id].get("padded", False)
        ]
        if not active_infos:
            return

        for info in active_infos:
            reward_components = dict(info.get("reward_components", {}) or {})
            reward_components["team_collision_to_ego"] = 0.0
            reward_components["team_ego_offroad"] = 0.0
            reward_components["team_ego_otherlane"] = 0.0
            reward_components["team_internal_collision"] = 0.0
            info["reward_components"] = reward_components
            info["reward_component_team_collision_to_ego"] = 0.0
            info["reward_component_team_ego_offroad"] = 0.0
            info["reward_component_team_ego_otherlane"] = 0.0
            info["reward_component_team_internal_collision"] = 0.0

        team_collision_weight, team_ego_offroad_weight, team_ego_otherlane_weight, team_internal_weight = self._team_reward_defaults()
        if (
            team_collision_weight == 0.0
            and team_ego_offroad_weight == 0.0
            and team_ego_otherlane_weight == 0.0
            and team_internal_weight == 0.0
        ):
            return

        team_collision_bonus = (
            team_collision_weight
            if self._team_event_active(active_infos, event_name="collision_to_ego", fallback_component="collision_to_ego")
            else 0.0
        )
        team_ego_offroad_bonus = (
            team_ego_offroad_weight
            if self._team_event_active(active_infos, event_name="ego_offroad", fallback_component="ego_offroad")
            else 0.0
        )
        team_ego_otherlane_bonus = (
            team_ego_otherlane_weight
            if self._team_event_active(active_infos, event_name="ego_otherlane", fallback_component="ego_otherlane")
            else 0.0
        )

        controlled_collision_deltas = []
        for agent_id in self.controlled_agents:
            info = infos.get(agent_id)
            if not info or info.get("padded", False):
                continue
            current_value = float(info.get("collision_to_controlled_npc", 0.0) or 0.0)
            previous_value = float(self._prev_controlled_npc_collisions.get(agent_id, 0.0))
            controlled_collision_deltas.append(max(current_value - previous_value, 0.0))
            self._prev_controlled_npc_collisions[agent_id] = current_value
        team_internal_collision = team_internal_weight if any(delta > 0.0 for delta in controlled_collision_deltas) else 0.0

        for agent_id in self.controlled_agents:
            info = infos.get(agent_id)
            if not info or info.get("padded", False):
                continue
            team_adjustment = team_collision_bonus + team_ego_offroad_bonus + team_ego_otherlane_bonus + team_internal_collision
            rewards[agent_id] = float(rewards.get(agent_id, 0.0)) + team_adjustment
            reward_components = dict(info.get("reward_components", {}) or {})
            reward_components["team_collision_to_ego"] = team_collision_bonus
            reward_components["team_ego_offroad"] = team_ego_offroad_bonus
            reward_components["team_ego_otherlane"] = team_ego_otherlane_bonus
            reward_components["team_internal_collision"] = team_internal_collision
            info["reward_components"] = reward_components
            info["reward_component_team_collision_to_ego"] = team_collision_bonus
            info["reward_component_team_ego_offroad"] = team_ego_offroad_bonus
            info["reward_component_team_ego_otherlane"] = team_ego_otherlane_bonus
            info["reward_component_team_internal_collision"] = team_internal_collision

    def _apply_signal_rule_reward(
        self,
        rewards: Dict[str, float],
        infos: Dict[str, Dict[str, Any]],
    ) -> None:
        for agent_id in self.controlled_agents:
            info = infos.get(agent_id)
            if not info or info.get("padded", False):
                continue
            if not self.config.signal_rule_reward_enabled:
                info["reward_component_signal_red_crossing"] = 0.0
                info["reward_component_invalid_red_collision_cancellation"] = 0.0
                continue
            if "reward_component_collision_to_ego" not in info:
                raise KeyError(
                    "signal rule reward requires info['reward_component_collision_to_ego']; "
                    "the collision reward must never be guessed or hard-coded"
                )
            crossing_penalty = -float(self.config.signal_red_crossing_penalty) * float(
                info.get("red_crossing_event", 0.0) or 0.0
            )
            collision_cancellation = 0.0
            if bool(info.get("invalid_red_collision_event", False)):
                collision_cancellation = -float(info["reward_component_collision_to_ego"] or 0.0)
            adjustment = crossing_penalty + collision_cancellation
            rewards[agent_id] = float(rewards.get(agent_id, 0.0)) + adjustment
            info["reward_component_signal_red_crossing"] = crossing_penalty
            info["reward_component_invalid_red_collision_cancellation"] = collision_cancellation

    def reset(self) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        self._force_full_env_reset()
        raw_obs = self._backend.reset()
        self._scene_metadata = self._backend.scene_metadata()
        self._sync_scene_config_from_backend(self._scene_metadata)
        self.agent_specs = {spec.agent_id: spec for spec in self.config.agent_specs()}
        self._family_vocab = self._build_family_vocab()
        self._max_env_steps = int(self._scene_metadata.max_episode_steps)
        self._agent_done = {agent_id: False for agent_id in self.controlled_agents}
        self._prev_controlled_npc_collisions = {agent_id: 0.0 for agent_id in self.controlled_agents}
        self._episode_step = 0
        self._reset_signal_episode_state()
        alive_mask = {agent_id: 1.0 for agent_id in self.controlled_agents}
        measurements = self._current_measurements()
        state_dict = {agent_id: self._state_from_measurement(measurements.get(agent_id)) for agent_id in self.controlled_agents}
        critic_motion_dict = {
            agent_id: self._critic_motion_from_measurement(measurements.get(agent_id))
            for agent_id in self.controlled_agents
        }
        planner_ref_dict = self._current_planner_refs()
        obs, image_obs = self._encode_obs_dict(
            raw_obs,
            alive_mask,
            measurements=measurements,
            planner_ref_dict=planner_ref_dict,
        )
        critic_obs = self._build_critic_obs_dict(
            obs, state_dict, alive_mask, measurements=measurements
        )
        return obs, {
            "alive_mask": alive_mask,
            "critic_obs": critic_obs,
            "image_obs": image_obs,
            "state_dict": state_dict,
            "critic_motion_dict": critic_motion_dict,
            "planner_ref_dict": planner_ref_dict,
        }

    def _normalize_action_value(self, action: Any) -> np.ndarray:
        array = np.asarray(action, dtype=np.float32).reshape(-1)
        if array.size != 2:
            raise ValueError(f"action must contain exactly 2 values, got shape {array.shape}")
        return array

    def _build_env_action_dict(self, action_dict: Dict[str, Any]) -> Dict[str, Any]:
        env_actions = {actor_id: self._neutral_action.copy() for actor_id in self._all_actor_ids}
        if self.config.ego_agent_id not in env_actions:
            env_actions[self.config.ego_agent_id] = self._neutral_action.copy()
        for agent_id in self.controlled_agents:
            env_actions[agent_id] = (
                self._neutral_action.copy()
                if self._agent_done[agent_id]
                else self._normalize_action_value(action_dict[agent_id])
            )
        return env_actions

    def step(self, action_dict: Dict[str, Any]):
        env_actions = self._build_env_action_dict(action_dict)
        step_result = self._backend.step(env_actions)
        raw_obs = step_result.observations
        raw_rewards = step_result.rewards
        raw_dones = step_result.dones
        raw_infos = step_result.infos
        episode_terminated_by_ego_collision = any(
            bool(info.get("episode_terminated_by_ego_collision", False))
            or bool(info.get("episode_terminated_by_avut_collision", False))
            or float(info.get("collision_to_ego", 0.0) or 0.0) > 0.0
            for info in raw_infos.values()
        )
        episode_terminated_by_ego_collision = (
            episode_terminated_by_ego_collision
            and bool(raw_dones.get("__all__", False))
        )
        self._episode_step += 1
        rewards: Dict[str, float] = {}
        terminated: Dict[str, bool] = {}
        truncated: Dict[str, bool] = {}
        infos: Dict[str, Dict[str, Any]] = {}
        next_alive_mask: Dict[str, float] = {}
        next_done_state = dict(self._agent_done)
        state_dict: Dict[str, np.ndarray] = {}
        critic_motion_dict: Dict[str, np.ndarray] = {}
        for agent_id in self.controlled_agents:
            if self._agent_done[agent_id]:
                rewards[agent_id] = 0.0
                terminated[agent_id] = False
                truncated[agent_id] = False
                infos[agent_id] = {"padded": True}
                next_alive_mask[agent_id] = 0.0
                state_dict[agent_id] = np.zeros(self.config.state_dim, dtype=np.float32)
                critic_motion_dict[agent_id] = np.zeros(4, dtype=np.float32)
                continue
            info = dict(raw_infos.get(agent_id, {}))
            self._update_signal_events(agent_id, info)
            collision = self._is_collision(info)
            reached_goal = info.get("next_command") == "REACH_GOAL"
            timed_out = bool(info.get("step", 0) > self._max_env_steps or self._episode_step >= self.config.max_episode_steps)
            terminated_now = bool(episode_terminated_by_ego_collision or collision or reached_goal)
            truncated_now = bool((not terminated_now) and timed_out)
            next_done_state[agent_id] = terminated_now or truncated_now
            rewards[agent_id] = float(raw_rewards.get(agent_id, 0.0))
            terminated[agent_id] = terminated_now
            truncated[agent_id] = truncated_now
            if episode_terminated_by_ego_collision:
                info["episode_terminated_by_ego_collision"] = 1.0
                info["episode_terminated_by_avut_collision"] = 1.0
            infos[agent_id] = info
            next_alive_mask[agent_id] = 0.0 if terminated_now else 1.0
            state_dict[agent_id] = self._state_from_measurement(info)
            critic_motion_dict[agent_id] = self._critic_motion_from_measurement(info)
        ego_agent_id = self.config.ego_agent_id
        ego_info = dict(raw_infos.get(ego_agent_id, {}))
        if ego_info:
            ego_collision = self._is_collision(ego_info)
            ego_reached_goal = ego_info.get("next_command") == "REACH_GOAL"
            ego_timed_out = bool(ego_info.get("step", 0) > self._max_env_steps or self._episode_step >= self.config.max_episode_steps)
            terminated[ego_agent_id] = bool(ego_collision or ego_reached_goal)
            truncated[ego_agent_id] = bool((not terminated[ego_agent_id]) and ego_timed_out)
            rewards[ego_agent_id] = float(raw_rewards.get(ego_agent_id, 0.0))
            infos[ego_agent_id] = ego_info
        self._apply_team_reward_mixing(rewards, infos)
        self._apply_signal_rule_reward(rewards, infos)
        route_measurements = {
            agent_id: dict(infos.get(agent_id, {}))
            for agent_id in self.controlled_agents
        }
        planner_ref_dict = self._current_planner_refs()
        obs, image_obs = self._encode_obs_dict(
            raw_obs,
            next_alive_mask,
            measurements=route_measurements,
            planner_ref_dict=planner_ref_dict,
        )
        self._agent_done = next_done_state
        episode_done = all(self._agent_done.values())
        critic_obs = self._build_critic_obs_dict(
            obs, state_dict, next_alive_mask, measurements=route_measurements
        )
        extras = StepExtras(
            alive_mask=next_alive_mask,
            critic_obs=critic_obs,
            image_obs=image_obs,
            state_dict=state_dict,
            critic_motion_dict=critic_motion_dict,
            planner_ref_dict=planner_ref_dict,
            episode_done=episode_done,
        )
        return obs, rewards, terminated, truncated, infos, extras

    def close(self) -> None:
        self._backend.close()


TJunctionAdapter = MACADAdapter
