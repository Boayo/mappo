from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from ...core.config import MAPPOConfig, build_agent_spec, normalize_npc_reward_version
from ..protocol import BackendStepResult, SceneMetadata
from .factory import make_env


_BLUEPRINT_TYPE_HINTS = (
    ("carlacola", "carlacola"),
    ("tesla", "tesla"),
    ("firetruck", "firetruck"),
)


class LegacyMACADBackend:
    """Wrap a MACAD-style env behind the backend protocol."""

    def __init__(self, config: MAPPOConfig, raw_env: Any) -> None:
        self.env_id = str(config.env_id)
        self._config = config
        self.raw_env = raw_env
        self._apply_vehicle_blueprint_pool()
        self._actor_configs = self._extract_actor_configs()
        self._scene_metadata = self._build_scene_metadata()

    def _apply_vehicle_blueprint_pool(self) -> None:
        pool = list(self._config.training_vehicle_blueprints)
        per_agent = dict(
            getattr(
                self._config,
                "_evaluation_vehicle_blueprints_by_agent",
                {},
            )
            or {}
        )
        if not pool and not per_agent:
            return
        configs = getattr(self.raw_env, "configs", None)
        actor_maps = []
        if isinstance(configs, dict) and isinstance(configs.get("actors"), dict):
            actor_maps.append(configs["actors"])
        raw_actor_configs = getattr(self.raw_env, "_actor_configs", None)
        if isinstance(raw_actor_configs, dict) and raw_actor_configs not in actor_maps:
            actor_maps.append(raw_actor_configs)
        for actor_map in actor_maps:
            for actor_id, actor_cfg in actor_map.items():
                if actor_id == self._config.ego_agent_id:
                    continue
                if not isinstance(actor_cfg, dict) or not str(actor_cfg.get("type", "")).startswith("vehicle"):
                    continue
                if bool(actor_cfg.get("auto_control", False)):
                    continue
                if actor_id in per_agent:
                    selected_blueprint = str(per_agent[actor_id])
                    actor_cfg["vehicle_blueprint_pool"] = [selected_blueprint]
                    # Scene metadata and AgentSpec are built before the first
                    # CARLA reset.  Mark the deterministic selection now so
                    # dynamics conditioning cannot retain the scenario's
                    # original Tesla/CarlaCola blueprint.
                    actor_cfg["active_vehicle_blueprint"] = selected_blueprint
                elif pool:
                    actor_cfg["vehicle_blueprint_pool"] = list(pool)

    @classmethod
    def from_config(cls, config: MAPPOConfig) -> "LegacyMACADBackend":
        return cls(config=config, raw_env=make_env(config.env_id))

    def _extract_actor_configs(self) -> Dict[str, Dict[str, Any]]:
        configs = getattr(self.raw_env, "configs", None)
        if not isinstance(configs, dict):
            return {}
        actors = configs.get("actors", {})
        if not isinstance(actors, dict):
            return {}
        return {str(actor_id): dict(actor_cfg) for actor_id, actor_cfg in actors.items() if isinstance(actor_cfg, dict)}

    def _infer_ego_agent_id(self, actor_configs: Dict[str, Dict[str, Any]]) -> str:
        if self._config.ego_agent_id in actor_configs:
            return self._config.ego_agent_id
        for actor_id, actor_cfg in actor_configs.items():
            if str(actor_cfg.get("reward_function", "")).lower() == "custom":
                return actor_id
        if "ego" in actor_configs:
            return "ego"
        return next(iter(actor_configs))

    def _infer_controlled_agents(self, actor_configs: Dict[str, Dict[str, Any]], ego_agent_id: str) -> list[str]:
        controlled_agents = []
        for actor_id, actor_cfg in actor_configs.items():
            if actor_id == ego_agent_id:
                continue
            actor_type = str(actor_cfg.get("type", ""))
            if not actor_type.startswith("vehicle"):
                continue
            if bool(actor_cfg.get("auto_control", False)):
                continue
            if str(actor_cfg.get("reward_function", "")).lower() == "custom":
                continue
            controlled_agents.append(actor_id)
        return controlled_agents

    def _infer_vehicle_type(self, actor_id: str, actor_cfg: Dict[str, Any]) -> str:
        explicit = actor_cfg.get("interceptor_vehicle_type") or actor_cfg.get("dynamics_critic_type")
        if explicit:
            return str(explicit)
        blueprint = str(actor_cfg.get("vehicle_blueprint", "")).lower()
        for token, vehicle_type in _BLUEPRINT_TYPE_HINTS:
            if token in blueprint:
                return vehicle_type
        raise ValueError(
            f"Actor {actor_id!r} in env {self.env_id!r} is missing interceptor_vehicle_type/vehicle_blueprint metadata; "
            "cannot derive dynamics-aware agent specs for multi-scene training."
        )

    def _infer_agent_spec(self, agent_id: str, actor_cfg: Dict[str, Any]):
        vehicle_type = self._infer_vehicle_type(agent_id, actor_cfg)
        blueprint = actor_cfg.get("active_vehicle_blueprint") or actor_cfg.get("vehicle_blueprint")
        if blueprint is None:
            pool = actor_cfg.get("vehicle_blueprint_pool") or []
            blueprint = pool[0] if pool else None
        evaluation_overrides = dict(
            getattr(self._config, "_evaluation_vehicle_blueprints_by_agent", {})
            or {}
        )
        launch_throttle_min = (
            None
            if agent_id in evaluation_overrides
            else actor_cfg.get("launch_throttle_min")
        )
        return build_agent_spec(
            agent_id=agent_id,
            vehicle_type=vehicle_type,
            vehicle_family=str(actor_cfg.get("vehicle_family", vehicle_type)),
            blueprint=blueprint,
            dynamics_critic_type=str(actor_cfg.get("dynamics_critic_type", vehicle_type)),
            launch_throttle_min=launch_throttle_min,
            entity_kind="car" if str(actor_cfg.get("type", "")).startswith("vehicle") else str(actor_cfg.get("type", "car")),
            vehicle_dynamics_source=self._config.vehicle_dynamics_source,
            vehicle_dynamics_manifest=self._config.vehicle_dynamics_manifest,
        )

    def _build_scene_metadata(self) -> SceneMetadata:
        env_config = getattr(self.raw_env, "configs", {}).get("env", {}) if hasattr(self.raw_env, "configs") else {}
        fixed_delta_seconds = float(env_config.get("fixed_delta_seconds", self._config.fixed_delta_seconds))
        scene_max_steps = int(getattr(self.raw_env, "_scenario_map", {}).get("max_steps", self._config.max_episode_steps))
        frame_stack = int(env_config.get("framestack", getattr(self.raw_env, "_framestack", self._config.frame_stack)))
        discrete_actions = bool(env_config.get("discrete_actions", False))
        if self._actor_configs:
            ego_agent_id = self._infer_ego_agent_id(self._actor_configs)
            controlled_agents = self._infer_controlled_agents(self._actor_configs, ego_agent_id)
            if not controlled_agents:
                raise ValueError(
                    f"Environment {self.env_id!r} exposes no controllable non-ego vehicle actors; "
                    "cannot bootstrap multi-scene MAPPO training."
                )
            agent_specs = [self._infer_agent_spec(agent_id, self._actor_configs[agent_id]) for agent_id in controlled_agents]
            all_actor_ids = list(self._actor_configs)
        else:
            ego_agent_id = self._config.ego_agent_id
            controlled_agents = list(self._config.controlled_agents)
            agent_specs = list(self._config.agent_specs())
            all_actor_ids = [ego_agent_id, *controlled_agents]
        return SceneMetadata(
            env_id=self.env_id,
            ego_agent_id=str(ego_agent_id),
            controlled_agents=tuple(str(agent_id) for agent_id in controlled_agents),
            agent_specs=tuple(agent_specs),
            all_actor_ids=tuple(str(actor_id) for actor_id in all_actor_ids),
            fixed_delta_seconds=fixed_delta_seconds,
            max_episode_steps=scene_max_steps,
            frame_stack=frame_stack,
            discrete_actions=discrete_actions,
            uses_image_obs=None,
        )

    def scene_metadata(self) -> SceneMetadata:
        self._actor_configs = self._extract_actor_configs()
        self._scene_metadata = self._build_scene_metadata()
        return self._scene_metadata

    def actor_configs(self) -> Dict[str, Dict[str, Any]]:
        return {actor_id: dict(actor_cfg) for actor_id, actor_cfg in self._actor_configs.items()}

    def reset(self) -> Dict[str, Any]:
        return self.raw_env.reset()

    def step(self, action_dict: Dict[str, Any]) -> BackendStepResult:
        env_result = self.raw_env.step(action_dict)
        if env_result is None:
            raise RuntimeError("Underlying environment step() returned None.")
        try:
            observations, rewards, dones, infos = env_result
        except ValueError as exc:
            raise RuntimeError(
                "Underlying environment step() must return (observations, rewards, dones, infos)."
            ) from exc
        return BackendStepResult(
            observations=dict(observations or {}),
            rewards={str(agent_id): float(value) for agent_id, value in dict(rewards or {}).items()},
            dones={str(agent_id): bool(value) for agent_id, value in dict(dones or {}).items()},
            infos={str(agent_id): dict(value or {}) for agent_id, value in dict(infos or {}).items()},
        )

    def current_measurements(self) -> Dict[str, Dict[str, Any]]:
        measurements = getattr(self.raw_env, "_prev_measurement", {}) or {}
        return {str(agent_id): dict(measurements.get(agent_id, {})) for agent_id in self._scene_metadata.controlled_agents}

    def configure_scenario_curriculum(self, **kwargs: Any) -> None:
        setter = getattr(self.raw_env, "configure_scenario_curriculum", None)
        if callable(setter):
            setter(**kwargs)

    def current_planner_refs(
        self,
        controlled_agents: Sequence[str],
        lookahead_steps: int,
    ) -> Dict[str, Dict[str, Any]]:
        default_ref = {
            "target_x": 0.0,
            "target_y": 0.0,
            "target_yaw": 0.0,
            "lookahead_x": 0.0,
            "lookahead_y": 0.0,
            "lookahead_yaw": 0.0,
            "queue_len": 0,
            "road_option_id": -1,
        }
        resolver = getattr(self.raw_env, "get_planner_ref_dict", None)
        if not callable(resolver):
            return {str(agent_id): dict(default_ref) for agent_id in controlled_agents}
        refs = resolver(controlled_agents, int(lookahead_steps)) or {}
        normalized: Dict[str, Dict[str, Any]] = {}
        for agent_id in controlled_agents:
            payload = dict(default_ref)
            payload.update(dict(refs.get(agent_id, {})))
            normalized[str(agent_id)] = payload
        return normalized

    def force_full_reset(self) -> None:
        done_dict = getattr(self.raw_env, "_done_dict", None)
        if not isinstance(done_dict, dict):
            return
        for actor_id in self._scene_metadata.all_actor_ids:
            done_dict[str(actor_id)] = True
        done_dict["__all__"] = True

    def apply_npc_reward_version(
        self,
        reward_version: str,
        *,
        ego_agent_id: str,
        controlled_agents: Sequence[str],
    ) -> None:
        normalized = normalize_npc_reward_version(reward_version)
        actor_maps = [self._actor_configs]
        env_actor_configs = getattr(self.raw_env, "_actor_configs", None)
        if isinstance(env_actor_configs, dict) and env_actor_configs is not self._actor_configs:
            actor_maps.append(env_actor_configs)
        configs = getattr(self.raw_env, "configs", None)
        if isinstance(configs, dict):
            config_actor_map = configs.get("actors")
            if isinstance(config_actor_map, dict) and all(config_actor_map is not actor_map for actor_map in actor_maps):
                actor_maps.append(config_actor_map)
        for actor_id in controlled_agents:
            for actor_map in actor_maps:
                actor_cfg = actor_map.get(actor_id)
                if not isinstance(actor_cfg, dict):
                    continue
                actor_cfg["reward_function"] = normalized
        for actor_map in actor_maps:
            ego_cfg = actor_map.get(ego_agent_id)
            if isinstance(ego_cfg, dict):
                ego_cfg["reward_function"] = "custom"
        self._actor_configs = self._extract_actor_configs()

    def apply_frame_stack(self, frame_stack: int) -> None:
        frame_stack = int(frame_stack)
        if frame_stack < 1:
            raise ValueError(f'frame_stack must be >= 1, got {frame_stack}')
        if hasattr(self.raw_env, "set_frame_stack"):
            self.raw_env.set_frame_stack(frame_stack)
        else:
            configs = getattr(self.raw_env, "configs", None)
            if isinstance(configs, dict):
                env_cfg = configs.get("env")
                if isinstance(env_cfg, dict):
                    env_cfg["framestack"] = frame_stack
            if hasattr(self.raw_env, "_env_config") and isinstance(self.raw_env._env_config, dict):
                self.raw_env._env_config["framestack"] = frame_stack
            if hasattr(self.raw_env, "_framestack"):
                self.raw_env._framestack = frame_stack
        self._actor_configs = self._extract_actor_configs()
        self._scene_metadata = self._build_scene_metadata()

    def set_interceptor_enabled(self, enabled: bool) -> None:
        if hasattr(self.raw_env, "_interceptor_enabled"):
            self.raw_env._interceptor_enabled = bool(enabled)

    def configure_evaluation_policy(
        self,
        evaluation_policy: str,
        *,
        ego_agent_id: str,
        controlled_agents: Sequence[str],
    ) -> None:
        """Apply evaluation-only NPC control without rebuilding scene metadata."""
        policy = str(evaluation_policy).strip().lower()
        if policy not in {"mappo", "random_strategy", "optimal_strategy", "conservative_os"}:
            raise ValueError("unsupported evaluation policy: {!r}".format(policy))
        if policy == "mappo":
            return

        actor_maps = [self._actor_configs]
        env_actor_configs = getattr(self.raw_env, "_actor_configs", None)
        if isinstance(env_actor_configs, dict) and all(
            env_actor_configs is not actor_map for actor_map in actor_maps
        ):
            actor_maps.append(env_actor_configs)
        configs = getattr(self.raw_env, "configs", None)
        if isinstance(configs, dict):
            config_actor_map = configs.get("actors")
            if isinstance(config_actor_map, dict) and all(
                config_actor_map is not actor_map for actor_map in actor_maps
            ):
                actor_maps.append(config_actor_map)

        # ``optimal_strategy`` is implemented by the evaluation driver with
        # AMACollision's external BasicAgent.  Keep the environment's own
        # BehaviorAgent available for route/measurement bookkeeping, but do
        # not let it overwrite the action supplied by that driver.  This is
        # evaluation-only; MAPPO/training configuration is untouched.
        use_local_planner = False
        for actor_id in controlled_agents:
            if actor_id == ego_agent_id:
                continue
            for actor_map in actor_maps:
                actor_cfg = actor_map.get(actor_id)
                if not isinstance(actor_cfg, dict):
                    continue
                actor_cfg["auto_control"] = use_local_planner
                actor_cfg["route_follower_control"] = False
                actor_cfg["frame_skip"] = False
                if use_local_planner:
                    actor_cfg["behavior_agent_ignore_obstacles"] = False
                    actor_cfg["behavior_agent_ignore_traffic_lights"] = False

        self.set_interceptor_enabled(False)
        self._actor_configs = self._extract_actor_configs()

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
        target_speed_mps_by_actor = dict(target_speed_mps_by_actor or {})
        actor_maps = [self._actor_configs]
        env_actor_configs = getattr(self.raw_env, "_actor_configs", None)
        if isinstance(env_actor_configs, dict) and env_actor_configs is not self._actor_configs:
            actor_maps.append(env_actor_configs)
        configs = getattr(self.raw_env, "configs", None)
        if isinstance(configs, dict):
            config_actor_map = configs.get("actors")
            if isinstance(config_actor_map, dict) and all(config_actor_map is not actor_map for actor_map in actor_maps):
                actor_maps.append(config_actor_map)

        for actor_id in controlled_agents:
            if actor_id == ego_agent_id:
                continue
            for actor_map in actor_maps:
                actor_cfg = actor_map.get(actor_id)
                if not isinstance(actor_cfg, dict):
                    continue
                actor_cfg["route_follower_control"] = bool(enabled)
                actor_cfg["route_follower_steer_residual_span"] = float(steer_residual_span)
                actor_cfg["route_follower_forward_residual_span"] = float(forward_residual_span)
                actor_cfg["route_follower_use_forward_residual"] = bool(use_forward_residual)
                actor_cfg["route_follower_brake_guard_enabled"] = bool(brake_guard_enabled)
                actor_cfg["route_follower_brake_guard_threshold"] = float(brake_guard_threshold)
                actor_cfg["route_follower_execution_mode"] = str(execution_mode)
                actor_cfg["behavior_agent_behavior"] = str(behavior_agent_behavior)
                if actor_id in target_speed_mps_by_actor:
                    actor_cfg["route_follower_target_speed_mps"] = float(
                        target_speed_mps_by_actor[actor_id]
                    )
                actor_cfg["route_follower_target_speed_residual_span_mps"] = float(
                    target_speed_residual_span_mps
                )
        self._actor_configs = self._extract_actor_configs()

    def close(self) -> None:
        if hasattr(self.raw_env, "close"):
            self.raw_env.close()
