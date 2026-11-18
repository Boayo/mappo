from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from research.offline_critic_pretrain.phase2_common import DEFAULT_VEHICLE_DYNAMICS
from .vehicle_dynamics import (
    normalize_vehicle_dynamics_source,
    resolve_vehicle_dynamics_catalog,
)


_DEF_DYN_KEYS = ("wheelbase", "delta_max", "a_max", "brake_max", "speed_max")
_DEF_DYN_MAX = {
    "wheelbase": max(v["wheelbase"] for v in DEFAULT_VEHICLE_DYNAMICS.values()),
    "delta_max": max(v["delta_max"] for v in DEFAULT_VEHICLE_DYNAMICS.values()),
    "a_max": max(v["a_max"] for v in DEFAULT_VEHICLE_DYNAMICS.values()),
    "brake_max": max(v["brake_max"] for v in DEFAULT_VEHICLE_DYNAMICS.values()),
    "speed_max": max(v["speed_max"] for v in DEFAULT_VEHICLE_DYNAMICS.values()),
}
_NPC_REWARD_VERSION_ALIASES = {
    "advrs": "advrs_local",
}
SUPPORTED_IMAGE_ENCODER_VARIANTS = (
    "scratch_cnn",
    "resnet18_frozen",
)
SUPPORTED_NPC_REWARD_VERSIONS = (
    "coop_normal",
    "advrs",
    "advrs_local",
    "advrs_hybrid",
    "advrs_hybrid_localff",
    "advrs_hybrid_localff_speedgoal",
    "advrs_residual_collision",
    "advrs_shared",
    "advrs1",
    "advrs4",
    "none",
    "corl2017",
    "madarl",
)
SUPPORTED_ROUTE_CONTROL_MODES = (
    "follower",
    "steer_residual",
    "speed_steer_residual",
    "target_speed_route",
    "policy_direct_route",
    "full_policy",
)
SUPPORTED_ROUTER_SELECTION_MODES = (
    "sample_train_argmax_eval",
    "argmax_with_router_logprob",
    "center_candidate",  # Explicit, opt-in trajectory-value ablation.
)
SUPPORTED_ROUTE_FOLLOWER_EXECUTION_MODES = (
    "behavior_residual",
    "route_only",
)
SUPPORTED_BEHAVIOR_AGENT_BEHAVIORS = (
    "cautious",
    "normal",
    "aggressive",
)


def normalize_npc_reward_version(value: str | None) -> str:
    raw_value = "advrs" if value is None else str(value).strip().lower()
    normalized = _NPC_REWARD_VERSION_ALIASES.get(raw_value, raw_value)
    if normalized not in SUPPORTED_NPC_REWARD_VERSIONS:
        raise ValueError(
            "npc_reward_version must be one of {0}, got {1!r}".format(
                sorted(SUPPORTED_NPC_REWARD_VERSIONS),
                value,
            )
        )
    return normalized


def normalize_image_encoder_variant(value: str | None) -> str:
    normalized = "scratch_cnn" if value is None else str(value).strip().lower()
    if normalized not in SUPPORTED_IMAGE_ENCODER_VARIANTS:
        raise ValueError(
            "image_encoder_variant must be one of {0}, got {1!r}".format(
                sorted(SUPPORTED_IMAGE_ENCODER_VARIANTS),
                value,
            )
        )
    return normalized


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    vehicle_type: str
    vehicle_family: str
    blueprint: str
    dynamics_critic_type: str
    dynamics_vector: Sequence[float]
    wheelbase: float
    delta_max: float
    a_max: float
    brake_max: float
    speed_max: float
    speed_gain: float
    target_gain: float
    launch_throttle_min: float
    lookahead_base: float
    lookahead_gain: float
    entity_kind: str = "car"


def build_agent_spec(
    agent_id: str,
    vehicle_type: str,
    *,
    vehicle_family: str | None = None,
    blueprint: str | None = None,
    dynamics_critic_type: str | None = None,
    launch_throttle_min: float | None = None,
    entity_kind: str = "car",
    vehicle_dynamics_source: str = "legacy",
    vehicle_dynamics_manifest: str | None = None,
) -> AgentSpec:
    catalog = resolve_vehicle_dynamics_catalog(
        source=vehicle_dynamics_source,
        manifest_path=vehicle_dynamics_manifest,
    )
    resolved = catalog.resolve(vehicle_type=vehicle_type, blueprint=blueprint)
    return AgentSpec(
        agent_id=agent_id,
        vehicle_type=str(resolved.vehicle_type),
        vehicle_family=vehicle_family or str(resolved.vehicle_type),
        blueprint=blueprint or resolved.blueprint,
        dynamics_critic_type=dynamics_critic_type or vehicle_type,
        dynamics_vector=tuple(float(getattr(resolved, key) / _DEF_DYN_MAX[key]) for key in _DEF_DYN_KEYS),
        wheelbase=float(resolved.wheelbase),
        delta_max=float(resolved.delta_max),
        a_max=float(resolved.a_max),
        brake_max=float(resolved.brake_max),
        speed_max=float(resolved.speed_max),
        speed_gain=float(resolved.speed_gain),
        target_gain=float(resolved.target_gain),
        launch_throttle_min=float(
            resolved.launch_throttle_min if launch_throttle_min is None else launch_throttle_min
        ),
        lookahead_base=float(resolved.lookahead_base),
        lookahead_gain=float(resolved.lookahead_gain),
        entity_kind=entity_kind,
    )


def _serialize_agent_spec(spec: AgentSpec) -> Dict[str, Any]:
    return {
        "agent_id": spec.agent_id,
        "vehicle_type": spec.vehicle_type,
        "vehicle_family": spec.vehicle_family,
        "blueprint": spec.blueprint,
        "dynamics_critic_type": spec.dynamics_critic_type,
        "dynamics_vector": list(spec.dynamics_vector),
        "wheelbase": float(spec.wheelbase),
        "delta_max": float(spec.delta_max),
        "a_max": float(spec.a_max),
        "brake_max": float(spec.brake_max),
        "speed_max": float(spec.speed_max),
        "speed_gain": float(spec.speed_gain),
        "target_gain": float(spec.target_gain),
        "launch_throttle_min": float(spec.launch_throttle_min),
        "lookahead_base": float(spec.lookahead_base),
        "lookahead_gain": float(spec.lookahead_gain),
        "entity_kind": spec.entity_kind,
    }


def _deserialize_agent_spec(payload: Dict[str, Any]) -> AgentSpec:
    fallback_fields = (
        "wheelbase",
        "delta_max",
        "a_max",
        "brake_max",
        "speed_max",
        "speed_gain",
        "target_gain",
        "lookahead_base",
        "lookahead_gain",
    )
    missing_fallback_fields = [
        field_name
        for field_name in fallback_fields
        if field_name not in payload
    ]
    legacy_defaults = None
    if missing_fallback_fields:
        # Old serialized configurations did not contain the explicit dynamics
        # fields.  Only those payloads need the three-vehicle legacy catalog.
        # Formal v3 assets already carry every value and may use any calibrated
        # CARLA blueprint, so eagerly resolving them through the legacy catalog
        # would incorrectly reject held-out vehicles.
        legacy_defaults = build_agent_spec(
            agent_id=str(payload["agent_id"]),
            vehicle_type=str(payload["vehicle_type"]),
            vehicle_family=str(payload["vehicle_family"]),
            blueprint=str(payload["blueprint"]),
            dynamics_critic_type=str(payload["dynamics_critic_type"]),
            launch_throttle_min=float(payload["launch_throttle_min"]),
            entity_kind=str(payload.get("entity_kind", "car")),
            vehicle_dynamics_source="legacy",
        )

    def explicit_or_legacy(field_name: str) -> float:
        if field_name in payload:
            return float(payload[field_name])
        assert legacy_defaults is not None
        return float(getattr(legacy_defaults, field_name))

    return AgentSpec(
        agent_id=str(payload["agent_id"]),
        vehicle_type=str(payload["vehicle_type"]),
        vehicle_family=str(payload["vehicle_family"]),
        blueprint=str(payload["blueprint"]),
        dynamics_critic_type=str(payload["dynamics_critic_type"]),
        dynamics_vector=tuple(float(value) for value in payload["dynamics_vector"]),
        wheelbase=explicit_or_legacy("wheelbase"),
        delta_max=explicit_or_legacy("delta_max"),
        a_max=explicit_or_legacy("a_max"),
        brake_max=explicit_or_legacy("brake_max"),
        speed_max=explicit_or_legacy("speed_max"),
        speed_gain=explicit_or_legacy("speed_gain"),
        target_gain=explicit_or_legacy("target_gain"),
        launch_throttle_min=float(payload["launch_throttle_min"]),
        lookahead_base=explicit_or_legacy("lookahead_base"),
        lookahead_gain=explicit_or_legacy("lookahead_gain"),
        entity_kind=str(payload.get("entity_kind", "car")),
    )


@dataclass
class MAPPOConfig:
    # Legacy/default path remains the original unsignalized intersection.
    # Signalized experiments opt in through their dedicated env id and runner.
    env_id: str = "Town03I4C2_measure_continuous-v0"
    controlled_agents: List[str] = field(default_factory=lambda: ["car2", "car3"])
    ego_agent_id: str = "ego"
    agent_specs_data: List[Dict[str, Any]] = field(default_factory=list)
    num_envs: int = 1
    rollout_length: int = 512
    total_timesteps: int = 50_000
    # Allows staged curriculum runs to stop at intermediate checkpoints while
    # keeping LR/entropy/router schedules normalized to the full experiment.
    schedule_total_timesteps: int | None = None
    learning_rate: float = 1e-4
    final_learning_rate: float = 2e-5
    lr_schedule: str = "hold_then_cosine"
    lr_hold_ratio: float = 0.3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    final_ent_coef: float = 0.005
    ent_schedule: str = "hold_then_cosine"
    ent_hold_ratio: float = 0.3
    vf_coef: float = 0.25
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 128
    clip_vloss: bool = True
    popart_enabled: bool = False
    popart_beta: float = 0.999
    popart_eps: float = 1e-5
    train_reward_scale: float = 1.0
    train_reward_clip: float | None = None
    seed: int = 1
    cuda: bool = True
    log_interval: int = 10
    checkpoint_interval_updates: int = 20
    checkpoint_dir: str = "checkpoints/cleanrl_mappo"
    log_dir: str = "logs/cleanrl_mappo"
    run_name: str = "tjunction2npc_mappo"
    evaluation_episodes: int = 5
    actor_hidden_dim: int = 256
    critic_hidden_dim: int = 256
    agent_feature_dim: int = 128
    use_lstm: bool = True
    lstm_cell_size: int = 64
    recurrent_sequence_length: int = 32
    actor_init_logstd: float = 0.0
    image_channels: int = 0
    image_height: int = 0
    image_width: int = 0
    image_encoder_variant: str = "scratch_cnn"
    pretrained_image_feature_dim: int = 256
    freeze_image_backbone: bool = True
    resnet_pretrained_checkpoint: Optional[str] = None
    resnet_backbone_source: str = "offline"
    candidate_generation_enabled: bool = True
    resnet_online_mode: str = "frozen"
    resnet_online_warmup_ratio: float = 0.0
    resnet_online_lr_mult: float = 0.04
    share_frozen_resnet_backbone: bool = False
    frozen_resnet_feature_cache: bool = False
    visual_architecture_version: str = "legacy_v1"
    frame_stack: int = 1
    frame_stack_override: Optional[int] = None
    measurement_dim: int = 11
    imitation_feature_dim: int = 512
    dynamics_dim: int = 5
    dynamics_conditioning_enabled: bool = True
    include_vehicle_family_onehot: bool = False
    state_dim: int = 4
    max_episode_steps: int = 512
    use_image_obs: bool = False
    share_feature_extractor: bool = False
    num_candidates: int = 5
    candidate_horizon: int = 24
    fixed_delta_seconds: float = 0.025
    tau_block: float = -120.0
    all_block_penalty: float = -500.0
    router_temperature: float = 1.0
    router_temperature_final: float = 0.25
    router_temperature_anneal: bool = True
    router_resample: bool = True
    steer_offset_span: float = 1.0
    speed_offset_span: float = 0.15
    base_target_speed: float = 4.0
    carlacola_base_target_speed: float | None = None
    tesla_base_target_speed: float | None = None
    low_speed_threshold: float = 1.0
    target_speed_launch_compensation_enabled: bool = False
    target_speed_max_accel_mps2: float | None = 2.5
    min_lookahead_distance: float = 3.0
    max_lookahead_distance: float = 6.0
    mix_speed_start: float = 0.8
    mix_speed_full: float = 3.0
    mix_dist_start: float = 2.0
    mix_dist_full: float = 6.0
    los_guard_max: float = 0.44
    planner_lookahead_steps: int = 8
    planner_anchor_mix: float = 0.65
    planner_steer_mode: str = "blend"
    planner_residual_steer_span: float = 0.25
    planner_launch_steer_limit: float = 1.0
    planner_launch_steer_limit_speed: float = 2.0
    selected_steer_feedforward_weight: float = 0.0
    route_control_mode: str = "follower"
    route_follower_target_speed: float = 3.0
    tesla_route_follower_target_speed: float | None = 3.0
    carlacola_route_follower_target_speed: float | None = 2.5
    target_speed_min_mps: float = 0.0
    tesla_target_speed_max_mps: float = 6.0
    carlacola_target_speed_max_mps: float = 5.0
    route_follower_speed_kp: float = 0.35
    route_follower_max_throttle: float = 0.45
    route_follower_max_brake: float = 0.35
    rl_steer_residual_span: float = 0.0
    rl_speed_residual_span: float = 0.0
    route_tracking_min_lookahead: float = 2.5
    route_tracking_speed_lookahead_gain: float = 1.0
    route_tracking_fallback_to_planner: bool = True
    route_debug_print: bool = False
    route_candidate_in_loop: bool = False
    router_selection_mode: str = "sample_train_argmax_eval"
    router_selection_temperature: float = 0.5
    beta_router_logprob: float = 0.0
    lambda_router_follow: float = 0.0
    route_follower_brake_guard_enabled: bool = True
    route_follower_brake_guard_threshold: float = 0.2
    route_follower_execution_mode: str = "behavior_residual"
    behavior_agent_behavior: str = "normal"
    router_goal_progress_weight: float = 4.0
    router_heading_alignment_weight: float = 1.0
    router_launch_turn_penalty_weight: float = 0.0
    router_anchor_deviation_penalty_weight: float = 0.0
    router_anchor_deviation_launch_multiplier: float = 2.0
    route_score_threshold_manifest: str | None = None
    route_score_gate_enabled: bool = False
    offline_critic_mode: str = "legacy_per_vehicle"
    unified_critic_weights: str | None = None
    unified_critic_meta: str | None = None
    shared_ppo_critic_manifest: str | None = None
    # Deprecated schema-v3 binary assets are retained only so old serialized
    # configs can still be read.  They are no longer selectable runtime modes.
    unified_critic_ensemble_manifest: str | None = None
    per_vehicle_feasibility_manifest: str | None = None
    critic_dynamics_manifest: str | None = None
    route_feasibility_filter_enabled: bool = True
    route_feasibility_max_lateral_error_tesla: float = 2.0
    route_feasibility_max_lateral_error_carlacola: float = 2.5
    route_feasibility_max_lateral_error: float = 2.25
    route_feasibility_endpoint_heading_error: float = 1.2
    route_feasibility_max_heading_error: float = 1.5
    route_feasibility_min_progress: float = -0.25
    route_invalid_ref_center_fallback: bool = True
    route_center_deviation_penalty_weight: float = 0.5
    route_actor_obs_enabled: bool = True
    route_actor_obs_norm_distance: float = 50.0
    route_actor_obs_norm_speed: float = 10.0
    vehicle_dynamics_source: str = "legacy"
    vehicle_dynamics_manifest: str | None = None
    training_vehicle_blueprints: List[str] = field(default_factory=list)
    held_out_vehicle_blueprints: List[str] = field(default_factory=list)
    signal_observation_enabled: bool = False
    signal_event_detection_enabled: bool = False
    signal_rule_reward_enabled: bool = False
    signal_stop_distance_norm_m: float = 50.0
    # Legacy runs are unchanged. Dedicated signal experiments enable rule
    # reward separately; E4 keeps event detection but disables reward shaping.
    signal_red_crossing_penalty: float = 10.0
    scenario_curriculum_level: int = 0
    scenario_curriculum_seed: int = 1
    scenario_position_jitter_m: float = 0.0
    scenario_speed_jitter_mps: float = 0.0
    scenario_signal_phase_jitter_s: float = 0.0
    team_collision_to_ego_bonus: float = 0.0
    team_ego_offroad_bonus: float = 0.0
    team_ego_otherlane_bonus: float = 0.0
    team_internal_collision_penalty: float = 0.0
    npc_reward_version: str = "advrs"
    global_step_unit: str = "env_steps"
    critic_obs_schema: str = "relative_v1"
    use_mixed_precision_masking: bool = False
    tesla_critic_weights: str = "research/offline_critic_pretrain/exported_tesla_critic/critic_weights.npz"
    tesla_critic_meta: str = "research/offline_critic_pretrain/exported_tesla_critic/critic_meta.json"
    carlacola_critic_weights: str = "research/offline_critic_pretrain/exported_carlacola_critic/critic_weights.npz"
    carlacola_critic_meta: str = "research/offline_critic_pretrain/exported_carlacola_critic/critic_meta.json"

    def __post_init__(self) -> None:
        if self.resnet_backbone_source not in {'offline', 'imagenet'}:
            raise ValueError('resnet_backbone_source must be offline or imagenet')
        if not isinstance(self.candidate_generation_enabled, bool):
            raise ValueError('candidate_generation_enabled must be boolean')
        if not self.candidate_generation_enabled:
            if self.route_control_mode != 'target_speed_route' or self.route_follower_execution_mode != 'route_only':
                raise ValueError('Direct action execution requires target_speed_route/route_only')
            if self.lambda_router_follow != 0.0:
                raise ValueError('Direct execution has no selected-candidate imitation target; lambda_router_follow must be zero')
        if self.resnet_backbone_source == 'imagenet' and (
            not self.freeze_image_backbone or self.resnet_online_mode != 'frozen'
        ):
            raise ValueError('ImageNet ablation requires the same frozen backbone')
        valid_schedules = {'constant', 'linear', 'cosine', 'hold_then_cosine'}
        self.candidate_horizon = int(self.candidate_horizon)
        if self.candidate_horizon <= 0:
            raise ValueError("candidate_horizon must be positive")
        self.fixed_delta_seconds = float(self.fixed_delta_seconds)
        if self.fixed_delta_seconds <= 0.0:
            raise ValueError("fixed_delta_seconds must be positive")
        if self.schedule_total_timesteps is not None:
            self.schedule_total_timesteps = int(self.schedule_total_timesteps)
            if self.schedule_total_timesteps <= 0:
                raise ValueError('schedule_total_timesteps must be positive when provided')
        self.npc_reward_version = normalize_npc_reward_version(self.npc_reward_version)
        self.image_encoder_variant = normalize_image_encoder_variant(self.image_encoder_variant)
        if self.all_block_penalty > 0.0:
            raise ValueError(f'all_block_penalty must be non-positive, got {self.all_block_penalty}')
        if self.learning_rate <= 0.0:
            raise ValueError(f'learning_rate must be positive, got {self.learning_rate}')
        if self.final_learning_rate <= 0.0:
            raise ValueError(f'final_learning_rate must be positive, got {self.final_learning_rate}')
        if self.ent_coef < 0.0:
            raise ValueError(f'ent_coef must be non-negative, got {self.ent_coef}')
        if self.final_ent_coef < 0.0:
            raise ValueError(f'final_ent_coef must be non-negative, got {self.final_ent_coef}')
        if self.lr_schedule not in valid_schedules:
            raise ValueError(f'lr_schedule must be one of {sorted(valid_schedules)}, got {self.lr_schedule!r}')
        if self.ent_schedule not in valid_schedules:
            raise ValueError(f'ent_schedule must be one of {sorted(valid_schedules)}, got {self.ent_schedule!r}')
        if not 0.0 <= self.lr_hold_ratio < 1.0:
            raise ValueError(f'lr_hold_ratio must be in [0, 1), got {self.lr_hold_ratio}')
        if not 0.0 <= self.ent_hold_ratio < 1.0:
            raise ValueError(f'ent_hold_ratio must be in [0, 1), got {self.ent_hold_ratio}')
        if self.train_reward_scale <= 0.0:
            raise ValueError(f'train_reward_scale must be positive, got {self.train_reward_scale}')
        if self.train_reward_clip is not None and self.train_reward_clip <= 0.0:
            raise ValueError(f'train_reward_clip must be positive when provided, got {self.train_reward_clip}')
        if int(self.checkpoint_interval_updates) < 1:
            raise ValueError(
                f'checkpoint_interval_updates must be >= 1, got {self.checkpoint_interval_updates}'
            )
        self.checkpoint_interval_updates = int(self.checkpoint_interval_updates)
        self.use_lstm = bool(self.use_lstm)
        self.lstm_cell_size = int(self.lstm_cell_size)
        self.recurrent_sequence_length = int(self.recurrent_sequence_length)
        if self.lstm_cell_size <= 0:
            raise ValueError('lstm_cell_size must be positive')
        if self.recurrent_sequence_length <= 0:
            raise ValueError('recurrent_sequence_length must be positive')
        if self.use_lstm:
            if self.minibatch_size < self.recurrent_sequence_length:
                raise ValueError(
                    'minibatch_size must be at least recurrent_sequence_length when '
                    f'use_lstm=True; got minibatch_size={self.minibatch_size}, '
                    f'recurrent_sequence_length={self.recurrent_sequence_length}'
                )
            if self.minibatch_size % self.recurrent_sequence_length != 0:
                raise ValueError(
                    'minibatch_size must be divisible by recurrent_sequence_length when '
                    f'use_lstm=True; got minibatch_size={self.minibatch_size}, '
                    f'recurrent_sequence_length={self.recurrent_sequence_length}'
                )
        if self.base_target_speed <= 0.0:
            raise ValueError(f'base_target_speed must be positive, got {self.base_target_speed}')
        for name in ('carlacola_base_target_speed', 'tesla_base_target_speed'):
            value = getattr(self, name)
            if value is not None and value <= 0.0:
                raise ValueError(f'{name} must be positive when provided, got {value}')
        if self.low_speed_threshold < 0.0:
            raise ValueError(f'low_speed_threshold must be non-negative, got {self.low_speed_threshold}')
        self.target_speed_launch_compensation_enabled = bool(
            self.target_speed_launch_compensation_enabled
        )
        if self.target_speed_max_accel_mps2 is not None:
            self.target_speed_max_accel_mps2 = float(self.target_speed_max_accel_mps2)
            if not math.isfinite(self.target_speed_max_accel_mps2) or self.target_speed_max_accel_mps2 <= 0.0:
                raise ValueError(
                    'target_speed_max_accel_mps2 must be finite and positive when provided'
                )
        if float(self.min_lookahead_distance) < 0.0:
            raise ValueError(
                f'min_lookahead_distance must be non-negative, got {self.min_lookahead_distance}'
            )
        self.min_lookahead_distance = float(self.min_lookahead_distance)
        if float(self.max_lookahead_distance) < self.min_lookahead_distance:
            raise ValueError(
                f'max_lookahead_distance must be >= min_lookahead_distance, got {self.max_lookahead_distance} < {self.min_lookahead_distance}'
            )
        self.max_lookahead_distance = float(self.max_lookahead_distance)
        for name in ('mix_speed_start', 'mix_speed_full', 'mix_dist_start', 'mix_dist_full', 'los_guard_max'):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f'{name} must be non-negative, got {value}')
            setattr(self, name, value)
        if self.mix_speed_full < self.mix_speed_start:
            raise ValueError(
                f'mix_speed_full must be >= mix_speed_start, got {self.mix_speed_full} < {self.mix_speed_start}'
            )
        if self.mix_dist_full < self.mix_dist_start:
            raise ValueError(
                f'mix_dist_full must be >= mix_dist_start, got {self.mix_dist_full} < {self.mix_dist_start}'
            )
        if self.los_guard_max <= 0.0:
            raise ValueError(f'los_guard_max must be positive, got {self.los_guard_max}')
        self.vehicle_dynamics_source = normalize_vehicle_dynamics_source(self.vehicle_dynamics_source)
        self.training_vehicle_blueprints = [str(value) for value in self.training_vehicle_blueprints]
        self.held_out_vehicle_blueprints = [str(value) for value in self.held_out_vehicle_blueprints]
        overlap = sorted(set(self.training_vehicle_blueprints) & set(self.held_out_vehicle_blueprints))
        if overlap:
            raise ValueError(
                "training and held-out vehicle blueprint sets must be disjoint: "
                + ", ".join(overlap)
            )
        if self.training_vehicle_blueprints and int(self.num_envs) != 1:
            raise ValueError(
                "episode-level vehicle blueprint sampling currently requires num_envs=1 "
                "so candidate dynamics stay aligned with the active CARLA actors"
            )
        self.dynamics_conditioning_enabled = bool(self.dynamics_conditioning_enabled)
        self.include_vehicle_family_onehot = bool(self.include_vehicle_family_onehot)
        self.offline_critic_mode = str(self.offline_critic_mode).strip().lower()
        if self.offline_critic_mode not in {
            "legacy_per_vehicle", "unified", "shared_ppo", "disabled"
        }:
            raise ValueError(
                'offline_critic_mode must be one of ["legacy_per_vehicle", "unified", '
                '"shared_ppo", "disabled"], '
                f"got {self.offline_critic_mode!r}"
            )
        if self.offline_critic_mode == "unified" and (
            not self.unified_critic_weights or not self.unified_critic_meta
        ):
            raise ValueError(
                "unified_critic_weights and unified_critic_meta are required when "
                'offline_critic_mode="unified"'
            )
        if self.offline_critic_mode == "shared_ppo" and not self.shared_ppo_critic_manifest:
            raise ValueError(
                "shared_ppo_critic_manifest is required when "
                'offline_critic_mode="shared_ppo"'
            )
        if self.offline_critic_mode == "shared_ppo":
            if self.candidate_horizon != 96:
                raise ValueError("shared_ppo keeps the MAPPO candidate horizon fixed at 96 points")
            if abs(self.fixed_delta_seconds - 0.025) > 1e-9:
                raise ValueError("shared_ppo requires fixed_delta_seconds=0.025")
        self.signal_observation_enabled = bool(self.signal_observation_enabled)
        self.signal_event_detection_enabled = bool(self.signal_event_detection_enabled)
        self.signal_rule_reward_enabled = bool(self.signal_rule_reward_enabled)
        if float(self.signal_stop_distance_norm_m) <= 0.0:
            raise ValueError("signal_stop_distance_norm_m must be positive")
        if float(self.signal_red_crossing_penalty) < 0.0:
            raise ValueError("signal_red_crossing_penalty must be non-negative")
        self.scenario_curriculum_level = int(self.scenario_curriculum_level)
        if self.scenario_curriculum_level not in {0, 1, 2}:
            raise ValueError("scenario_curriculum_level must be 0, 1, or 2")
        for name in (
            "scenario_position_jitter_m",
            "scenario_speed_jitter_mps",
            "scenario_signal_phase_jitter_s",
        ):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            setattr(self, name, value)
        if int(self.planner_lookahead_steps) < 1:
            raise ValueError(
                f'planner_lookahead_steps must be >= 1, got {self.planner_lookahead_steps}'
            )
        self.planner_lookahead_steps = int(self.planner_lookahead_steps)
        if not 0.0 <= float(self.planner_anchor_mix) <= 1.0:
            raise ValueError(
                f'planner_anchor_mix must be in [0, 1], got {self.planner_anchor_mix}'
            )
        self.planner_anchor_mix = float(self.planner_anchor_mix)
        self.planner_steer_mode = str(self.planner_steer_mode).strip().lower()
        if self.planner_steer_mode not in {"blend", "residual"}:
            raise ValueError(
                f'planner_steer_mode must be one of ["blend", "residual"], got {self.planner_steer_mode!r}'
            )
        if self.planner_steer_mode == "residual" and not math.isclose(
            self.planner_anchor_mix,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise ValueError(
                f'planner_anchor_mix must be 1.0 when planner_steer_mode="residual", got {self.planner_anchor_mix}'
            )
        if float(self.planner_residual_steer_span) < 0.0:
            raise ValueError(
                f'planner_residual_steer_span must be non-negative, got {self.planner_residual_steer_span}'
            )
        self.planner_residual_steer_span = float(self.planner_residual_steer_span)
        if not 0.0 <= float(self.planner_launch_steer_limit) <= 1.0:
            raise ValueError(
                f'planner_launch_steer_limit must be in [0, 1], got {self.planner_launch_steer_limit}'
            )
        self.planner_launch_steer_limit = float(self.planner_launch_steer_limit)
        if float(self.planner_launch_steer_limit_speed) < 0.0:
            raise ValueError(
                f'planner_launch_steer_limit_speed must be non-negative, got {self.planner_launch_steer_limit_speed}'
            )
        self.planner_launch_steer_limit_speed = float(self.planner_launch_steer_limit_speed)
        if not 0.0 <= float(self.selected_steer_feedforward_weight) <= 1.0:
            raise ValueError(
                f'selected_steer_feedforward_weight must be in [0, 1], got {self.selected_steer_feedforward_weight}'
            )
        self.selected_steer_feedforward_weight = float(self.selected_steer_feedforward_weight)
        self.route_control_mode = str(self.route_control_mode).strip().lower()
        if self.route_control_mode not in SUPPORTED_ROUTE_CONTROL_MODES:
            raise ValueError(
                f'route_control_mode must be one of {list(SUPPORTED_ROUTE_CONTROL_MODES)}, got {self.route_control_mode!r}'
            )
        if float(self.route_follower_target_speed) <= 0.0:
            raise ValueError(
                f'route_follower_target_speed must be positive, got {self.route_follower_target_speed}'
            )
        self.route_follower_target_speed = float(self.route_follower_target_speed)
        for name in ('tesla_route_follower_target_speed', 'carlacola_route_follower_target_speed'):
            value = getattr(self, name)
            if value is not None:
                if float(value) <= 0.0:
                    raise ValueError(f'{name} must be positive when provided, got {value}')
                setattr(self, name, float(value))
        for name in (
            'target_speed_min_mps',
            'tesla_target_speed_max_mps',
            'carlacola_target_speed_max_mps',
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f'{name} must be non-negative and finite, got {value}')
            setattr(self, name, value)
        for name in ('tesla_target_speed_max_mps', 'carlacola_target_speed_max_mps'):
            value = float(getattr(self, name))
            if value <= float(self.target_speed_min_mps):
                raise ValueError(
                    f'{name} must be > target_speed_min_mps, got {value} <= {self.target_speed_min_mps}'
                )
        for name in (
            'route_follower_speed_kp',
            'route_follower_max_throttle',
            'route_follower_max_brake',
            'rl_steer_residual_span',
            'rl_speed_residual_span',
            'route_tracking_min_lookahead',
            'route_tracking_speed_lookahead_gain',
        ):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f'{name} must be non-negative, got {value}')
            setattr(self, name, value)
        if self.route_follower_max_throttle > 1.0:
            raise ValueError(
                f'route_follower_max_throttle must be <= 1, got {self.route_follower_max_throttle}'
            )
        if self.route_follower_max_brake > 1.0:
            raise ValueError(
                f'route_follower_max_brake must be <= 1, got {self.route_follower_max_brake}'
            )
        self.route_tracking_fallback_to_planner = bool(self.route_tracking_fallback_to_planner)
        self.route_candidate_in_loop = bool(self.route_candidate_in_loop)
        self.router_selection_mode = str(self.router_selection_mode).strip().lower()
        if self.router_selection_mode not in SUPPORTED_ROUTER_SELECTION_MODES:
            raise ValueError(
                "router_selection_mode must be one of {0}, got {1!r}".format(
                    list(SUPPORTED_ROUTER_SELECTION_MODES),
                    self.router_selection_mode,
                )
            )
        if not math.isfinite(float(self.router_selection_temperature)) or float(self.router_selection_temperature) <= 0.0:
            raise ValueError(
                f'router_selection_temperature must be positive and finite, got {self.router_selection_temperature}'
            )
        self.router_selection_temperature = float(self.router_selection_temperature)
        if not math.isfinite(float(self.beta_router_logprob)) or float(self.beta_router_logprob) < 0.0:
            raise ValueError(f'beta_router_logprob must be non-negative and finite, got {self.beta_router_logprob}')
        self.beta_router_logprob = float(self.beta_router_logprob)
        if not math.isfinite(float(self.lambda_router_follow)) or float(self.lambda_router_follow) < 0.0:
            raise ValueError(
                f'lambda_router_follow must be non-negative and finite, got {self.lambda_router_follow}'
            )
        self.lambda_router_follow = float(self.lambda_router_follow)
        self.route_follower_brake_guard_enabled = bool(self.route_follower_brake_guard_enabled)
        self.route_follower_execution_mode = str(self.route_follower_execution_mode).strip().lower()
        if self.route_follower_execution_mode not in SUPPORTED_ROUTE_FOLLOWER_EXECUTION_MODES:
            raise ValueError(
                "route_follower_execution_mode must be one of {0}, got {1!r}".format(
                    list(SUPPORTED_ROUTE_FOLLOWER_EXECUTION_MODES),
                    self.route_follower_execution_mode,
                )
            )
        if self.route_control_mode == "target_speed_route" and self.route_follower_execution_mode != "route_only":
            raise ValueError(
                'route_follower_execution_mode must be "route_only" when route_control_mode="target_speed_route"'
            )
        self.behavior_agent_behavior = str(self.behavior_agent_behavior).strip().lower()
        if self.behavior_agent_behavior not in SUPPORTED_BEHAVIOR_AGENT_BEHAVIORS:
            raise ValueError(
                "behavior_agent_behavior must be one of {0}, got {1!r}".format(
                    list(SUPPORTED_BEHAVIOR_AGENT_BEHAVIORS),
                    self.behavior_agent_behavior,
                )
            )
        if (
            not math.isfinite(float(self.route_follower_brake_guard_threshold))
            or float(self.route_follower_brake_guard_threshold) < 0.0
        ):
            raise ValueError(
                "route_follower_brake_guard_threshold must be non-negative and finite, "
                f"got {self.route_follower_brake_guard_threshold}"
            )
        self.route_follower_brake_guard_threshold = float(self.route_follower_brake_guard_threshold)
        if float(self.router_goal_progress_weight) < 0.0:
            raise ValueError(
                f'router_goal_progress_weight must be non-negative, got {self.router_goal_progress_weight}'
            )
        self.router_goal_progress_weight = float(self.router_goal_progress_weight)
        if float(self.router_heading_alignment_weight) < 0.0:
            raise ValueError(
                f'router_heading_alignment_weight must be non-negative, got {self.router_heading_alignment_weight}'
            )
        self.router_heading_alignment_weight = float(self.router_heading_alignment_weight)
        if float(self.router_launch_turn_penalty_weight) < 0.0:
            raise ValueError(
                f'router_launch_turn_penalty_weight must be non-negative, got {self.router_launch_turn_penalty_weight}'
            )
        self.router_launch_turn_penalty_weight = float(self.router_launch_turn_penalty_weight)
        if float(self.router_anchor_deviation_penalty_weight) < 0.0:
            raise ValueError(
                f'router_anchor_deviation_penalty_weight must be non-negative, got {self.router_anchor_deviation_penalty_weight}'
            )
        self.router_anchor_deviation_penalty_weight = float(self.router_anchor_deviation_penalty_weight)
        if float(self.router_anchor_deviation_launch_multiplier) < 0.0:
            raise ValueError(
                f'router_anchor_deviation_launch_multiplier must be non-negative, got {self.router_anchor_deviation_launch_multiplier}'
            )
        self.router_anchor_deviation_launch_multiplier = float(self.router_anchor_deviation_launch_multiplier)
        if self.route_score_threshold_manifest is not None:
            self.route_score_threshold_manifest = str(self.route_score_threshold_manifest)
        self.route_score_gate_enabled = bool(self.route_score_gate_enabled)
        self.route_feasibility_filter_enabled = bool(self.route_feasibility_filter_enabled)
        self.route_invalid_ref_center_fallback = bool(self.route_invalid_ref_center_fallback)
        self.route_actor_obs_enabled = bool(self.route_actor_obs_enabled)
        for name in (
            'route_feasibility_max_lateral_error_tesla',
            'route_feasibility_max_lateral_error_carlacola',
            'route_feasibility_max_lateral_error',
            'route_feasibility_endpoint_heading_error',
            'route_feasibility_max_heading_error',
            'route_center_deviation_penalty_weight',
            'route_actor_obs_norm_distance',
            'route_actor_obs_norm_speed',
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f'{name} must be non-negative and finite, got {value}')
            setattr(self, name, value)
        if self.route_actor_obs_norm_distance <= 0.0:
            raise ValueError(
                f'route_actor_obs_norm_distance must be positive, got {self.route_actor_obs_norm_distance}'
            )
        if self.route_actor_obs_norm_speed <= 0.0:
            raise ValueError(
                f'route_actor_obs_norm_speed must be positive, got {self.route_actor_obs_norm_speed}'
            )
        self.route_feasibility_min_progress = float(self.route_feasibility_min_progress)
        if not math.isfinite(self.route_feasibility_min_progress):
            raise ValueError(
                f'route_feasibility_min_progress must be finite, got {self.route_feasibility_min_progress}'
            )
        if self.popart_enabled and self.clip_vloss:
            raise ValueError('clip_vloss must be disabled when popart_enabled=True')
        if not 0.0 < self.popart_beta < 1.0:
            raise ValueError(f'popart_beta must be in (0, 1), got {self.popart_beta}')
        if self.popart_eps <= 0.0:
            raise ValueError(f'popart_eps must be positive, got {self.popart_eps}')
        if not math.isfinite(float(self.actor_init_logstd)):
            raise ValueError(f'actor_init_logstd must be finite, got {self.actor_init_logstd}')
        if self.router_temperature <= 0.0:
            raise ValueError(f'router_temperature must be positive, got {self.router_temperature}')
        if self.router_temperature_final <= 0.0:
            raise ValueError(f'router_temperature_final must be positive, got {self.router_temperature_final}')
        if int(self.pretrained_image_feature_dim) <= 0:
            raise ValueError(
                f'pretrained_image_feature_dim must be positive, got {self.pretrained_image_feature_dim}'
            )
        self.pretrained_image_feature_dim = int(self.pretrained_image_feature_dim)
        if self.resnet_pretrained_checkpoint is not None:
            self.resnet_pretrained_checkpoint = str(self.resnet_pretrained_checkpoint)
        self.resnet_online_mode = str(self.resnet_online_mode).strip().lower()
        if self.resnet_online_mode not in {"frozen", "actor_layer4", "actor_layer4_after_warmup"}:
            raise ValueError(
                'resnet_online_mode must be one of "frozen", "actor_layer4", or '
                f'"actor_layer4_after_warmup", got {self.resnet_online_mode!r}'
            )
        self.resnet_online_warmup_ratio = float(self.resnet_online_warmup_ratio)
        if not 0.0 <= self.resnet_online_warmup_ratio <= 1.0:
            raise ValueError(
                f"resnet_online_warmup_ratio must be in [0, 1], got {self.resnet_online_warmup_ratio}"
            )
        self.resnet_online_lr_mult = float(self.resnet_online_lr_mult)
        if not math.isfinite(self.resnet_online_lr_mult) or self.resnet_online_lr_mult <= 0.0:
            raise ValueError(
                f"resnet_online_lr_mult must be positive and finite, got {self.resnet_online_lr_mult}"
            )
        self.share_frozen_resnet_backbone = bool(self.share_frozen_resnet_backbone)
        self.frozen_resnet_feature_cache = bool(self.frozen_resnet_feature_cache)
        if self.frozen_resnet_feature_cache and not self.share_frozen_resnet_backbone:
            raise ValueError(
                "frozen_resnet_feature_cache requires share_frozen_resnet_backbone=True"
            )
        if self.share_frozen_resnet_backbone:
            if self.image_encoder_variant != "resnet18_frozen":
                raise ValueError(
                    "share_frozen_resnet_backbone requires image_encoder_variant='resnet18_frozen'"
                )
            if self.resnet_online_mode != "frozen":
                raise ValueError(
                    "share_frozen_resnet_backbone requires resnet_online_mode='frozen'"
                )
            if self.share_feature_extractor:
                raise ValueError(
                    "share_frozen_resnet_backbone requires share_feature_extractor=False"
                )
            self.visual_architecture_version = "shared_frozen_resnet_v1"
        else:
            self.visual_architecture_version = "legacy_v1"
        if self.global_step_unit not in {'env_steps', 'agent_steps'}:
            raise ValueError(f'global_step_unit must be "env_steps" or "agent_steps", got {self.global_step_unit!r}')
        if self.critic_obs_schema != 'relative_v1':
            raise ValueError(f'critic_obs_schema must be "relative_v1", got {self.critic_obs_schema!r}')
        if int(self.frame_stack) < 1:
            raise ValueError(f'frame_stack must be >= 1, got {self.frame_stack}')
        self.frame_stack = int(self.frame_stack)
        if self.frame_stack_override is not None:
            if int(self.frame_stack_override) < 1:
                raise ValueError(f'frame_stack_override must be >= 1 when provided, got {self.frame_stack_override}')
            self.frame_stack_override = int(self.frame_stack_override)

    def router_temperature_at(self, global_step: int) -> float:
        if not self.router_temperature_anneal:
            return float(self.router_temperature)
        denom = max(float(self.schedule_total_timesteps or self.total_timesteps), 1.0)
        progress = min(max(float(global_step) / denom, 0.0), 1.0)
        return float((1.0 - progress) * self.router_temperature + progress * self.router_temperature_final)

    def router_eval_temperature(self) -> float:
        if self.router_temperature_anneal:
            return float(self.router_temperature_final)
        return float(self.router_temperature)

    def _scheduled_value(
        self,
        *,
        initial: float,
        final: float,
        schedule: str,
        hold_ratio: float,
        global_step: int,
    ) -> float:
        if schedule == 'constant':
            return float(initial)
        denom = max(float(self.schedule_total_timesteps or self.total_timesteps), 1.0)
        progress = min(max(float(global_step) / denom, 0.0), 1.0)
        if schedule == 'linear':
            return float((1.0 - progress) * initial + progress * final)
        if schedule == 'cosine':
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return float(final + (initial - final) * cosine)
        if progress <= hold_ratio:
            return float(initial)
        tail_progress = (progress - hold_ratio) / max(1.0 - hold_ratio, 1e-8)
        tail_progress = min(max(tail_progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * tail_progress))
        return float(final + (initial - final) * cosine)

    def learning_rate_at(self, global_step: int) -> float:
        return self._scheduled_value(
            initial=float(self.learning_rate),
            final=float(self.final_learning_rate),
            schedule=self.lr_schedule,
            hold_ratio=float(self.lr_hold_ratio),
            global_step=global_step,
        )

    def entropy_coef_at(self, global_step: int) -> float:
        return self._scheduled_value(
            initial=float(self.ent_coef),
            final=float(self.final_ent_coef),
            schedule=self.ent_schedule,
            hold_ratio=float(self.ent_hold_ratio),
            global_step=global_step,
        )

    @property
    def action_dim(self) -> int:
        return 2

    def agent_specs(self) -> List[AgentSpec]:
        if self.agent_specs_data:
            return [_deserialize_agent_spec(payload) for payload in self.agent_specs_data]
        return [
            build_agent_spec(
                agent_id="car2",
                vehicle_type="carlacola",
                vehicle_dynamics_source=self.vehicle_dynamics_source,
                vehicle_dynamics_manifest=self.vehicle_dynamics_manifest,
            ),
            build_agent_spec(
                agent_id="car3",
                vehicle_type="tesla",
                vehicle_dynamics_source=self.vehicle_dynamics_source,
                vehicle_dynamics_manifest=self.vehicle_dynamics_manifest,
            ),
        ]

    def base_target_speed_overrides(self) -> Dict[str, float]:
        overrides: Dict[str, float] = {}
        if self.carlacola_base_target_speed is not None:
            overrides["carlacola"] = float(self.carlacola_base_target_speed)
        if self.tesla_base_target_speed is not None:
            overrides["tesla"] = float(self.tesla_base_target_speed)
        return overrides

    def route_follower_target_speed_overrides(self) -> Dict[str, float]:
        overrides: Dict[str, float] = {}
        if self.carlacola_route_follower_target_speed is not None:
            overrides["carlacola"] = float(self.carlacola_route_follower_target_speed)
        if self.tesla_route_follower_target_speed is not None:
            overrides["tesla"] = float(self.tesla_route_follower_target_speed)
        return overrides

    def target_speed_max_overrides(self) -> Dict[str, float]:
        return {
            "carlacola": float(self.carlacola_target_speed_max_mps),
            "tesla": float(self.tesla_target_speed_max_mps),
        }

    def configure_scene(
        self,
        *,
        ego_agent_id: str,
        controlled_agents: Sequence[str],
        agent_specs: Sequence[AgentSpec],
    ) -> None:
        self.ego_agent_id = str(ego_agent_id)
        self.controlled_agents = [str(agent_id) for agent_id in controlled_agents]
        self.agent_specs_data = [_serialize_agent_spec(spec) for spec in agent_specs]
