from __future__ import annotations

from datetime import datetime
import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cleanrl_mappo.cli.train_routeaware import *  # noqa: F401,F403
from cleanrl_mappo.cli.train_routeaware import main
from cleanrl_mappo.core.config import normalize_image_encoder_variant, normalize_npc_reward_version
from cleanrl_mappo.core.vehicle_dynamics import normalize_vehicle_dynamics_source
from cleanrl_mappo.scene_presets import SCENE_PRESETS, ScenePreset, resolve_scene_preset

# Right-click / Run File mode:
# 1. Change SCRIPT_SCENE_KEY to the scene you want.
# 2. Pick a SCRIPT_TRAIN_PROFILE_KEY.
# 3. Optionally tweak SCRIPT_TRAIN_OVERRIDES below.
# 4. Run this file directly from the IDE with no extra CLI args.
#
# Supported keys live in cleanrl_mappo/scene_presets.py.
# When you do pass CLI args explicitly, the original training interface stays unchanged.
SCRIPT_SCENE_KEY = "intersection2npc"
TRAIN_SCRIPT_PROFILES = {
    # Recommended first pass after architecture changes.
    "baseline_verify": {
        "total_timesteps": 200_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 1e-4,
        "final_learning_rate": 2e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 128,
        "ent_coef": 0.01,
        "final_ent_coef": 0.005,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.25,
        "train_reward_scale": 1.0,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    # Closest right-click profile to the strong 2026-03-31 legacy run.
    # Reward version is controlled separately via SCRIPT_NPC_REWARD_VERSION.
    # This profile now prefers GPU and will fall back to CPU if CUDA is unavailable.
    "legacy_mar31": {
        "total_timesteps": 300_000,
        "rollout_length": 128,
        "num_envs": 1,
        "learning_rate": 3e-4,
        "final_learning_rate": 3e-4,
        "lr_schedule": "constant",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "ent_coef": 0.01,
        "final_ent_coef": 0.01,
        "ent_schedule": "constant",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.5,
        "train_reward_scale": 1.0,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 200,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "base_target_speed": 8.0,
        "low_speed_threshold": 1.0,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    # Recommended single-scene run before launching multi-scene sweeps.
    "baseline_formal": {
        "total_timesteps": 1_000_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 1e-4,
        "final_learning_rate": 2e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 128,
        "ent_coef": 0.01,
        "final_ent_coef": 0.005,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.25,
        "train_reward_scale": 1.0,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    # Stabilized continuous-action profile: single-env long rollout + PopArt critic.
    "continuous_popart_stable": {
        "total_timesteps": 2_000_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 5e-5,
        "final_learning_rate": 1e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "update_epochs": 4,
        "ent_coef": 0.003,
        "final_ent_coef": 0.001,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.1,
        "clip_vloss": False,
        "train_reward_scale": 1.0,
        "train_reward_clip": None,
        "popart_enabled": True,
        "popart_beta": 0.999,
        "popart_eps": 1e-5,
        "actor_init_logstd": -0.5,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "carlacola_base_target_speed": 8.0,
        "tesla_base_target_speed": 4.0,
        "low_speed_threshold": 2.0,
        "router_resample": False,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    "continuous_popart_routeaware": {
        "total_timesteps": 2_000_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 5e-5,
        "final_learning_rate": 1e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "update_epochs": 4,
        "ent_coef": 0.001,
        "final_ent_coef": 0.0005,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.1,
        "clip_vloss": False,
        "train_reward_scale": 1.0,
        "train_reward_clip": None,
        "popart_enabled": True,
        "popart_beta": 0.999,
        "popart_eps": 1e-5,
        "actor_init_logstd": -1.5,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 48,
        "steer_offset_span": 0.25,
        "speed_offset_span": 0.30,
        "planner_lookahead_steps": 8,
        "planner_anchor_mix": 1.0,
        "planner_steer_mode": "residual",
        "planner_residual_steer_span": 0.25,
        "planner_launch_steer_limit": 0.45,
        "planner_launch_steer_limit_speed": 2.0,
        "selected_steer_feedforward_weight": 0.7,
        "router_goal_progress_weight": 4.0,
        "router_heading_alignment_weight": 1.0,
        "router_launch_turn_penalty_weight": 8.0,
        "router_anchor_deviation_penalty_weight": 4.0,
        "router_anchor_deviation_launch_multiplier": 2.0,
        "carlacola_base_target_speed": 8.0,
        "tesla_base_target_speed": 4.0,
        "low_speed_threshold": 2.0,
        "router_resample": False,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    "continuous_popart_routeaware_speedgoal": {
        "total_timesteps": 2_000_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 5e-5,
        "final_learning_rate": 1e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "update_epochs": 4,
        "ent_coef": 0.003,
        "final_ent_coef": 0.001,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.1,
        "clip_vloss": False,
        "train_reward_scale": 1.0,
        "train_reward_clip": None,
        "popart_enabled": True,
        "popart_beta": 0.999,
        "popart_eps": 1e-5,
        "actor_init_logstd": -1.5,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 48,
        "steer_offset_span": 0.25,
        "speed_offset_span": 0.30,
        "planner_lookahead_steps": 8,
        "planner_anchor_mix": 1.0,
        "planner_steer_mode": "residual",
        "planner_residual_steer_span": 0.25,
        "planner_launch_steer_limit": 0.45,
        "planner_launch_steer_limit_speed": 2.0,
        "selected_steer_feedforward_weight": 0.7,
        "router_goal_progress_weight": 4.0,
        "router_heading_alignment_weight": 1.0,
        "router_launch_turn_penalty_weight": 8.0,
        "router_anchor_deviation_penalty_weight": 4.0,
        "router_anchor_deviation_launch_multiplier": 2.0,
        "carlacola_base_target_speed": 8.0,
        "tesla_base_target_speed": 4.0,
        "low_speed_threshold": 2.0,
        "router_resample": False,
        "npc_reward_version": "advrs_hybrid_localff_speedgoal",
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    "routeaware_stage1_coop_normal": {
        "total_timesteps": 200_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 5e-5,
        "final_learning_rate": 1e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "update_epochs": 4,
        "ent_coef": 0.003,
        "final_ent_coef": 0.001,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.1,
        "clip_vloss": False,
        "train_reward_scale": 1.0,
        "train_reward_clip": None,
        "popart_enabled": True,
        "popart_beta": 0.999,
        "popart_eps": 1e-5,
        "actor_init_logstd": -1.5,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 48,
        "steer_offset_span": 0.25,
        "speed_offset_span": 0.30,
        "planner_lookahead_steps": 8,
        "planner_anchor_mix": 1.0,
        "planner_steer_mode": "residual",
        "planner_residual_steer_span": 0.25,
        "planner_launch_steer_limit": 0.45,
        "planner_launch_steer_limit_speed": 2.0,
        "selected_steer_feedforward_weight": 0.7,
        "max_lookahead_distance": 5.0,
        "router_goal_progress_weight": 4.0,
        "router_heading_alignment_weight": 1.0,
        "router_launch_turn_penalty_weight": 8.0,
        "router_anchor_deviation_penalty_weight": 4.0,
        "router_anchor_deviation_launch_multiplier": 2.0,
        "carlacola_base_target_speed": 8.0,
        "tesla_base_target_speed": 4.0,
        "low_speed_threshold": 2.0,
        "router_resample": False,
        "npc_reward_version": "coop_normal",
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": "roundabout2npc_stage1_coop_normal_200k",
    },
    "routeaware_stage2_advrs_from_coop": {
        "total_timesteps": 200_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 5e-5,
        "final_learning_rate": 1e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "update_epochs": 4,
        "ent_coef": 0.003,
        "final_ent_coef": 0.001,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.1,
        "clip_vloss": False,
        "train_reward_scale": 1.0,
        "train_reward_clip": None,
        "popart_enabled": True,
        "popart_beta": 0.999,
        "popart_eps": 1e-5,
        "actor_init_logstd": -1.5,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 48,
        "steer_offset_span": 0.25,
        "speed_offset_span": 0.30,
        "planner_lookahead_steps": 8,
        "planner_anchor_mix": 1.0,
        "planner_steer_mode": "residual",
        "planner_residual_steer_span": 0.25,
        "planner_launch_steer_limit": 0.45,
        "planner_launch_steer_limit_speed": 2.0,
        "selected_steer_feedforward_weight": 0.7,
        "router_goal_progress_weight": 4.0,
        "router_heading_alignment_weight": 1.0,
        "router_launch_turn_penalty_weight": 8.0,
        "router_anchor_deviation_penalty_weight": 4.0,
        "router_anchor_deviation_launch_multiplier": 2.0,
        "carlacola_base_target_speed": 8.0,
        "tesla_base_target_speed": 4.0,
        "low_speed_threshold": 2.0,
        "router_resample": False,
        "npc_reward_version": "advrs_hybrid_localff_speedgoal",
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": "roundabout2npc_stage2_advrs_from_coop_200k",
    },
    # Short smoke test when you only want to check plumbing.
    "smoke_fast": {
        "total_timesteps": 2_000,
        "rollout_length": 128,
        "num_envs": 1,
        "learning_rate": 1e-4,
        "final_learning_rate": 2e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "ent_coef": 0.01,
        "final_ent_coef": 0.005,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.25,
        "train_reward_scale": 1.0,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 256,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
}
SCRIPT_TRAIN_PROFILE_KEY = "continuous_popart_routeaware_speedgoal"
SCRIPT_NPC_REWARD_VERSION = "advrs_residual_collision"
SCRIPT_IMAGE_ENCODER_VARIANT = "resnet18_frozen"
SCRIPT_FRAMESTACK = 3
SCRIPT_RESNET_PRETRAINED_CHECKPOINT: str | None = str(
    _REPO_ROOT
    / "artifacts"
    / "resnet_finetune"
    / "intersection2npc_resnet18_photoaug"
    / "best.pt"
)
SCRIPT_VEHICLE_DYNAMICS_SOURCE: str | None = "carla_calibrated"
SCRIPT_VEHICLE_DYNAMICS_MANIFEST: str | None = str(
    _REPO_ROOT
    / "logs"
    / "vehicle_dynamics"
    / "town03_default_calibration"
    / "calibrated_vehicle_dynamics.json"
)
# Geometry-fix pilot runs should not preload an old calibrated block-threshold manifest.
SCRIPT_ROUTE_SCORE_THRESHOLD_MANIFEST: str | None = None
SCRIPT_STAGE1_RESUME_CHECKPOINT: str | None = None
SCRIPT_FORMAL_RESUME_CHECKPOINT: str | None = None
SCRIPT_SMOKE_MODE = False
SCRIPT_SMOKE_TOTAL_TIMESTEPS = 2_000
SCRIPT_TRAIN_OVERRIDES = {
    # Start formal recurrent runs from a fresh policy checkpoint.
    "run_name": None,
    "npc_reward_version": "advrs_residual_collision",
    "total_timesteps": 1_000_000,
    "resume": None,
    "use_lstm": True,
    "lstm_cell_size": 64,
    "recurrent_sequence_length": 32,
    "resnet_pretrained_checkpoint": SCRIPT_RESNET_PRETRAINED_CHECKPOINT,
    "rollout_length": 128,
    "num_candidates": 5,
    "candidate_horizon": 96,
    "steer_offset_span": 0.25,
    "speed_offset_span": 0.30,
    "planner_anchor_mix": 1.0,
    "planner_steer_mode": "residual",
    "planner_residual_steer_span": 0.45,
    "planner_launch_steer_limit": None,
    "planner_launch_steer_limit_speed": None,
    "selected_steer_feedforward_weight": 0.5,
    "route_control_mode": "target_speed_route",
    "tesla_route_follower_target_speed": 3.0,
    "carlacola_route_follower_target_speed": 2.5,
    "target_speed_min_mps": 0.0,
    "tesla_target_speed_max_mps": 6.0,
    "carlacola_target_speed_max_mps": 5.0,
    "route_follower_brake_guard_enabled": False,
    "route_follower_brake_guard_threshold": 0.2,
    # Route-only keeps BehaviorAgent's route queue but leaves final longitudinal control to MAPPO.
    "route_follower_execution_mode": "route_only",
    "behavior_agent_behavior": "cautious",
    "route_candidate_in_loop": True,
    "router_selection_mode": "sample_train_argmax_eval",
    "router_selection_temperature": 0.5,
    "beta_router_logprob": 0.0,
    "lambda_router_follow": 0.05,
    "rl_steer_residual_span": 0.45,
    "rl_speed_residual_span": 0.0,
    "route_tracking_min_lookahead": 4.0,
    "route_tracking_speed_lookahead_gain": 1.0,
    "route_tracking_fallback_to_planner": True,
    "route_debug_print": True,
    "router_resample": True,
    "tau_block": -90.0,
    "route_score_gate_enabled": False,
    "route_feasibility_filter_enabled": True,
    "route_actor_obs_enabled": True,
    "route_actor_obs_norm_distance": 50.0,
    "route_actor_obs_norm_speed": 10.0,
    "route_feasibility_max_lateral_error_tesla": 2.5,
    "route_feasibility_max_lateral_error_carlacola": 5.0,
    "route_feasibility_endpoint_heading_error": 1.2,
    "route_feasibility_max_heading_error": 1.5,
    "route_feasibility_min_progress": -0.25,
    "route_invalid_ref_center_fallback": True,
    "route_center_deviation_penalty_weight": 0.5,
    "router_anchor_deviation_penalty_weight": 0.5,
}

# When enabled, right-click runs append a timestamp suffix to the resolved run name.
# This applies to both auto-generated names and explicit SCRIPT_TRAIN_OVERRIDES["run_name"].
SCRIPT_APPEND_TIMESTAMP_SUFFIX = True
SCRIPT_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
SCRIPT_EXTRA_ARGS: list[str] = []


def resolve_script_scene(scene_key: str) -> ScenePreset:
    return resolve_scene_preset(scene_key)


def resolve_train_profile(profile_key: str) -> dict[str, object]:
    profile = TRAIN_SCRIPT_PROFILES.get(profile_key)
    if profile is None:
        raise ValueError(
            "Unknown SCRIPT_TRAIN_PROFILE_KEY={!r}. Available profiles: {}".format(
                profile_key,
                ", ".join(sorted(TRAIN_SCRIPT_PROFILES)),
            )
        )
    return dict(profile)


def _script_resume_requested(overrides: dict[str, object]) -> bool:
    if overrides.get("resume"):
        return True
    return "--resume" in SCRIPT_EXTRA_ARGS


def _timestamp_suffix() -> str:
    return datetime.now().strftime(SCRIPT_TIMESTAMP_FORMAT)


def _resolve_right_click_run_name(
    *,
    preset_key: str,
    reward_version: str,
    image_encoder_variant: str,
    frame_stack: int | None,
    requested_run_name: object,
    resume_requested: bool,
) -> str | None:
    if resume_requested:
        if requested_run_name is None:
            return None
        suffix = _timestamp_suffix() if SCRIPT_APPEND_TIMESTAMP_SUFFIX else None
        base_name = str(requested_run_name)
        return base_name if not suffix else f"{base_name}_{suffix}"

    suffix = _timestamp_suffix() if SCRIPT_APPEND_TIMESTAMP_SUFFIX else None
    if requested_run_name:
        base_name = str(requested_run_name)
        return base_name if not suffix else f"{base_name}_{suffix}"

    generated_name = "{0}_{1}_mappo_{2}_routeaware".format(
        preset_key,
        f"{reward_version}_{image_encoder_variant}_fs{int(frame_stack)}",
        suffix or _timestamp_suffix(),
    )
    return generated_name


def build_script_argv(argv: list[str]) -> list[str]:
    if len(argv) > 1:
        return list(argv)

    preset = resolve_script_scene(SCRIPT_SCENE_KEY)
    overrides = resolve_train_profile(SCRIPT_TRAIN_PROFILE_KEY)
    overrides.update(SCRIPT_TRAIN_OVERRIDES)
    if SCRIPT_TRAIN_PROFILE_KEY == "routeaware_stage2_advrs_from_coop" and SCRIPT_STAGE1_RESUME_CHECKPOINT:
        overrides["resume"] = str(SCRIPT_STAGE1_RESUME_CHECKPOINT)
    reward_version_source = overrides.pop("npc_reward_version", SCRIPT_NPC_REWARD_VERSION)
    reward_version = normalize_npc_reward_version(reward_version_source)
    image_encoder_variant = normalize_image_encoder_variant(SCRIPT_IMAGE_ENCODER_VARIANT)
    overrides["npc_reward_version"] = reward_version
    overrides["image_encoder_variant"] = image_encoder_variant
    if SCRIPT_VEHICLE_DYNAMICS_SOURCE is not None:
        overrides["vehicle_dynamics_source"] = normalize_vehicle_dynamics_source(SCRIPT_VEHICLE_DYNAMICS_SOURCE)
    if SCRIPT_VEHICLE_DYNAMICS_MANIFEST is not None:
        overrides["vehicle_dynamics_manifest"] = str(SCRIPT_VEHICLE_DYNAMICS_MANIFEST)
    if SCRIPT_ROUTE_SCORE_THRESHOLD_MANIFEST is not None:
        overrides["route_score_threshold_manifest"] = str(SCRIPT_ROUTE_SCORE_THRESHOLD_MANIFEST)
    if SCRIPT_FRAMESTACK is not None:
        overrides["frame_stack"] = int(SCRIPT_FRAMESTACK)
    if SCRIPT_SMOKE_MODE:
        overrides["total_timesteps"] = int(SCRIPT_SMOKE_TOTAL_TIMESTEPS)
    run_name = overrides.pop("run_name", None)
    resume_requested = _script_resume_requested(overrides)
    run_name = _resolve_right_click_run_name(
        preset_key=preset.key,
        reward_version=reward_version,
        image_encoder_variant=image_encoder_variant,
        frame_stack=SCRIPT_FRAMESTACK,
        requested_run_name=run_name,
        resume_requested=resume_requested,
    )
    if SCRIPT_SMOKE_MODE and run_name:
        run_name = f"{run_name}_lstm_smoke"

    cli_args = [
        argv[0],
        "--env-id",
        preset.env_id,
    ]
    if run_name:
        cli_args.extend(["--run-name", str(run_name)])
    bool_flag_overrides = {
        "use_lstm": ("--use-lstm", "--no-use-lstm"),
        "clip_vloss": ("--clip-vloss", "--no-clip-vloss"),
        "popart_enabled": ("--popart-enabled", "--no-popart-enabled"),
        "router_resample": ("--router-resample", "--no-router-resample"),
        "route_tracking_fallback_to_planner": (
            "--route-tracking-fallback-to-planner",
            "--no-route-tracking-fallback-to-planner",
        ),
        "route_debug_print": ("--route-debug-print", "--no-route-debug-print"),
        "route_candidate_in_loop": ("--route-candidate-in-loop", "--no-route-candidate-in-loop"),
        "route_score_gate_enabled": ("--route-score-gate-enabled", "--no-route-score-gate-enabled"),
        "route_feasibility_filter_enabled": (
            "--route-feasibility-filter-enabled",
            "--no-route-feasibility-filter-enabled",
        ),
        "route_actor_obs_enabled": (
            "--route-actor-obs-enabled",
            "--no-route-actor-obs-enabled",
        ),
        "route_invalid_ref_center_fallback": (
            "--route-invalid-ref-center-fallback",
            "--no-route-invalid-ref-center-fallback",
        ),
        "route_follower_brake_guard_enabled": (
            "--route-follower-brake-guard-enabled",
            "--no-route-follower-brake-guard-enabled",
        ),
    }
    for key, value in overrides.items():
        if value is None:
            continue
        flag = "--{0}".format(key.replace("_", "-"))
        if isinstance(value, bool):
            positive_flag, negative_flag = bool_flag_overrides.get(key, (flag, None))
            if value:
                cli_args.append(positive_flag)
            elif negative_flag is not None:
                cli_args.append(negative_flag)
            continue
        cli_args.extend([flag, str(value)])
    cli_args.extend(SCRIPT_EXTRA_ARGS)
    return cli_args


def apply_script_defaults(argv: list[str] | None = None) -> list[str]:
    current_argv = list(sys.argv if argv is None else argv)
    resolved_argv = build_script_argv(current_argv)
    if argv is None:
        sys.argv[:] = resolved_argv
    return resolved_argv


def _resolved_argv_value(resolved_argv: list[str], flag: str) -> str | None:
    try:
        return resolved_argv[resolved_argv.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def _validate_right_click_resnet_checkpoint(resolved_argv: list[str]) -> None:
    checkpoint = _resolved_argv_value(resolved_argv, "--resnet-pretrained-checkpoint")
    if checkpoint is None:
        return
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"ResNet pretrained checkpoint not found: {checkpoint_path}"
        )


if __name__ == '__main__':
    original_argv = list(sys.argv)
    resolved_argv = apply_script_defaults()
    if len(original_argv) == 1:
        preset = resolve_script_scene(SCRIPT_SCENE_KEY)
        resolved_reward_version = (
            resolved_argv[resolved_argv.index("--npc-reward-version") + 1]
            if "--npc-reward-version" in resolved_argv
            else normalize_npc_reward_version(SCRIPT_NPC_REWARD_VERSION)
        )
        print("Right-click train profile:", SCRIPT_TRAIN_PROFILE_KEY)
        print(
            "Right-click run mode: scene={0} env_id={1} reward_version={2} image_encoder_variant={3} frame_stack={4}".format(
                preset.label,
                preset.env_id,
                resolved_reward_version,
                normalize_image_encoder_variant(SCRIPT_IMAGE_ENCODER_VARIANT),
                int(SCRIPT_FRAMESTACK),
            )
        )
        print(f"Smoke mode: {SCRIPT_SMOKE_MODE}")
        print(f"Resolved total timesteps: {_resolved_argv_value(resolved_argv, '--total-timesteps')}")
        print(f"Use LSTM: {'--use-lstm' in resolved_argv and '--no-use-lstm' not in resolved_argv}")
        print(f"LSTM cell size: {_resolved_argv_value(resolved_argv, '--lstm-cell-size')}")
        print(
            "Recurrent sequence length: "
            f"{_resolved_argv_value(resolved_argv, '--recurrent-sequence-length')}"
        )
        print(
            "ResNet pretrained checkpoint: "
            f"{_resolved_argv_value(resolved_argv, '--resnet-pretrained-checkpoint')}"
        )
        print(
            "Resume checkpoint: "
            f"{_resolved_argv_value(resolved_argv, '--resume')}"
        )
        if "--run-name" in resolved_argv:
            run_name = resolved_argv[resolved_argv.index("--run-name") + 1]
            print("Resolved run output:", f"logs/cleanrl_mappo/{run_name}")
        elif "--resume" in resolved_argv:
            resume_path = Path(resolved_argv[resolved_argv.index("--resume") + 1]).expanduser()
            if resume_path.parent.name == "checkpoints":
                print("Resolved run output:", str(resume_path.parent.parent))
        print("Resolved argv:", " ".join(resolved_argv))
        _validate_right_click_resnet_checkpoint(resolved_argv)
    main()
