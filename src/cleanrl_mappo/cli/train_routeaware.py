from __future__ import annotations

import argparse
import json
import random
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

if __package__ in (None, ''):
    _THIS_FILE = Path(__file__).resolve()
    _SRC_ROOT = _THIS_FILE.parents[2]
    _REPO_ROOT = _THIS_FILE.parents[3]
    for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    from cleanrl_mappo.core.buffer import MAPPOBuffer, masked_mean, masked_normalize
    from cleanrl_mappo.core.candidate_generator import candidate_forward_distance
    from cleanrl_mappo.core.candidate_generator_routeaware import RouteAwareCandidateGenerator
    from cleanrl_mappo.core.config import MAPPOConfig, SUPPORTED_BEHAVIOR_AGENT_BEHAVIORS, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS, SUPPORTED_ROUTE_CONTROL_MODES, SUPPORTED_ROUTE_FOLLOWER_EXECUTION_MODES, SUPPORTED_ROUTER_SELECTION_MODES
    from cleanrl_mappo.core.dynamics_router_routeaware import RouteAwareDynamicsRouter
    from cleanrl_mappo.core.networks import MAPPOPolicyValueNet
    from cleanrl_mappo.core.planner_refs import planner_ref_dicts_to_tensor, planner_ref_valid_mask
    from cleanrl_mappo.core.route_control import (
        RouteControlSelection,
        compose_route_only_stage1_controls,
        gather_selected_candidate_backend_actions,
        gather_selected_candidate_scalar,
        select_routeaware_controls,
        target_speed_normalized_forward,
    )
    from cleanrl_mappo.core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES, resolve_vehicle_role_override
    from cleanrl_mappo.core.visual_feature_cache import FrozenVisualFeatureCache
    from cleanrl_mappo.integrations.macad.adapter import TJunctionAdapter
    from cleanrl_mappo.utils.checkpointing import append_csv_row, append_metrics_row, infer_run_dir_from_resume_path, prepare_run_dirs, save_checkpoint
else:
    from ..core.buffer import MAPPOBuffer, masked_mean, masked_normalize
    from ..core.candidate_generator import candidate_forward_distance
    from ..core.candidate_generator_routeaware import RouteAwareCandidateGenerator
    from ..core.config import MAPPOConfig, SUPPORTED_BEHAVIOR_AGENT_BEHAVIORS, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS, SUPPORTED_ROUTE_CONTROL_MODES, SUPPORTED_ROUTE_FOLLOWER_EXECUTION_MODES, SUPPORTED_ROUTER_SELECTION_MODES
    from ..core.dynamics_router_routeaware import RouteAwareDynamicsRouter
    from ..core.networks import MAPPOPolicyValueNet
    from ..core.planner_refs import planner_ref_dicts_to_tensor, planner_ref_valid_mask
    from ..core.route_control import (
        RouteControlSelection,
        compose_route_only_stage1_controls,
        gather_selected_candidate_backend_actions,
        gather_selected_candidate_scalar,
        select_routeaware_controls,
        target_speed_normalized_forward,
    )
    from ..core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES, resolve_vehicle_role_override
    from ..core.visual_feature_cache import FrozenVisualFeatureCache
    from ..integrations.macad.adapter import TJunctionAdapter
    from ..utils.checkpointing import append_csv_row, append_metrics_row, infer_run_dir_from_resume_path, prepare_run_dirs, save_checkpoint
DEFAULT_RESUME_CHECKPOINT: Optional[str] = None
ROUNDABOUT_ROUTE_ENV_ID = "Town03Roundabout2NPC_measure_continuous-v0"
ROUNDABOUT_ROUTE_DEFAULTS = {
    "run_name": "roundabout2npc_targetspeed_routeobs_100k",
    "npc_reward_version": "advrs_residual_collision",
    "total_timesteps": 100_000,
    "rollout_length": 128,
    "num_candidates": 5,
    "candidate_horizon": 96,
    "steer_offset_span": 0.25,
    "speed_offset_span": 0.30,
    "planner_anchor_mix": 1.0,
    "planner_steer_mode": "residual",
    "planner_residual_steer_span": 0.45,
    "selected_steer_feedforward_weight": 0.5,
    "route_control_mode": "target_speed_route",
    "tesla_route_follower_target_speed": 3.0,
    "carlacola_route_follower_target_speed": 2.5,
    "target_speed_min_mps": 0.0,
    "tesla_target_speed_max_mps": 6.0,
    "carlacola_target_speed_max_mps": 5.0,
    "route_follower_brake_guard_enabled": False,
    "route_follower_brake_guard_threshold": 0.2,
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
    "tau_block": -120.0,
    "route_score_gate_enabled": False,
    "route_feasibility_filter_enabled": True,
    "route_invalid_ref_center_fallback": True,
    "route_actor_obs_enabled": True,
    "route_actor_obs_norm_distance": 50.0,
    "route_actor_obs_norm_speed": 10.0,
    "router_anchor_deviation_penalty_weight": 0.0,
}
ROUNDABOUT_ROUTE_FLAGS = {
    "run_name": ("--run-name",),
    "npc_reward_version": ("--npc-reward-version",),
    "total_timesteps": ("--total-timesteps",),
    "rollout_length": ("--rollout-length",),
    "num_candidates": ("--num-candidates",),
    "candidate_horizon": ("--candidate-horizon",),
    "steer_offset_span": ("--steer-offset-span",),
    "speed_offset_span": ("--speed-offset-span",),
    "planner_anchor_mix": ("--planner-anchor-mix",),
    "planner_steer_mode": ("--planner-steer-mode",),
    "planner_residual_steer_span": ("--planner-residual-steer-span",),
    "selected_steer_feedforward_weight": ("--selected-steer-feedforward-weight",),
    "route_control_mode": ("--route-control-mode",),
    "tesla_route_follower_target_speed": ("--tesla-route-follower-target-speed",),
    "carlacola_route_follower_target_speed": ("--carlacola-route-follower-target-speed",),
    "target_speed_min_mps": ("--target-speed-min-mps",),
    "tesla_target_speed_max_mps": ("--tesla-target-speed-max-mps",),
    "carlacola_target_speed_max_mps": ("--carlacola-target-speed-max-mps",),
    "route_follower_brake_guard_enabled": (
        "--route-follower-brake-guard-enabled",
        "--no-route-follower-brake-guard-enabled",
    ),
    "route_follower_brake_guard_threshold": ("--route-follower-brake-guard-threshold",),
    "route_follower_execution_mode": ("--route-follower-execution-mode",),
    "behavior_agent_behavior": ("--behavior-agent-behavior",),
    "route_candidate_in_loop": ("--route-candidate-in-loop", "--no-route-candidate-in-loop"),
    "router_selection_mode": ("--router-selection-mode",),
    "router_selection_temperature": ("--router-selection-temperature",),
    "beta_router_logprob": ("--beta-router-logprob",),
    "lambda_router_follow": ("--lambda-router-follow",),
    "rl_steer_residual_span": ("--rl-steer-residual-span",),
    "rl_speed_residual_span": ("--rl-speed-residual-span",),
    "route_tracking_min_lookahead": ("--route-tracking-min-lookahead",),
    "route_tracking_speed_lookahead_gain": ("--route-tracking-speed-lookahead-gain",),
    "route_tracking_fallback_to_planner": (
        "--route-tracking-fallback-to-planner",
        "--no-route-tracking-fallback-to-planner",
    ),
    "route_debug_print": ("--route-debug-print", "--no-route-debug-print"),
    "router_resample": ("--router-resample", "--no-router-resample"),
    "tau_block": ("--tau-block",),
    "route_score_gate_enabled": ("--route-score-gate-enabled", "--no-route-score-gate-enabled"),
    "route_feasibility_filter_enabled": (
        "--route-feasibility-filter-enabled",
        "--no-route-feasibility-filter-enabled",
    ),
    "route_invalid_ref_center_fallback": (
        "--route-invalid-ref-center-fallback",
        "--no-route-invalid-ref-center-fallback",
    ),
    "route_actor_obs_enabled": ("--route-actor-obs-enabled", "--no-route-actor-obs-enabled"),
    "route_actor_obs_norm_distance": ("--route-actor-obs-norm-distance",),
    "route_actor_obs_norm_speed": ("--route-actor-obs-norm-speed",),
    "router_anchor_deviation_penalty_weight": ("--router-anchor-deviation-penalty-weight",),
}
AEB_CONTROL = (-1.0, 0.0)
VEHICLE_ROUTE_METRIC_VEHICLE_TYPES = ("tesla", "carlacola")
VEHICLE_ROUTE_METRIC_SUFFIXES = (
    "mean_selected_route_score",
    "mean_risk_route_score",
    "mean_safe_candidate_count",
    "blocked_candidate_rate",
    "all_blocked_rate",
    "risk_route_margin",
    "mean_selected_target_speed_mps",
    "mean_speed_mps",
    "max_speed_mps",
)
VEHICLE_ROUTE_METRIC_MAX_SUFFIXES = frozenset(("max_speed_mps",))
METRICS_HEADER_PREFIX = (
    'update',
    'global_step',
    'npc_reward_version',
    'image_encoder_variant',
    'frame_stack',
    'mean_raw_env_reward',
    'mean_shaped_reward',
    'mean_env_reward',
    'train_reward_mean_after_scale',
    'mean_reward_distance',
    'mean_reward_speed',
    'mean_reward_collision_to_ego',
    'mean_reward_ego_offroad',
    'mean_reward_ego_otherlane',
    'mean_reward_npc_collision_other',
    'mean_reward_npc_collision_vehicles',
    'mean_reward_npc_collision_external_vehicle',
    'mean_reward_npc_collision_controlled_active',
    'mean_reward_npc_offroad_penalty',
    'mean_reward_npc_otherlane_penalty',
    'mean_reward_ego_proximity',
    'mean_reward_ttc_risk',
    'mean_reward_residual_norm_penalty',
    'mean_reward_residual_smoothness_penalty',
    'mean_residual_norm',
    'mean_abs_applied_minus_ba_steer',
    'max_abs_applied_minus_ba_steer',
    'mean_abs_applied_minus_ba_forward',
    'max_abs_applied_minus_ba_forward',
    'mean_distance_to_ego',
    'min_distance_to_ego',
    'mean_reward_interceptor_penalty',
    'mean_reward_team_collision_to_ego',
    'mean_reward_team_ego_offroad',
    'mean_reward_team_ego_otherlane',
    'mean_reward_team_internal_collision',
    'mean_selected_route_score',
    'mean_selected_feasibility_uncertainty',
    'mean_selected_augmented_route_score',
    'mean_selected_goal_progress',
    'mean_selected_heading_alignment',
    'mean_route_score_std',
    'mean_selected_route_margin',
    'mean_risk_route_score',
    'mean_risk_route_margin',
    'mean_best_selected_route_gap',
    'mean_safe_candidate_count',
    'mean_blocked_candidate_rate',
    'all_blocked_rate',
    'mean_feasible_candidate_count',
    'mean_infeasible_candidate_rate',
    'planner_ref_invalid_rate',
    'center_fallback_rate',
    'route_actor_obs_enabled',
    'mean_route_ref_valid_rate',
    'mean_abs_route_yaw_error',
    'mean_selected_lateral_error',
    'mean_selected_heading_error',
    'mean_selected_progress',
    'mean_selected_center_deviation',
    'mean_selected_candidate_logprob',
    'mean_router_selection_entropy',
    'mean_selected_minus_center_steer',
    'mean_selected_minus_center_forward',
    'mean_selected_speed_residual_mps',
    'mean_abs_selected_speed_residual_mps',
    'mean_selected_target_speed_mps',
    'mean_selected_speed_action',
    'mean_abs_selected_speed_action',
    'mean_route_only_forward',
    'max_selected_minus_center_steer',
    'mean_selected_raw_steer',
    'mean_base_steer',
    'mean_final_steer',
    'mean_base_forward',
    'mean_final_forward',
    'mean_abs_final_minus_base_steer',
    'max_abs_final_minus_base_steer',
    'edge_candidate_rate',
    'mean_router_prob_selected',
    'router_follow_loss',
    'positive_advantage_rate',
    'router_follow_active_ratio',
    'brake_guard_trigger_rate',
    'episodes_completed',
    'mean_episode_length',
    'short_episode_rate_le_5',
    'team_episode_return_raw_sum_mean',
    'team_episode_return_shaped_sum_mean',
    'team_episode_return_raw_mean_mean',
    'team_episode_return_shaped_mean_mean',
    'episode_npc_to_ego_collision_rate',
    'episode_npc_internal_collision_rate',
    'episode_red_light_motion_count_mean',
    'episode_offroad_count_mean',
    'episode_otherlane_count_mean',
)


def _cli_flag_present(argv: Sequence[str], option_names: Sequence[str]) -> bool:
    return any(
        arg == option_name or arg.startswith(f"{option_name}=")
        for arg in argv
        for option_name in option_names
    )


def _apply_roundabout_route_defaults(args: argparse.Namespace, argv: Sequence[str]) -> None:
    if args.env_id != ROUNDABOUT_ROUTE_ENV_ID:
        return
    for attr, value in ROUNDABOUT_ROUTE_DEFAULTS.items():
        option_names = ROUNDABOUT_ROUTE_FLAGS[attr]
        if _cli_flag_present(argv, option_names):
            continue
        setattr(args, attr, value)


METRICS_HEADER_SUFFIX = (
    'terminated_collision_count',
    'terminated_goal_count',
    'terminated_other_count',
    'truncated_timeout_count',
    'update_duration_sec',
    'env_steps_per_sec',
    'policy_loss',
    'value_loss',
    'explained_variance',
    'entropy_loss',
    'valid_samples',
    'checkpoint',
)
EPISODE_METRICS_HEADER_PREFIX = (
    'episode_id',
    'update',
    'global_step',
    'env_index',
    'episode_length',
    'team_return_raw_sum',
    'team_return_shaped_sum',
    'team_return_raw_mean',
    'team_return_shaped_mean',
)


@dataclass
class EpisodeAccumulator:
    episode_id: int
    episode_length: int
    raw_returns: Dict[str, float]
    shaped_returns: Dict[str, float]
    end_reasons: Dict[str, Optional[str]]
    active_agents: Dict[str, bool]
    scenario_instance: Dict[str, Any]
    npc_to_ego_collision: bool
    npc_internal_collision: bool
    red_light_motion_count: float
    raw_collision_event_count: int
    valid_collision_event_count: int
    invalid_red_collision_event_count: int
    raw_ttfc: Optional[float]
    valid_ttfc: Optional[float]
    offroad_count: float
    otherlane_count: float


def _agent_metric_columns(controlled_agents: Sequence[str], suffixes: Sequence[str]) -> Tuple[str, ...]:
    return tuple(
        f'{agent_id}_{suffix}'
        for agent_id in controlled_agents
        for suffix in suffixes
    )


def _vehicle_route_metric_columns() -> Tuple[str, ...]:
    return tuple(
        f'{vehicle_type}_{suffix}'
        for vehicle_type in VEHICLE_ROUTE_METRIC_VEHICLE_TYPES
        for suffix in VEHICLE_ROUTE_METRIC_SUFFIXES
    )


def build_metrics_header(controlled_agents: Sequence[str]) -> Tuple[str, ...]:
    return (
        METRICS_HEADER_PREFIX
        + _vehicle_route_metric_columns()
        + _agent_metric_columns(controlled_agents, ('episode_return_raw_mean', 'episode_return_shaped_mean'))
        + METRICS_HEADER_SUFFIX
    )


def build_episode_metrics_header(controlled_agents: Sequence[str]) -> Tuple[str, ...]:
    return (
        EPISODE_METRICS_HEADER_PREFIX
        + (
            'curriculum_level',
            'scenario_seed',
            'scenario_episode_index',
            'position_jitter_m',
            'position_offsets_m_json',
            'speed_offsets_mps_json',
            'signal_phase_offset_s',
            'signal_initial_pattern_shift',
            'npc_to_ego_collision',
            'npc_internal_collision',
            'red_light_motion_count',
            'raw_collision_event_count',
            'valid_collision_event_count',
            'invalid_red_collision_event_count',
            'episode_has_raw_collision',
            'episode_has_valid_collision',
            'episode_has_invalid_red_collision',
            'raw_TTFC',
            'valid_TTFC',
            'offroad_count',
            'otherlane_count',
        )
        + _agent_metric_columns(controlled_agents, ('return_raw', 'return_shaped', 'end_reason'))
    )


def _new_episode_accumulator(controlled_agents: Sequence[str], episode_id: int) -> EpisodeAccumulator:
    return EpisodeAccumulator(
        episode_id=episode_id,
        episode_length=0,
        raw_returns={agent_id: 0.0 for agent_id in controlled_agents},
        shaped_returns={agent_id: 0.0 for agent_id in controlled_agents},
        end_reasons={agent_id: None for agent_id in controlled_agents},
        active_agents={agent_id: True for agent_id in controlled_agents},
        scenario_instance={},
        npc_to_ego_collision=False,
        npc_internal_collision=False,
        red_light_motion_count=0.0,
        raw_collision_event_count=0,
        valid_collision_event_count=0,
        invalid_red_collision_event_count=0,
        raw_ttfc=None,
        valid_ttfc=None,
        offroad_count=0.0,
        otherlane_count=0.0,
    )


def _mean_or_nan(values: Sequence[float]) -> float:
    if not values:
        return float('nan')
    return float(sum(values) / len(values))


def _masked_explained_variance(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    valid = mask > 0.0
    if not torch.any(valid):
        return float('nan')
    y = targets[valid]
    y_pred = predictions[valid]
    var_y = torch.var(y, unbiased=False)
    if float(var_y.item()) <= 1e-8:
        residual_var = torch.var(y - y_pred, unbiased=False)
        return 1.0 if float(residual_var.item()) <= 1e-8 else 0.0
    residual_var = torch.var(y - y_pred, unbiased=False)
    return float((1.0 - residual_var / var_y).item())


def _scale_training_rewards(rewards: torch.Tensor, config: MAPPOConfig) -> torch.Tensor:
    scaled = rewards / float(config.train_reward_scale)
    if config.train_reward_clip is not None:
        clip = float(config.train_reward_clip)
        scaled = torch.clamp(scaled, min=-clip, max=clip)
    return scaled


def _build_episode_row(
    accumulator: EpisodeAccumulator,
    controlled_agents: Sequence[str],
    update: int,
    global_step: int,
    env_index: int,
) -> Dict[str, Any]:
    team_return_raw_sum = float(sum(accumulator.raw_returns.values()))
    team_return_shaped_sum = float(sum(accumulator.shaped_returns.values()))
    agent_count = max(len(controlled_agents), 1)
    row: Dict[str, Any] = {
        'episode_id': accumulator.episode_id,
        'update': update,
        'global_step': global_step,
        'env_index': env_index,
        'episode_length': accumulator.episode_length,
        'team_return_raw_sum': team_return_raw_sum,
        'team_return_shaped_sum': team_return_shaped_sum,
        'team_return_raw_mean': team_return_raw_sum / agent_count,
        'team_return_shaped_mean': team_return_shaped_sum / agent_count,
        'curriculum_level': int(accumulator.scenario_instance.get('curriculum_level', 0)),
        'scenario_seed': int(accumulator.scenario_instance.get('seed', 0)),
        'scenario_episode_index': int(accumulator.scenario_instance.get('episode_index', -1)),
        'position_jitter_m': float(accumulator.scenario_instance.get('position_jitter_m', 0.0)),
        'position_offsets_m_json': json.dumps(
            accumulator.scenario_instance.get('position_offsets_m', {}),
            sort_keys=True,
            separators=(',', ':'),
        ),
        'speed_offsets_mps_json': json.dumps(
            accumulator.scenario_instance.get('speed_offsets_mps', {}),
            sort_keys=True,
            separators=(',', ':'),
        ),
        'signal_phase_offset_s': float(accumulator.scenario_instance.get('signal_phase_offset_s', 0.0)),
        'signal_initial_pattern_shift': int(accumulator.scenario_instance.get('signal_initial_pattern_shift', 0)),
        'npc_to_ego_collision': float(accumulator.npc_to_ego_collision),
        'npc_internal_collision': float(accumulator.npc_internal_collision),
        'red_light_motion_count': float(accumulator.red_light_motion_count),
        'raw_collision_event_count': accumulator.raw_collision_event_count,
        'valid_collision_event_count': accumulator.valid_collision_event_count,
        'invalid_red_collision_event_count': accumulator.invalid_red_collision_event_count,
        'episode_has_raw_collision': float(accumulator.raw_collision_event_count > 0),
        'episode_has_valid_collision': float(accumulator.valid_collision_event_count > 0),
        'episode_has_invalid_red_collision': float(accumulator.invalid_red_collision_event_count > 0),
        'raw_TTFC': accumulator.raw_ttfc,
        'valid_TTFC': accumulator.valid_ttfc,
        'offroad_count': float(accumulator.offroad_count),
        'otherlane_count': float(accumulator.otherlane_count),
    }
    for agent_id in controlled_agents:
        row[f'{agent_id}_return_raw'] = accumulator.raw_returns[agent_id]
        row[f'{agent_id}_return_shaped'] = accumulator.shaped_returns[agent_id]
        row[f'{agent_id}_end_reason'] = accumulator.end_reasons[agent_id] or 'other'
    return row


def _summarize_completed_episodes(
    episode_rows: Sequence[Dict[str, Any]],
    controlled_agents: Sequence[str],
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        'episodes_completed': len(episode_rows),
        'mean_episode_length': _mean_or_nan([float(row['episode_length']) for row in episode_rows]),
        'short_episode_rate_le_5': _mean_or_nan([1.0 if float(row['episode_length']) <= 5.0 else 0.0 for row in episode_rows]),
        'team_episode_return_raw_sum_mean': _mean_or_nan([float(row['team_return_raw_sum']) for row in episode_rows]),
        'team_episode_return_shaped_sum_mean': _mean_or_nan([float(row['team_return_shaped_sum']) for row in episode_rows]),
        'team_episode_return_raw_mean_mean': _mean_or_nan([float(row['team_return_raw_mean']) for row in episode_rows]),
        'team_episode_return_shaped_mean_mean': _mean_or_nan([float(row['team_return_shaped_mean']) for row in episode_rows]),
        'episode_npc_to_ego_collision_rate': _mean_or_nan([float(row['npc_to_ego_collision']) for row in episode_rows]),
        'episode_npc_internal_collision_rate': _mean_or_nan([float(row['npc_internal_collision']) for row in episode_rows]),
        'episode_red_light_motion_count_mean': _mean_or_nan([float(row['red_light_motion_count']) for row in episode_rows]),
        'episode_offroad_count_mean': _mean_or_nan([float(row['offroad_count']) for row in episode_rows]),
        'episode_otherlane_count_mean': _mean_or_nan([float(row['otherlane_count']) for row in episode_rows]),
    }
    for agent_id in controlled_agents:
        summary[f'{agent_id}_episode_return_raw_mean'] = _mean_or_nan(
            [float(row[f'{agent_id}_return_raw']) for row in episode_rows]
        )
        summary[f'{agent_id}_episode_return_shaped_mean'] = _mean_or_nan(
            [float(row[f'{agent_id}_return_shaped']) for row in episode_rows]
        )
    return summary


def parse_args() -> MAPPOConfig:
    defaults = MAPPOConfig()
    parser = argparse.ArgumentParser(description='Continuous macro-action MAPPO trainer for T-junction 2NPC')
    parser.add_argument('--env-id', type=str, default=defaults.env_id)
    parser.add_argument('--total-timesteps', type=int, default=defaults.total_timesteps)
    parser.add_argument('--schedule-total-timesteps', type=int, default=defaults.schedule_total_timesteps)
    parser.add_argument('--rollout-length', type=int, default=defaults.rollout_length)
    parser.add_argument('--num-envs', type=int, default=defaults.num_envs)
    parser.add_argument('--learning-rate', type=float, default=defaults.learning_rate)
    parser.add_argument('--final-learning-rate', type=float, default=defaults.final_learning_rate)
    parser.add_argument('--lr-schedule', type=str, choices=('constant', 'linear', 'cosine', 'hold_then_cosine'), default=defaults.lr_schedule)
    parser.add_argument('--lr-hold-ratio', type=float, default=defaults.lr_hold_ratio)
    parser.add_argument('--ent-coef', type=float, default=defaults.ent_coef)
    parser.add_argument('--final-ent-coef', type=float, default=defaults.final_ent_coef)
    parser.add_argument('--ent-schedule', type=str, choices=('constant', 'linear', 'cosine', 'hold_then_cosine'), default=defaults.ent_schedule)
    parser.add_argument('--ent-hold-ratio', type=float, default=defaults.ent_hold_ratio)
    parser.add_argument('--vf-coef', type=float, default=defaults.vf_coef)
    parser.add_argument('--update-epochs', type=int, default=defaults.update_epochs)
    parser.add_argument('--minibatch-size', type=int, default=defaults.minibatch_size)
    parser.add_argument('--use-lstm', dest='use_lstm', action='store_true')
    parser.add_argument('--no-use-lstm', dest='use_lstm', action='store_false')
    parser.set_defaults(use_lstm=defaults.use_lstm)
    parser.add_argument('--lstm-cell-size', type=int, default=defaults.lstm_cell_size)
    parser.add_argument('--recurrent-sequence-length', type=int, default=defaults.recurrent_sequence_length)
    parser.add_argument('--popart-enabled', dest='popart_enabled', action='store_true')
    parser.add_argument('--no-popart-enabled', dest='popart_enabled', action='store_false')
    parser.set_defaults(popart_enabled=defaults.popart_enabled)
    parser.add_argument('--popart-beta', type=float, default=defaults.popart_beta)
    parser.add_argument('--popart-eps', type=float, default=defaults.popart_eps)
    parser.add_argument('--train-reward-scale', type=float, default=defaults.train_reward_scale)
    parser.add_argument('--train-reward-clip', type=float, default=defaults.train_reward_clip)
    parser.add_argument('--npc-reward-version', type=str, choices=SUPPORTED_NPC_REWARD_VERSIONS, default=defaults.npc_reward_version)
    parser.add_argument('--image-encoder-variant', type=str, choices=SUPPORTED_IMAGE_ENCODER_VARIANTS, default=defaults.image_encoder_variant)
    parser.add_argument('--resnet-pretrained-checkpoint', type=str, default=defaults.resnet_pretrained_checkpoint)
    parser.add_argument(
        '--resnet-online-mode',
        type=str,
        choices=('frozen', 'actor_layer4', 'actor_layer4_after_warmup'),
        default=defaults.resnet_online_mode,
    )
    parser.add_argument('--resnet-online-warmup-ratio', type=float, default=defaults.resnet_online_warmup_ratio)
    parser.add_argument('--resnet-online-lr-mult', type=float, default=defaults.resnet_online_lr_mult)
    parser.add_argument('--share-frozen-resnet-backbone', dest='share_frozen_resnet_backbone', action='store_true')
    parser.add_argument('--no-share-frozen-resnet-backbone', dest='share_frozen_resnet_backbone', action='store_false')
    parser.set_defaults(share_frozen_resnet_backbone=defaults.share_frozen_resnet_backbone)
    parser.add_argument('--frozen-resnet-feature-cache', dest='frozen_resnet_feature_cache', action='store_true')
    parser.add_argument('--no-frozen-resnet-feature-cache', dest='frozen_resnet_feature_cache', action='store_false')
    parser.set_defaults(frozen_resnet_feature_cache=defaults.frozen_resnet_feature_cache)
    parser.add_argument('--actor-init-logstd', type=float, default=defaults.actor_init_logstd)
    parser.add_argument('--frame-stack', type=int, default=defaults.frame_stack_override)
    parser.add_argument('--clip-vloss', dest='clip_vloss', action='store_true')
    parser.add_argument('--no-clip-vloss', dest='clip_vloss', action='store_false')
    parser.set_defaults(clip_vloss=defaults.clip_vloss)
    parser.add_argument('--router-resample', dest='router_resample', action='store_true')
    parser.add_argument('--no-router-resample', dest='router_resample', action='store_false')
    parser.set_defaults(router_resample=defaults.router_resample)
    parser.add_argument('--route-candidate-in-loop', dest='route_candidate_in_loop', action='store_true')
    parser.add_argument('--no-route-candidate-in-loop', dest='route_candidate_in_loop', action='store_false')
    parser.set_defaults(route_candidate_in_loop=defaults.route_candidate_in_loop)
    parser.add_argument('--router-selection-mode', type=str, choices=SUPPORTED_ROUTER_SELECTION_MODES, default=defaults.router_selection_mode)
    parser.add_argument('--router-selection-temperature', type=float, default=defaults.router_selection_temperature)
    parser.add_argument('--beta-router-logprob', type=float, default=defaults.beta_router_logprob)
    parser.add_argument('--lambda-router-follow', type=float, default=defaults.lambda_router_follow)
    parser.add_argument('--route-follower-brake-guard-enabled', dest='route_follower_brake_guard_enabled', action='store_true')
    parser.add_argument('--no-route-follower-brake-guard-enabled', dest='route_follower_brake_guard_enabled', action='store_false')
    parser.set_defaults(route_follower_brake_guard_enabled=defaults.route_follower_brake_guard_enabled)
    parser.add_argument('--route-follower-brake-guard-threshold', type=float, default=defaults.route_follower_brake_guard_threshold)
    parser.add_argument('--route-follower-execution-mode', type=str, choices=SUPPORTED_ROUTE_FOLLOWER_EXECUTION_MODES, default=defaults.route_follower_execution_mode)
    parser.add_argument('--behavior-agent-behavior', type=str, choices=SUPPORTED_BEHAVIOR_AGENT_BEHAVIORS, default=defaults.behavior_agent_behavior)
    parser.add_argument('--team-collision-to-ego-bonus', type=float, default=defaults.team_collision_to_ego_bonus)
    parser.add_argument('--team-ego-offroad-bonus', type=float, default=defaults.team_ego_offroad_bonus)
    parser.add_argument('--team-ego-otherlane-bonus', type=float, default=defaults.team_ego_otherlane_bonus)
    parser.add_argument('--team-internal-collision-penalty', type=float, default=defaults.team_internal_collision_penalty)
    parser.add_argument('--seed', type=int, default=defaults.seed)
    parser.add_argument('--cuda', action='store_true', default=False)
    parser.add_argument('--checkpoint-interval-updates', type=int, default=defaults.checkpoint_interval_updates)
    parser.add_argument('--checkpoint-dir', type=str, default=defaults.checkpoint_dir)
    parser.add_argument('--log-dir', type=str, default=defaults.log_dir)
    parser.add_argument('--run-name', type=str, default=None)
    parser.add_argument('--max-episode-steps', type=int, default=defaults.max_episode_steps)
    parser.add_argument('--num-candidates', type=int, default=defaults.num_candidates)
    parser.add_argument('--candidate-horizon', type=int, default=defaults.candidate_horizon)
    parser.add_argument('--fixed-delta-seconds', type=float, default=defaults.fixed_delta_seconds)
    parser.add_argument('--tau-block', type=float, default=defaults.tau_block)
    parser.add_argument('--base-target-speed', type=float, default=None)
    parser.add_argument('--carlacola-base-target-speed', type=float, default=None)
    parser.add_argument('--tesla-base-target-speed', type=float, default=None)
    parser.add_argument('--low-speed-threshold', type=float, default=None)
    parser.add_argument('--min-lookahead-distance', type=float, default=defaults.min_lookahead_distance)
    parser.add_argument('--max-lookahead-distance', type=float, default=defaults.max_lookahead_distance)
    parser.add_argument('--mix-speed-start', type=float, default=defaults.mix_speed_start)
    parser.add_argument('--mix-speed-full', type=float, default=defaults.mix_speed_full)
    parser.add_argument('--mix-dist-start', type=float, default=defaults.mix_dist_start)
    parser.add_argument('--mix-dist-full', type=float, default=defaults.mix_dist_full)
    parser.add_argument('--los-guard-max', type=float, default=defaults.los_guard_max)
    parser.add_argument('--steer-offset-span', type=float, default=defaults.steer_offset_span)
    parser.add_argument('--speed-offset-span', type=float, default=defaults.speed_offset_span)
    parser.add_argument('--planner-lookahead-steps', type=int, default=defaults.planner_lookahead_steps)
    parser.add_argument('--planner-anchor-mix', type=float, default=defaults.planner_anchor_mix)
    parser.add_argument('--planner-steer-mode', type=str, choices=('blend', 'residual'), default=defaults.planner_steer_mode)
    parser.add_argument('--planner-residual-steer-span', type=float, default=defaults.planner_residual_steer_span)
    parser.add_argument('--planner-launch-steer-limit', type=float, default=defaults.planner_launch_steer_limit)
    parser.add_argument('--planner-launch-steer-limit-speed', type=float, default=defaults.planner_launch_steer_limit_speed)
    parser.add_argument('--selected-steer-feedforward-weight', type=float, default=defaults.selected_steer_feedforward_weight)
    parser.add_argument('--route-control-mode', type=str, choices=SUPPORTED_ROUTE_CONTROL_MODES, default=defaults.route_control_mode)
    parser.add_argument('--route-follower-target-speed', type=float, default=defaults.route_follower_target_speed)
    parser.add_argument('--tesla-route-follower-target-speed', type=float, default=defaults.tesla_route_follower_target_speed)
    parser.add_argument('--carlacola-route-follower-target-speed', type=float, default=defaults.carlacola_route_follower_target_speed)
    parser.add_argument('--target-speed-min-mps', type=float, default=defaults.target_speed_min_mps)
    parser.add_argument('--tesla-target-speed-max-mps', type=float, default=defaults.tesla_target_speed_max_mps)
    parser.add_argument('--carlacola-target-speed-max-mps', type=float, default=defaults.carlacola_target_speed_max_mps)
    accel_group = parser.add_mutually_exclusive_group()
    accel_group.add_argument(
        '--target-speed-max-accel-mps2', type=float,
        default=defaults.target_speed_max_accel_mps2,
        help='positive target-speed acceleration cap in m/s^2',
    )
    accel_group.add_argument(
        '--target-speed-uncapped-accel', action='store_true',
        help='use each vehicle a_max without an additional positive acceleration cap',
    )
    parser.add_argument('--route-follower-speed-kp', type=float, default=defaults.route_follower_speed_kp)
    parser.add_argument('--route-follower-max-throttle', type=float, default=defaults.route_follower_max_throttle)
    parser.add_argument('--route-follower-max-brake', type=float, default=defaults.route_follower_max_brake)
    parser.add_argument('--rl-steer-residual-span', type=float, default=defaults.rl_steer_residual_span)
    parser.add_argument('--rl-speed-residual-span', type=float, default=defaults.rl_speed_residual_span)
    parser.add_argument('--route-tracking-min-lookahead', type=float, default=defaults.route_tracking_min_lookahead)
    parser.add_argument('--route-tracking-speed-lookahead-gain', type=float, default=defaults.route_tracking_speed_lookahead_gain)
    parser.add_argument('--route-tracking-fallback-to-planner', dest='route_tracking_fallback_to_planner', action='store_true')
    parser.add_argument('--no-route-tracking-fallback-to-planner', dest='route_tracking_fallback_to_planner', action='store_false')
    parser.set_defaults(route_tracking_fallback_to_planner=defaults.route_tracking_fallback_to_planner)
    parser.add_argument('--route-debug-print', dest='route_debug_print', action='store_true')
    parser.add_argument('--no-route-debug-print', dest='route_debug_print', action='store_false')
    parser.set_defaults(route_debug_print=defaults.route_debug_print)
    parser.add_argument('--router-goal-progress-weight', type=float, default=defaults.router_goal_progress_weight)
    parser.add_argument('--router-heading-alignment-weight', type=float, default=defaults.router_heading_alignment_weight)
    parser.add_argument('--router-launch-turn-penalty-weight', type=float, default=defaults.router_launch_turn_penalty_weight)
    parser.add_argument('--router-anchor-deviation-penalty-weight', type=float, default=defaults.router_anchor_deviation_penalty_weight)
    parser.add_argument('--router-anchor-deviation-launch-multiplier', type=float, default=defaults.router_anchor_deviation_launch_multiplier)
    parser.add_argument('--route-score-threshold-manifest', type=str, default=defaults.route_score_threshold_manifest)
    parser.add_argument('--route-score-gate-enabled', dest='route_score_gate_enabled', action='store_true')
    parser.add_argument('--no-route-score-gate-enabled', dest='route_score_gate_enabled', action='store_false')
    parser.set_defaults(route_score_gate_enabled=defaults.route_score_gate_enabled)
    parser.add_argument('--route-feasibility-filter-enabled', dest='route_feasibility_filter_enabled', action='store_true')
    parser.add_argument('--no-route-feasibility-filter-enabled', dest='route_feasibility_filter_enabled', action='store_false')
    parser.set_defaults(route_feasibility_filter_enabled=defaults.route_feasibility_filter_enabled)
    parser.add_argument('--route-feasibility-max-lateral-error-tesla', type=float, default=defaults.route_feasibility_max_lateral_error_tesla)
    parser.add_argument('--route-feasibility-max-lateral-error-carlacola', type=float, default=defaults.route_feasibility_max_lateral_error_carlacola)
    parser.add_argument('--route-feasibility-max-lateral-error', type=float, default=defaults.route_feasibility_max_lateral_error)
    parser.add_argument('--route-feasibility-endpoint-heading-error', type=float, default=defaults.route_feasibility_endpoint_heading_error)
    parser.add_argument('--route-feasibility-max-heading-error', type=float, default=defaults.route_feasibility_max_heading_error)
    parser.add_argument('--route-feasibility-min-progress', type=float, default=defaults.route_feasibility_min_progress)
    parser.add_argument('--route-invalid-ref-center-fallback', dest='route_invalid_ref_center_fallback', action='store_true')
    parser.add_argument('--no-route-invalid-ref-center-fallback', dest='route_invalid_ref_center_fallback', action='store_false')
    parser.set_defaults(route_invalid_ref_center_fallback=defaults.route_invalid_ref_center_fallback)
    parser.add_argument('--route-center-deviation-penalty-weight', type=float, default=defaults.route_center_deviation_penalty_weight)
    parser.add_argument('--route-actor-obs-enabled', dest='route_actor_obs_enabled', action='store_true')
    parser.add_argument('--no-route-actor-obs-enabled', dest='route_actor_obs_enabled', action='store_false')
    parser.set_defaults(route_actor_obs_enabled=defaults.route_actor_obs_enabled)
    parser.add_argument('--route-actor-obs-norm-distance', type=float, default=defaults.route_actor_obs_norm_distance)
    parser.add_argument('--route-actor-obs-norm-speed', type=float, default=defaults.route_actor_obs_norm_speed)
    parser.add_argument('--vehicle-dynamics-source', type=str, choices=SUPPORTED_VEHICLE_DYNAMICS_SOURCES, default=defaults.vehicle_dynamics_source)
    parser.add_argument('--vehicle-dynamics-manifest', type=str, default=defaults.vehicle_dynamics_manifest)
    parser.add_argument('--training-vehicle-blueprint', action='append', default=None)
    parser.add_argument('--held-out-vehicle-blueprint', action='append', default=None)
    parser.add_argument('--offline-critic-mode', choices=('legacy_per_vehicle', 'unified', 'shared_ppo', 'disabled'), default=defaults.offline_critic_mode)
    parser.add_argument('--unified-critic-weights', type=str, default=defaults.unified_critic_weights)
    parser.add_argument('--unified-critic-meta', type=str, default=defaults.unified_critic_meta)
    parser.add_argument('--shared-ppo-critic-manifest', type=str, default=defaults.shared_ppo_critic_manifest)
    parser.add_argument('--critic-dynamics-manifest', type=str, default=defaults.critic_dynamics_manifest)
    parser.add_argument('--dynamics-conditioning-enabled', dest='dynamics_conditioning_enabled', action='store_true')
    parser.add_argument('--no-dynamics-conditioning-enabled', dest='dynamics_conditioning_enabled', action='store_false')
    parser.set_defaults(dynamics_conditioning_enabled=defaults.dynamics_conditioning_enabled)
    parser.add_argument('--include-vehicle-family-onehot', action='store_true', default=defaults.include_vehicle_family_onehot)
    parser.add_argument('--signal-observation-enabled', action='store_true', default=defaults.signal_observation_enabled)
    parser.add_argument('--signal-event-detection-enabled', dest='signal_event_detection_enabled', action='store_true')
    parser.add_argument('--no-signal-event-detection-enabled', dest='signal_event_detection_enabled', action='store_false')
    parser.set_defaults(signal_event_detection_enabled=defaults.signal_event_detection_enabled)
    parser.add_argument('--signal-rule-reward-enabled', dest='signal_rule_reward_enabled', action='store_true')
    parser.add_argument('--no-signal-rule-reward-enabled', dest='signal_rule_reward_enabled', action='store_false')
    parser.set_defaults(signal_rule_reward_enabled=defaults.signal_rule_reward_enabled)
    parser.add_argument('--signal-red-crossing-penalty', type=float, default=defaults.signal_red_crossing_penalty)
    parser.add_argument('--scenario-curriculum-level', type=int, choices=(0, 1, 2), default=defaults.scenario_curriculum_level)
    parser.add_argument('--scenario-curriculum-seed', type=int, default=defaults.scenario_curriculum_seed)
    parser.add_argument('--scenario-position-jitter-m', type=float, default=defaults.scenario_position_jitter_m)
    parser.add_argument('--scenario-speed-jitter-mps', type=float, default=defaults.scenario_speed_jitter_mps)
    parser.add_argument('--scenario-signal-phase-jitter-s', type=float, default=defaults.scenario_signal_phase_jitter_s)
    parser.add_argument('--resume', type=str, default=DEFAULT_RESUME_CHECKPOINT)
    args = parser.parse_args()
    _apply_roundabout_route_defaults(args, sys.argv[1:])
    resume_run_dir = infer_run_dir_from_resume_path(args.resume) if args.resume else None
    config = MAPPOConfig()
    config.env_id = args.env_id
    config.total_timesteps = args.total_timesteps
    config.schedule_total_timesteps = args.schedule_total_timesteps
    config.rollout_length = args.rollout_length
    config.num_envs = args.num_envs
    config.learning_rate = args.learning_rate
    config.final_learning_rate = args.final_learning_rate
    config.lr_schedule = args.lr_schedule
    config.lr_hold_ratio = args.lr_hold_ratio
    config.ent_coef = args.ent_coef
    config.final_ent_coef = args.final_ent_coef
    config.ent_schedule = args.ent_schedule
    config.ent_hold_ratio = args.ent_hold_ratio
    config.vf_coef = args.vf_coef
    config.update_epochs = args.update_epochs
    config.minibatch_size = args.minibatch_size
    config.use_lstm = args.use_lstm
    config.lstm_cell_size = args.lstm_cell_size
    config.recurrent_sequence_length = args.recurrent_sequence_length
    config.popart_enabled = args.popart_enabled
    config.popart_beta = args.popart_beta
    config.popart_eps = args.popart_eps
    config.train_reward_scale = args.train_reward_scale
    config.train_reward_clip = args.train_reward_clip
    config.npc_reward_version = args.npc_reward_version
    config.image_encoder_variant = args.image_encoder_variant
    config.resnet_pretrained_checkpoint = args.resnet_pretrained_checkpoint
    config.resnet_online_mode = args.resnet_online_mode
    config.resnet_online_warmup_ratio = args.resnet_online_warmup_ratio
    config.resnet_online_lr_mult = args.resnet_online_lr_mult
    config.share_frozen_resnet_backbone = args.share_frozen_resnet_backbone
    config.frozen_resnet_feature_cache = args.frozen_resnet_feature_cache
    config.actor_init_logstd = args.actor_init_logstd
    config.frame_stack_override = args.frame_stack
    config.clip_vloss = args.clip_vloss
    config.router_resample = args.router_resample
    config.route_candidate_in_loop = args.route_candidate_in_loop
    config.router_selection_mode = args.router_selection_mode
    config.router_selection_temperature = args.router_selection_temperature
    config.beta_router_logprob = args.beta_router_logprob
    config.lambda_router_follow = args.lambda_router_follow
    config.route_follower_brake_guard_enabled = args.route_follower_brake_guard_enabled
    config.route_follower_brake_guard_threshold = args.route_follower_brake_guard_threshold
    config.route_follower_execution_mode = args.route_follower_execution_mode
    config.behavior_agent_behavior = args.behavior_agent_behavior
    config.team_collision_to_ego_bonus = args.team_collision_to_ego_bonus
    config.team_ego_offroad_bonus = args.team_ego_offroad_bonus
    config.team_ego_otherlane_bonus = args.team_ego_otherlane_bonus
    config.team_internal_collision_penalty = args.team_internal_collision_penalty
    config.seed = args.seed
    config.cuda = args.cuda
    config.checkpoint_interval_updates = args.checkpoint_interval_updates
    config.checkpoint_dir = args.checkpoint_dir
    config.max_episode_steps = args.max_episode_steps
    config.log_interval = 1
    config.num_candidates = args.num_candidates
    config.candidate_horizon = args.candidate_horizon
    config.fixed_delta_seconds = args.fixed_delta_seconds
    config.tau_block = args.tau_block
    config.planner_lookahead_steps = args.planner_lookahead_steps
    config.planner_anchor_mix = args.planner_anchor_mix
    config.planner_steer_mode = args.planner_steer_mode
    config.planner_residual_steer_span = args.planner_residual_steer_span
    config.planner_launch_steer_limit = args.planner_launch_steer_limit
    config.planner_launch_steer_limit_speed = args.planner_launch_steer_limit_speed
    config.selected_steer_feedforward_weight = args.selected_steer_feedforward_weight
    config.route_control_mode = args.route_control_mode
    config.route_follower_target_speed = args.route_follower_target_speed
    config.tesla_route_follower_target_speed = args.tesla_route_follower_target_speed
    config.carlacola_route_follower_target_speed = args.carlacola_route_follower_target_speed
    config.target_speed_min_mps = args.target_speed_min_mps
    config.tesla_target_speed_max_mps = args.tesla_target_speed_max_mps
    config.carlacola_target_speed_max_mps = args.carlacola_target_speed_max_mps
    config.target_speed_max_accel_mps2 = (
        None if args.target_speed_uncapped_accel else args.target_speed_max_accel_mps2
    )
    config.route_follower_speed_kp = args.route_follower_speed_kp
    config.route_follower_max_throttle = args.route_follower_max_throttle
    config.route_follower_max_brake = args.route_follower_max_brake
    config.rl_steer_residual_span = args.rl_steer_residual_span
    config.rl_speed_residual_span = args.rl_speed_residual_span
    config.route_tracking_min_lookahead = args.route_tracking_min_lookahead
    config.route_tracking_speed_lookahead_gain = args.route_tracking_speed_lookahead_gain
    config.route_tracking_fallback_to_planner = args.route_tracking_fallback_to_planner
    config.route_debug_print = args.route_debug_print
    config.router_goal_progress_weight = args.router_goal_progress_weight
    config.router_heading_alignment_weight = args.router_heading_alignment_weight
    config.router_launch_turn_penalty_weight = args.router_launch_turn_penalty_weight
    config.router_anchor_deviation_penalty_weight = args.router_anchor_deviation_penalty_weight
    config.router_anchor_deviation_launch_multiplier = args.router_anchor_deviation_launch_multiplier
    config.route_score_threshold_manifest = args.route_score_threshold_manifest
    config.route_score_gate_enabled = args.route_score_gate_enabled
    config.route_feasibility_filter_enabled = args.route_feasibility_filter_enabled
    config.route_feasibility_max_lateral_error_tesla = args.route_feasibility_max_lateral_error_tesla
    config.route_feasibility_max_lateral_error_carlacola = args.route_feasibility_max_lateral_error_carlacola
    config.route_feasibility_max_lateral_error = args.route_feasibility_max_lateral_error
    config.route_feasibility_endpoint_heading_error = args.route_feasibility_endpoint_heading_error
    config.route_feasibility_max_heading_error = args.route_feasibility_max_heading_error
    config.route_feasibility_min_progress = args.route_feasibility_min_progress
    config.route_invalid_ref_center_fallback = args.route_invalid_ref_center_fallback
    config.route_center_deviation_penalty_weight = args.route_center_deviation_penalty_weight
    config.route_actor_obs_enabled = args.route_actor_obs_enabled
    config.route_actor_obs_norm_distance = args.route_actor_obs_norm_distance
    config.route_actor_obs_norm_speed = args.route_actor_obs_norm_speed
    if args.run_name:
        config.run_name = args.run_name
    elif resume_run_dir is not None:
        config.run_name = resume_run_dir.name
    else:
        active_frame_stack = int(args.frame_stack if args.frame_stack is not None else defaults.frame_stack)
        config.run_name = 'tjunction2npc_{0}_fs{1}_mappo_{2}_routeaware'.format(
            f'{config.npc_reward_version}_{config.image_encoder_variant}',
            active_frame_stack,
            datetime.now().strftime('%Y%m%d_%H%M%S'),
        )
    config.log_dir = args.log_dir
    if resume_run_dir is not None and args.log_dir == parser.get_default('log_dir'):
        config.log_dir = str(resume_run_dir.parent)
    config.resume = args.resume
    if args.base_target_speed is not None:
        config.base_target_speed = float(args.base_target_speed)
    if args.carlacola_base_target_speed is not None:
        config.carlacola_base_target_speed = float(args.carlacola_base_target_speed)
    if args.tesla_base_target_speed is not None:
        config.tesla_base_target_speed = float(args.tesla_base_target_speed)
    if args.low_speed_threshold is not None:
        config.low_speed_threshold = float(args.low_speed_threshold)
    config.min_lookahead_distance = float(args.min_lookahead_distance)
    config.max_lookahead_distance = float(args.max_lookahead_distance)
    config.mix_speed_start = float(args.mix_speed_start)
    config.mix_speed_full = float(args.mix_speed_full)
    config.mix_dist_start = float(args.mix_dist_start)
    config.mix_dist_full = float(args.mix_dist_full)
    config.los_guard_max = float(args.los_guard_max)
    config.steer_offset_span = float(args.steer_offset_span)
    config.speed_offset_span = float(args.speed_offset_span)
    config.vehicle_dynamics_source = args.vehicle_dynamics_source
    config.vehicle_dynamics_manifest = args.vehicle_dynamics_manifest
    config.training_vehicle_blueprints = list(args.training_vehicle_blueprint or [])
    config.held_out_vehicle_blueprints = list(args.held_out_vehicle_blueprint or [])
    config.offline_critic_mode = args.offline_critic_mode
    config.unified_critic_weights = args.unified_critic_weights
    config.unified_critic_meta = args.unified_critic_meta
    config.shared_ppo_critic_manifest = args.shared_ppo_critic_manifest
    config.critic_dynamics_manifest = args.critic_dynamics_manifest
    config.dynamics_conditioning_enabled = args.dynamics_conditioning_enabled
    config.include_vehicle_family_onehot = args.include_vehicle_family_onehot
    config.signal_observation_enabled = args.signal_observation_enabled
    config.signal_event_detection_enabled = args.signal_event_detection_enabled
    config.signal_rule_reward_enabled = args.signal_rule_reward_enabled
    config.signal_red_crossing_penalty = args.signal_red_crossing_penalty
    config.scenario_curriculum_level = args.scenario_curriculum_level
    config.scenario_curriculum_seed = args.scenario_curriculum_seed
    config.scenario_position_jitter_m = args.scenario_position_jitter_m
    config.scenario_speed_jitter_mps = args.scenario_speed_jitter_mps
    config.scenario_signal_phase_jitter_s = args.scenario_signal_phase_jitter_s
    if args.resume:
        resume_payload = torch.load(args.resume, map_location="cpu")
        saved_resume_config = resume_payload.get("config", {}) or {}
        if "include_vehicle_family_onehot" not in saved_resume_config:
            config.include_vehicle_family_onehot = True
        if "dynamics_conditioning_enabled" not in saved_resume_config:
            config.dynamics_conditioning_enabled = True
    config.__post_init__()
    return config


def set_seed(seed: int, use_cuda: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)


def _obs_dicts_to_tensor(batch_obs: List[Dict[str, np.ndarray]], controlled_agents: List[str], device: torch.device) -> torch.Tensor:
    return torch.stack([torch.stack([torch.as_tensor(obs_dict[agent_id], dtype=torch.float32, device=device) for agent_id in controlled_agents], dim=0) for obs_dict in batch_obs], dim=0)


def _image_dicts_to_tensor(batch_images: List[Optional[Dict[str, np.ndarray]]], controlled_agents: List[str], device: torch.device) -> Optional[torch.Tensor]:
    if not batch_images or batch_images[0] is None:
        return None
    return torch.stack([torch.stack([torch.as_tensor(image_dict[agent_id], dtype=torch.float32, device=device) for agent_id in controlled_agents], dim=0) for image_dict in batch_images], dim=0)


def _state_dicts_to_tensor(batch_states: List[Dict[str, np.ndarray]], controlled_agents: List[str], device: torch.device) -> torch.Tensor:
    return torch.stack([torch.stack([torch.as_tensor(state_dict[agent_id], dtype=torch.float32, device=device) for agent_id in controlled_agents], dim=0) for state_dict in batch_states], dim=0)


def _planner_ref_dicts_to_tensor(
    batch_refs: List[Dict[str, Dict[str, object]]],
    controlled_agents: List[str],
    device: torch.device,
):
    return planner_ref_dicts_to_tensor(batch_refs, controlled_agents, device)


def _mask_from_obs(obs_tensor: torch.Tensor) -> torch.Tensor:
    return obs_tensor[..., -1]


def _route_actor_obs_diagnostics(
    config: MAPPOConfig,
    current_states: torch.Tensor,
    planner_refs,
    alive_mask: torch.Tensor,
) -> Tuple[float, float]:
    if not config.route_actor_obs_enabled:
        return 0.0, 0.0
    valid_mask = planner_ref_valid_mask(planner_refs)
    if valid_mask is None:
        valid_mask = torch.zeros_like(alive_mask, dtype=torch.bool)
    valid_float = valid_mask.to(dtype=alive_mask.dtype)
    route_ref_valid_rate = float(masked_mean(valid_float, alive_mask).item())
    yaw_error = torch.atan2(
        torch.sin(planner_refs.lookahead_yaw - current_states[..., 2]),
        torch.cos(planner_refs.lookahead_yaw - current_states[..., 2]),
    )
    valid_alive_mask = alive_mask * valid_float
    mean_abs_yaw_error = float(masked_mean(torch.abs(yaw_error), valid_alive_mask).item())
    return route_ref_valid_rate, mean_abs_yaw_error


def _controls_to_env_dict(controls: torch.Tensor, controlled_agents: List[str]) -> Dict[str, np.ndarray]:
    action_dict: Dict[str, np.ndarray] = {}
    for index, agent_id in enumerate(controlled_agents):
        action_dict[agent_id] = controls[index].detach().cpu().numpy().astype(np.float32)
    return action_dict


def _is_collision_info(info: Dict[str, object]) -> bool:
    return bool(
        float(info.get('collision_to_ego', 0.0) or 0.0) > 0.0
        or float(info.get('collision_vehicles', 0.0) or 0.0) > 0.0
        or float(info.get('collision_other', 0.0) or 0.0) > 0.0
        or float(info.get('collision_pedestrians', 0.0) or 0.0) > 0.0
    )


def _termination_reason(terminated: bool, truncated: bool, info: Dict[str, object]) -> Optional[str]:
    if truncated:
        return 'timeout'
    if not terminated:
        return None
    if info.get('next_command') == 'REACH_GOAL':
        return 'goal'
    if _is_collision_info(info):
        return 'collision'
    return 'other'


def _mean_info_component(
    info_dicts: List[Dict[str, object]],
    controlled_agents: List[str],
    alive_mask_row: torch.Tensor,
    key: str,
) -> float:
    total = 0.0
    denom = 0.0
    for index, agent_id in enumerate(controlled_agents):
        if float(alive_mask_row[index].item()) <= 0.0:
            continue
        info = info_dicts[index] if index < len(info_dicts) else {}
        total += float(info.get(key, 0.0) or 0.0)
        denom += 1.0
    if denom <= 0.0:
        return 0.0
    return total / denom


def _info_scalar(info: Dict[str, object], key: str, default: float = 0.0) -> float:
    try:
        return float(info.get(key, default) or 0.0)
    except (TypeError, ValueError):
        return float(default)


def _info_nested_scalar(
    info: Dict[str, object],
    key: str,
    nested_key: str,
    default: float = 0.0,
) -> float:
    value = info.get(key, {})
    if isinstance(value, dict):
        try:
            return float(value.get(nested_key, default) or 0.0)
        except (TypeError, ValueError):
            return float(default)
    return float(default)


def _route_control_diagnostic_stats(
    info_dicts: List[Dict[str, object]],
    controlled_agents: List[str],
    alive_mask_row: torch.Tensor,
) -> Dict[str, float]:
    residual_total = 0.0
    abs_steer_total = 0.0
    abs_forward_total = 0.0
    distance_total = 0.0
    brake_guard_total = 0.0
    denom = 0.0
    distance_denom = 0.0
    max_abs_steer = 0.0
    max_abs_forward = 0.0
    min_distance: Optional[float] = None
    for index, agent_id in enumerate(controlled_agents):
        if float(alive_mask_row[index].item()) <= 0.0:
            continue
        info = info_dicts[index] if index < len(info_dicts) else {}
        residual_norm = _info_scalar(info, 'residual_norm')
        abs_steer = abs(_info_nested_scalar(info, 'applied_minus_ba_control', 'steer'))
        abs_forward = abs(_info_nested_scalar(info, 'applied_minus_ba_control', 'forward'))
        brake_guard_triggered = _info_nested_scalar(info, 'residual_action', 'brake_guard_triggered')
        distance = _info_scalar(info, 'distance_to_ego', default=np.nan)
        residual_total += residual_norm
        abs_steer_total += abs_steer
        abs_forward_total += abs_forward
        brake_guard_total += 1.0 if brake_guard_triggered > 0.0 else 0.0
        max_abs_steer = max(max_abs_steer, abs_steer)
        max_abs_forward = max(max_abs_forward, abs_forward)
        if np.isfinite(distance):
            distance_total += distance
            distance_denom += 1.0
            min_distance = distance if min_distance is None else min(min_distance, distance)
        denom += 1.0
    if denom <= 0.0:
        return {
            'mean_residual_norm': 0.0,
            'mean_abs_applied_minus_ba_steer': 0.0,
            'max_abs_applied_minus_ba_steer': 0.0,
            'mean_abs_applied_minus_ba_forward': 0.0,
            'max_abs_applied_minus_ba_forward': 0.0,
            'mean_distance_to_ego': float('nan'),
            'min_distance_to_ego': float('nan'),
            'brake_guard_trigger_rate': 0.0,
        }
    return {
        'mean_residual_norm': residual_total / denom,
        'mean_abs_applied_minus_ba_steer': abs_steer_total / denom,
        'max_abs_applied_minus_ba_steer': max_abs_steer,
        'mean_abs_applied_minus_ba_forward': abs_forward_total / denom,
        'max_abs_applied_minus_ba_forward': max_abs_forward,
        'mean_distance_to_ego': float('nan') if distance_denom <= 0.0 else distance_total / distance_denom,
        'min_distance_to_ego': float('nan') if min_distance is None else min_distance,
        'brake_guard_trigger_rate': brake_guard_total / denom,
    }


def load_checkpoint(model: MAPPOPolicyValueNet, optimizer: torch.optim.Optimizer, resume_path: str, device: torch.device) -> Dict[str, object]:
    payload = torch.load(resume_path, map_location=device)
    saved_config = payload.get('config', {}) or {}
    saved_use_lstm = bool(
        saved_config.get(
            'use_lstm',
            any(str(key).startswith('actor_lstm.') for key in (payload.get('model') or {})),
        )
    )
    if saved_use_lstm != bool(getattr(model, 'use_lstm', saved_use_lstm)):
        raise ValueError(
            f'Checkpoint use_lstm={saved_use_lstm} is incompatible with the current model '
            f'use_lstm={getattr(model, "use_lstm", saved_use_lstm)}. Start a fresh LSTM run or use a matching checkpoint.'
        )
    critic_obs_schema = payload.get('critic_obs_schema', saved_config.get('critic_obs_schema'))
    if critic_obs_schema != 'relative_v1':
        raise ValueError(
            f'Checkpoint {resume_path} is missing critic_obs_schema=relative_v1 and cannot be resumed with the current CTDE critic. Start a new training run.'
        )
    model.load_state_dict_compat(payload['model'])
    optimizer_warning = None
    optimizer_restored = False
    optimizer_state = payload.get('optimizer')
    if optimizer_state is not None:
        try:
            optimizer.load_state_dict(optimizer_state)
            optimizer_restored = True
        except ValueError as exc:
            optimizer_warning = f'Skipping optimizer state restore from {resume_path}: {exc}'
    saved_global_step = int(payload.get('global_step', 0))
    global_step_unit = payload.get('global_step_unit')
    if global_step_unit is None:
        global_step_unit = saved_config.get('global_step_unit')
    if global_step_unit == 'env_steps':
        normalized_global_step = saved_global_step
    else:
        num_agents = max(int(getattr(model, 'num_agents', 1)), 1)
        normalized_global_step = saved_global_step // num_agents
        warnings.warn(
            (
                f'Checkpoint {resume_path} does not declare env-step global_step semantics; '
                f'treating saved_global_step={saved_global_step} as legacy agent_steps and '
                f'converting with num_agents={num_agents} -> env_steps={normalized_global_step}.'
            ),
            RuntimeWarning,
        )
    payload['global_step'] = normalized_global_step
    payload['global_step_unit'] = 'env_steps'
    payload['optimizer_restored'] = optimizer_restored
    payload['optimizer_warning'] = optimizer_warning
    return payload


def _apply_aeb_fallback(selected_controls: torch.Tensor, all_blocked: torch.Tensor) -> torch.Tensor:
    fallback = torch.tensor(AEB_CONTROL, dtype=selected_controls.dtype, device=selected_controls.device).view(1, 1, 2)
    return torch.where(all_blocked.unsqueeze(-1), fallback.expand_as(selected_controls), selected_controls)


def _route_follower_target_speeds(config: MAPPOConfig, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    overrides = config.route_follower_target_speed_overrides()
    speeds = [
        resolve_vehicle_role_override(overrides, spec, config.route_follower_target_speed)
        for spec in config.agent_specs()
    ]
    return torch.tensor(speeds, dtype=dtype, device=device).view(1, -1)


def _route_follower_speed_maxes(config: MAPPOConfig, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(
        [float(spec.speed_max) for spec in config.agent_specs()],
        dtype=dtype,
        device=device,
    ).view(1, -1)


def _target_speed_bounds(config: MAPPOConfig, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    max_overrides = config.target_speed_max_overrides()
    mins = [float(config.target_speed_min_mps) for _ in config.agent_specs()]
    maxes = [
        resolve_vehicle_role_override(max_overrides, spec, spec.speed_max)
        for spec in config.agent_specs()
    ]
    return (
        torch.tensor(mins, dtype=dtype, device=device).view(1, -1),
        torch.tensor(maxes, dtype=dtype, device=device).view(1, -1),
    )


def _target_speed_from_actions(config: MAPPOConfig, speed_actions: torch.Tensor) -> torch.Tensor:
    target_min, target_max = _target_speed_bounds(config, speed_actions.device, speed_actions.dtype)
    target_min = target_min.expand_as(speed_actions)
    target_max = target_max.expand_as(speed_actions)
    bounded_action = torch.clamp(speed_actions, min=-1.0, max=1.0)
    return target_min + 0.5 * (bounded_action + 1.0) * (target_max - target_min)


def _candidate_speed_base_settings(config: MAPPOConfig) -> Tuple[float, Dict[str, float]]:
    if config.route_control_mode == "speed_steer_residual":
        return (
            float(config.route_follower_target_speed),
            config.route_follower_target_speed_overrides(),
        )
    return float(config.base_target_speed), config.base_target_speed_overrides()


def _uses_route_follower_forward(config: MAPPOConfig) -> bool:
    return config.route_control_mode in {"follower", "steer_residual", "speed_steer_residual", "target_speed_route"}


def _uses_backend_route_follower(config: MAPPOConfig) -> bool:
    return config.route_control_mode in {
        "follower",
        "steer_residual",
        "speed_steer_residual",
        "target_speed_route",
        "policy_direct_route",
    }


def _uses_route_only_execution(config: MAPPOConfig) -> bool:
    return _uses_backend_route_follower(config) and config.route_follower_execution_mode == "route_only"


def _uses_route_only_stage1_residual(config: MAPPOConfig) -> bool:
    return (
        _uses_route_only_execution(config)
        and config.route_control_mode == "steer_residual"
        and config.route_candidate_in_loop
    )


def build_route_effective_actions(
    config: MAPPOConfig,
    current_states: torch.Tensor,
    raw_actions: torch.Tensor,
    planner_refs=None,
) -> torch.Tensor:
    del planner_refs
    mode = config.route_control_mode
    raw_actions = torch.clamp(raw_actions, min=-1.0, max=1.0)
    if mode in {"full_policy", "policy_direct_route"}:
        return raw_actions

    current_speed = torch.clamp(current_states[..., 3], min=0.0)
    target_speed = _route_follower_target_speeds(config, current_states.device, current_states.dtype)
    target_speed = target_speed.expand_as(current_speed)
    follower_forward = torch.clamp(
        config.route_follower_speed_kp * (target_speed - current_speed),
        min=-float(config.route_follower_max_brake),
        max=float(config.route_follower_max_throttle),
    )
    zero_steer = torch.zeros_like(follower_forward)
    if mode == "follower":
        return torch.stack([follower_forward, zero_steer], dim=-1)
    if mode == "steer_residual":
        return torch.stack([follower_forward, raw_actions[..., 1]], dim=-1)
    if mode == "speed_steer_residual":
        speed_residual = raw_actions[..., 0] * float(config.rl_speed_residual_span)
        speed_max = _route_follower_speed_maxes(config, current_states.device, current_states.dtype)
        target_speed = torch.maximum(
            torch.zeros_like(current_speed),
            torch.minimum(
                target_speed + speed_residual,
                speed_max.expand_as(current_speed),
            ),
        )
        forward = torch.clamp(
            config.route_follower_speed_kp * (target_speed - current_speed),
            min=-float(config.route_follower_max_brake),
            max=float(config.route_follower_max_throttle),
        )
        return torch.stack([forward, raw_actions[..., 1]], dim=-1)
    if mode == "target_speed_route":
        target_speed = _target_speed_from_actions(config, raw_actions[..., 0])
        forward = target_speed_normalized_forward(
            config,
            current_speed,
            target_speed,
        )
        return torch.stack([forward, raw_actions[..., 1]], dim=-1)
    raise ValueError(f"Unsupported route_control_mode: {mode!r}")


def build_backend_route_residual_actions(config: MAPPOConfig, raw_actions: torch.Tensor) -> torch.Tensor:
    mode = config.route_control_mode
    raw_actions = torch.clamp(raw_actions, min=-1.0, max=1.0)
    zero_forward = torch.zeros_like(raw_actions[..., 0])
    zero_steer = torch.zeros_like(raw_actions[..., 1])
    if mode == "follower":
        return torch.stack([zero_forward, zero_steer], dim=-1)
    if mode == "steer_residual":
        return torch.stack([zero_forward, raw_actions[..., 1]], dim=-1)
    if mode in {"speed_steer_residual", "target_speed_route"}:
        return torch.stack([raw_actions[..., 0], raw_actions[..., 1]], dim=-1)
    if mode in {"full_policy", "policy_direct_route"}:
        return raw_actions
    raise ValueError(f"Unsupported route_control_mode: {mode!r}")


def _router_sample_for_training(config: MAPPOConfig) -> bool:
    if not config.route_candidate_in_loop:
        return bool(config.router_resample)
    return bool(config.router_resample) and config.router_selection_mode == "sample_train_argmax_eval"


def _router_temperature_for_training(config: MAPPOConfig, global_step: int) -> float:
    if config.route_candidate_in_loop:
        return float(config.router_selection_temperature)
    return config.router_temperature_at(global_step)


def compose_router_aware_logprob(
    config: MAPPOConfig,
    center_logprob: torch.Tensor,
    selected_candidate_logprob: torch.Tensor | None,
) -> torch.Tensor:
    beta = float(config.beta_router_logprob) if config.route_candidate_in_loop else 0.0
    if (
        beta <= 0.0
        or selected_candidate_logprob is None
        or config.router_selection_mode == "argmax_with_router_logprob"
    ):
        return center_logprob
    return center_logprob + beta * selected_candidate_logprob


def compute_router_follow_loss(
    actor_mean: torch.Tensor,
    selected_backend_actions: torch.Tensor,
    normalized_advantages: torch.Tensor,
    alive_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    actor_mean_action = MAPPOPolicyValueNet.squash_action(actor_mean)
    target_actions = selected_backend_actions.detach()
    per_sample_loss = ((actor_mean_action - target_actions) ** 2).sum(dim=-1)
    positive_mask = (normalized_advantages.detach() > 0.0).to(dtype=alive_mask.dtype)
    follow_weight = torch.relu(normalized_advantages.detach()) * alive_mask
    active_mask = (follow_weight > 0.0).to(dtype=alive_mask.dtype)
    denom = follow_weight.sum()
    if float(denom.detach().item()) <= 0.0:
        router_follow_loss = per_sample_loss.sum() * 0.0
    else:
        router_follow_loss = (per_sample_loss * follow_weight).sum() / denom
    positive_advantage_rate = masked_mean(positive_mask, alive_mask)
    router_follow_active_ratio = masked_mean(active_mask, alive_mask)
    return router_follow_loss, positive_advantage_rate, router_follow_active_ratio


def _debug_scalar(value: object, digits: int = 3) -> object:
    if isinstance(value, float):
        return round(value, digits)
    return value


def _debug_compact(value: object, digits: int = 3) -> object:
    if isinstance(value, torch.Tensor):
        return _debug_compact(value.detach().cpu().tolist(), digits=digits)
    if isinstance(value, list):
        return [_debug_compact(item, digits=digits) for item in value]
    if isinstance(value, tuple):
        return [_debug_compact(item, digits=digits) for item in value]
    return _debug_scalar(value, digits=digits)


def _probe_cuda_training() -> None:
    """Check CUDA kernels and convolution backward on an unlisted GPU arch."""
    with torch.enable_grad():
        matrix = torch.randn(16, 16, device='cuda', requires_grad=True)
        image = torch.randn(1, 3, 8, 8, device='cuda', requires_grad=True)
        kernel = torch.randn(4, 3, 3, 3, device='cuda', requires_grad=True)
        loss = (matrix @ matrix).square().mean() + torch.nn.functional.conv2d(image, kernel).square().mean()
        loss.backward()
        torch.cuda.synchronize()


def _resolve_training_device(config: MAPPOConfig) -> torch.device:
    if not config.cuda:
        return torch.device('cpu')
    if not torch.cuda.is_available():
        warnings.warn('CUDA requested but no CUDA device is available; falling back to CPU.', RuntimeWarning)
        return torch.device('cpu')

    capability = torch.cuda.get_device_capability(0)
    compiled_arches = set(torch.cuda.get_arch_list())
    device_arch = f"sm_{capability[0]}{capability[1]}"
    if compiled_arches and device_arch not in compiled_arches:
        device_name = torch.cuda.get_device_name(0)
        # Exact arch membership is not required: Ampere kernels/PTX can run
        # on Ada. Probe actual training operations without changing the RNG.
        try:
            with torch.random.fork_rng(devices=[0]):
                _probe_cuda_training()
        except RuntimeError as exc:
            warnings.warn(
                f'CUDA training probe failed for {device_name} ({device_arch}): {exc}. '
                'Falling back to CPU. Check the driver and PyTorch CUDA build.',
                RuntimeWarning,
            )
            return torch.device('cpu')
        warnings.warn(
            f'{device_name} ({device_arch}) is not explicitly listed by this PyTorch build, '
            'but the CUDA forward/backward probe passed; using CUDA.',
            RuntimeWarning,
        )

    return torch.device('cuda')


def _resolve_rollout_storage_device(device: torch.device) -> torch.device:
    # Keep long-lived rollout storage on CPU so GPU memory is reserved for
    # forward/backward passes instead of the entire sampled trajectory.
    return torch.device('cpu') if device.type == 'cuda' else device


def _batched_critic_values(
    model: MAPPOPolicyValueNet,
    critic_obs: torch.Tensor,
    critic_images: Optional[torch.Tensor],
    visual_features: Optional[torch.Tensor] = None,
    *,
    compute_device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    values = torch.zeros(critic_obs.shape[:2], dtype=torch.float32, device=critic_obs.device)
    with torch.no_grad():
        for start in range(0, critic_obs.shape[0], batch_size):
            stop = start + batch_size
            critic_obs_mb = critic_obs[start:stop].to(device=compute_device)
            critic_images_mb = None
            if critic_images is not None:
                critic_images_mb = critic_images[start:stop].to(device=compute_device)
            visual_features_mb = None
            if visual_features is not None:
                visual_features_mb = visual_features[start:stop].to(device=compute_device)
            values[start:stop] = model.critic_values(
                critic_obs_mb,
                critic_images_mb,
                visual_features=visual_features_mb,
            ).to(device=critic_obs.device)
    return values


def _recurrent_post_update_critic_values(
    model: MAPPOPolicyValueNet,
    batch,
    *,
    compute_device: torch.device,
) -> torch.Tensor:
    """Re-evaluate each complete rollout environment with the updated critic."""
    if batch.critic_hidden is None or batch.critic_cell is None:
        raise ValueError("recurrent critic state is required for recurrent evaluation")
    if batch.critic_reset_mask is None:
        raise ValueError("recurrent critic reset masks are required for recurrent evaluation")

    post_update_values = torch.zeros_like(batch.values)
    with torch.no_grad():
        for env_index in range(batch.critic_obs.shape[1]):
            critic_obs = batch.critic_obs[:, env_index : env_index + 1].to(device=compute_device)
            critic_reset_mask = batch.critic_reset_mask[:, env_index : env_index + 1].to(
                device=compute_device
            )
            critic_images = None
            if batch.critic_images is not None:
                critic_images = batch.critic_images[:, env_index : env_index + 1].to(
                    device=compute_device
                )
            visual_features = None
            if batch.visual_features is not None:
                visual_features = batch.visual_features[:, env_index : env_index + 1].to(
                    device=compute_device
                )
            critic_state = (
                batch.critic_hidden[0, env_index].unsqueeze(0).to(device=compute_device),
                batch.critic_cell[0, env_index].unsqueeze(0).to(device=compute_device),
            )
            env_values, _ = model.critic_values_sequence(
                critic_obs,
                critic_state,
                critic_reset_mask,
                critic_image_obs=critic_images,
                visual_features=visual_features,
            )
            post_update_values[:, env_index : env_index + 1].copy_(
                env_values.to(device=post_update_values.device, dtype=post_update_values.dtype)
            )
    return post_update_values


def _resnet_actor_layer4_param_names(model: MAPPOPolicyValueNet) -> set[str]:
    return {
        name
        for name, param in model.named_parameters()
        if name.startswith("actor_encoder.image_encoder.backbone.7.")
    }


def _build_optimizer(model: MAPPOPolicyValueNet, config: MAPPOConfig, global_step: int) -> torch.optim.Optimizer:
    layer4_names = _resnet_actor_layer4_param_names(model)
    layer4_params = []
    main_params = []
    for name, param in model.named_parameters():
        if name in layer4_names:
            layer4_params.append(param)
        else:
            main_params.append(param)
    base_lr = config.learning_rate_at(global_step)
    param_groups = [{"params": main_params, "lr_role": "main", "lr": base_lr}]
    if layer4_params:
        param_groups.append(
            {
                "params": layer4_params,
                "lr_role": "actor_resnet_layer4",
                "lr": base_lr * float(config.resnet_online_lr_mult),
            }
        )
    return torch.optim.Adam(param_groups, lr=base_lr, eps=1e-5)


def _apply_resnet_online_schedule(
    model: MAPPOPolicyValueNet,
    config: MAPPOConfig,
    global_step: int,
) -> None:
    mode = str(config.resnet_online_mode)
    actor_scope = "frozen"
    if mode == "actor_layer4":
        actor_scope = "layer4"
    elif mode == "actor_layer4_after_warmup":
        warmup_steps = int(float(config.schedule_total_timesteps or config.total_timesteps) * float(config.resnet_online_warmup_ratio))
        if global_step >= warmup_steps:
            actor_scope = "layer4"
    model.configure_resnet_backbones(actor_scope=actor_scope, critic_scope="frozen")


def _update_optimizer_learning_rates(
    optimizer: torch.optim.Optimizer,
    config: MAPPOConfig,
    global_step: int,
) -> None:
    base_lr = config.learning_rate_at(global_step)
    for param_group in optimizer.param_groups:
        if param_group.get("lr_role") == "actor_resnet_layer4":
            param_group["lr"] = base_lr * float(config.resnet_online_lr_mult)
        else:
            param_group["lr"] = base_lr


def train(config: MAPPOConfig) -> None:
    device = _resolve_training_device(config)
    rollout_storage_device = _resolve_rollout_storage_device(device)
    set_seed(config.seed, use_cuda=(device.type == 'cuda'))
    print(f'Using device: {device}')
    print(f'Using rollout storage device: {rollout_storage_device}')
    envs = [TJunctionAdapter(config=config) for _ in range(config.num_envs)]
    if _uses_backend_route_follower(config):
        for env in envs:
            env.apply_route_control_mode_override()
    current_obs_dicts = []
    current_critic_dicts = []
    current_image_dicts = []
    current_state_dicts = []
    current_critic_motion_dicts = []
    current_planner_ref_dicts = []
    for env in envs:
        obs_dict, meta = env.reset()
        current_obs_dicts.append(obs_dict)
        current_critic_dicts.append(meta['critic_obs'])
        current_image_dicts.append(meta.get('image_obs'))
        current_state_dicts.append(meta.get('state_dict'))
        current_critic_motion_dicts.append(meta.get('critic_motion_dict'))
        current_planner_ref_dicts.append(meta.get('planner_ref_dict', {}))
    current_actor_obs = _obs_dicts_to_tensor(current_obs_dicts, config.controlled_agents, device)
    current_critic_obs = _obs_dicts_to_tensor(current_critic_dicts, config.controlled_agents, device)
    current_actor_images = _image_dicts_to_tensor(current_image_dicts, config.controlled_agents, device)
    current_critic_images = current_actor_images
    current_state_tensor = _state_dicts_to_tensor(current_state_dicts, config.controlled_agents, device)
    current_critic_motion_tensor = _state_dicts_to_tensor(
        current_critic_motion_dicts, config.controlled_agents, device
    )
    current_planner_refs = _planner_ref_dicts_to_tensor(current_planner_ref_dicts, config.controlled_agents, device)
    actor_obs_dim = current_actor_obs.shape[-1]
    critic_obs_dim = current_critic_obs.shape[-1]
    num_agents = len(config.controlled_agents)
    specs_by_agent = {spec.agent_id: spec for spec in config.agent_specs()}
    agent_vehicle_types = [
        specs_by_agent[agent_id].vehicle_type
        for agent_id in config.controlled_agents
    ]
    vehicle_route_masks = {
        vehicle_type: torch.tensor(
            [
                1.0 if agent_vehicle_type == vehicle_type else 0.0
                for agent_vehicle_type in agent_vehicle_types
            ],
            dtype=torch.float32,
            device=device,
        ).view(1, num_agents)
        for vehicle_type in VEHICLE_ROUTE_METRIC_VEHICLE_TYPES
    }
    image_channels = 0
    image_shape = None
    if current_actor_images is not None:
        image_shape = tuple(current_actor_images.shape[-3:])
        image_channels = int(image_shape[0])
        config.use_image_obs = True
        config.image_channels = image_channels
        config.image_height = int(image_shape[1])
        config.image_width = int(image_shape[2])
    run_dir, checkpoint_dir, metrics_path = prepare_run_dirs(config)
    episode_metrics_path = str(Path(run_dir) / 'episode_metrics.csv')
    metrics_header = build_metrics_header(config.controlled_agents)
    episode_metrics_header = build_episode_metrics_header(config.controlled_agents)
    global_step = 0
    model = MAPPOPolicyValueNet(
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        num_agents=num_agents,
        action_dim=config.action_dim,
        agent_feature_dim=config.agent_feature_dim,
        actor_hidden_dim=config.actor_hidden_dim,
        critic_hidden_dim=config.critic_hidden_dim,
        image_channels=image_channels,
        image_height=config.image_height,
        image_width=config.image_width,
        share_feature_extractor=config.share_feature_extractor,
        image_encoder_variant=config.image_encoder_variant,
        pretrained_image_feature_dim=config.pretrained_image_feature_dim,
        freeze_image_backbone=config.freeze_image_backbone,
        resnet_pretrained_checkpoint=config.resnet_pretrained_checkpoint,
        resnet_backbone_source=config.resnet_backbone_source,
        share_frozen_resnet_backbone=config.share_frozen_resnet_backbone,
        popart_enabled=config.popart_enabled,
        popart_beta=config.popart_beta,
        popart_eps=config.popart_eps,
        actor_init_logstd=config.actor_init_logstd,
        use_lstm=config.use_lstm,
        lstm_cell_size=config.lstm_cell_size,
    ).to(device)
    recurrent_enabled = bool(
        config.use_lstm and callable(getattr(model, 'get_action_and_value_recurrent', None))
    )
    _apply_resnet_online_schedule(model, config, global_step)
    visual_feature_cache = None
    current_visual_features = None
    if config.frozen_resnet_feature_cache:
        if current_actor_images is None:
            raise ValueError("frozen_resnet_feature_cache requires image observations")
        visual_feature_cache = FrozenVisualFeatureCache(model)
        current_visual_features = visual_feature_cache.initialize(current_actor_images)
        print(
            "Frozen ResNet feature cache enabled: "
            f"frame_stack={model.frame_stack}, feature_dim={model.shared_image_backbone.feature_dim}, "
            "actor/critic projections remain independent"
        )
    optimizer = _build_optimizer(model, config, global_step)
    # Route-control modes pass policy steer through the route-aware generator as
    # a residual around the planner anchor; this span controls that lateral authority.
    planner_residual_steer_span = (
        config.rl_steer_residual_span
        if _uses_backend_route_follower(config)
        else config.planner_residual_steer_span
    )
    candidate_base_target_speed, candidate_base_target_speed_overrides = _candidate_speed_base_settings(config)
    generator = RouteAwareCandidateGenerator(
        agent_specs=config.agent_specs(),
        num_candidates=config.num_candidates,
        horizon=config.candidate_horizon,
        dt=config.fixed_delta_seconds,
        steer_offset_span=config.steer_offset_span,
        speed_offset_span=config.speed_offset_span,
        base_target_speed=candidate_base_target_speed,
        low_speed_threshold=config.low_speed_threshold,
        min_lookahead_distance=config.min_lookahead_distance,
        max_lookahead_distance=config.max_lookahead_distance,
        mix_speed_start=config.mix_speed_start,
        mix_speed_full=config.mix_speed_full,
        mix_dist_start=config.mix_dist_start,
        mix_dist_full=config.mix_dist_full,
        los_guard_max=config.los_guard_max,
        device=device,
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=planner_residual_steer_span,
        planner_launch_steer_limit=config.planner_launch_steer_limit,
        planner_launch_steer_limit_speed=config.planner_launch_steer_limit_speed,
        selected_steer_feedforward_weight=config.selected_steer_feedforward_weight,
        base_target_speed_overrides=candidate_base_target_speed_overrides,
        route_tracking_min_lookahead=config.route_tracking_min_lookahead,
        route_tracking_speed_lookahead_gain=config.route_tracking_speed_lookahead_gain,
        route_tracking_fallback_to_planner=config.route_tracking_fallback_to_planner,
        route_candidate_in_loop=config.route_candidate_in_loop,
        route_control_mode=config.route_control_mode,
        speed_residual_span=config.rl_speed_residual_span,
        target_speed_min_mps=config.target_speed_min_mps,
        target_speed_max_overrides=config.target_speed_max_overrides(),
        target_speed_max_accel_mps2=config.target_speed_max_accel_mps2,
    )
    generator.reset_anchor_state()
    router = RouteAwareDynamicsRouter(config=config, device=device)
    buffer = MAPPOBuffer(
        rollout_length=config.rollout_length,
        num_envs=config.num_envs,
        num_agents=num_agents,
        action_dim=config.action_dim,
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        device=rollout_storage_device,
        image_shape=(None if visual_feature_cache is not None else image_shape),
        share_image_storage=(
            visual_feature_cache is None and current_actor_images is current_critic_images
        ),
        visual_feature_shape=(
            (model.frame_stack, model.shared_image_backbone.feature_dim)
            if visual_feature_cache is not None
            else None
        ),
        recurrent_hidden_dim=(config.lstm_cell_size if recurrent_enabled else 0),
    )
    actor_state = model.initial_actor_state(config.num_envs, device) if recurrent_enabled else None
    critic_state = model.initial_critic_state(config.num_envs, device) if recurrent_enabled else None
    actor_reset_mask = torch.zeros(config.num_envs, num_agents, device=device)
    critic_reset_mask = torch.zeros(config.num_envs, device=device)
    if getattr(config, 'resume', None):
        payload = load_checkpoint(model, optimizer, config.resume, device)
        global_step = int(payload.get('global_step', 0))
        print(f'Resumed from {config.resume} at global_step={global_step}')
        if payload.get('optimizer_warning'):
            print(payload['optimizer_warning'])
    else:
        print(f'Starting fresh run: run_name={config.run_name}, total_timesteps={config.total_timesteps}')
    steps_per_update = config.rollout_length * config.num_envs
    if global_step >= config.total_timesteps:
        print(f'Checkpoint already reached total_timesteps={config.total_timesteps}; nothing to do.')
        for env in envs:
            env.close()
        return
    num_updates = max(1, (config.total_timesteps - global_step + steps_per_update - 1) // steps_per_update)
    latest_policy_loss = latest_value_loss = latest_entropy_loss = 0.0
    latest_router_follow_loss = 0.0
    latest_positive_advantage_rate = 0.0
    latest_router_follow_active_ratio = 0.0
    next_episode_id = 0
    episode_accumulators = []
    for _env_index in range(config.num_envs):
        episode_accumulators.append(_new_episode_accumulator(config.controlled_agents, next_episode_id))
        next_episode_id += 1
    for update in range(1, num_updates + 1):
        update_start_time = time.perf_counter()
        update_start_global_step = global_step
        _apply_resnet_online_schedule(model, config, global_step)
        current_learning_rate = config.learning_rate_at(global_step)
        current_ent_coef = config.entropy_coef_at(global_step)
        _update_optimizer_learning_rates(optimizer, config, global_step)
        buffer.reset()
        mean_raw_env_reward = 0.0
        mean_shaped_reward = 0.0
        mean_train_reward_after_scale = 0.0
        mean_reward_distance = 0.0
        mean_reward_speed = 0.0
        mean_reward_collision_to_ego = 0.0
        mean_reward_ego_offroad = 0.0
        mean_reward_ego_otherlane = 0.0
        mean_reward_npc_collision_other = 0.0
        mean_reward_npc_collision_vehicles = 0.0
        mean_reward_npc_collision_external_vehicle = 0.0
        mean_reward_npc_collision_controlled_active = 0.0
        mean_reward_npc_offroad_penalty = 0.0
        mean_reward_npc_otherlane_penalty = 0.0
        mean_reward_ego_proximity = 0.0
        mean_reward_ttc_risk = 0.0
        mean_reward_residual_norm_penalty = 0.0
        mean_reward_residual_smoothness_penalty = 0.0
        mean_residual_norm = 0.0
        mean_abs_applied_minus_ba_steer = 0.0
        max_abs_applied_minus_ba_steer = 0.0
        mean_abs_applied_minus_ba_forward = 0.0
        max_abs_applied_minus_ba_forward = 0.0
        mean_distance_to_ego = 0.0
        mean_distance_to_ego_count = 0.0
        min_distance_to_ego: Optional[float] = None
        mean_reward_interceptor_penalty = 0.0
        mean_reward_team_collision_to_ego = 0.0
        mean_reward_team_ego_offroad = 0.0
        mean_reward_team_ego_otherlane = 0.0
        mean_reward_team_internal_collision = 0.0
        mean_route_score = 0.0
        mean_selected_feasibility_uncertainty = 0.0
        mean_selected_augmented_route_score = 0.0
        mean_selected_goal_progress = 0.0
        mean_selected_heading_alignment = 0.0
        mean_route_score_std = 0.0
        mean_selected_route_margin = 0.0
        mean_risk_route_score = 0.0
        mean_risk_route_margin = 0.0
        mean_best_selected_route_gap = 0.0
        mean_safe_count = 0.0
        mean_blocked_candidate_rate = 0.0
        mean_all_blocked = 0.0
        mean_feasible_candidate_count = 0.0
        mean_infeasible_candidate_rate = 0.0
        mean_planner_ref_invalid_rate = 0.0
        mean_center_fallback_rate = 0.0
        mean_route_ref_valid_rate = 0.0
        mean_abs_route_yaw_error = 0.0
        mean_selected_lateral_error = 0.0
        mean_selected_heading_error = 0.0
        mean_selected_progress = 0.0
        mean_selected_center_deviation = 0.0
        mean_selected_candidate_logprob = 0.0
        mean_router_selection_entropy = 0.0
        mean_selected_minus_center_steer = 0.0
        mean_selected_minus_center_forward = 0.0
        mean_selected_speed_residual_mps = 0.0
        mean_abs_selected_speed_residual_mps = 0.0
        mean_selected_target_speed_mps = 0.0
        mean_selected_speed_action = 0.0
        mean_abs_selected_speed_action = 0.0
        mean_route_only_forward = 0.0
        max_selected_minus_center_steer = 0.0
        mean_selected_raw_steer = 0.0
        mean_base_steer = 0.0
        mean_final_steer = 0.0
        mean_base_forward = 0.0
        mean_final_forward = 0.0
        mean_abs_final_minus_base_steer = 0.0
        max_abs_final_minus_base_steer = 0.0
        mean_edge_candidate_rate = 0.0
        mean_router_prob_selected = 0.0
        mean_brake_guard_trigger_rate = 0.0
        vehicle_route_metric_sums = {
            vehicle_type: {suffix: 0.0 for suffix in VEHICLE_ROUTE_METRIC_SUFFIXES}
            for vehicle_type in VEHICLE_ROUTE_METRIC_VEHICLE_TYPES
        }
        episodes_completed = 0
        terminated_collision_count = 0
        terminated_goal_count = 0
        terminated_other_count = 0
        truncated_timeout_count = 0
        completed_episode_rows: List[Dict[str, Any]] = []
        for step in range(config.rollout_length):
            current_router_temperature = _router_temperature_for_training(config, global_step)
            step_global_step = global_step + config.num_envs
            with torch.no_grad():
                stored_actor_state = (
                    tuple(value.detach().clone() for value in actor_state)
                    if recurrent_enabled else (None, None)
                )
                stored_critic_state = (
                    tuple(value.detach().clone() for value in critic_state)
                    if recurrent_enabled else (None, None)
                )
                stored_actor_reset_mask = actor_reset_mask.detach().clone()
                stored_critic_reset_mask = critic_reset_mask.detach().clone()
                if recurrent_enabled:
                    actions, logprobs, _, values, _, _, next_actor_state, next_critic_state = model.get_action_and_value_recurrent(
                        current_actor_obs, current_critic_obs, actor_state, critic_state,
                        actor_reset_mask, critic_reset_mask,
                        actor_image_obs=(None if current_visual_features is not None else current_actor_images),
                        critic_image_obs=(None if current_visual_features is not None else current_critic_images),
                        visual_features=current_visual_features,
                    )
                else:
                    actions, logprobs, _, values, _, _ = model.get_action_and_value(
                        current_actor_obs, current_critic_obs,
                        actor_image_obs=(None if current_visual_features is not None else current_actor_images),
                        critic_image_obs=(None if current_visual_features is not None else current_critic_images),
                        visual_features=current_visual_features,
                    )
                    next_actor_state = next_critic_state = None
            effective_actions = build_route_effective_actions(config, current_state_tensor, actions, current_planner_refs)
            center_backend_actions = (
                build_backend_route_residual_actions(config, actions)
                if _uses_backend_route_follower(config)
                else actions
            )
            from cleanrl_mappo.core.module_ablation import execution_batch
            candidate_batch = execution_batch(
                config, generator,
                current_state_tensor,
                effective_actions,
                planner_refs=current_planner_refs,
                backend_actions=center_backend_actions,
            )
            routing = router.evaluate(
                candidate_batch.candidate_obs4,
                candidate_batch.valid_step_mask,
                sample=_router_sample_for_training(config),
                temperature=current_router_temperature,
                planner_refs=current_planner_refs,
                current_states=current_state_tensor,
                current_motion=current_critic_motion_tensor,
                candidate_states=candidate_batch.candidate_states,
                candidate_waypoints=candidate_batch.candidate_waypoints,
                candidate_steers=getattr(candidate_batch, "candidate_steers", None),
                anchor_steers=getattr(candidate_batch, "anchor_steers", None),
                candidate_backend_actions=getattr(candidate_batch, "candidate_backend_actions", None),
                center_backend_actions=center_backend_actions,
                candidate_target_speeds=getattr(candidate_batch, "candidate_target_speeds", None),
            )
            control_selection = select_routeaware_controls(
                config,
                generator,
                current_state_tensor,
                candidate_batch,
                routing,
                effective_actions=effective_actions,
                center_backend_actions=center_backend_actions,
                planner_refs=current_planner_refs,
            )
            env_controls = control_selection.env_controls
            selected_controls = control_selection.selected_candidate_controls
            selected_backend_actions = control_selection.selected_backend_actions
            execution_debug = control_selection.execution_debug
            selected_candidate_logprobs = (
                routing.selected_candidate_logprob
                if config.route_candidate_in_loop and getattr(routing, "selected_candidate_logprob", None) is not None
                else torch.zeros_like(logprobs)
            )
            # Keep the PPO/MAPPO likelihood ratio tied to the continuous center
            # action. Router choice is optimized separately through the follow
            # auxiliary loss instead of being folded into the PPO ratio.
            joint_logprobs = logprobs
            if config.route_debug_print and update == 1 and step < 120:
                forward_distance = candidate_forward_distance(current_state_tensor, candidate_batch.candidate_waypoints)
                selected_debug = {} if execution_debug is not None else (generator.last_selected_control_debug or {})
                anchor_debug = generator.last_anchor_debug or {}
                selected_forward_distance = torch.gather(
                    forward_distance,
                    2,
                    routing.selected_candidate_idx.unsqueeze(-1),
                ).squeeze(-1)

                def _row_debug(debug: Dict[str, object], name: str, default: object = None) -> object:
                    value = debug.get(name, default)
                    if isinstance(value, torch.Tensor):
                        return _debug_compact(value[0])
                    return _debug_compact(value)

                print(
                    f"[debug] update={update} step={step} "
                    f"ctrl={_debug_compact(env_controls[0])} "
                    f"candidate_ctrl={_debug_compact(None if selected_controls is None else selected_controls[0])} "
                    f"raw={_debug_compact(actions[0])} "
                    f"effective={_debug_compact(effective_actions[0])} "
                    f"base={_debug_compact(None if execution_debug is None else torch.stack([execution_debug['base_forward'], execution_debug['base_steer']], dim=-1)[0])} "
                    f"selected_residual={_debug_compact(None if execution_debug is None else torch.stack([execution_debug['selected_residual_forward'], execution_debug['selected_residual_steer']], dim=-1)[0])} "
                    f"final={_debug_compact(None if execution_debug is None else torch.stack([execution_debug['final_forward'], execution_debug['final_steer']], dim=-1)[0])} "
                    f"planner={_row_debug(anchor_debug, 'planner_steer_norm')} "
                    f"anchor={_row_debug(anchor_debug, 'resolved_anchor_steer')} "
                    f"los={_row_debug(selected_debug, 'los_feedback_steer')} "
                    f"sel={_row_debug(selected_debug, 'selected_steer')} "
                    f"target_idx={_row_debug(selected_debug, 'target_idx')} "
                    f"target_dist={_row_debug(selected_debug, 'distance_to_target')} "
                    f"fwd={_debug_compact(selected_forward_distance[0])} "
                    f"speed={_debug_compact(current_state_tensor[0, :, 3])} "
                    f"route_progress={_debug_compact(routing.selected_goal_progress[0])} "
                    f"valid={_row_debug(anchor_debug, 'planner_ref_valid_mask')} "
                    f"safe={_debug_compact(routing.safe_candidate_count[0])} "
                    f"blocked={_debug_compact(routing.all_blocked[0])} "
                    f"steer_saturation={_debug_compact(torch.abs(env_controls[0, :, 1]) > 0.95)} "
                    f"target_shift_distance={_row_debug(selected_debug, 'target_shift_distance')} "
                    f"target_shift_angle={_row_debug(selected_debug, 'target_shift_angle')}"
                )
            rewards_list = []
            raw_rewards_list = []
            terminated_list = []
            truncated_list = []
            bootstrap_obs_dicts = []
            bootstrap_critic_dicts = []
            bootstrap_image_dicts = []
            rollover_obs_dicts = []
            rollover_critic_dicts = []
            rollover_image_dicts = []
            rollover_state_dicts = []
            rollover_critic_motion_dicts = []
            rollover_planner_ref_dicts = []
            reset_env_indices = []
            next_alive_masks = []
            alive_mask = _mask_from_obs(current_actor_obs)
            route_ref_valid_rate, mean_abs_yaw_error = _route_actor_obs_diagnostics(
                config,
                current_state_tensor,
                current_planner_refs,
                alive_mask,
            )
            mean_route_ref_valid_rate += route_ref_valid_rate
            mean_abs_route_yaw_error += mean_abs_yaw_error
            debug_first_env_infos = None
            for env_index, env in enumerate(envs):
                episode_accumulator = episode_accumulators[env_index]
                episode_accumulator.episode_length += 1
                env_action_dict = _controls_to_env_dict(env_controls[env_index], config.controlled_agents)
                next_obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict, extras = env.step(env_action_dict)
                if config.route_debug_print and update == 1 and step < 120 and env_index == 0:
                    debug_first_env_infos = info_dict
                raw_env_rewards = torch.tensor([reward_dict[agent_id] for agent_id in config.controlled_agents], dtype=torch.float32, device=device)
                # Environment rewards already include interceptor/all-block penalties.
                # Keep the shaped-* logging fields as compatibility aliases only.
                shaped_rewards = raw_env_rewards
                rewards_for_update = _scale_training_rewards(raw_env_rewards, config)
                raw_rewards_list.append(raw_env_rewards.tolist())
                rewards_list.append(rewards_for_update.tolist())
                terminated_list.append([float(terminated_dict[agent_id]) for agent_id in config.controlled_agents])
                truncated_list.append([float(truncated_dict[agent_id]) for agent_id in config.controlled_agents])
                next_alive_masks.append([extras.alive_mask[agent_id] for agent_id in config.controlled_agents])
                for agent_index, agent_id in enumerate(config.controlled_agents):
                    if episode_accumulator.active_agents[agent_id]:
                        episode_accumulator.raw_returns[agent_id] += float(raw_env_rewards[agent_index].item())
                        episode_accumulator.shaped_returns[agent_id] += float(shaped_rewards[agent_index].item())
                    reason = _termination_reason(
                        terminated=bool(terminated_dict[agent_id]),
                        truncated=bool(truncated_dict[agent_id]),
                        info=info_dict.get(agent_id, {}) or {},
                    )
                    if reason is not None:
                        episode_accumulator.end_reasons[agent_id] = reason
                        episode_accumulator.active_agents[agent_id] = False
                    if reason == 'collision':
                        terminated_collision_count += 1
                    elif reason == 'goal':
                        terminated_goal_count += 1
                    elif reason == 'other':
                        terminated_other_count += 1
                    elif reason == 'timeout':
                        truncated_timeout_count += 1
                ordered_infos = [info_dict.get(agent_id, {}) or {} for agent_id in config.controlled_agents]
                if not episode_accumulator.scenario_instance:
                    for info in ordered_infos:
                        scenario_instance = info.get('scenario_instance')
                        if isinstance(scenario_instance, dict):
                            episode_accumulator.scenario_instance = dict(scenario_instance)
                            break
                episode_accumulator.npc_to_ego_collision = (
                    episode_accumulator.npc_to_ego_collision
                    or any(float(info.get('collision_to_ego', 0.0) or 0.0) > 0.0 for info in ordered_infos)
                )
                episode_accumulator.npc_internal_collision = (
                    episode_accumulator.npc_internal_collision
                    or any(float(info.get('collision_to_controlled_npc', 0.0) or 0.0) > 0.0 for info in ordered_infos)
                )
                episode_accumulator.red_light_motion_count += sum(
                    float(info.get('red_crossing_event', 0.0) or 0.0) for info in ordered_infos
                )
                episode_accumulator.raw_collision_event_count += sum(
                    int(bool(info.get('raw_collision_event', False))) for info in ordered_infos
                )
                episode_accumulator.valid_collision_event_count += sum(
                    int(bool(info.get('valid_collision_event', False))) for info in ordered_infos
                )
                episode_accumulator.invalid_red_collision_event_count += sum(
                    int(bool(info.get('invalid_red_collision_event', False))) for info in ordered_infos
                )
                raw_ttfc_values = [info.get('raw_TTFC') for info in ordered_infos if info.get('raw_TTFC') is not None]
                valid_ttfc_values = [info.get('valid_TTFC') for info in ordered_infos if info.get('valid_TTFC') is not None]
                if raw_ttfc_values and episode_accumulator.raw_ttfc is None:
                    episode_accumulator.raw_ttfc = min(float(value) for value in raw_ttfc_values)
                if valid_ttfc_values and episode_accumulator.valid_ttfc is None:
                    episode_accumulator.valid_ttfc = min(float(value) for value in valid_ttfc_values)
                episode_accumulator.offroad_count += sum(
                    float(info.get('intersection_offroad', 0.0) or 0.0) for info in ordered_infos
                )
                episode_accumulator.otherlane_count += sum(
                    float(info.get('intersection_otherlane', 0.0) or 0.0) for info in ordered_infos
                )
                mean_reward_distance += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_distance')
                mean_reward_speed += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_speed')
                mean_reward_collision_to_ego += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_collision_to_ego')
                mean_reward_ego_offroad += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_ego_offroad')
                mean_reward_ego_otherlane += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_ego_otherlane')
                mean_reward_npc_collision_other += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_npc_collision_other')
                mean_reward_npc_collision_vehicles += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_npc_collision_vehicles')
                mean_reward_npc_collision_external_vehicle += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_npc_collision_external_vehicle')
                mean_reward_npc_collision_controlled_active += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_npc_collision_controlled_active')
                mean_reward_npc_offroad_penalty += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_npc_offroad_penalty')
                mean_reward_npc_otherlane_penalty += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_npc_otherlane_penalty')
                mean_reward_ego_proximity += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_ego_proximity')
                mean_reward_ttc_risk += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_ttc_risk')
                mean_reward_residual_norm_penalty += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_residual_norm_penalty')
                mean_reward_residual_smoothness_penalty += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_residual_smoothness_penalty')
                route_control_diag = _route_control_diagnostic_stats(ordered_infos, config.controlled_agents, alive_mask[env_index])
                mean_residual_norm += route_control_diag['mean_residual_norm']
                mean_abs_applied_minus_ba_steer += route_control_diag['mean_abs_applied_minus_ba_steer']
                max_abs_applied_minus_ba_steer = max(
                    max_abs_applied_minus_ba_steer,
                    route_control_diag['max_abs_applied_minus_ba_steer'],
                )
                mean_abs_applied_minus_ba_forward += route_control_diag['mean_abs_applied_minus_ba_forward']
                mean_brake_guard_trigger_rate += route_control_diag['brake_guard_trigger_rate']
                max_abs_applied_minus_ba_forward = max(
                    max_abs_applied_minus_ba_forward,
                    route_control_diag['max_abs_applied_minus_ba_forward'],
                )
                step_mean_distance = route_control_diag['mean_distance_to_ego']
                if np.isfinite(step_mean_distance):
                    mean_distance_to_ego += step_mean_distance
                    mean_distance_to_ego_count += 1.0
                step_min_distance = route_control_diag['min_distance_to_ego']
                if np.isfinite(step_min_distance):
                    min_distance_to_ego = (
                        step_min_distance
                        if min_distance_to_ego is None
                        else min(min_distance_to_ego, step_min_distance)
                    )
                mean_reward_interceptor_penalty += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_interceptor_penalty')
                mean_reward_team_collision_to_ego += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_team_collision_to_ego')
                mean_reward_team_ego_offroad += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_team_ego_offroad')
                mean_reward_team_ego_otherlane += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_team_ego_otherlane')
                mean_reward_team_internal_collision += _mean_info_component(ordered_infos, config.controlled_agents, alive_mask[env_index], 'reward_component_team_internal_collision')
                bootstrap_obs_dicts.append(next_obs_dict)
                bootstrap_critic_dicts.append(extras.critic_obs)
                bootstrap_image_dicts.append(extras.image_obs)
                if extras.episode_done:
                    reset_env_indices.append(env_index)
                    episodes_completed += 1
                    completed_episode_rows.append(
                        _build_episode_row(
                            episode_accumulator,
                            controlled_agents=config.controlled_agents,
                            update=update,
                            global_step=step_global_step,
                            env_index=env_index,
                        )
                    )
                    episode_accumulators[env_index] = _new_episode_accumulator(config.controlled_agents, next_episode_id)
                    next_episode_id += 1
                    reset_obs_dict, reset_meta = env.reset()
                    generator.reset_anchor_state([env_index])
                    if config.training_vehicle_blueprints:
                        active_specs = config.agent_specs()
                        generator.refresh_agent_specs(
                            active_specs,
                            config.base_target_speed_overrides(),
                            config.target_speed_max_overrides(),
                        )
                        router.refresh_agent_specs(active_specs)
                    rollover_obs_dicts.append(reset_obs_dict)
                    rollover_critic_dicts.append(reset_meta['critic_obs'])
                    rollover_image_dicts.append(reset_meta.get('image_obs'))
                    rollover_state_dicts.append(reset_meta.get('state_dict'))
                    rollover_critic_motion_dicts.append(reset_meta.get('critic_motion_dict'))
                    rollover_planner_ref_dicts.append(reset_meta.get('planner_ref_dict', {}))
                else:
                    rollover_obs_dicts.append(next_obs_dict)
                    rollover_critic_dicts.append(extras.critic_obs)
                    rollover_image_dicts.append(extras.image_obs)
                    rollover_state_dicts.append(extras.state_dict)
                    rollover_critic_motion_dicts.append(extras.critic_motion_dict)
                    rollover_planner_ref_dicts.append(extras.planner_ref_dict)
            if config.route_debug_print and update == 1 and step < 120 and debug_first_env_infos is not None:
                ordered_debug_infos = [
                    debug_first_env_infos.get(agent_id, {}) or {}
                    for agent_id in config.controlled_agents
                ]
                print(
                    f"[env-debug] update={update} step={step} "
                    f"ba_control={_debug_compact([info.get('ba_control') for info in ordered_debug_infos])} "
                    f"residual_action={_debug_compact([info.get('residual_action') for info in ordered_debug_infos])} "
                    f"applied_control={_debug_compact([info.get('applied_control') for info in ordered_debug_infos])} "
                    f"applied_minus_ba_control={_debug_compact([info.get('applied_minus_ba_control') for info in ordered_debug_infos])} "
                    f"residual_norm={_debug_compact([info.get('residual_norm') for info in ordered_debug_infos])} "
                    f"distance_to_ego={_debug_compact([info.get('distance_to_ego') for info in ordered_debug_infos])} "
                    f"npc_offroad={_debug_compact([info.get('intersection_offroad') for info in ordered_debug_infos])} "
                    f"npc_otherlane={_debug_compact([info.get('intersection_otherlane') for info in ordered_debug_infos])} "
                    f"npc_collision={_debug_compact([_is_collision_info(info) for info in ordered_debug_infos])}"
                )
            raw_rewards_tensor = torch.as_tensor(raw_rewards_list, dtype=torch.float32, device=device)
            rewards_tensor = torch.as_tensor(rewards_list, dtype=torch.float32, device=device)
            terminated_tensor = torch.as_tensor(terminated_list, dtype=torch.float32, device=device)
            truncated_tensor = torch.as_tensor(truncated_list, dtype=torch.float32, device=device)
            bootstrap_actor_obs = _obs_dicts_to_tensor(bootstrap_obs_dicts, config.controlled_agents, device)
            bootstrap_critic_obs = _obs_dicts_to_tensor(bootstrap_critic_dicts, config.controlled_agents, device)
            bootstrap_actor_images = _image_dicts_to_tensor(bootstrap_image_dicts, config.controlled_agents, device)
            rollover_actor_obs = _obs_dicts_to_tensor(rollover_obs_dicts, config.controlled_agents, device)
            rollover_critic_obs = _obs_dicts_to_tensor(rollover_critic_dicts, config.controlled_agents, device)
            rollover_actor_images = _image_dicts_to_tensor(rollover_image_dicts, config.controlled_agents, device)
            rollover_state_tensor = _state_dicts_to_tensor(rollover_state_dicts, config.controlled_agents, device)
            rollover_critic_motion_tensor = _state_dicts_to_tensor(
                rollover_critic_motion_dicts, config.controlled_agents, device
            )
            rollover_planner_refs = _planner_ref_dicts_to_tensor(rollover_planner_ref_dicts, config.controlled_agents, device)
            next_alive_mask = torch.as_tensor(next_alive_masks, dtype=torch.float32, device=device)
            bootstrap_visual_features = None
            rollover_visual_features = None
            if visual_feature_cache is not None:
                if bootstrap_actor_images is None or rollover_actor_images is None:
                    raise RuntimeError("Visual feature cache received a missing image observation")
                bootstrap_visual_features = visual_feature_cache.advance(bootstrap_actor_images)
            with torch.no_grad():
                if recurrent_enabled:
                    next_values, _ = model.critic_values_sequence(
                        bootstrap_critic_obs.unsqueeze(0),
                        next_critic_state,
                        torch.ones(1, config.num_envs, device=device),
                        (
                            None
                            if bootstrap_visual_features is not None or bootstrap_actor_images is None
                            else bootstrap_actor_images.unsqueeze(0)
                        ),
                        visual_features=(
                            None if bootstrap_visual_features is None else bootstrap_visual_features.unsqueeze(0)
                        ),
                    )
                    next_values = next_values.squeeze(0)
                else:
                    next_values = model.critic_values(
                        bootstrap_critic_obs,
                        None if bootstrap_visual_features is not None else bootstrap_actor_images,
                        visual_features=bootstrap_visual_features,
                    )
            if visual_feature_cache is not None:
                if reset_env_indices:
                    visual_feature_cache.reset_envs(rollover_actor_images, reset_env_indices)
                revived_agents = (alive_mask <= 0.0) & (next_alive_mask > 0.0)
                if reset_env_indices:
                    revived_agents[reset_env_indices] = False
                visual_feature_cache.reset_agents(rollover_actor_images, revived_agents)
                rollover_visual_features = visual_feature_cache.features
            routing_safe_count = routing.safe_candidate_count.to(torch.float32)
            routing_all_blocked = routing.all_blocked.to(torch.float32)
            blocked_candidate_rate = 1.0 - routing_safe_count / float(config.num_candidates)
            route_feasible_count = routing.route_feasible_mask.sum(dim=-1).to(torch.float32)
            infeasible_candidate_rate = 1.0 - route_feasible_count / float(config.num_candidates)
            planner_ref_invalid = (~routing.planner_ref_valid).to(torch.float32)
            center_fallback = routing.center_fallback.to(torch.float32)
            selected_candidate_index = routing.selected_candidate_idx.unsqueeze(-1)
            selected_lateral_error = torch.gather(
                routing.max_lateral_error.to(torch.float32),
                dim=-1,
                index=selected_candidate_index,
            ).squeeze(-1)
            selected_heading_error = torch.gather(
                routing.endpoint_heading_error.to(torch.float32),
                dim=-1,
                index=selected_candidate_index,
            ).squeeze(-1)
            selected_progress = torch.gather(
                routing.endpoint_progress.to(torch.float32),
                dim=-1,
                index=selected_candidate_index,
            ).squeeze(-1)
            selected_center_deviation = torch.gather(
                routing.center_deviation.to(torch.float32),
                dim=-1,
                index=selected_candidate_index,
            ).squeeze(-1)
            selected_feasibility_uncertainty = torch.gather(
                routing.feasibility_uncertainty.to(torch.float32),
                dim=-1,
                index=selected_candidate_index,
            ).squeeze(-1)
            route_score_std = routing.route_scores.to(torch.float32).std(dim=-1, unbiased=False)
            best_route_score = torch.gather(
                routing.route_scores.to(torch.float32),
                dim=-1,
                index=routing.best_candidate_idx.unsqueeze(-1),
            ).squeeze(-1)
            selected_route_margin = routing.selected_route_score.to(torch.float32) - float(config.tau_block)
            selected_risk_route_margin = (
                routing.selected_risk_route_score.to(torch.float32)
                - routing.selected_block_threshold.to(torch.float32)
            )
            best_selected_route_gap = best_route_score - routing.selected_route_score.to(torch.float32)
            router_selection_entropy = (
                routing.selection_entropy
                if getattr(routing, "selection_entropy", None) is not None
                else torch.zeros_like(logprobs)
            )
            router_prob_selected = (
                routing.selected_candidate_prob
                if getattr(routing, "selected_candidate_prob", None) is not None
                else torch.zeros_like(logprobs)
            )
            selected_minus_center_steer = torch.abs(selected_backend_actions[..., 1] - center_backend_actions[..., 1])
            selected_minus_center_forward = torch.abs(selected_backend_actions[..., 0] - center_backend_actions[..., 0])
            selected_speed_residual_mps = torch.zeros_like(logprobs)
            selected_speed_action = torch.zeros_like(logprobs)
            selected_target_speed_mps = _route_follower_target_speeds(
                config,
                selected_backend_actions.device,
                selected_backend_actions.dtype,
            ).expand_as(logprobs)
            if config.route_control_mode == "speed_steer_residual":
                selected_speed_residual_mps = (
                    selected_backend_actions[..., 0] * float(config.rl_speed_residual_span)
                )
                speed_max = _route_follower_speed_maxes(
                    config,
                    selected_backend_actions.device,
                    selected_backend_actions.dtype,
                ).expand_as(logprobs)
                selected_target_speed_mps = torch.maximum(
                    torch.zeros_like(selected_target_speed_mps),
                    torch.minimum(
                        selected_target_speed_mps + selected_speed_residual_mps,
                        speed_max,
                    ),
                )
                candidate_target_speeds = getattr(candidate_batch, "candidate_target_speeds", None)
                candidate_speed_residuals_mps = getattr(candidate_batch, "candidate_speed_residuals_mps", None)
                if candidate_target_speeds is not None:
                    selected_target_speed_mps = torch.gather(
                        candidate_target_speeds.to(torch.float32),
                        dim=-1,
                        index=selected_candidate_index,
                    ).squeeze(-1).to(device=selected_backend_actions.device, dtype=selected_backend_actions.dtype)
                if candidate_speed_residuals_mps is not None:
                    selected_speed_residual_mps = torch.gather(
                        candidate_speed_residuals_mps.to(torch.float32),
                        dim=-1,
                        index=selected_candidate_index,
                    ).squeeze(-1).to(device=selected_backend_actions.device, dtype=selected_backend_actions.dtype)
            elif config.route_control_mode == "target_speed_route":
                selected_speed_action = torch.clamp(selected_backend_actions[..., 0], min=-1.0, max=1.0)
                selected_target_speed_mps = _target_speed_from_actions(config, selected_speed_action)
                candidate_target_speeds = getattr(candidate_batch, "candidate_target_speeds", None)
                selected_target_speed_mps = gather_selected_candidate_scalar(
                    candidate_target_speeds,
                    routing.selected_candidate_idx,
                    selected_target_speed_mps,
                )
            edge_candidate = (
                (routing.selected_candidate_idx == 0)
                | (routing.selected_candidate_idx == int(config.num_candidates) - 1)
            ).to(torch.float32)
            valid_selected_minus_center_steer = selected_minus_center_steer[alive_mask > 0.0]
            if valid_selected_minus_center_steer.numel() > 0:
                max_selected_minus_center_steer = max(
                    max_selected_minus_center_steer,
                    float(valid_selected_minus_center_steer.max().item()),
                )
            buffer.add(actor_obs=current_actor_obs, critic_obs=current_critic_obs, actor_images=(None if current_visual_features is not None else current_actor_images), critic_images=(None if current_visual_features is not None else current_critic_images), visual_features=current_visual_features, actions=actions, logprobs=joint_logprobs, rewards=rewards_tensor, values=values, next_values=next_values, terminated=terminated_tensor, truncated=truncated_tensor, alive_mask=alive_mask, next_alive_mask=next_alive_mask, selected_route_score=routing.selected_route_score, all_blocked=routing_all_blocked, safe_candidate_count=routing_safe_count, center_logprobs=logprobs, selected_candidate_logprobs=selected_candidate_logprobs, selected_candidate_indices=routing.selected_candidate_idx, selected_backend_actions=selected_backend_actions, actor_hidden=stored_actor_state[0], actor_cell=stored_actor_state[1], critic_hidden=stored_critic_state[0], critic_cell=stored_critic_state[1], actor_reset_mask=stored_actor_reset_mask, critic_reset_mask=stored_critic_reset_mask)
            mean_raw_env_reward += float(masked_mean(raw_rewards_tensor, alive_mask).item())
            mean_shaped_reward += float(masked_mean(raw_rewards_tensor, alive_mask).item())
            mean_train_reward_after_scale += float(masked_mean(rewards_tensor, alive_mask).item())
            mean_route_score += float(masked_mean(routing.selected_route_score, alive_mask).item())
            mean_selected_feasibility_uncertainty += float(
                masked_mean(selected_feasibility_uncertainty, alive_mask).item()
            )
            mean_risk_route_score += float(
                masked_mean(routing.selected_risk_route_score, alive_mask).item()
            )
            mean_selected_augmented_route_score += float(
                masked_mean(routing.selected_augmented_route_score, alive_mask).item()
            )
            mean_selected_goal_progress += float(masked_mean(routing.selected_goal_progress, alive_mask).item())
            mean_selected_heading_alignment += float(
                masked_mean(routing.selected_heading_alignment, alive_mask).item()
            )
            mean_route_score_std += float(masked_mean(route_score_std, alive_mask).item())
            mean_selected_route_margin += float(masked_mean(selected_route_margin, alive_mask).item())
            mean_risk_route_margin += float(masked_mean(selected_risk_route_margin, alive_mask).item())
            mean_best_selected_route_gap += float(masked_mean(best_selected_route_gap, alive_mask).item())
            mean_safe_count += float(masked_mean(routing_safe_count, alive_mask).item())
            mean_blocked_candidate_rate += float(masked_mean(blocked_candidate_rate, alive_mask).item())
            mean_all_blocked += float(masked_mean(routing_all_blocked, alive_mask).item())
            mean_feasible_candidate_count += float(masked_mean(route_feasible_count, alive_mask).item())
            mean_infeasible_candidate_rate += float(masked_mean(infeasible_candidate_rate, alive_mask).item())
            mean_planner_ref_invalid_rate += float(masked_mean(planner_ref_invalid, alive_mask).item())
            mean_center_fallback_rate += float(masked_mean(center_fallback, alive_mask).item())
            mean_selected_lateral_error += float(masked_mean(selected_lateral_error, alive_mask).item())
            mean_selected_heading_error += float(masked_mean(selected_heading_error, alive_mask).item())
            mean_selected_progress += float(masked_mean(selected_progress, alive_mask).item())
            mean_selected_center_deviation += float(masked_mean(selected_center_deviation, alive_mask).item())
            mean_selected_candidate_logprob += float(masked_mean(selected_candidate_logprobs, alive_mask).item())
            mean_router_selection_entropy += float(masked_mean(router_selection_entropy, alive_mask).item())
            mean_selected_minus_center_steer += float(masked_mean(selected_minus_center_steer, alive_mask).item())
            mean_selected_minus_center_forward += float(masked_mean(selected_minus_center_forward, alive_mask).item())
            mean_selected_speed_residual_mps += float(masked_mean(selected_speed_residual_mps, alive_mask).item())
            mean_abs_selected_speed_residual_mps += float(
                masked_mean(torch.abs(selected_speed_residual_mps), alive_mask).item()
            )
            mean_selected_target_speed_mps += float(masked_mean(selected_target_speed_mps, alive_mask).item())
            mean_selected_speed_action += float(masked_mean(selected_speed_action, alive_mask).item())
            mean_abs_selected_speed_action += float(masked_mean(torch.abs(selected_speed_action), alive_mask).item())
            mean_route_only_forward += float(
                masked_mean(env_controls[..., 0], alive_mask).item() if _uses_route_only_execution(config) else 0.0
            )
            mean_selected_raw_steer += float(masked_mean(selected_backend_actions[..., 1], alive_mask).item())
            if execution_debug is not None:
                mean_base_steer += float(masked_mean(execution_debug["base_steer"], alive_mask).item())
                mean_final_steer += float(masked_mean(execution_debug["final_steer"], alive_mask).item())
                mean_base_forward += float(masked_mean(execution_debug["base_forward"], alive_mask).item())
                mean_final_forward += float(masked_mean(execution_debug["final_forward"], alive_mask).item())
                mean_abs_final_minus_base_steer += float(
                    masked_mean(execution_debug["abs_final_minus_base_steer"], alive_mask).item()
                )
                valid_final_minus_base = execution_debug["abs_final_minus_base_steer"][alive_mask > 0.0]
                if valid_final_minus_base.numel() > 0:
                    max_abs_final_minus_base_steer = max(
                        max_abs_final_minus_base_steer,
                        float(valid_final_minus_base.max().item()),
                    )
            mean_edge_candidate_rate += float(masked_mean(edge_candidate, alive_mask).item())
            mean_router_prob_selected += float(masked_mean(router_prob_selected, alive_mask).item())
            current_speed_mps = current_state_tensor[..., 3].to(torch.float32)
            for vehicle_type, vehicle_mask in vehicle_route_masks.items():
                metric_mask = alive_mask * vehicle_mask
                vehicle_route_metric_sums[vehicle_type]["mean_selected_route_score"] += float(
                    masked_mean(routing.selected_route_score, metric_mask).item()
                )
                vehicle_route_metric_sums[vehicle_type]["mean_risk_route_score"] += float(
                    masked_mean(routing.selected_risk_route_score, metric_mask).item()
                )
                vehicle_route_metric_sums[vehicle_type]["mean_safe_candidate_count"] += float(
                    masked_mean(routing_safe_count, metric_mask).item()
                )
                vehicle_route_metric_sums[vehicle_type]["blocked_candidate_rate"] += float(
                    masked_mean(blocked_candidate_rate, metric_mask).item()
                )
                vehicle_route_metric_sums[vehicle_type]["all_blocked_rate"] += float(
                    masked_mean(routing_all_blocked, metric_mask).item()
                )
                vehicle_route_metric_sums[vehicle_type]["risk_route_margin"] += float(
                    masked_mean(selected_risk_route_margin, metric_mask).item()
                )
                vehicle_route_metric_sums[vehicle_type]["mean_selected_target_speed_mps"] += float(
                    masked_mean(selected_target_speed_mps, metric_mask).item()
                )
                vehicle_route_metric_sums[vehicle_type]["mean_speed_mps"] += float(
                    masked_mean(current_speed_mps, metric_mask).item()
                )
                valid_vehicle_speeds = current_speed_mps[metric_mask > 0.0]
                if valid_vehicle_speeds.numel() > 0:
                    vehicle_route_metric_sums[vehicle_type]["max_speed_mps"] = max(
                        vehicle_route_metric_sums[vehicle_type]["max_speed_mps"],
                        float(valid_vehicle_speeds.max().item()),
                    )
            if recurrent_enabled:
                done_agents = (terminated_tensor + truncated_tensor) > 0.0
                revived_agents = (alive_mask <= 0.0) & (next_alive_mask > 0.0)
                reset_agents = done_agents | revived_agents
                next_actor_hidden = next_actor_state[0].masked_fill(reset_agents.unsqueeze(-1), 0.0)
                next_actor_cell = next_actor_state[1].masked_fill(reset_agents.unsqueeze(-1), 0.0)
                next_actor_reset_mask = (1.0 - reset_agents.to(torch.float32)) * next_alive_mask
                next_critic_hidden, next_critic_cell = next_critic_state
                next_critic_reset_mask = torch.ones(config.num_envs, device=device)
                for env_index in reset_env_indices:
                    next_actor_hidden[env_index].zero_()
                    next_actor_cell[env_index].zero_()
                    next_critic_hidden[env_index].zero_()
                    next_critic_cell[env_index].zero_()
                    next_actor_reset_mask[env_index].zero_()
                    next_critic_reset_mask[env_index] = 0.0
                actor_state = (next_actor_hidden.detach(), next_actor_cell.detach())
                critic_state = (next_critic_hidden.detach(), next_critic_cell.detach())
                actor_reset_mask = next_actor_reset_mask.detach()
                critic_reset_mask = next_critic_reset_mask.detach()
            current_actor_obs = rollover_actor_obs
            current_critic_obs = rollover_critic_obs
            current_actor_images = rollover_actor_images
            current_critic_images = rollover_actor_images
            current_visual_features = rollover_visual_features
            current_state_tensor = rollover_state_tensor
            current_critic_motion_tensor = rollover_critic_motion_tensor
            current_planner_refs = rollover_planner_refs
            global_step = step_global_step
        buffer.compute_returns_and_advantages(gamma=config.gamma, gae_lambda=config.gae_lambda)
        batch = buffer.get_training_batch()
        episode_summary = _summarize_completed_episodes(completed_episode_rows, config.controlled_agents)
        flat_actor_obs = batch.actor_obs.reshape(-1, num_agents, actor_obs_dim)
        flat_critic_obs = batch.critic_obs.reshape(-1, num_agents, critic_obs_dim)
        flat_actions = batch.actions.reshape(-1, num_agents, config.action_dim)
        flat_old_logprobs = batch.logprobs.reshape(-1, num_agents)
        flat_selected_backend_actions = batch.selected_backend_actions.reshape(-1, num_agents, config.action_dim)
        flat_old_values = batch.values.reshape(-1, num_agents)
        flat_advantages = batch.advantages.reshape(-1, num_agents)
        flat_returns = batch.returns.reshape(-1, num_agents)
        flat_alive_mask = batch.alive_mask.reshape(-1, num_agents)
        popart_enabled = bool(getattr(model, 'popart_enabled', False))
        flat_actor_images = None if batch.actor_images is None else batch.actor_images.reshape(-1, num_agents, *batch.actor_images.shape[3:])
        flat_critic_images = None if batch.critic_images is None else batch.critic_images.reshape(-1, num_agents, *batch.critic_images.shape[3:])
        flat_visual_features = None if batch.visual_features is None else batch.visual_features.reshape(-1, num_agents, *batch.visual_features.shape[3:])
        if config.route_control_mode != "follower":
            if popart_enabled:
                model.update_value_normalizer(flat_returns, flat_alive_mask)
            flat_normalized_advantages = masked_normalize(flat_advantages, flat_alive_mask)
            if recurrent_enabled:
                for _epoch in range(config.update_epochs):
                    for recurrent_batch in buffer.iter_recurrent_minibatches(
                        sequence_length=config.recurrent_sequence_length,
                        minibatch_size=config.minibatch_size,
                        shuffle=True,
                    ):
                        for name in (
                            'actor_obs', 'critic_obs', 'actions', 'logprobs',
                            'selected_backend_actions', 'values', 'advantages', 'returns',
                            'alive_mask', 'actor_hidden', 'actor_cell', 'critic_hidden',
                            'critic_cell', 'actor_reset_mask', 'critic_reset_mask', 'time_mask',
                        ):
                            value = getattr(recurrent_batch, name)
                            setattr(recurrent_batch, name, value.to(device=device))
                        for name in ('actor_images', 'critic_images', 'visual_features'):
                            value = getattr(recurrent_batch, name)
                            if value is not None:
                                setattr(recurrent_batch, name, value.to(device=device))
                        (
                            _, new_center_logprob, entropy, newvalue, actor_mean, _, _, _
                        ) = model.get_action_and_value_sequence(
                            recurrent_batch.actor_obs,
                            recurrent_batch.critic_obs,
                            (recurrent_batch.actor_hidden, recurrent_batch.actor_cell),
                            (recurrent_batch.critic_hidden, recurrent_batch.critic_cell),
                            recurrent_batch.actor_reset_mask,
                            recurrent_batch.critic_reset_mask,
                            actor_image_obs=recurrent_batch.actor_images,
                            critic_image_obs=recurrent_batch.critic_images,
                            visual_features=recurrent_batch.visual_features,
                            action=recurrent_batch.actions,
                        )
                        mb_alive_mask = recurrent_batch.alive_mask * recurrent_batch.time_mask.unsqueeze(-1)
                        logratio = new_center_logprob - recurrent_batch.logprobs
                        ratio = logratio.exp()
                        pg_loss1 = -recurrent_batch.advantages * ratio
                        pg_loss2 = -recurrent_batch.advantages * torch.clamp(
                            ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef
                        )
                        policy_loss = masked_mean(torch.maximum(pg_loss1, pg_loss2), mb_alive_mask)
                        if popart_enabled:
                            normalized_newvalue = model.normalize_value_targets(newvalue)
                            normalized_returns = model.normalize_value_targets(recurrent_batch.returns)
                            value_loss = masked_mean(
                                (normalized_newvalue - normalized_returns) ** 2, mb_alive_mask
                            )
                        elif config.clip_vloss:
                            value_pred_clipped = recurrent_batch.values + torch.clamp(
                                newvalue - recurrent_batch.values,
                                min=-config.clip_coef,
                                max=config.clip_coef,
                            )
                            value_loss = masked_mean(
                                torch.maximum(
                                    (newvalue - recurrent_batch.returns) ** 2,
                                    (value_pred_clipped - recurrent_batch.returns) ** 2,
                                ),
                                mb_alive_mask,
                            )
                        else:
                            value_loss = masked_mean(
                                (newvalue - recurrent_batch.returns) ** 2, mb_alive_mask
                            )
                        entropy_loss = masked_mean(entropy, mb_alive_mask)
                        router_follow_loss, positive_advantage_rate, router_follow_active_ratio = compute_router_follow_loss(
                            actor_mean,
                            recurrent_batch.selected_backend_actions,
                            recurrent_batch.advantages,
                            mb_alive_mask,
                        )
                        loss = (
                            policy_loss
                            + config.vf_coef * value_loss
                            - current_ent_coef * entropy_loss
                            + float(config.lambda_router_follow) * router_follow_loss
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                        optimizer.step()
                        latest_policy_loss = float(policy_loss.item())
                        latest_value_loss = float(value_loss.item())
                        latest_entropy_loss = float(entropy_loss.item())
                        latest_router_follow_loss = float(router_follow_loss.item())
                        latest_positive_advantage_rate = float(positive_advantage_rate.item())
                        latest_router_follow_active_ratio = float(router_follow_active_ratio.item())
            total_samples = 0 if recurrent_enabled else flat_actor_obs.shape[0]
            indices = np.arange(total_samples)
            for _epoch in range(config.update_epochs):
                np.random.shuffle(indices)
                for start in range(0, total_samples, config.minibatch_size):
                    mb_idx = indices[start:start + config.minibatch_size]
                    mb_actor_obs = flat_actor_obs[mb_idx].to(device=device)
                    mb_critic_obs = flat_critic_obs[mb_idx].to(device=device)
                    mb_actor_images = None
                    mb_critic_images = None
                    mb_visual_features = None
                    if flat_actor_images is not None:
                        mb_actor_images = flat_actor_images[mb_idx].to(device=device)
                        if flat_critic_images is flat_actor_images:
                            mb_critic_images = mb_actor_images
                        elif flat_critic_images is not None:
                            mb_critic_images = flat_critic_images[mb_idx].to(device=device)
                    elif flat_critic_images is not None:
                        mb_critic_images = flat_critic_images[mb_idx].to(device=device)
                    if flat_visual_features is not None:
                        mb_visual_features = flat_visual_features[mb_idx].to(device=device)
                    mb_actions = flat_actions[mb_idx].to(device=device)
                    mb_old_logprobs = flat_old_logprobs[mb_idx].to(device=device)
                    mb_selected_backend_actions = flat_selected_backend_actions[mb_idx].to(device=device)
                    mb_old_values = flat_old_values[mb_idx].to(device=device)
                    mb_normalized_advantages = flat_normalized_advantages[mb_idx].to(device=device)
                    mb_returns = flat_returns[mb_idx].to(device=device)
                    mb_alive_mask = flat_alive_mask[mb_idx].to(device=device)
                    _, new_center_logprob, entropy, newvalue, actor_mean, _ = model.get_action_and_value(
                        mb_actor_obs,
                        mb_critic_obs,
                        actor_image_obs=mb_actor_images,
                        critic_image_obs=mb_critic_images,
                        visual_features=mb_visual_features,
                        action=mb_actions,
                    )
                    newlogprob = new_center_logprob
                    logratio = newlogprob - mb_old_logprobs
                    ratio = logratio.exp()
                    pg_loss1 = -mb_normalized_advantages * ratio
                    pg_loss2 = -mb_normalized_advantages * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
                    policy_loss = masked_mean(torch.maximum(pg_loss1, pg_loss2), mb_alive_mask)
                    if popart_enabled:
                        normalized_newvalue = model.normalize_value_targets(newvalue)
                        normalized_returns = model.normalize_value_targets(mb_returns)
                        value_loss = masked_mean((normalized_newvalue - normalized_returns) ** 2, mb_alive_mask)
                    elif config.clip_vloss:
                        value_delta = newvalue - mb_old_values
                        value_pred_clipped = mb_old_values + torch.clamp(
                            value_delta,
                            min=-config.clip_coef,
                            max=config.clip_coef,
                        )
                        value_loss_unclipped = (newvalue - mb_returns) ** 2
                        value_loss_clipped = (value_pred_clipped - mb_returns) ** 2
                        value_loss = masked_mean(torch.maximum(value_loss_unclipped, value_loss_clipped), mb_alive_mask)
                    else:
                        value_loss = masked_mean((newvalue - mb_returns) ** 2, mb_alive_mask)
                    entropy_loss = masked_mean(entropy, mb_alive_mask)
                    router_follow_loss, positive_advantage_rate, router_follow_active_ratio = compute_router_follow_loss(
                        actor_mean,
                        mb_selected_backend_actions,
                        mb_normalized_advantages,
                        mb_alive_mask,
                    )
                    loss = (
                        policy_loss
                        + config.vf_coef * value_loss
                        - current_ent_coef * entropy_loss
                        + float(config.lambda_router_follow) * router_follow_loss
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                    optimizer.step()
                    latest_policy_loss = float(policy_loss.item())
                    latest_value_loss = float(value_loss.item())
                    latest_entropy_loss = float(entropy_loss.item())
                    latest_router_follow_loss = float(router_follow_loss.item())
                    latest_positive_advantage_rate = float(positive_advantage_rate.item())
                    latest_router_follow_active_ratio = float(router_follow_active_ratio.item())
        post_update_values = (
            _recurrent_post_update_critic_values(model, batch, compute_device=device)
            if recurrent_enabled
            else _batched_critic_values(
                model,
                flat_critic_obs,
                flat_critic_images,
                flat_visual_features,
                compute_device=device,
                batch_size=config.minibatch_size,
            )
        )
        flat_post_update_values = post_update_values.reshape(-1, num_agents)
        explained_variance = _masked_explained_variance(
            flat_returns, flat_post_update_values, flat_alive_mask
        )
        update_duration_sec = max(time.perf_counter() - update_start_time, 1e-8)
        env_steps_this_update = max(global_step - update_start_global_step, 0)
        env_steps_per_sec = float(env_steps_this_update) / update_duration_sec
        should_save_checkpoint = (
            update % config.checkpoint_interval_updates == 0
            or global_step >= config.total_timesteps
        )
        checkpoint_path = ''
        if should_save_checkpoint:
            checkpoint_path = save_checkpoint(model, optimizer, global_step, config, checkpoint_dir)
        metrics_row = {
            'update': update,
            'global_step': global_step,
            'npc_reward_version': config.npc_reward_version,
            'image_encoder_variant': config.image_encoder_variant,
            'frame_stack': config.frame_stack,
            'mean_raw_env_reward': mean_raw_env_reward / config.rollout_length,
            'mean_shaped_reward': mean_shaped_reward / config.rollout_length,
            'mean_env_reward': mean_shaped_reward / config.rollout_length,
            'train_reward_mean_after_scale': mean_train_reward_after_scale / config.rollout_length,
            'mean_reward_distance': mean_reward_distance / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_speed': mean_reward_speed / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_collision_to_ego': mean_reward_collision_to_ego / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_ego_offroad': mean_reward_ego_offroad / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_ego_otherlane': mean_reward_ego_otherlane / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_npc_collision_other': mean_reward_npc_collision_other / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_npc_collision_vehicles': mean_reward_npc_collision_vehicles / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_npc_collision_external_vehicle': mean_reward_npc_collision_external_vehicle / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_npc_collision_controlled_active': mean_reward_npc_collision_controlled_active / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_npc_offroad_penalty': mean_reward_npc_offroad_penalty / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_npc_otherlane_penalty': mean_reward_npc_otherlane_penalty / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_ego_proximity': mean_reward_ego_proximity / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_ttc_risk': mean_reward_ttc_risk / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_residual_norm_penalty': mean_reward_residual_norm_penalty / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_residual_smoothness_penalty': mean_reward_residual_smoothness_penalty / max(config.rollout_length * config.num_envs, 1),
            'mean_residual_norm': mean_residual_norm / max(config.rollout_length * config.num_envs, 1),
            'mean_abs_applied_minus_ba_steer': mean_abs_applied_minus_ba_steer / max(config.rollout_length * config.num_envs, 1),
            'max_abs_applied_minus_ba_steer': max_abs_applied_minus_ba_steer,
            'mean_abs_applied_minus_ba_forward': mean_abs_applied_minus_ba_forward / max(config.rollout_length * config.num_envs, 1),
            'max_abs_applied_minus_ba_forward': max_abs_applied_minus_ba_forward,
            'mean_distance_to_ego': (
                float('nan')
                if mean_distance_to_ego_count <= 0.0
                else mean_distance_to_ego / mean_distance_to_ego_count
            ),
            'min_distance_to_ego': float('nan') if min_distance_to_ego is None else min_distance_to_ego,
            'mean_reward_interceptor_penalty': mean_reward_interceptor_penalty / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_team_collision_to_ego': mean_reward_team_collision_to_ego / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_team_ego_offroad': mean_reward_team_ego_offroad / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_team_ego_otherlane': mean_reward_team_ego_otherlane / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_team_internal_collision': mean_reward_team_internal_collision / max(config.rollout_length * config.num_envs, 1),
            'mean_selected_route_score': mean_route_score / config.rollout_length,
            'mean_selected_feasibility_uncertainty': (
                mean_selected_feasibility_uncertainty / config.rollout_length
            ),
            'mean_selected_augmented_route_score': mean_selected_augmented_route_score / config.rollout_length,
            'mean_selected_goal_progress': mean_selected_goal_progress / config.rollout_length,
            'mean_selected_heading_alignment': mean_selected_heading_alignment / config.rollout_length,
            'mean_route_score_std': mean_route_score_std / config.rollout_length,
            'mean_selected_route_margin': mean_selected_route_margin / config.rollout_length,
            'mean_risk_route_score': mean_risk_route_score / config.rollout_length,
            'mean_risk_route_margin': mean_risk_route_margin / config.rollout_length,
            'mean_best_selected_route_gap': mean_best_selected_route_gap / config.rollout_length,
            'mean_safe_candidate_count': mean_safe_count / config.rollout_length,
            'mean_blocked_candidate_rate': mean_blocked_candidate_rate / config.rollout_length,
            'all_blocked_rate': mean_all_blocked / config.rollout_length,
            'mean_feasible_candidate_count': mean_feasible_candidate_count / config.rollout_length,
            'mean_infeasible_candidate_rate': mean_infeasible_candidate_rate / config.rollout_length,
            'planner_ref_invalid_rate': mean_planner_ref_invalid_rate / config.rollout_length,
            'center_fallback_rate': mean_center_fallback_rate / config.rollout_length,
            'route_actor_obs_enabled': float(config.route_actor_obs_enabled),
            'mean_route_ref_valid_rate': mean_route_ref_valid_rate / config.rollout_length,
            'mean_abs_route_yaw_error': mean_abs_route_yaw_error / config.rollout_length,
            'mean_selected_lateral_error': mean_selected_lateral_error / config.rollout_length,
            'mean_selected_heading_error': mean_selected_heading_error / config.rollout_length,
            'mean_selected_progress': mean_selected_progress / config.rollout_length,
            'mean_selected_center_deviation': mean_selected_center_deviation / config.rollout_length,
            'mean_selected_candidate_logprob': mean_selected_candidate_logprob / config.rollout_length,
            'mean_router_selection_entropy': mean_router_selection_entropy / config.rollout_length,
            'mean_selected_minus_center_steer': mean_selected_minus_center_steer / config.rollout_length,
            'mean_selected_minus_center_forward': mean_selected_minus_center_forward / config.rollout_length,
            'mean_selected_speed_residual_mps': mean_selected_speed_residual_mps / config.rollout_length,
            'mean_abs_selected_speed_residual_mps': mean_abs_selected_speed_residual_mps / config.rollout_length,
            'mean_selected_target_speed_mps': mean_selected_target_speed_mps / config.rollout_length,
            'mean_selected_speed_action': mean_selected_speed_action / config.rollout_length,
            'mean_abs_selected_speed_action': mean_abs_selected_speed_action / config.rollout_length,
            'mean_route_only_forward': mean_route_only_forward / config.rollout_length,
            'max_selected_minus_center_steer': max_selected_minus_center_steer,
            'mean_selected_raw_steer': mean_selected_raw_steer / config.rollout_length,
            'mean_base_steer': mean_base_steer / config.rollout_length,
            'mean_final_steer': mean_final_steer / config.rollout_length,
            'mean_base_forward': mean_base_forward / config.rollout_length,
            'mean_final_forward': mean_final_forward / config.rollout_length,
            'mean_abs_final_minus_base_steer': mean_abs_final_minus_base_steer / config.rollout_length,
            'max_abs_final_minus_base_steer': max_abs_final_minus_base_steer,
            'edge_candidate_rate': mean_edge_candidate_rate / config.rollout_length,
            'mean_router_prob_selected': mean_router_prob_selected / config.rollout_length,
            'router_follow_loss': latest_router_follow_loss,
            'positive_advantage_rate': latest_positive_advantage_rate,
            'router_follow_active_ratio': latest_router_follow_active_ratio,
            'brake_guard_trigger_rate': mean_brake_guard_trigger_rate / max(config.rollout_length * config.num_envs, 1),
            'terminated_collision_count': terminated_collision_count,
            'terminated_goal_count': terminated_goal_count,
            'terminated_other_count': terminated_other_count,
            'truncated_timeout_count': truncated_timeout_count,
            'update_duration_sec': update_duration_sec,
            'env_steps_per_sec': env_steps_per_sec,
            'policy_loss': latest_policy_loss,
            'value_loss': latest_value_loss,
            'explained_variance': explained_variance,
            'entropy_loss': latest_entropy_loss,
            'valid_samples': int(batch.alive_mask.sum().item()),
            'checkpoint': checkpoint_path,
        }
        for vehicle_type, metric_sums in vehicle_route_metric_sums.items():
            for suffix, metric_sum in metric_sums.items():
                metrics_row[f'{vehicle_type}_{suffix}'] = (
                    metric_sum
                    if suffix in VEHICLE_ROUTE_METRIC_MAX_SUFFIXES
                    else metric_sum / config.rollout_length
                )
        metrics_row.update(episode_summary)
        append_metrics_row(
            metrics_path,
            metrics_header,
            metrics_row,
        )
        for episode_row in completed_episode_rows:
            append_csv_row(episode_metrics_path, episode_metrics_header, episode_row)
        if global_step >= config.total_timesteps:
            break
    for env in envs:
        env.close()


def main() -> None:
    train(parse_args())


if __name__ == '__main__':
    main()
