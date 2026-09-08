from __future__ import annotations

import argparse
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
    from cleanrl_mappo.core.candidate_generator import VectorizedCandidateGenerator, candidate_forward_distance
    from cleanrl_mappo.core.config import MAPPOConfig, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS
    from cleanrl_mappo.core.dynamics_router import DynamicsRouter
    from cleanrl_mappo.core.networks import MAPPOPolicyValueNet
    from cleanrl_mappo.core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES
    from cleanrl_mappo.integrations.macad.adapter import TJunctionAdapter
    from cleanrl_mappo.utils.checkpointing import append_csv_row, append_metrics_row, infer_run_dir_from_resume_path, prepare_run_dirs, save_checkpoint
else:
    from ..core.buffer import MAPPOBuffer, masked_mean, masked_normalize
    from ..core.candidate_generator import VectorizedCandidateGenerator, candidate_forward_distance
    from ..core.config import MAPPOConfig, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS
    from ..core.dynamics_router import DynamicsRouter
    from ..core.networks import MAPPOPolicyValueNet
    from ..core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES
    from ..integrations.macad.adapter import TJunctionAdapter
    from ..utils.checkpointing import append_csv_row, append_metrics_row, infer_run_dir_from_resume_path, prepare_run_dirs, save_checkpoint
DEFAULT_RESUME_CHECKPOINT: Optional[str] = None
AEB_CONTROL = (-1.0, 0.0)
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
    'mean_reward_interceptor_penalty',
    'mean_reward_team_collision_to_ego',
    'mean_reward_team_ego_offroad',
    'mean_reward_team_ego_otherlane',
    'mean_reward_team_internal_collision',
    'mean_selected_route_score',
    'mean_route_score_std',
    'mean_selected_route_margin',
    'mean_best_selected_route_gap',
    'mean_safe_candidate_count',
    'all_blocked_rate',
    'episodes_completed',
    'mean_episode_length',
    'short_episode_rate_le_5',
    'team_episode_return_raw_sum_mean',
    'team_episode_return_shaped_sum_mean',
    'team_episode_return_raw_mean_mean',
    'team_episode_return_shaped_mean_mean',
)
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


def _agent_metric_columns(controlled_agents: Sequence[str], suffixes: Sequence[str]) -> Tuple[str, ...]:
    return tuple(
        f'{agent_id}_{suffix}'
        for agent_id in controlled_agents
        for suffix in suffixes
    )


def build_metrics_header(controlled_agents: Sequence[str]) -> Tuple[str, ...]:
    return (
        METRICS_HEADER_PREFIX
        + _agent_metric_columns(controlled_agents, ('episode_return_raw_mean', 'episode_return_shaped_mean'))
        + METRICS_HEADER_SUFFIX
    )


def build_episode_metrics_header(controlled_agents: Sequence[str]) -> Tuple[str, ...]:
    return (
        EPISODE_METRICS_HEADER_PREFIX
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
    parser.add_argument('--actor-init-logstd', type=float, default=defaults.actor_init_logstd)
    parser.add_argument('--frame-stack', type=int, default=defaults.frame_stack_override)
    parser.add_argument('--clip-vloss', dest='clip_vloss', action='store_true')
    parser.add_argument('--no-clip-vloss', dest='clip_vloss', action='store_false')
    parser.set_defaults(clip_vloss=defaults.clip_vloss)
    parser.add_argument('--router-resample', dest='router_resample', action='store_true')
    parser.add_argument('--no-router-resample', dest='router_resample', action='store_false')
    parser.set_defaults(router_resample=defaults.router_resample)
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
    parser.add_argument('--vehicle-dynamics-source', type=str, choices=SUPPORTED_VEHICLE_DYNAMICS_SOURCES, default=defaults.vehicle_dynamics_source)
    parser.add_argument('--vehicle-dynamics-manifest', type=str, default=defaults.vehicle_dynamics_manifest)
    parser.add_argument('--resume', type=str, default=DEFAULT_RESUME_CHECKPOINT)
    args = parser.parse_args()
    resume_run_dir = infer_run_dir_from_resume_path(args.resume) if args.resume else None
    config = MAPPOConfig()
    config.env_id = args.env_id
    config.total_timesteps = args.total_timesteps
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
    config.actor_init_logstd = args.actor_init_logstd
    config.frame_stack_override = args.frame_stack
    config.clip_vloss = args.clip_vloss
    config.router_resample = args.router_resample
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
    if args.run_name:
        config.run_name = args.run_name
    elif resume_run_dir is not None:
        config.run_name = resume_run_dir.name
    else:
        active_frame_stack = int(args.frame_stack if args.frame_stack is not None else defaults.frame_stack)
        config.run_name = 'tjunction2npc_{0}_fs{1}_mappo_{2}'.format(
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
    config.vehicle_dynamics_source = args.vehicle_dynamics_source
    config.vehicle_dynamics_manifest = args.vehicle_dynamics_manifest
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


def _mask_from_obs(obs_tensor: torch.Tensor) -> torch.Tensor:
    return obs_tensor[..., -1]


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
        warnings.warn(
            (
                f'CUDA requested, but the current PyTorch build does not support '
                f'{device_name} ({device_arch}). Falling back to CPU so environment stepping can continue. '
                'Install a newer PyTorch build to train on this GPU.'
            ),
            RuntimeWarning,
        )
        return torch.device('cpu')

    return torch.device('cuda')


def _resolve_rollout_storage_device(device: torch.device) -> torch.device:
    # Keep long-lived rollout storage on CPU so GPU memory is reserved for
    # forward/backward passes instead of the entire sampled trajectory.
    return torch.device('cpu') if device.type == 'cuda' else device


def _batched_critic_values(
    model: MAPPOPolicyValueNet,
    critic_obs: torch.Tensor,
    critic_images: Optional[torch.Tensor],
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
            values[start:stop] = model.critic_values(critic_obs_mb, critic_images_mb).to(device=critic_obs.device)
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


def train(config: MAPPOConfig) -> None:
    device = _resolve_training_device(config)
    rollout_storage_device = _resolve_rollout_storage_device(device)
    set_seed(config.seed, use_cuda=(device.type == 'cuda'))
    print(f'Using device: {device}')
    print(f'Using rollout storage device: {rollout_storage_device}')
    envs = [TJunctionAdapter(config=config) for _ in range(config.num_envs)]
    current_obs_dicts = []
    current_critic_dicts = []
    current_image_dicts = []
    current_state_dicts = []
    for env in envs:
        obs_dict, meta = env.reset()
        current_obs_dicts.append(obs_dict)
        current_critic_dicts.append(meta['critic_obs'])
        current_image_dicts.append(meta.get('image_obs'))
        current_state_dicts.append(meta.get('state_dict'))
    current_actor_obs = _obs_dicts_to_tensor(current_obs_dicts, config.controlled_agents, device)
    current_critic_obs = _obs_dicts_to_tensor(current_critic_dicts, config.controlled_agents, device)
    current_actor_images = _image_dicts_to_tensor(current_image_dicts, config.controlled_agents, device)
    current_critic_images = current_actor_images
    current_state_tensor = _state_dicts_to_tensor(current_state_dicts, config.controlled_agents, device)
    actor_obs_dim = current_actor_obs.shape[-1]
    critic_obs_dim = current_critic_obs.shape[-1]
    num_agents = len(config.controlled_agents)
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
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate_at(global_step), eps=1e-5)
    generator = VectorizedCandidateGenerator(
        agent_specs=config.agent_specs(),
        num_candidates=config.num_candidates,
        horizon=config.candidate_horizon,
        dt=config.fixed_delta_seconds,
        steer_offset_span=config.steer_offset_span,
        speed_offset_span=config.speed_offset_span,
        base_target_speed=config.base_target_speed,
        low_speed_threshold=config.low_speed_threshold,
        min_lookahead_distance=config.min_lookahead_distance,
        max_lookahead_distance=config.max_lookahead_distance,
        mix_speed_start=config.mix_speed_start,
        mix_speed_full=config.mix_speed_full,
        mix_dist_start=config.mix_dist_start,
        mix_dist_full=config.mix_dist_full,
        los_guard_max=config.los_guard_max,
        device=device,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    router = DynamicsRouter(config=config, device=device)
    buffer = MAPPOBuffer(
        rollout_length=config.rollout_length,
        num_envs=config.num_envs,
        num_agents=num_agents,
        action_dim=config.action_dim,
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        device=rollout_storage_device,
        image_shape=image_shape,
        share_image_storage=(current_actor_images is current_critic_images),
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
    next_episode_id = 0
    episode_accumulators = []
    for _env_index in range(config.num_envs):
        episode_accumulators.append(_new_episode_accumulator(config.controlled_agents, next_episode_id))
        next_episode_id += 1
    for update in range(1, num_updates + 1):
        update_start_time = time.perf_counter()
        update_start_global_step = global_step
        current_learning_rate = config.learning_rate_at(global_step)
        current_ent_coef = config.entropy_coef_at(global_step)
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_learning_rate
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
        mean_reward_interceptor_penalty = 0.0
        mean_reward_team_collision_to_ego = 0.0
        mean_reward_team_ego_offroad = 0.0
        mean_reward_team_ego_otherlane = 0.0
        mean_reward_team_internal_collision = 0.0
        mean_route_score = 0.0
        mean_route_score_std = 0.0
        mean_selected_route_margin = 0.0
        mean_best_selected_route_gap = 0.0
        mean_safe_count = 0.0
        mean_all_blocked = 0.0
        episodes_completed = 0
        terminated_collision_count = 0
        terminated_goal_count = 0
        terminated_other_count = 0
        truncated_timeout_count = 0
        completed_episode_rows: List[Dict[str, Any]] = []
        for step in range(config.rollout_length):
            current_router_temperature = config.router_temperature_at(global_step)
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
                        actor_image_obs=current_actor_images,
                        critic_image_obs=current_critic_images,
                    )
                else:
                    actions, logprobs, _, values, _, _ = model.get_action_and_value(
                        current_actor_obs, current_critic_obs,
                        actor_image_obs=current_actor_images,
                        critic_image_obs=current_critic_images,
                    )
                    next_actor_state = next_critic_state = None
            candidate_batch = generator.generate(current_state_tensor, actions)
            routing = router.evaluate(candidate_batch.candidate_obs4, candidate_batch.valid_step_mask, sample=config.router_resample, temperature=current_router_temperature)
            selected_controls = generator.selected_controls(current_state_tensor, candidate_batch.candidate_waypoints, routing.selected_candidate_idx)
            selected_controls = _apply_aeb_fallback(selected_controls, routing.all_blocked)
            if update == 1 and step < 5:
                forward_distance = candidate_forward_distance(current_state_tensor, candidate_batch.candidate_waypoints)
                print(f'[debug] update={update} step={step}')
                print('macro_actions', torch.clamp(actions[0], -1.0, 1.0).tolist())
                print('router_temperature', current_router_temperature)
                print('best_idx', routing.best_candidate_idx[0].tolist())
                print('selected_idx', routing.selected_candidate_idx[0].tolist())
                print('safe_count', routing.safe_candidate_count[0].tolist())
                print('route_scores', routing.route_scores[0].tolist())
                selected_debug = generator.last_selected_control_debug or {}
                for debug_name in (
                    'target_idx',
                    'lookahead_distance',
                    'distance_to_target',
                    'los_error',
                    'yaw_error',
                    'yaw_mix',
                    'selected_steer',
                ):
                    debug_value = selected_debug.get(debug_name)
                    if debug_value is not None:
                        print(debug_name, debug_value[0].tolist())
                print('selected_controls', selected_controls[0].tolist())
                print('candidate_forward_distance', forward_distance[0].tolist())
                if candidate_batch.target_indices is not None:
                    print('target_idx_head', candidate_batch.target_indices[0, :, :, :4].tolist())
                print('candidate_end_xy', candidate_batch.candidate_waypoints[0, :, :, -1, :2].tolist())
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
            reset_env_indices = []
            next_alive_masks = []
            alive_mask = _mask_from_obs(current_actor_obs)
            for env_index, env in enumerate(envs):
                episode_accumulator = episode_accumulators[env_index]
                episode_accumulator.episode_length += 1
                env_action_dict = _controls_to_env_dict(selected_controls[env_index], config.controlled_agents)
                next_obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict, extras = env.step(env_action_dict)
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
                    rollover_obs_dicts.append(reset_obs_dict)
                    rollover_critic_dicts.append(reset_meta['critic_obs'])
                    rollover_image_dicts.append(reset_meta.get('image_obs'))
                    rollover_state_dicts.append(reset_meta.get('state_dict'))
                else:
                    rollover_obs_dicts.append(next_obs_dict)
                    rollover_critic_dicts.append(extras.critic_obs)
                    rollover_image_dicts.append(extras.image_obs)
                    rollover_state_dicts.append(extras.state_dict)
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
            with torch.no_grad():
                if recurrent_enabled:
                    next_values, _ = model.critic_values_sequence(
                        bootstrap_critic_obs.unsqueeze(0),
                        next_critic_state,
                        torch.ones(1, config.num_envs, device=device),
                        None if bootstrap_actor_images is None else bootstrap_actor_images.unsqueeze(0),
                    )
                    next_values = next_values.squeeze(0)
                else:
                    next_values = model.critic_values(bootstrap_critic_obs, bootstrap_actor_images)
            next_alive_mask = torch.as_tensor(next_alive_masks, dtype=torch.float32, device=device)
            routing_safe_count = routing.safe_candidate_count.to(torch.float32)
            routing_all_blocked = routing.all_blocked.to(torch.float32)
            route_score_std = routing.route_scores.to(torch.float32).std(dim=-1, unbiased=False)
            best_route_score = torch.gather(
                routing.route_scores.to(torch.float32),
                dim=-1,
                index=routing.best_candidate_idx.unsqueeze(-1),
            ).squeeze(-1)
            selected_route_margin = routing.selected_route_score.to(torch.float32) - float(config.tau_block)
            best_selected_route_gap = best_route_score - routing.selected_route_score.to(torch.float32)
            buffer.add(actor_obs=current_actor_obs, critic_obs=current_critic_obs, actor_images=current_actor_images, critic_images=current_critic_images, actions=actions, logprobs=logprobs, rewards=rewards_tensor, values=values, next_values=next_values, terminated=terminated_tensor, truncated=truncated_tensor, alive_mask=alive_mask, next_alive_mask=next_alive_mask, selected_route_score=routing.selected_route_score, all_blocked=routing_all_blocked, safe_candidate_count=routing_safe_count, actor_hidden=stored_actor_state[0], actor_cell=stored_actor_state[1], critic_hidden=stored_critic_state[0], critic_cell=stored_critic_state[1], actor_reset_mask=stored_actor_reset_mask, critic_reset_mask=stored_critic_reset_mask)
            mean_raw_env_reward += float(masked_mean(raw_rewards_tensor, alive_mask).item())
            mean_shaped_reward += float(masked_mean(raw_rewards_tensor, alive_mask).item())
            mean_train_reward_after_scale += float(masked_mean(rewards_tensor, alive_mask).item())
            mean_route_score += float(masked_mean(routing.selected_route_score, alive_mask).item())
            mean_route_score_std += float(masked_mean(route_score_std, alive_mask).item())
            mean_selected_route_margin += float(masked_mean(selected_route_margin, alive_mask).item())
            mean_best_selected_route_gap += float(masked_mean(best_selected_route_gap, alive_mask).item())
            mean_safe_count += float(masked_mean(routing_safe_count, alive_mask).item())
            mean_all_blocked += float(masked_mean(routing_all_blocked, alive_mask).item())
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
            current_state_tensor = rollover_state_tensor
            global_step = step_global_step
        buffer.compute_returns_and_advantages(gamma=config.gamma, gae_lambda=config.gae_lambda)
        batch = buffer.get_training_batch()
        episode_summary = _summarize_completed_episodes(completed_episode_rows, config.controlled_agents)
        flat_actor_obs = batch.actor_obs.reshape(-1, num_agents, actor_obs_dim)
        flat_critic_obs = batch.critic_obs.reshape(-1, num_agents, critic_obs_dim)
        flat_actions = batch.actions.reshape(-1, num_agents, config.action_dim)
        flat_old_logprobs = batch.logprobs.reshape(-1, num_agents)
        flat_old_values = batch.values.reshape(-1, num_agents)
        flat_advantages = batch.advantages.reshape(-1, num_agents)
        flat_returns = batch.returns.reshape(-1, num_agents)
        flat_alive_mask = batch.alive_mask.reshape(-1, num_agents)
        popart_enabled = bool(getattr(model, 'popart_enabled', False))
        if popart_enabled:
            model.update_value_normalizer(flat_returns, flat_alive_mask)
        flat_normalized_advantages = masked_normalize(flat_advantages, flat_alive_mask)
        flat_actor_images = None if batch.actor_images is None else batch.actor_images.reshape(-1, num_agents, *batch.actor_images.shape[3:])
        flat_critic_images = None if batch.critic_images is None else batch.critic_images.reshape(-1, num_agents, *batch.critic_images.shape[3:])
        if recurrent_enabled:
            for _epoch in range(config.update_epochs):
                for recurrent_batch in buffer.iter_recurrent_minibatches(
                    sequence_length=config.recurrent_sequence_length,
                    minibatch_size=config.minibatch_size,
                    shuffle=True,
                ):
                    for name in (
                        'actor_obs', 'critic_obs', 'actions', 'logprobs', 'values',
                        'advantages', 'returns', 'alive_mask', 'actor_hidden', 'actor_cell',
                        'critic_hidden', 'critic_cell', 'actor_reset_mask',
                        'critic_reset_mask', 'time_mask',
                    ):
                        value = getattr(recurrent_batch, name)
                        setattr(recurrent_batch, name, value.to(device=device))
                    for name in ('actor_images', 'critic_images'):
                        value = getattr(recurrent_batch, name)
                        if value is not None:
                            setattr(recurrent_batch, name, value.to(device=device))
                    _, newlogprob, entropy, newvalue, _, _, _, _ = model.get_action_and_value_sequence(
                        recurrent_batch.actor_obs,
                        recurrent_batch.critic_obs,
                        (recurrent_batch.actor_hidden, recurrent_batch.actor_cell),
                        (recurrent_batch.critic_hidden, recurrent_batch.critic_cell),
                        recurrent_batch.actor_reset_mask,
                        recurrent_batch.critic_reset_mask,
                        actor_image_obs=recurrent_batch.actor_images,
                        critic_image_obs=recurrent_batch.critic_images,
                        action=recurrent_batch.actions,
                    )
                    mb_alive_mask = recurrent_batch.alive_mask * recurrent_batch.time_mask.unsqueeze(-1)
                    logratio = newlogprob - recurrent_batch.logprobs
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
                    loss = policy_loss + config.vf_coef * value_loss - current_ent_coef * entropy_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                    optimizer.step()
                    latest_policy_loss = float(policy_loss.item())
                    latest_value_loss = float(value_loss.item())
                    latest_entropy_loss = float(entropy_loss.item())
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
                if flat_actor_images is not None:
                    mb_actor_images = flat_actor_images[mb_idx].to(device=device)
                    if flat_critic_images is flat_actor_images:
                        mb_critic_images = mb_actor_images
                    elif flat_critic_images is not None:
                        mb_critic_images = flat_critic_images[mb_idx].to(device=device)
                elif flat_critic_images is not None:
                    mb_critic_images = flat_critic_images[mb_idx].to(device=device)
                mb_actions = flat_actions[mb_idx].to(device=device)
                mb_old_logprobs = flat_old_logprobs[mb_idx].to(device=device)
                mb_old_values = flat_old_values[mb_idx].to(device=device)
                mb_normalized_advantages = flat_normalized_advantages[mb_idx].to(device=device)
                mb_returns = flat_returns[mb_idx].to(device=device)
                mb_alive_mask = flat_alive_mask[mb_idx].to(device=device)
                _, newlogprob, entropy, newvalue, _, _ = model.get_action_and_value(
                    mb_actor_obs,
                    mb_critic_obs,
                    actor_image_obs=mb_actor_images,
                    critic_image_obs=mb_critic_images,
                    action=mb_actions,
                )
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
                loss = policy_loss + config.vf_coef * value_loss - current_ent_coef * entropy_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                latest_policy_loss = float(policy_loss.item())
                latest_value_loss = float(value_loss.item())
                latest_entropy_loss = float(entropy_loss.item())
        post_update_values = (
            _recurrent_post_update_critic_values(model, batch, compute_device=device)
            if recurrent_enabled
            else _batched_critic_values(
                model,
                flat_critic_obs,
                flat_critic_images,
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
            'mean_reward_interceptor_penalty': mean_reward_interceptor_penalty / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_team_collision_to_ego': mean_reward_team_collision_to_ego / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_team_ego_offroad': mean_reward_team_ego_offroad / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_team_ego_otherlane': mean_reward_team_ego_otherlane / max(config.rollout_length * config.num_envs, 1),
            'mean_reward_team_internal_collision': mean_reward_team_internal_collision / max(config.rollout_length * config.num_envs, 1),
            'mean_selected_route_score': mean_route_score / config.rollout_length,
            'mean_route_score_std': mean_route_score_std / config.rollout_length,
            'mean_selected_route_margin': mean_selected_route_margin / config.rollout_length,
            'mean_best_selected_route_gap': mean_best_selected_route_gap / config.rollout_length,
            'mean_safe_candidate_count': mean_safe_count / config.rollout_length,
            'all_blocked_rate': mean_all_blocked / config.rollout_length,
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
