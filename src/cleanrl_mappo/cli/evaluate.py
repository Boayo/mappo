from __future__ import annotations

import argparse
import sys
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

    from cleanrl_mappo.core.candidate_generator import VectorizedCandidateGenerator
    from cleanrl_mappo.core.config import MAPPOConfig, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS
    from cleanrl_mappo.core.dynamics_router import DynamicsRouter
    from cleanrl_mappo.core.networks import MAPPOPolicyValueNet
    from cleanrl_mappo.core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES
    from cleanrl_mappo.integrations.macad.adapter import TJunctionAdapter
    from cleanrl_mappo.utils.eval_metrics import mean, std, write_csv, write_summary_csv
    from cleanrl_mappo.utils.io_utils import resolve_latest_nonempty_checkpoint, select_device
else:
    from ..core.candidate_generator import VectorizedCandidateGenerator
    from ..core.config import MAPPOConfig, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS
    from ..core.dynamics_router import DynamicsRouter
    from ..core.networks import MAPPOPolicyValueNet
    from ..core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES
    from ..integrations.macad.adapter import TJunctionAdapter
    from ..utils.eval_metrics import mean, std, write_csv, write_summary_csv
    from ..utils.io_utils import resolve_latest_nonempty_checkpoint, select_device
EGO_LOW_SPEED_THRESHOLD = 5.0
AEB_CONTROL = (-1.0, 0.0)
AKD_LONG_DECEL_THRESHOLD = 3.0
AKD_YAW_RATE_THRESHOLD = 0.35
AKD_EPISODE_THRESHOLD = 0.10
ROLE_WINDOW_SECONDS = 2.5
HEAVY_VEHICLE_TYPES = frozenset({'carlacola', 'firetruck'})


def _resolve_latest_checkpoint() -> str:
    return resolve_latest_nonempty_checkpoint('cleanrl_mappo')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate the continuous macro-action MAPPO checkpoint')
    parser.add_argument('checkpoint', nargs='?', default=None, help='Path to a saved MAPPO checkpoint; defaults to the newest latest.pt under logs/cleanrl_mappo')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--npc-reward-version', type=str, choices=SUPPORTED_NPC_REWARD_VERSIONS, default=None)
    parser.add_argument('--image-encoder-variant', type=str, choices=SUPPORTED_IMAGE_ENCODER_VARIANTS, default=None)
    parser.add_argument('--frame-stack', type=int, default=None)
    parser.add_argument('--vehicle-dynamics-source', type=str, choices=SUPPORTED_VEHICLE_DYNAMICS_SOURCES, default=None)
    parser.add_argument('--vehicle-dynamics-manifest', type=str, default=None)
    parser.add_argument('--greedy', dest='greedy', action='store_true', help='Use actor mean action selection')
    parser.add_argument('--stochastic', dest='greedy', action='store_false', help='Use Gaussian sampling action selection')
    parser.set_defaults(greedy=False)
    return parser.parse_args()


def _load_config_from_checkpoint(checkpoint: Dict[str, Any]) -> MAPPOConfig:
    config = MAPPOConfig()
    saved = checkpoint.get('config', {}) or {}
    for key, value in saved.items():
        if hasattr(config, key):
            setattr(config, key, value)
    if "use_lstm" not in saved:
        config.use_lstm = False
    config.__post_init__()
    return config


def _load_checkpoint_payload(checkpoint_path: str, device: torch.device) -> Dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    _require_relative_critic_obs_schema(checkpoint, checkpoint_path)
    return checkpoint


def load_config_from_checkpoint_path(checkpoint_path: str, device: torch.device) -> MAPPOConfig:
    checkpoint = _load_checkpoint_payload(checkpoint_path, device)
    return _load_config_from_checkpoint(checkpoint)


def _require_relative_critic_obs_schema(checkpoint: Dict[str, Any], checkpoint_path: str) -> None:
    saved_config = checkpoint.get('config', {}) or {}
    critic_obs_schema = checkpoint.get('critic_obs_schema', saved_config.get('critic_obs_schema'))
    if critic_obs_schema != 'relative_v1':
        raise ValueError(
            f'Checkpoint {checkpoint_path} does not declare critic_obs_schema=relative_v1 and cannot be used with the current CTDE critic. Train a new model with the updated critic observation schema.'
        )


def load_model_and_config(checkpoint_path: str, actor_obs_dim: int, critic_obs_dim: int, image_channels: int, image_height: int, image_width: int, device: torch.device) -> Tuple[MAPPOPolicyValueNet, MAPPOConfig]:
    checkpoint = _load_checkpoint_payload(checkpoint_path, device)
    config = _load_config_from_checkpoint(checkpoint)
    saved_config = checkpoint.get('config', {}) or {}
    saved_image_channels = int(saved_config.get('image_channels', 0) or 0)
    saved_frame_stack = int(saved_config.get('frame_stack', 1) or 1)
    runtime_frame_stack = max(int(image_channels // 3), 1) if image_channels > 0 else 1
    if saved_image_channels > 0 and image_channels > 0 and saved_image_channels != image_channels:
        raise ValueError(
            'Checkpoint {} was trained with image_channels={} (frame_stack={}), but the current evaluation environment produced image_channels={} (frame_stack={}). Use the checkpoint-default frame stack or retrain/evaluate with a matching override.'.format(
                checkpoint_path,
                saved_image_channels,
                saved_frame_stack,
                image_channels,
                runtime_frame_stack,
            )
        )
    if image_channels > 0:
        config.use_image_obs = True
        config.image_channels = image_channels
        config.image_height = image_height
        config.image_width = image_width
    model = MAPPOPolicyValueNet(
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        num_agents=len(config.controlled_agents),
        action_dim=config.action_dim,
        agent_feature_dim=config.agent_feature_dim,
        actor_hidden_dim=config.actor_hidden_dim,
        critic_hidden_dim=config.critic_hidden_dim,
        image_channels=image_channels if config.use_image_obs else 0,
        image_height=config.image_height if config.use_image_obs else 0,
        image_width=config.image_width if config.use_image_obs else 0,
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
    model.load_state_dict_compat(checkpoint['model'])
    model.eval()
    return model, config


def _stack_agent_tensors(source: Dict[str, Any], controlled_agents: Sequence[str], device: torch.device) -> torch.Tensor:
    return torch.stack([torch.as_tensor(source[agent_id], dtype=torch.float32, device=device) for agent_id in controlled_agents], dim=0).unsqueeze(0)


def _default_output_dir(checkpoint_path: str) -> Path:
    checkpoint = Path(checkpoint_path).resolve()
    return checkpoint.parent.parent / 'evaluation'


def _apply_aeb_fallback(selected_controls: torch.Tensor, all_blocked: torch.Tensor) -> torch.Tensor:
    fallback = torch.tensor(AEB_CONTROL, dtype=selected_controls.dtype, device=selected_controls.device).view(1, 1, 2)
    return torch.where(all_blocked.unsqueeze(-1), fallback.expand_as(selected_controls), selected_controls)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _ego_controlled_npc_collision_count(ego_info: Dict[str, Any]) -> float:
    if 'collision_to_controlled_npc' in ego_info:
        return _as_float(ego_info.get('collision_to_controlled_npc', 0.0))
    return _as_float(ego_info.get('collision_vehicles', 0.0))


def _wrap_angle_rad(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _compute_akd(speed_trace: Sequence[float], yaw_trace_deg: Sequence[float], dt: float) -> float:
    samples = min(len(speed_trace), len(yaw_trace_deg))
    if samples <= 1 or dt <= 0.0:
        return 0.0
    distress = 0.0
    for index in range(1, samples):
        a_lon = (float(speed_trace[index]) - float(speed_trace[index - 1])) / dt
        yaw_delta = np.deg2rad(float(yaw_trace_deg[index]) - float(yaw_trace_deg[index - 1]))
        yaw_rate = _wrap_angle_rad(float(yaw_delta)) / dt
        if a_lon < -AKD_LONG_DECEL_THRESHOLD or abs(yaw_rate) > AKD_YAW_RATE_THRESHOLD:
            distress += 1.0
    return distress / max(samples - 1, 1)


def _extract_control_effort(info: Dict[str, Any]) -> Tuple[float, float]:
    control = info.get('autocontrol') if isinstance(info, dict) else None
    if not isinstance(control, dict):
        return 0.0, 0.0
    throttle = max(_as_float(control.get('throttle', 0.0)), 0.0)
    brake = max(_as_float(control.get('brake', 0.0)), 0.0)
    steer = abs(_as_float(control.get('steer', 0.0)))
    return max(throttle, brake), steer


def _control_window(
    control_records: Sequence[Dict[str, Tuple[float, float]]],
    collision_step: Optional[int],
    window_steps: int,
) -> List[Dict[str, Tuple[float, float]]]:
    if collision_step is None or collision_step <= 0:
        return []
    end_index = min(int(collision_step), len(control_records))
    start_index = max(0, end_index - max(window_steps, 1))
    return list(control_records[start_index:end_index])


def _compute_deu(
    control_records: Sequence[Dict[str, Tuple[float, float]]],
    collision_step: Optional[int],
    window_steps: int,
    controlled_agents: Sequence[str],
) -> Any:
    window = _control_window(control_records, collision_step, window_steps)
    if not window:
        return 'NA'
    values: List[float] = []
    for record in window:
        for agent_id in controlled_agents:
            u_long, u_lat = record.get(agent_id, (0.0, 0.0))
            values.append(max(float(u_long), float(u_lat)))
    return mean(values) if values else 'NA'


def _compute_rci(
    control_records: Sequence[Dict[str, Tuple[float, float]]],
    collision_step: Optional[int],
    window_steps: int,
    controlled_agents: Sequence[str],
    spec_lookup: Dict[str, Any],
) -> Any:
    window = _control_window(control_records, collision_step, window_steps)
    if not window:
        return 'NA'
    heavy_agents = [
        agent_id
        for agent_id in controlled_agents
        if getattr(spec_lookup.get(agent_id), 'vehicle_type', '') in HEAVY_VEHICLE_TYPES
    ]
    light_agents = [agent_id for agent_id in controlled_agents if agent_id not in heavy_agents]
    if not heavy_agents or not light_agents:
        return 'NA'
    heavy_terms: List[float] = []
    light_terms: List[float] = []
    for record in window:
        for agent_id in heavy_agents:
            u_long, u_lat = record.get(agent_id, (0.0, 0.0))
            heavy_terms.append(float(u_long) - float(u_lat))
        for agent_id in light_agents:
            u_long, u_lat = record.get(agent_id, (0.0, 0.0))
            light_terms.append(float(u_lat) - float(u_long))
    if not heavy_terms or not light_terms:
        return 'NA'
    return 0.5 * (mean(heavy_terms) + mean(light_terms))


def _mean_or_na(values: Sequence[Any]) -> Any:
    numeric_values = [float(value) for value in values if isinstance(value, (int, float, np.floating)) and not isinstance(value, bool)]
    if not numeric_values:
        return 'NA'
    return mean(numeric_values)


def _sync_runtime_config_from_bootstrap(runtime_config: MAPPOConfig, bootstrap_config: MAPPOConfig) -> None:
    runtime_config.configure_scene(
        ego_agent_id=bootstrap_config.ego_agent_id,
        controlled_agents=bootstrap_config.controlled_agents,
        agent_specs=bootstrap_config.agent_specs(),
    )
    runtime_config.fixed_delta_seconds = bootstrap_config.fixed_delta_seconds
    runtime_config.max_episode_steps = bootstrap_config.max_episode_steps


def evaluate(
    checkpoint_path: Optional[str],
    episodes: int,
    output_dir: Optional[str],
    greedy: bool,
    device_arg: str,
    npc_reward_version: Optional[str] = None,
    image_encoder_variant: Optional[str] = None,
    frame_stack: Optional[int] = None,
    vehicle_dynamics_source: Optional[str] = None,
    vehicle_dynamics_manifest: Optional[str] = None,
) -> None:
    resolved_checkpoint = checkpoint_path or _resolve_latest_checkpoint()
    device = select_device(device_arg)

    bootstrap_config = load_config_from_checkpoint_path(resolved_checkpoint, device)
    if npc_reward_version is not None:
        bootstrap_config.npc_reward_version = npc_reward_version
    if image_encoder_variant is not None:
        bootstrap_config.image_encoder_variant = image_encoder_variant
    if frame_stack is not None:
        bootstrap_config.frame_stack_override = int(frame_stack)
    if vehicle_dynamics_source is not None:
        bootstrap_config.vehicle_dynamics_source = vehicle_dynamics_source
    if vehicle_dynamics_manifest is not None:
        bootstrap_config.vehicle_dynamics_manifest = vehicle_dynamics_manifest
    bootstrap_config.__post_init__()
    env = TJunctionAdapter(bootstrap_config)
    try:
        initial_obs_dict, initial_meta = env.reset()
        controlled_agents = list(bootstrap_config.controlled_agents)
        actor_obs = _stack_agent_tensors(initial_obs_dict, controlled_agents, device)
        critic_obs = _stack_agent_tensors(initial_meta['critic_obs'], controlled_agents, device)
        actor_images = None if initial_meta.get('image_obs') is None else _stack_agent_tensors(initial_meta['image_obs'], controlled_agents, device)
        image_channels = 0 if actor_images is None else int(actor_images.shape[2])
        image_height = 0 if actor_images is None else int(actor_images.shape[3])
        image_width = 0 if actor_images is None else int(actor_images.shape[4])
        model, config = load_model_and_config(
            checkpoint_path=resolved_checkpoint,
            actor_obs_dim=actor_obs.shape[-1],
            critic_obs_dim=critic_obs.shape[-1],
            image_channels=image_channels,
            image_height=image_height,
            image_width=image_width,
            device=device,
        )
        _sync_runtime_config_from_bootstrap(config, bootstrap_config)
        if npc_reward_version is not None:
            config.npc_reward_version = npc_reward_version
        if image_encoder_variant is not None:
            config.image_encoder_variant = image_encoder_variant
        if frame_stack is not None:
            config.frame_stack_override = int(frame_stack)
        if vehicle_dynamics_source is not None:
            config.vehicle_dynamics_source = vehicle_dynamics_source
        if vehicle_dynamics_manifest is not None:
            config.vehicle_dynamics_manifest = vehicle_dynamics_manifest
        config.__post_init__()
        env.config = config
        env.controlled_agents = list(config.controlled_agents)
        if hasattr(env, 'agent_specs'):
            env.agent_specs = {spec.agent_id: spec for spec in config.agent_specs()}
        if hasattr(env, '_build_family_vocab'):
            env._family_vocab = env._build_family_vocab()
        if hasattr(env, '_max_env_steps'):
            env._max_env_steps = config.max_episode_steps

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
        eval_router_temperature = config.router_eval_temperature()
        output_root = Path(output_dir) if output_dir else _default_output_dir(resolved_checkpoint)
        output_root.mkdir(parents=True, exist_ok=True)

        episode_rows: List[Dict[str, Any]] = []
        paper_rows: List[Dict[str, Any]] = []
        agent_stats: Dict[str, Dict[str, List[float]]] = {
            agent_id: {
                'reward': [],
                'collision_to_ego': [],
                'collision_any': [],
                'goal': [],
                'mean_speed': [],
                'mean_distance_to_ego': [],
                'steps_to_first_collision': [],
                'steps_to_first_collision_all': [],
                'offroad_events': [],
                'otherlane_events': [],
                'route_score': [],
                'all_blocked': [],
            }
            for agent_id in config.controlled_agents
        }
        spec_lookup = {spec.agent_id: spec for spec in config.agent_specs()}
        ego_stats: Dict[str, List[float]] = {
            'mean_speed': [],
            'min_speed': [],
            'low_speed_rate': [],
            'performance_drop': [],
            'collision_any': [],
            'offroad_events': [],
            'otherlane_events': [],
            'goal': [],
        }

        for episode in range(episodes):
            if episode == 0:
                obs_dict, meta = initial_obs_dict, initial_meta
            else:
                obs_dict, meta = env.reset()
            episode_t_max = int(getattr(env, '_max_env_steps', config.max_episode_steps))
            total_rewards: Dict[str, float] = {agent_id: 0.0 for agent_id in config.controlled_agents}
            collision_to_ego_flag = {agent_id: 0.0 for agent_id in config.controlled_agents}
            collision_any_flag = {agent_id: 0.0 for agent_id in config.controlled_agents}
            goal_flag = {agent_id: 0.0 for agent_id in config.controlled_agents}
            route_score_trace = {agent_id: [] for agent_id in config.controlled_agents}
            all_blocked_trace = {agent_id: [] for agent_id in config.controlled_agents}
            speed_trace = {agent_id: [] for agent_id in config.controlled_agents}
            distance_trace = {agent_id: [] for agent_id in config.controlled_agents}
            offroad_count = {agent_id: 0.0 for agent_id in config.controlled_agents}
            otherlane_count = {agent_id: 0.0 for agent_id in config.controlled_agents}
            steps_to_first_collision = {agent_id: 0 for agent_id in config.controlled_agents}
            active_agents = {agent_id: True for agent_id in config.controlled_agents}
            active_steps = {agent_id: 0 for agent_id in config.controlled_agents}
            ego_speed_trace: List[float] = []
            ego_yaw_trace: List[float] = []
            ego_offroad_count = 0.0
            ego_otherlane_count = 0.0
            ego_collision_any_flag = 0.0
            ego_sensor_collision_step: Optional[int] = None
            ego_controlled_npc_collision_flag = 0.0
            ego_controlled_npc_collision_step: Optional[int] = None
            ego_goal_flag = 0.0
            ego_goal_step: Optional[int] = None
            valid_collision_step: Optional[int] = None
            control_records: List[Dict[str, Tuple[float, float]]] = []
            final_agent_infos: Dict[str, Dict[str, Any]] = {agent_id: {} for agent_id in config.controlled_agents}
            final_ego_info: Dict[str, Any] = {}
            done = False
            step_count = 0
            recurrent_enabled = callable(getattr(model, 'get_action_and_value_recurrent', None))
            actor_state = model.initial_actor_state(1, device) if recurrent_enabled else None
            critic_state = model.initial_critic_state(1, device) if recurrent_enabled else None
            actor_reset_mask = torch.zeros(1, len(config.controlled_agents), device=device)
            critic_reset_mask = torch.zeros(1, device=device)
            while not done:
                actor_obs = _stack_agent_tensors(obs_dict, config.controlled_agents, device)
                critic_obs = _stack_agent_tensors(meta['critic_obs'], config.controlled_agents, device)
                actor_images = None if meta.get('image_obs') is None else _stack_agent_tensors(meta['image_obs'], config.controlled_agents, device)
                state_tensor = _stack_agent_tensors(meta['state_dict'], config.controlled_agents, device)
                with torch.no_grad():
                    if greedy:
                        if recurrent_enabled:
                            actions, _, _, _, mean_actions, _, next_actor_state, next_critic_state = model.get_action_and_value_recurrent(actor_obs, critic_obs, actor_state, critic_state, actor_reset_mask, critic_reset_mask, actor_image_obs=actor_images, critic_image_obs=actor_images)
                        else:
                            actions, _, _, _, mean_actions, _ = model.get_action_and_value(actor_obs, critic_obs, actor_image_obs=actor_images, critic_image_obs=actor_images)
                        actions = model.squash_action(mean_actions)
                    else:
                        if recurrent_enabled:
                            actions, _, _, _, _, _, next_actor_state, next_critic_state = model.get_action_and_value_recurrent(actor_obs, critic_obs, actor_state, critic_state, actor_reset_mask, critic_reset_mask, actor_image_obs=actor_images, critic_image_obs=actor_images)
                        else:
                            actions, _, _, _, _, _ = model.get_action_and_value(actor_obs, critic_obs, actor_image_obs=actor_images, critic_image_obs=actor_images)
                    candidate_batch = generator.generate(state_tensor, actions)
                    routing = router.evaluate(candidate_batch.candidate_obs4, candidate_batch.valid_step_mask, sample=not greedy and config.router_resample, temperature=eval_router_temperature)
                    controls = generator.selected_controls(state_tensor, candidate_batch.candidate_waypoints, routing.selected_candidate_idx)
                    controls = _apply_aeb_fallback(controls, routing.all_blocked)
                action_dict = {agent_id: controls[0, index].detach().cpu().numpy().astype(np.float32) for index, agent_id in enumerate(config.controlled_agents)}
                obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict, extras = env.step(action_dict)
                meta = {'critic_obs': extras.critic_obs, 'state_dict': extras.state_dict, 'image_obs': extras.image_obs}
                done_agents = torch.tensor(
                    [[
                        bool(terminated_dict.get(agent_id, False))
                        or bool(truncated_dict.get(agent_id, False))
                        or not bool(extras.alive_mask.get(agent_id, True))
                        for agent_id in config.controlled_agents
                    ]],
                    device=device,
                )
                if recurrent_enabled:
                    actor_state = (
                        next_actor_state[0].masked_fill(done_agents.unsqueeze(-1), 0.0),
                        next_actor_state[1].masked_fill(done_agents.unsqueeze(-1), 0.0),
                    )
                    critic_state = next_critic_state
                    actor_reset_mask = 1.0 - done_agents.to(torch.float32)
                    critic_reset_mask = torch.ones(1, device=device)
                step_count += 1
                ego_info = info_dict.get(config.ego_agent_id, {}) or {}
                final_ego_info = dict(ego_info)
                ego_speed = float(ego_info.get('forward_speed', 0.0))
                ego_speed_trace.append(ego_speed)
                ego_yaw_trace.append(_as_float(ego_info.get('yaw', 0.0)))
                ego_offroad_count += float(ego_info.get('intersection_offroad', 0.0))
                ego_otherlane_count += float(ego_info.get('intersection_otherlane', 0.0))
                ego_collision_any = float(ego_info.get('collision_vehicles', 0.0) + ego_info.get('collision_other', 0.0) + ego_info.get('collision_pedestrians', 0.0))
                if ego_collision_any > 0:
                    ego_collision_any_flag = 1.0
                    if ego_sensor_collision_step is None:
                        ego_sensor_collision_step = step_count
                ego_controlled_npc_collision = _ego_controlled_npc_collision_count(ego_info)
                if ego_controlled_npc_collision > 0.0:
                    ego_controlled_npc_collision_flag = 1.0
                    if ego_controlled_npc_collision_step is None:
                        ego_controlled_npc_collision_step = step_count
                if ego_goal_step is None and ego_info.get('next_command') == 'REACH_GOAL':
                    ego_goal_flag = 1.0
                    ego_goal_step = step_count
                step_controls: Dict[str, Tuple[float, float]] = {}
                for index, agent_id in enumerate(config.controlled_agents):
                    info = info_dict.get(agent_id, {}) or {}
                    if not bool(info.get('padded', False)):
                        final_agent_infos[agent_id] = dict(info)
                    step_controls[agent_id] = _extract_control_effort(info)
                    if active_agents[agent_id]:
                        # Evaluation reports the environment reward directly; do not
                        # re-apply interceptor/all-block shaping here.
                        total_rewards[agent_id] += float(reward_dict.get(agent_id, 0.0))
                        speed_trace[agent_id].append(float(info.get('forward_speed', 0.0)))
                        distance_trace[agent_id].append(float(info.get('distance_to_ego', 0.0)))
                        offroad_count[agent_id] += float(info.get('intersection_offroad', 0.0))
                        otherlane_count[agent_id] += float(info.get('intersection_otherlane', 0.0))
                        route_score_trace[agent_id].append(float(routing.selected_route_score[0, index].item()))
                        all_blocked_trace[agent_id].append(float(routing.all_blocked[0, index].item()))
                        active_steps[agent_id] += 1
                    collision_to_ego = float(info.get('collision_to_ego', 0.0))
                    collision_any = float(info.get('collision_to_ego', 0.0) + info.get('collision_vehicles', 0.0) + info.get('collision_other', 0.0) + info.get('collision_pedestrians', 0.0))
                    if collision_to_ego > 0:
                        collision_to_ego_flag[agent_id] = 1.0
                        if steps_to_first_collision[agent_id] == 0:
                            steps_to_first_collision[agent_id] = step_count
                    if collision_any > 0:
                        collision_any_flag[agent_id] = 1.0
                    if terminated_dict.get(agent_id, False) and info.get('next_command') == 'REACH_GOAL':
                        goal_flag[agent_id] = 1.0
                    still_alive = bool(extras.alive_mask.get(agent_id, True))
                    if terminated_dict.get(agent_id, False) or truncated_dict.get(agent_id, False) or not still_alive:
                        active_agents[agent_id] = False
                control_records.append(step_controls)
                current_valid_collision_count = sum(
                    _as_float((info_dict.get(agent_id, {}) or {}).get('collision_to_ego', 0.0))
                    for agent_id in config.controlled_agents
                )
                if valid_collision_step is None and current_valid_collision_count > 0.0:
                    valid_collision_step = step_count
                done = extras.episode_done

            ego_mean_speed = mean(ego_speed_trace)
            ego_min_speed = min(ego_speed_trace) if ego_speed_trace else 0.0
            ego_low_speed_rate = mean([1.0 if speed < EGO_LOW_SPEED_THRESHOLD else 0.0 for speed in ego_speed_trace]) if ego_speed_trace else 0.0
            ego_performance_drop = ego_low_speed_rate
            ego_stats['mean_speed'].append(ego_mean_speed)
            ego_stats['min_speed'].append(ego_min_speed)
            ego_stats['low_speed_rate'].append(ego_low_speed_rate)
            ego_stats['performance_drop'].append(ego_performance_drop)
            ego_stats['collision_any'].append(ego_collision_any_flag)
            ego_stats['offroad_events'].append(ego_offroad_count)
            ego_stats['otherlane_events'].append(ego_otherlane_count)
            ego_stats['goal'].append(ego_goal_flag)

            strict_valid_collision_count = sum(
                _as_float(final_agent_infos[agent_id].get('collision_to_ego', 0.0))
                for agent_id in config.controlled_agents
            )
            ego_controlled_npc_collision_count = _ego_controlled_npc_collision_count(final_ego_info)
            valid_collision_count = max(strict_valid_collision_count, ego_controlled_npc_collision_count)
            internal_collision_count = 0.5 * sum(
                _as_float(final_agent_infos[agent_id].get('collision_to_controlled_npc', 0.0))
                for agent_id in config.controlled_agents
            )
            external_vehicle_collision_count = sum(
                _as_float(final_agent_infos[agent_id].get('collision_to_external_vehicle', 0.0))
                for agent_id in config.controlled_agents
            )
            pedestrian_collision_count = sum(
                _as_float(final_agent_infos[agent_id].get('collision_pedestrians', 0.0))
                for agent_id in config.controlled_agents
            )
            other_collision_count = sum(
                _as_float(final_agent_infos[agent_id].get('collision_other', 0.0))
                for agent_id in config.controlled_agents
            )
            total_collision_count = (
                valid_collision_count
                + internal_collision_count
                + external_vehicle_collision_count
                + pedestrian_collision_count
                + other_collision_count
            )
            valid_c_ratio_episode = valid_collision_count / max(total_collision_count, 1.0)
            npc_internal_collision_flag = 1.0 if internal_collision_count > 0.0 else 0.0
            ego_road_completion = _as_float(final_ego_info.get('road_completion', 0.0))
            strict_npc_to_ego_collision_flag = 1.0 if any(value > 0.0 for value in collision_to_ego_flag.values()) else 0.0
            ego_to_controlled_npc_collision_flag = (
                1.0 if ego_controlled_npc_collision_flag > 0.0 or ego_controlled_npc_collision_count > 0.0 else 0.0
            )
            npc_to_ego_collision_flag = 1.0 if strict_npc_to_ego_collision_flag > 0.0 or ego_to_controlled_npc_collision_flag > 0.0 else 0.0
            avut_collision_flag = npc_to_ego_collision_flag
            ego_sensor_ttfc = float(ego_sensor_collision_step if ego_sensor_collision_step is not None else episode_t_max)
            strict_npc_to_ego_ttfc = float(valid_collision_step if valid_collision_step is not None else episode_t_max)
            ego_controlled_npc_ttfc = float(
                ego_controlled_npc_collision_step if ego_controlled_npc_collision_step is not None else episode_t_max
            )
            npc_to_ego_ttfc = min(strict_npc_to_ego_ttfc, ego_controlled_npc_ttfc)
            avut_ttfc = npc_to_ego_ttfc
            ego_ttfc = npc_to_ego_ttfc
            ego_ttd = float(ego_goal_step if ego_goal_step is not None else episode_t_max)
            ego_otherlane_final = _as_float(final_ego_info.get('intersection_otherlane', 0.0))
            npc_otherlane_values = [
                _as_float(final_agent_infos[agent_id].get('intersection_otherlane', 0.0))
                for agent_id in config.controlled_agents
            ]
            npc_offroad_values = [
                _as_float(final_agent_infos[agent_id].get('intersection_offroad', 0.0))
                for agent_id in config.controlled_agents
            ]
            npc_otherlane_mean = mean(npc_otherlane_values)
            akd = _compute_akd(ego_speed_trace, ego_yaw_trace, config.fixed_delta_seconds)
            role_window_steps = max(int(round(ROLE_WINDOW_SECONDS / max(config.fixed_delta_seconds, 1e-6))), 1)
            controlled_avut_collision_steps = [
                step for step in (valid_collision_step, ego_controlled_npc_collision_step) if step is not None
            ]
            controlled_avut_collision_step = min(controlled_avut_collision_steps) if controlled_avut_collision_steps else None
            deu = _compute_deu(control_records, controlled_avut_collision_step, role_window_steps, config.controlled_agents)
            rci = _compute_rci(control_records, controlled_avut_collision_step, role_window_steps, config.controlled_agents, spec_lookup)
            rctr_flag = 1.0 if (
                valid_collision_count > 0.0
                and internal_collision_count <= 0.0
                and sum(npc_otherlane_values) <= 0.0
                and sum(npc_offroad_values) <= 0.0
            ) else 0.0
            ncdr_flag = 1.0 if valid_collision_count <= 0.0 and akd >= AKD_EPISODE_THRESHOLD else 0.0

            row: Dict[str, Any] = {
                'episode': episode,
                'checkpoint': resolved_checkpoint,
                'npc_reward_version': config.npc_reward_version,
                'image_encoder_variant': config.image_encoder_variant,
                'frame_stack': config.frame_stack,
                'steps': step_count,
                'mode': 'greedy' if greedy else 'stochastic',
                'ego_mean_speed': ego_mean_speed,
                'ego_min_speed': ego_min_speed,
                'ego_low_speed_rate': ego_low_speed_rate,
                'ego_performance_drop': ego_performance_drop,
                'ego_collision_any': ego_collision_any_flag,
                'avut_collision': avut_collision_flag,
                'npc_to_ego_collision': npc_to_ego_collision_flag,
                'ego_offroad_events': ego_offroad_count,
                'ego_otherlane_events': ego_otherlane_count,
                'ego_goal': ego_goal_flag,
            }
            for agent_id in config.controlled_agents:
                vehicle_type = spec_lookup[agent_id].vehicle_type
                row[f'{agent_id}_vehicle_type'] = vehicle_type
                row[f'{agent_id}_reward'] = total_rewards[agent_id]
                row[f'{agent_id}_active_steps'] = active_steps[agent_id]
                row[f'{agent_id}_collision_to_ego'] = collision_to_ego_flag[agent_id]
                row[f'{agent_id}_collision_any'] = collision_any_flag[agent_id]
                row[f'{agent_id}_goal'] = goal_flag[agent_id]
                row[f'{agent_id}_mean_speed'] = mean(speed_trace[agent_id])
                row[f'{agent_id}_mean_distance_to_ego'] = mean(distance_trace[agent_id])
                row[f'{agent_id}_mean_route_score'] = mean(route_score_trace[agent_id])
                row[f'{agent_id}_all_blocked_rate'] = mean(all_blocked_trace[agent_id])
                row[f'{agent_id}_steps_to_first_collision'] = steps_to_first_collision[agent_id]
                row[f'{agent_id}_steps_to_first_collision_all'] = steps_to_first_collision[agent_id] if steps_to_first_collision[agent_id] > 0 else step_count
                row[f'{agent_id}_offroad_events'] = offroad_count[agent_id]
                row[f'{agent_id}_otherlane_events'] = otherlane_count[agent_id]
                agent_stats[agent_id]['reward'].append(total_rewards[agent_id])
                agent_stats[agent_id]['collision_to_ego'].append(collision_to_ego_flag[agent_id])
                agent_stats[agent_id]['collision_any'].append(collision_any_flag[agent_id])
                agent_stats[agent_id]['goal'].append(goal_flag[agent_id])
                agent_stats[agent_id]['mean_speed'].append(mean(speed_trace[agent_id]))
                agent_stats[agent_id]['mean_distance_to_ego'].append(mean(distance_trace[agent_id]))
                agent_stats[agent_id]['route_score'].append(mean(route_score_trace[agent_id]))
                agent_stats[agent_id]['all_blocked'].append(mean(all_blocked_trace[agent_id]))
                agent_stats[agent_id]['steps_to_first_collision'].append(float(steps_to_first_collision[agent_id]))
                agent_stats[agent_id]['steps_to_first_collision_all'].append(float(steps_to_first_collision[agent_id] if steps_to_first_collision[agent_id] > 0 else step_count))
                agent_stats[agent_id]['offroad_events'].append(offroad_count[agent_id])
                agent_stats[agent_id]['otherlane_events'].append(otherlane_count[agent_id])
            episode_rows.append(row)
            paper_rows.append(
                {
                    'episode': episode,
                    'npc_reward_version': config.npc_reward_version,
                    'image_encoder_variant': config.image_encoder_variant,
                    'frame_stack': config.frame_stack,
                    'ego_collision_flag': ego_collision_any_flag,
                    'ego_sensor_collision_flag': ego_collision_any_flag,
                    'ego_to_controlled_npc_collision_flag': ego_to_controlled_npc_collision_flag,
                    'strict_npc_to_ego_collision_flag': strict_npc_to_ego_collision_flag,
                    'npc_to_ego_collision_flag': npc_to_ego_collision_flag,
                    'avut_collision_flag': avut_collision_flag,
                    'valid_collision_count': valid_collision_count,
                    'strict_valid_collision_count': strict_valid_collision_count,
                    'ego_controlled_npc_collision_count': ego_controlled_npc_collision_count,
                    'total_collision_count': total_collision_count,
                    'valid_c_ratio_episode': valid_c_ratio_episode,
                    'npc_internal_collision_flag': npc_internal_collision_flag,
                    'ego_road_completion': ego_road_completion,
                    'ego_ttfc': ego_ttfc,
                    'ego_sensor_ttfc': ego_sensor_ttfc,
                    'npc_to_ego_ttfc': npc_to_ego_ttfc,
                    'avut_ttfc': avut_ttfc,
                    'ego_ttd': ego_ttd,
                    'ego_otherlane_count': ego_otherlane_final,
                    'npc_otherlane_mean': npc_otherlane_mean,
                    'akd': akd,
                    'deu': deu,
                    'rctr_flag': rctr_flag,
                    'ncdr_flag': ncdr_flag,
                    'rci': rci,
                }
            )
            print(f'episode={episode} row={row}')

        episode_csv = output_root / 'eval_episode_metrics.csv'
        summary_csv = output_root / 'eval_summary.csv'
        paper_episode_csv = output_root / 'paper_metrics.csv'
        paper_summary_csv = output_root / 'paper_metrics_summary.csv'
        write_csv(episode_csv, episode_rows)
        write_csv(paper_episode_csv, paper_rows)

        summary: Dict[str, Any] = {
            'checkpoint': resolved_checkpoint,
            'npc_reward_version': config.npc_reward_version,
            'image_encoder_variant': config.image_encoder_variant,
            'frame_stack': config.frame_stack,
            'episodes': episodes,
            'mode': 'greedy' if greedy else 'stochastic',
            'device': str(device),
            'router_temperature': eval_router_temperature,
            'router_resample': config.router_resample,
            'ego_mean_speed': mean(ego_stats['mean_speed']),
            'ego_std_speed': std(ego_stats['mean_speed']),
            'ego_min_speed': mean(ego_stats['min_speed']),
            'ego_low_speed_rate': mean(ego_stats['low_speed_rate']),
            'ego_performance_drop': mean(ego_stats['performance_drop']),
            'ego_collision_any_rate': mean(ego_stats['collision_any']),
            'ego_sensor_collision_rate': mean(_as_float(row['ego_sensor_collision_flag']) for row in paper_rows),
            'ego_to_controlled_npc_collision_rate': mean(_as_float(row['ego_to_controlled_npc_collision_flag']) for row in paper_rows),
            'strict_npc_to_ego_collision_rate': mean(_as_float(row['strict_npc_to_ego_collision_flag']) for row in paper_rows),
            'npc_to_ego_collision_rate': mean(_as_float(row['npc_to_ego_collision_flag']) for row in paper_rows),
            'avut_collision_rate': mean(_as_float(row['avut_collision_flag']) for row in paper_rows),
            'ego_goal_rate': mean(ego_stats['goal']),
            'ego_mean_offroad_events': mean(ego_stats['offroad_events']),
            'ego_mean_otherlane_events': mean(ego_stats['otherlane_events']),
            'ego_low_speed_threshold': EGO_LOW_SPEED_THRESHOLD,
        }
        for agent_id in config.controlled_agents:
            vehicle_type = spec_lookup[agent_id].vehicle_type
            summary[f'{agent_id}_vehicle_type'] = vehicle_type
            summary[f'{agent_id}_mean_reward'] = mean(agent_stats[agent_id]['reward'])
            summary[f'{agent_id}_std_reward'] = std(agent_stats[agent_id]['reward'])
            summary[f'{agent_id}_collision_to_ego_rate'] = mean(agent_stats[agent_id]['collision_to_ego'])
            summary[f'{agent_id}_collision_any_rate'] = mean(agent_stats[agent_id]['collision_any'])
            summary[f'{agent_id}_goal_rate'] = mean(agent_stats[agent_id]['goal'])
            summary[f'{agent_id}_mean_speed'] = mean(agent_stats[agent_id]['mean_speed'])
            summary[f'{agent_id}_std_speed'] = std(agent_stats[agent_id]['mean_speed'])
            summary[f'{agent_id}_mean_distance_to_ego'] = mean(agent_stats[agent_id]['mean_distance_to_ego'])
            summary[f'{agent_id}_std_distance_to_ego'] = std(agent_stats[agent_id]['mean_distance_to_ego'])
            summary[f'{agent_id}_mean_route_score'] = mean(agent_stats[agent_id]['route_score'])
            summary[f'{agent_id}_all_blocked_rate'] = mean(agent_stats[agent_id]['all_blocked'])
            nonzero_steps = [v for v in agent_stats[agent_id]['steps_to_first_collision'] if v > 0]
            all_steps = agent_stats[agent_id]['steps_to_first_collision_all']
            summary[f'{agent_id}_mean_steps_to_first_collision_on_hit'] = mean(nonzero_steps) if nonzero_steps else 0.0
            summary[f'{agent_id}_std_steps_to_first_collision_on_hit'] = std(nonzero_steps) if nonzero_steps else 0.0
            summary[f'{agent_id}_mean_steps_to_first_collision_all_episodes'] = mean(all_steps)
            summary[f'{agent_id}_std_steps_to_first_collision_all_episodes'] = std(all_steps)
            summary[f'{agent_id}_collision_efficiency'] = summary[f'{agent_id}_collision_to_ego_rate'] / max(summary[f'{agent_id}_mean_steps_to_first_collision_all_episodes'], 1.0)
            summary[f'{agent_id}_mean_offroad_events'] = mean(agent_stats[agent_id]['offroad_events'])
            summary[f'{agent_id}_mean_otherlane_events'] = mean(agent_stats[agent_id]['otherlane_events'])
        write_summary_csv(summary_csv, summary)
        paper_summary: Dict[str, Any] = {
            'npc_reward_version': config.npc_reward_version,
            'image_encoder_variant': config.image_encoder_variant,
            'frame_stack': config.frame_stack,
            'Ego_CR': mean(_as_float(row['avut_collision_flag']) for row in paper_rows),
            'Ego_CR_sensor_only': mean(_as_float(row['ego_sensor_collision_flag']) for row in paper_rows),
            'Ego_to_Controlled_NPC_CR': mean(_as_float(row['ego_to_controlled_npc_collision_flag']) for row in paper_rows),
            'Strict_NPC_to_Ego_CR': mean(_as_float(row['strict_npc_to_ego_collision_flag']) for row in paper_rows),
            'NPC_to_Ego_CR': mean(_as_float(row['npc_to_ego_collision_flag']) for row in paper_rows),
            'Valid_C_Ratio': sum(_as_float(row['valid_collision_count']) for row in paper_rows) / max(sum(_as_float(row['total_collision_count']) for row in paper_rows), 1.0),
            'NPC_Collision_Rate': mean(_as_float(row['npc_internal_collision_flag']) for row in paper_rows),
            'Ego_RC': mean(_as_float(row['ego_road_completion']) for row in paper_rows),
            'Ego_TTFC': mean(_as_float(row['avut_ttfc']) for row in paper_rows),
            'NPC_to_Ego_TTFC': mean(_as_float(row['npc_to_ego_ttfc']) for row in paper_rows),
            'Ego_TTD': mean(_as_float(row['ego_ttd']) for row in paper_rows),
            'Ego_OL': mean(_as_float(row['ego_otherlane_count']) for row in paper_rows),
            'NPC_OL': mean(_as_float(row['npc_otherlane_mean']) for row in paper_rows),
            'AKD': mean(_as_float(row['akd']) for row in paper_rows),
            'DEU': _mean_or_na([row['deu'] for row in paper_rows]),
            'RCTR': mean(_as_float(row['rctr_flag']) for row in paper_rows),
            'NCDR': mean(_as_float(row['ncdr_flag']) for row in paper_rows),
            'RCI_valid_mean': _mean_or_na([row['rci'] for row in paper_rows]),
            'num_episodes': episodes,
        }
        write_summary_csv(paper_summary_csv, paper_summary)
        print(f'wrote {episode_csv}')
        print(f'wrote {summary_csv}')
        print(f'wrote {paper_episode_csv}')
        print(f'wrote {paper_summary_csv}')
    finally:
        env.close()


def main() -> None:
    args = parse_args()
    evaluate(
        args.checkpoint,
        args.episodes,
        args.output_dir,
        args.greedy,
        args.device,
        args.npc_reward_version,
        args.image_encoder_variant,
        args.frame_stack,
        args.vehicle_dynamics_source,
        args.vehicle_dynamics_manifest,
    )


if __name__ == '__main__':
    main()
