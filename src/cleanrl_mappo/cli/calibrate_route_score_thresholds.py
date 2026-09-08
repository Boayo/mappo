from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

if __package__ in (None, ''):
    _THIS_FILE = Path(__file__).resolve()
    _SRC_ROOT = _THIS_FILE.parents[2]
    _REPO_ROOT = _THIS_FILE.parents[3]
    for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    from cleanrl_mappo.cli.evaluate_routeaware import (
        _apply_aeb_fallback,
        _resolve_latest_checkpoint,
        _stack_agent_tensors,
        _stack_planner_refs,
        _sync_runtime_config_from_bootstrap,
        load_config_from_checkpoint_path,
        load_model_and_config,
    )
    from cleanrl_mappo.cli.train_routeaware import (
        _uses_backend_route_follower,
        _uses_route_only_execution,
        _uses_route_follower_forward,
        _candidate_speed_base_settings,
        build_backend_route_residual_actions,
        build_route_effective_actions,
    )
    from cleanrl_mappo.core.route_control import select_routeaware_controls
    from cleanrl_mappo.core.candidate_generator_routeaware import RouteAwareCandidateGenerator
    from cleanrl_mappo.core.config import MAPPOConfig, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS
    from cleanrl_mappo.core.dynamics_router_routeaware import RouteAwareDynamicsRouter
    from cleanrl_mappo.core.route_score_thresholds import write_route_score_threshold_manifest
    from cleanrl_mappo.core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES
    from cleanrl_mappo.integrations.macad.adapter import TJunctionAdapter
    from cleanrl_mappo.utils.io_utils import select_device
else:
    from .evaluate_routeaware import (
        _apply_aeb_fallback,
        _resolve_latest_checkpoint,
        _stack_agent_tensors,
        _stack_planner_refs,
        _sync_runtime_config_from_bootstrap,
        load_config_from_checkpoint_path,
        load_model_and_config,
    )
    from .train_routeaware import (
        _uses_backend_route_follower,
        _uses_route_only_execution,
        _uses_route_follower_forward,
        _candidate_speed_base_settings,
        build_backend_route_residual_actions,
        build_route_effective_actions,
    )
    from ..core.route_control import select_routeaware_controls
    from ..core.candidate_generator_routeaware import RouteAwareCandidateGenerator
    from ..core.config import MAPPOConfig, SUPPORTED_IMAGE_ENCODER_VARIANTS, SUPPORTED_NPC_REWARD_VERSIONS
    from ..core.dynamics_router_routeaware import RouteAwareDynamicsRouter
    from ..core.route_score_thresholds import write_route_score_threshold_manifest
    from ..core.vehicle_dynamics import SUPPORTED_VEHICLE_DYNAMICS_SOURCES
    from ..integrations.macad.adapter import TJunctionAdapter
    from ..utils.io_utils import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Calibrate route-aware per-vehicle route score thresholds')
    parser.add_argument('checkpoint', nargs='?', default=None, help='Path to a saved route-aware MAPPO checkpoint; defaults to the newest latest.pt under logs/cleanrl_mappo')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--output-path', type=str, default=None)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--quantile', type=float, default=0.10)
    parser.add_argument('--npc-reward-version', type=str, choices=SUPPORTED_NPC_REWARD_VERSIONS, default=None)
    parser.add_argument('--image-encoder-variant', type=str, choices=SUPPORTED_IMAGE_ENCODER_VARIANTS, default=None)
    parser.add_argument('--frame-stack', type=int, default=None)
    parser.add_argument('--router-launch-turn-penalty-weight', type=float, default=None)
    parser.add_argument('--router-anchor-deviation-penalty-weight', type=float, default=None)
    parser.add_argument('--router-anchor-deviation-launch-multiplier', type=float, default=None)
    parser.add_argument('--planner-steer-mode', type=str, choices=('blend', 'residual'), default=None)
    parser.add_argument('--planner-residual-steer-span', type=float, default=None)
    parser.add_argument('--planner-launch-steer-limit', type=float, default=None)
    parser.add_argument('--planner-launch-steer-limit-speed', type=float, default=None)
    parser.add_argument('--selected-steer-feedforward-weight', type=float, default=None)
    parser.add_argument('--vehicle-dynamics-source', type=str, choices=SUPPORTED_VEHICLE_DYNAMICS_SOURCES, default=None)
    parser.add_argument('--vehicle-dynamics-manifest', type=str, default=None)
    parser.add_argument('--greedy', dest='greedy', action='store_true', help='Use actor mean action selection')
    parser.add_argument('--stochastic', dest='greedy', action='store_false', help='Use Gaussian sampling action selection')
    parser.set_defaults(greedy=False)
    return parser.parse_args()


def _default_output_path(checkpoint_path: str) -> Path:
    checkpoint = Path(checkpoint_path).resolve()
    return checkpoint.parent.parent / 'route_score_thresholds.json'


def calibrate(
    checkpoint_path: Optional[str],
    episodes: int,
    output_path: Optional[str],
    greedy: bool,
    device_arg: str,
    quantile: float,
    npc_reward_version: Optional[str] = None,
    image_encoder_variant: Optional[str] = None,
    frame_stack: Optional[int] = None,
    router_launch_turn_penalty_weight: Optional[float] = None,
    router_anchor_deviation_penalty_weight: Optional[float] = None,
    router_anchor_deviation_launch_multiplier: Optional[float] = None,
    planner_steer_mode: Optional[str] = None,
    planner_residual_steer_span: Optional[float] = None,
    planner_launch_steer_limit: Optional[float] = None,
    planner_launch_steer_limit_speed: Optional[float] = None,
    selected_steer_feedforward_weight: Optional[float] = None,
    vehicle_dynamics_source: Optional[str] = None,
    vehicle_dynamics_manifest: Optional[str] = None,
) -> Path:
    resolved_checkpoint = checkpoint_path or _resolve_latest_checkpoint()
    device = select_device(device_arg)

    bootstrap_config = load_config_from_checkpoint_path(resolved_checkpoint, device)
    if npc_reward_version is not None:
        bootstrap_config.npc_reward_version = npc_reward_version
    if image_encoder_variant is not None:
        bootstrap_config.image_encoder_variant = image_encoder_variant
    if frame_stack is not None:
        bootstrap_config.frame_stack_override = int(frame_stack)
    if router_launch_turn_penalty_weight is not None:
        bootstrap_config.router_launch_turn_penalty_weight = float(router_launch_turn_penalty_weight)
    if router_anchor_deviation_penalty_weight is not None:
        bootstrap_config.router_anchor_deviation_penalty_weight = float(router_anchor_deviation_penalty_weight)
    if router_anchor_deviation_launch_multiplier is not None:
        bootstrap_config.router_anchor_deviation_launch_multiplier = float(router_anchor_deviation_launch_multiplier)
    if planner_steer_mode is not None:
        bootstrap_config.planner_steer_mode = planner_steer_mode
    if planner_residual_steer_span is not None:
        bootstrap_config.planner_residual_steer_span = float(planner_residual_steer_span)
    if planner_launch_steer_limit is not None:
        bootstrap_config.planner_launch_steer_limit = float(planner_launch_steer_limit)
    if planner_launch_steer_limit_speed is not None:
        bootstrap_config.planner_launch_steer_limit_speed = float(planner_launch_steer_limit_speed)
    if selected_steer_feedforward_weight is not None:
        bootstrap_config.selected_steer_feedforward_weight = float(selected_steer_feedforward_weight)
    if vehicle_dynamics_source is not None:
        bootstrap_config.vehicle_dynamics_source = vehicle_dynamics_source
    if vehicle_dynamics_manifest is not None:
        bootstrap_config.vehicle_dynamics_manifest = vehicle_dynamics_manifest
    bootstrap_config.__post_init__()

    env = TJunctionAdapter(bootstrap_config)
    try:
        if _uses_backend_route_follower(bootstrap_config):
            env.apply_route_control_mode_override()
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
        if router_launch_turn_penalty_weight is not None:
            config.router_launch_turn_penalty_weight = float(router_launch_turn_penalty_weight)
        if router_anchor_deviation_penalty_weight is not None:
            config.router_anchor_deviation_penalty_weight = float(router_anchor_deviation_penalty_weight)
        if router_anchor_deviation_launch_multiplier is not None:
            config.router_anchor_deviation_launch_multiplier = float(router_anchor_deviation_launch_multiplier)
        if planner_steer_mode is not None:
            config.planner_steer_mode = planner_steer_mode
        if planner_residual_steer_span is not None:
            config.planner_residual_steer_span = float(planner_residual_steer_span)
        if planner_launch_steer_limit is not None:
            config.planner_launch_steer_limit = float(planner_launch_steer_limit)
        if planner_launch_steer_limit_speed is not None:
            config.planner_launch_steer_limit_speed = float(planner_launch_steer_limit_speed)
        if selected_steer_feedforward_weight is not None:
            config.selected_steer_feedforward_weight = float(selected_steer_feedforward_weight)
        if vehicle_dynamics_source is not None:
            config.vehicle_dynamics_source = vehicle_dynamics_source
        if vehicle_dynamics_manifest is not None:
            config.vehicle_dynamics_manifest = vehicle_dynamics_manifest
        config.route_score_threshold_manifest = None
        config.__post_init__()
        env.config = config
        env.controlled_agents = list(config.controlled_agents)
        if hasattr(env, 'agent_specs'):
            env.agent_specs = {spec.agent_id: spec for spec in config.agent_specs()}
        if hasattr(env, '_build_family_vocab'):
            env._family_vocab = env._build_family_vocab()
        if hasattr(env, '_max_env_steps'):
            env._max_env_steps = config.max_episode_steps
        if _uses_backend_route_follower(config):
            env.apply_route_control_mode_override()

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
        eval_router_temperature = config.router_eval_temperature()
        spec_lookup = {spec.agent_id: spec for spec in config.agent_specs()}
        score_samples_by_vehicle: Dict[str, List[float]] = {}
        total_steps = 0

        for episode in range(episodes):
            if episode == 0:
                obs_dict, meta = initial_obs_dict, initial_meta
            else:
                obs_dict, meta = env.reset()
            generator.reset_anchor_state()
            done = False
            actor_state = model.initial_actor_state(1, device)
            critic_state = model.initial_critic_state(1, device)
            actor_reset_mask = torch.zeros(1, len(config.controlled_agents), device=device)
            critic_reset_mask = torch.zeros(1, device=device)
            while not done:
                actor_obs = _stack_agent_tensors(obs_dict, config.controlled_agents, device)
                critic_obs = _stack_agent_tensors(meta['critic_obs'], config.controlled_agents, device)
                critic_motion_tensor = _stack_agent_tensors(
                    meta['critic_motion_dict'],
                    config.controlled_agents,
                    device,
                )
                actor_images = None if meta.get('image_obs') is None else _stack_agent_tensors(meta['image_obs'], config.controlled_agents, device)
                state_tensor = _stack_agent_tensors(meta['state_dict'], config.controlled_agents, device)
                planner_refs = _stack_planner_refs(meta.get('planner_ref_dict', {}), config.controlled_agents, device)
                with torch.no_grad():
                    if greedy:
                        actions, _, _, _, mean_actions, _, next_actor_state, next_critic_state = model.get_action_and_value_recurrent(
                            actor_obs,
                            critic_obs,
                            actor_state,
                            critic_state,
                            actor_reset_mask,
                            critic_reset_mask,
                            actor_image_obs=actor_images,
                            critic_image_obs=actor_images,
                        )
                        actions = model.squash_action(mean_actions)
                    else:
                        actions, _, _, _, _, _, next_actor_state, next_critic_state = model.get_action_and_value_recurrent(
                            actor_obs,
                            critic_obs,
                            actor_state,
                            critic_state,
                            actor_reset_mask,
                            critic_reset_mask,
                            actor_image_obs=actor_images,
                            critic_image_obs=actor_images,
                        )
                    effective_actions = build_route_effective_actions(config, state_tensor, actions, planner_refs)
                    center_backend_actions = (
                        build_backend_route_residual_actions(config, actions)
                        if _uses_backend_route_follower(config)
                        else actions
                    )
                    candidate_batch = generator.generate(
                        state_tensor,
                        effective_actions,
                        planner_refs=planner_refs,
                        backend_actions=center_backend_actions,
                    )
                    routing = router.evaluate(
                        candidate_batch.candidate_obs4,
                        candidate_batch.valid_step_mask,
                        sample=not greedy and config.router_resample,
                        temperature=eval_router_temperature,
                        planner_refs=planner_refs,
                        current_states=state_tensor,
                        current_motion=critic_motion_tensor,
                        candidate_states=candidate_batch.candidate_states,
                        candidate_waypoints=candidate_batch.candidate_waypoints,
                        candidate_steers=getattr(candidate_batch, "candidate_steers", None),
                        anchor_steers=getattr(candidate_batch, "anchor_steers", None),
                        candidate_target_speeds=getattr(candidate_batch, "candidate_target_speeds", None),
                    )
                    control_selection = select_routeaware_controls(
                        config,
                        generator,
                        state_tensor,
                        candidate_batch,
                        routing,
                        effective_actions=effective_actions,
                        center_backend_actions=center_backend_actions,
                        planner_refs=planner_refs,
                    )
                    controls = control_selection.env_controls
                for index, agent_id in enumerate(config.controlled_agents):
                    vehicle_type = spec_lookup[agent_id].vehicle_type
                    score_samples_by_vehicle.setdefault(vehicle_type, []).extend(
                        float(value) for value in routing.risk_route_scores[0, index].detach().cpu().tolist()
                    )
                action_dict = {
                    agent_id: controls[0, index].detach().cpu().numpy().astype('float32')
                    for index, agent_id in enumerate(config.controlled_agents)
                }
                obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict, extras = env.step(action_dict)
                meta = {
                    'critic_obs': extras.critic_obs,
                    'state_dict': extras.state_dict,
                    'image_obs': extras.image_obs,
                    'planner_ref_dict': extras.planner_ref_dict,
                }
                done_agents = torch.tensor(
                    [[
                        bool(terminated_dict.get(agent_id, False))
                        or bool(truncated_dict.get(agent_id, False))
                        or not bool(extras.alive_mask.get(agent_id, True))
                        for agent_id in config.controlled_agents
                    ]],
                    device=device,
                )
                actor_state = (
                    next_actor_state[0].masked_fill(done_agents.unsqueeze(-1), 0.0),
                    next_actor_state[1].masked_fill(done_agents.unsqueeze(-1), 0.0),
                )
                critic_state = next_critic_state
                actor_reset_mask = 1.0 - done_agents.to(torch.float32)
                critic_reset_mask = torch.ones(1, device=device)
                done = extras.episode_done
                total_steps += 1

        output_manifest = Path(output_path) if output_path is not None else _default_output_path(resolved_checkpoint)
        saved_path = write_route_score_threshold_manifest(
            output_manifest,
            score_samples_by_vehicle,
            quantile=quantile,
            metadata={
                "checkpoint": resolved_checkpoint,
                "episodes": int(episodes),
                "mode": "greedy" if greedy else "stochastic",
                "device": str(device),
                "env_id": config.env_id,
                "npc_reward_version": config.npc_reward_version,
                "image_encoder_variant": config.image_encoder_variant,
                "frame_stack": config.frame_stack,
                "num_candidates": config.num_candidates,
                "candidate_horizon": config.candidate_horizon,
                "total_steps": int(total_steps),
            },
        )
        payload = load_route_score_threshold_payload(saved_path)
        print(f'wrote {saved_path}')
        print(payload)
        return saved_path
    finally:
        env.close()


def load_route_score_threshold_payload(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main() -> None:
    args = parse_args()
    calibrate(
        args.checkpoint,
        args.episodes,
        args.output_path,
        args.greedy,
        args.device,
        args.quantile,
        args.npc_reward_version,
        args.image_encoder_variant,
        args.frame_stack,
        args.router_launch_turn_penalty_weight,
        args.router_anchor_deviation_penalty_weight,
        args.router_anchor_deviation_launch_multiplier,
        args.planner_steer_mode,
        args.planner_residual_steer_span,
        args.planner_launch_steer_limit,
        args.planner_launch_steer_limit_speed,
        args.selected_steer_feedforward_weight,
        args.vehicle_dynamics_source,
        args.vehicle_dynamics_manifest,
    )


if __name__ == '__main__':
    main()
