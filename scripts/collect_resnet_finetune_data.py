from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cleanrl_mappo.cli.train_routeaware import (  # noqa: E402
    _controls_to_env_dict,
    _image_dicts_to_tensor,
    _obs_dicts_to_tensor,
    _planner_ref_dicts_to_tensor,
    _resolve_training_device,
    _state_dicts_to_tensor,
    build_backend_route_residual_actions,
    build_route_effective_actions,
    select_routeaware_controls,
    set_seed,
)
from cleanrl_mappo.core.candidate_generator_routeaware import RouteAwareCandidateGenerator  # noqa: E402
from cleanrl_mappo.core.config import MAPPOConfig  # noqa: E402
from cleanrl_mappo.core.dynamics_router_routeaware import RouteAwareDynamicsRouter  # noqa: E402
from cleanrl_mappo.core.networks import MAPPOPolicyValueNet  # noqa: E402
from cleanrl_mappo.integrations.macad.adapter import TJunctionAdapter  # noqa: E402


DEFAULT_DYNAMICS_MANIFEST = (
    _REPO_ROOT
    / "logs"
    / "vehicle_dynamics"
    / "town03_default_calibration"
    / "calibrated_vehicle_dynamics.json"
)
RIGHT_CLICK_OUTPUT_DIR = "artifacts/resnet_finetune/intersection2npc_dataset"
RIGHT_CLICK_POLICY_CHECKPOINT: str | None = None
RIGHT_CLICK_EPISODES = 30
RIGHT_CLICK_MIN_SAMPLES = 20_000
RIGHT_CLICK_MAX_EPISODE_STEPS = 512
RIGHT_CLICK_SEED = 1
RIGHT_CLICK_CURRICULUM_SEED = 101
RIGHT_CLICK_SPLIT_SEED = 2026
RIGHT_CLICK_CUDA = False


def _make_config(args: argparse.Namespace) -> MAPPOConfig:
    config = MAPPOConfig()
    config.env_id = "Town03I4C2_measure_continuous-v0"
    config.seed = int(args.seed)
    config.cuda = bool(args.cuda)
    config.npc_reward_version = "advrs_residual_collision"
    config.image_encoder_variant = "resnet18_frozen"
    config.frame_stack_override = 3
    config.max_episode_steps = int(args.max_episode_steps)
    config.num_candidates = 5
    config.candidate_horizon = 96
    config.steer_offset_span = 0.25
    config.speed_offset_span = 0.30
    config.planner_anchor_mix = 1.0
    config.planner_steer_mode = "residual"
    config.planner_residual_steer_span = 0.45
    config.selected_steer_feedforward_weight = 0.5
    config.route_control_mode = "target_speed_route"
    config.tesla_route_follower_target_speed = 3.0
    config.carlacola_route_follower_target_speed = 2.5
    config.target_speed_min_mps = 0.0
    config.tesla_target_speed_max_mps = 6.0
    config.carlacola_target_speed_max_mps = 5.0
    config.route_follower_brake_guard_enabled = False
    config.route_follower_execution_mode = "route_only"
    config.behavior_agent_behavior = "cautious"
    config.route_candidate_in_loop = True
    config.router_selection_mode = "sample_train_argmax_eval"
    config.router_selection_temperature = 0.5
    config.lambda_router_follow = 0.05
    config.rl_steer_residual_span = 0.45
    config.rl_speed_residual_span = 0.0
    config.route_tracking_min_lookahead = 4.0
    config.route_tracking_speed_lookahead_gain = 1.0
    config.route_tracking_fallback_to_planner = True
    config.router_resample = True
    config.tau_block = -90.0
    config.route_feasibility_filter_enabled = True
    config.route_actor_obs_enabled = True
    config.route_actor_obs_norm_distance = 50.0
    config.route_actor_obs_norm_speed = 10.0
    config.route_feasibility_max_lateral_error_tesla = 2.5
    config.route_feasibility_max_lateral_error_carlacola = 5.0
    config.route_feasibility_endpoint_heading_error = 1.2
    config.route_feasibility_max_heading_error = 1.5
    config.route_feasibility_min_progress = -0.25
    config.route_invalid_ref_center_fallback = True
    config.route_center_deviation_penalty_weight = 0.5
    config.router_anchor_deviation_penalty_weight = 0.5
    config.scenario_curriculum_level = 2
    config.scenario_curriculum_seed = int(args.curriculum_seed)
    config.scenario_position_jitter_m = 2.0
    config.scenario_speed_jitter_mps = 0.5
    config.signal_observation_enabled = False
    config.dynamics_conditioning_enabled = True
    if DEFAULT_DYNAMICS_MANIFEST.exists():
        config.vehicle_dynamics_source = "carla_calibrated"
        config.vehicle_dynamics_manifest = str(DEFAULT_DYNAMICS_MANIFEST)
    config.__post_init__()
    return config


def _local_relative_state(states: np.ndarray) -> np.ndarray:
    result = np.zeros((states.shape[0], 4), dtype=np.float32)
    for idx in range(states.shape[0]):
        other_idx = 1 - idx
        x, y, yaw, speed = [float(v) for v in states[idx]]
        ox, oy, oyaw, ospeed = [float(v) for v in states[other_idx]]
        dx = ox - x
        dy = oy - y
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        dx_local = dx * cos_yaw + dy * sin_yaw
        dy_local = -dx * sin_yaw + dy * cos_yaw
        yaw_diff = math.atan2(math.sin(oyaw - yaw), math.cos(oyaw - yaw))
        result[idx] = np.asarray([dx_local / 50.0, dy_local / 50.0, (ospeed - speed) / 10.0, yaw_diff / math.pi])
    return result


def _images_to_uint8(images: torch.Tensor) -> np.ndarray:
    array = images.detach().cpu().numpy()
    if array.size == 0:
        return array.astype(np.uint8)
    if float(np.nanmax(array)) <= 1.5:
        array = array * 255.0
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def _load_policy(
    config: MAPPOConfig,
    checkpoint_path: Optional[str],
    actor_obs_dim: int,
    critic_obs_dim: int,
    image_channels: int,
    device: torch.device,
) -> Optional[MAPPOPolicyValueNet]:
    if not checkpoint_path:
        return None
    payload = torch.load(checkpoint_path, map_location=device)
    saved_config = payload.get("config", {}) or {}
    config.use_lstm = bool(saved_config.get("use_lstm", False))
    config.lstm_cell_size = int(saved_config.get("lstm_cell_size", config.lstm_cell_size))
    model = MAPPOPolicyValueNet(
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        num_agents=len(config.controlled_agents),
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
        freeze_image_backbone=True,
        popart_enabled=config.popart_enabled,
        popart_beta=config.popart_beta,
        popart_eps=config.popart_eps,
        actor_init_logstd=config.actor_init_logstd,
        use_lstm=config.use_lstm,
        lstm_cell_size=config.lstm_cell_size,
    ).to(device)
    model.load_state_dict_compat(payload["model"])
    model.eval()
    return model


def _make_generator(config: MAPPOConfig, device: torch.device) -> RouteAwareCandidateGenerator:
    return RouteAwareCandidateGenerator(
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
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=config.rl_steer_residual_span,
        selected_steer_feedforward_weight=config.selected_steer_feedforward_weight,
        base_target_speed_overrides=config.base_target_speed_overrides(),
        route_tracking_min_lookahead=config.route_tracking_min_lookahead,
        route_tracking_speed_lookahead_gain=config.route_tracking_speed_lookahead_gain,
        route_tracking_fallback_to_planner=config.route_tracking_fallback_to_planner,
        route_candidate_in_loop=config.route_candidate_in_loop,
        route_control_mode=config.route_control_mode,
        speed_residual_span=config.rl_speed_residual_span,
        target_speed_min_mps=config.target_speed_min_mps,
        target_speed_max_overrides=config.target_speed_max_overrides(),
    )


def collect(args: argparse.Namespace) -> None:
    config = _make_config(args)
    device = _resolve_training_device(config)
    set_seed(config.seed, use_cuda=(device.type == "cuda"))
    output_dir = Path(args.output_dir)
    episodes_dir = output_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    env = TJunctionAdapter(config=config)
    env.apply_route_control_mode_override()
    obs_dict, meta = env.reset()
    actor_obs = _obs_dicts_to_tensor([obs_dict], config.controlled_agents, device)
    critic_obs = _obs_dicts_to_tensor([meta["critic_obs"]], config.controlled_agents, device)
    images = _image_dicts_to_tensor([meta.get("image_obs")], config.controlled_agents, device)
    if images is None:
        raise RuntimeError("The configured CARLA environment did not return RGB image observations.")
    config.image_channels = int(images.shape[-3])
    config.image_height = int(images.shape[-2])
    config.image_width = int(images.shape[-1])
    state = _state_dicts_to_tensor([meta["state_dict"]], config.controlled_agents, device)
    motion = _state_dicts_to_tensor([meta["critic_motion_dict"]], config.controlled_agents, device)
    planner_refs = _planner_ref_dicts_to_tensor([meta.get("planner_ref_dict", {})], config.controlled_agents, device)

    policy = _load_policy(
        config,
        args.policy_checkpoint,
        actor_obs.shape[-1],
        critic_obs.shape[-1],
        config.image_channels,
        device,
    )
    generator = _make_generator(config, device)
    router = RouteAwareDynamicsRouter(config=config, device=device)

    manifest: Dict[str, Any] = {
        "scene": "intersection2npc",
        "env_id": config.env_id,
        "collector": "policy_checkpoint" if policy is not None else "route_only_zero_center_action",
        "policy_checkpoint": args.policy_checkpoint,
        "controlled_agents": list(config.controlled_agents),
        "image_shape_chw": [config.image_channels, config.image_height, config.image_width],
        "frame_stack": config.frame_stack,
        "curriculum": {
            "level": config.scenario_curriculum_level,
            "seed": config.scenario_curriculum_seed,
            "position_jitter_m": config.scenario_position_jitter_m,
            "speed_jitter_mps": config.scenario_speed_jitter_mps,
        },
        "episodes": [],
        "splits": {},
    }
    episode_rows: List[Dict[str, Any]] = []
    episode_index = 0
    collected_samples = 0
    try:
        while episode_index < int(args.episodes) or collected_samples < int(args.min_samples):
            arrays: Dict[str, List[np.ndarray]] = {
                "images": [],
                "actor_obs": [],
                "critic_obs": [],
                "states": [],
                "critic_motion": [],
                "relative_state": [],
                "policy_action": [],
                "env_control": [],
                "selected_backend_action": [],
                "selected_candidate_idx": [],
            }
            scenario_instance: Dict[str, Any] = {}
            actor_state = None if policy is None else policy.initial_actor_state(1, device)
            critic_state = None if policy is None else policy.initial_critic_state(1, device)
            actor_reset_mask = torch.zeros(1, len(config.controlled_agents), device=device)
            critic_reset_mask = torch.zeros(1, device=device)
            for step_index in range(config.max_episode_steps):
                with torch.no_grad():
                    if policy is None:
                        actions = torch.zeros(
                            (1, len(config.controlled_agents), config.action_dim),
                            dtype=torch.float32,
                            device=device,
                        )
                    else:
                        actions, _, _, _, _, _, next_actor_state, next_critic_state = policy.get_action_and_value_recurrent(
                            actor_obs,
                            critic_obs,
                            actor_state,
                            critic_state,
                            actor_reset_mask,
                            critic_reset_mask,
                            actor_image_obs=images,
                            critic_image_obs=images,
                        )
                    effective_actions = build_route_effective_actions(config, state, actions, planner_refs)
                    center_backend_actions = build_backend_route_residual_actions(config, actions)
                    candidate_batch = generator.generate(
                        state,
                        effective_actions,
                        planner_refs=planner_refs,
                        backend_actions=center_backend_actions,
                    )
                    routing = router.evaluate(
                        candidate_batch.candidate_obs4,
                        candidate_batch.valid_step_mask,
                        sample=True,
                        temperature=float(config.router_selection_temperature),
                        planner_refs=planner_refs,
                        current_states=state,
                        current_motion=motion,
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
                        state,
                        candidate_batch,
                        routing,
                        effective_actions=effective_actions,
                        center_backend_actions=center_backend_actions,
                        planner_refs=planner_refs,
                    )
                current_state_np = state[0].detach().cpu().numpy().astype(np.float32)
                arrays["images"].append(_images_to_uint8(images[0]))
                arrays["actor_obs"].append(actor_obs[0].detach().cpu().numpy().astype(np.float32))
                arrays["critic_obs"].append(critic_obs[0].detach().cpu().numpy().astype(np.float32))
                arrays["states"].append(current_state_np)
                arrays["critic_motion"].append(motion[0].detach().cpu().numpy().astype(np.float32))
                arrays["relative_state"].append(_local_relative_state(current_state_np))
                arrays["policy_action"].append(actions[0].detach().cpu().numpy().astype(np.float32))
                arrays["env_control"].append(control_selection.env_controls[0].detach().cpu().numpy().astype(np.float32))
                arrays["selected_backend_action"].append(
                    control_selection.selected_backend_actions[0].detach().cpu().numpy().astype(np.float32)
                )
                arrays["selected_candidate_idx"].append(
                    routing.selected_candidate_idx[0].detach().cpu().numpy().astype(np.int64)
                )
                next_obs, _, terminated, truncated, infos, extras = env.step(
                    _controls_to_env_dict(control_selection.env_controls[0], config.controlled_agents)
                )
                if policy is not None:
                    done_agents = torch.tensor(
                        [[
                            bool(terminated.get(agent_id, False))
                            or bool(truncated.get(agent_id, False))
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
                for info in infos.values():
                    instance = info.get("scenario_instance") if isinstance(info, dict) else None
                    if isinstance(instance, dict):
                        scenario_instance = dict(instance)
                        break
                if extras.episode_done:
                    obs_dict, meta = env.reset()
                    generator.reset_anchor_state()
                    actor_obs = _obs_dicts_to_tensor([obs_dict], config.controlled_agents, device)
                    critic_obs = _obs_dicts_to_tensor([meta["critic_obs"]], config.controlled_agents, device)
                    images = _image_dicts_to_tensor([meta.get("image_obs")], config.controlled_agents, device)
                    state = _state_dicts_to_tensor([meta["state_dict"]], config.controlled_agents, device)
                    motion = _state_dicts_to_tensor([meta["critic_motion_dict"]], config.controlled_agents, device)
                    planner_refs = _planner_ref_dicts_to_tensor(
                        [meta.get("planner_ref_dict", {})],
                        config.controlled_agents,
                        device,
                    )
                    break
                actor_obs = _obs_dicts_to_tensor([next_obs], config.controlled_agents, device)
                critic_obs = _obs_dicts_to_tensor([extras.critic_obs], config.controlled_agents, device)
                images = _image_dicts_to_tensor([extras.image_obs], config.controlled_agents, device)
                state = _state_dicts_to_tensor([extras.state_dict], config.controlled_agents, device)
                motion = _state_dicts_to_tensor([extras.critic_motion_dict], config.controlled_agents, device)
                planner_refs = _planner_ref_dicts_to_tensor([extras.planner_ref_dict], config.controlled_agents, device)
            if not arrays["images"]:
                continue
            episode_path = episodes_dir / f"episode_{episode_index:04d}.npz"
            np.savez_compressed(
                episode_path,
                **{key: np.asarray(value) for key, value in arrays.items()},
            )
            samples = int(len(arrays["images"]) * len(config.controlled_agents))
            collected_samples += samples
            row = {
                "episode_id": episode_index,
                "path": str(episode_path.relative_to(output_dir)),
                "steps": int(len(arrays["images"])),
                "samples": samples,
                "scenario_instance": scenario_instance,
            }
            manifest["episodes"].append(row)
            episode_rows.append(row)
            print(f"episode={episode_index} steps={row['steps']} samples_total={collected_samples}")
            episode_index += 1
    finally:
        env.close()

    rng = np.random.default_rng(int(args.split_seed))
    indices = np.arange(len(episode_rows))
    rng.shuffle(indices)
    n_total = len(indices)
    n_train = int(round(n_total * 0.70))
    n_val = int(round(n_total * 0.15))
    split_ids = {
        "train": sorted(int(episode_rows[i]["episode_id"]) for i in indices[:n_train]),
        "val": sorted(int(episode_rows[i]["episode_id"]) for i in indices[n_train:n_train + n_val]),
        "test": sorted(int(episode_rows[i]["episode_id"]) for i in indices[n_train + n_val:]),
    }
    manifest["splits"] = split_ids
    manifest["total_samples"] = collected_samples
    manifest["total_episodes"] = len(episode_rows)
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect single-scene multi-trajectory RGB data for ResNet18 fine-tuning.")
    parser.add_argument("--output-dir", type=str, default=RIGHT_CLICK_OUTPUT_DIR)
    parser.add_argument("--policy-checkpoint", type=str, default=RIGHT_CLICK_POLICY_CHECKPOINT)
    parser.add_argument("--episodes", type=int, default=RIGHT_CLICK_EPISODES)
    parser.add_argument("--min-samples", type=int, default=RIGHT_CLICK_MIN_SAMPLES)
    parser.add_argument("--max-episode-steps", type=int, default=RIGHT_CLICK_MAX_EPISODE_STEPS)
    parser.add_argument("--seed", type=int, default=RIGHT_CLICK_SEED)
    parser.add_argument("--curriculum-seed", type=int, default=RIGHT_CLICK_CURRICULUM_SEED)
    parser.add_argument("--split-seed", type=int, default=RIGHT_CLICK_SPLIT_SEED)
    parser.add_argument("--cuda", action="store_true", default=RIGHT_CLICK_CUDA)
    return parser.parse_args()


if __name__ == "__main__":
    resolved_args = parse_args()
    print("ResNet fine-tune data collection")
    print(f"  scene: intersection2npc / Town03I4C2_measure_continuous-v0")
    print(f"  collector: {'policy_checkpoint' if resolved_args.policy_checkpoint else 'route_only_zero_center_action'}")
    print(f"  output_dir: {resolved_args.output_dir}")
    print(f"  episodes: {resolved_args.episodes}, min_samples: {resolved_args.min_samples}")
    print("  curriculum: level=2, position_jitter_m=2.0, speed_jitter_mps=0.5")
    collect(resolved_args)
