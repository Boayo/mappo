"""Train the shared dynamics-conditioned waypoint-following PPO.

The environment is injected as ``module:function`` and must return normalized
90-D observations defined by ``shared_waypoint_ppo.py``.  The bundled CARLA
factory is the default; importing this module does not import CARLA.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from cleanrl_mappo.core.shared_waypoint_ppo import (
    CANDIDATE_SAMPLE_INDICES,
    DYNAMICS_ORDER,
    INPUT_DIM,
    NORMALIZATION,
    STATE_ORDER,
    TRAJECTORY_POINT_ORDER,
    SharedWaypointPPO,
)
from research.offline_critic_pretrain.feasibility_scenarios import load_scenario_bank
from research.offline_critic_pretrain.formal_asset_protocol import (
    FORMAL_ASSET_VERSION,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shared dynamics-conditioned waypoint PPO")
    parser.add_argument("--scenario-bank", required=True)
    parser.add_argument("--vehicle-split-manifest", required=True)
    parser.add_argument("--vehicle-dynamics-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--env-factory",
        default="research.offline_critic_pretrain.shared_waypoint_carla_env:create_env",
    )
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--pilot", action="store_true", help="run the fixed 200k-step pilot")
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--final-learning-rate", type=float, default=3e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--final-ent-coef", type=float, default=0.001)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--save-interval", type=int, default=100_000)
    parser.add_argument("--curriculum-total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--carla-no-rendering",
        action="store_true",
        help="disable CARLA scene rendering while retaining physics and collision sensors",
    )
    parser.add_argument("--no-dynamics-conditioning", action="store_true")
    return parser.parse_args()


def _factory(spec: str):
    module_name, function_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)


def _reset(env: Any) -> np.ndarray:
    result = env.reset()
    obs = result[0] if isinstance(result, tuple) else result
    obs = np.asarray(obs, dtype=np.float32)
    if obs.shape != (INPUT_DIM,):
        raise ValueError("shared PPO environment reset must return a 90-D observation")
    return obs


def _step(env: Any, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        done = bool(terminated or truncated)
    else:
        obs, reward, done, info = result
    obs = np.asarray(obs, dtype=np.float32)
    if obs.shape != (INPUT_DIM,):
        raise ValueError("shared PPO environment step must return a 90-D observation")
    return obs, float(reward), bool(done), dict(info or {})


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros((), device=rewards.device)
    for index in reversed(range(rewards.shape[0])):
        next_nonterminal = 1.0 - dones[index]
        following_value = next_value if index == rewards.shape[0] - 1 else values[index + 1]
        delta = rewards[index] + gamma * following_value * next_nonterminal - values[index]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[index] = last_gae
    return advantages, advantages + values


def _apply_ablation(obs: np.ndarray, no_dynamics_conditioning: bool) -> np.ndarray:
    if not no_dynamics_conditioning:
        return obs
    result = np.array(obs, dtype=np.float32, copy=True)
    result[-6:] = 0.0
    return result


def evaluate_policy(
    env: Any,
    model: SharedWaypointPPO,
    device: torch.device,
    episodes: int = 10,
    no_dynamics_conditioning: bool = False,
):
    returns = []
    success = []
    tracking_errors = []
    for _ in range(int(episodes)):
        obs = _apply_ablation(_reset(env), no_dynamics_conditioning)
        done = False
        episode_return = 0.0
        final_info = {}
        while not done:
            with torch.no_grad():
                action, _ = model.actor.sample(
                    torch.as_tensor(obs, dtype=torch.float32, device=device),
                    deterministic=True,
                )
            obs, reward, done, final_info = _step(env, action.cpu().numpy())
            obs = _apply_ablation(obs, no_dynamics_conditioning)
            episode_return += reward
            tracking_errors.append(float(final_info.get("tracking_error_m", 0.0)))
        returns.append(episode_return)
        success.append(float(bool(final_info.get("route_complete", False))))
    return {
        "episodes": int(episodes),
        "mean_return": float(np.mean(returns)),
        "route_completion_rate": float(np.mean(success)),
        "mean_tracking_error_m": float(np.mean(tracking_errors)) if tracking_errors else 0.0,
    }


def _manifest(
    args: argparse.Namespace,
    checkpoint_name: str,
    split_payload: Dict[str, Any],
    value_mean: float,
    value_std: float,
) -> Dict[str, Any]:
    scenarios = load_scenario_bank(args.scenario_bank, require_complete_bank=True)
    return {
        "schema_version": 1,
        "asset_version": FORMAL_ASSET_VERSION,
        "training_revision": "shared_ppo_v2_balanced_terminal_failure_kl_annealed",
        "method": (
            "shared_waypoint_ppo_no_dynamics"
            if args.no_dynamics_conditioning
            else "shared_dynamics_conditioned_waypoint_ppo"
        ),
        "dynamics_conditioned": not args.no_dynamics_conditioning,
        "input_dim": INPUT_DIM,
        "input_groups": {
            "state": list(STATE_ORDER),
            "trajectory_shape": [20, 4],
            "trajectory_point": list(TRAJECTORY_POINT_ORDER),
            "dynamics": list(DYNAMICS_ORDER),
        },
        "normalization": dict(NORMALIZATION),
        "candidate_source": {"points": 96, "dt": 0.025, "used_prefix_points": 80},
        "candidate_sample_indices": list(CANDIDATE_SAMPLE_INDICES),
        "sample_times_s": [0.1 * (index + 1) for index in range(20)],
        "network": {
            "activation": "tanh",
            "actor_critic_encoders_shared": False,
            "state_encoder": [4, 32, 32],
            "trajectory_encoder": [80, 128, 128],
            "dynamics_encoder": [6, 32, 32],
            "fusion_dim": 192,
            "trunk": [192, 256, 256],
            "actor_action": ["steer", "throttle_brake"],
            "critic_output": "discounted_return_value",
        },
        "ppo": {
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip": args.clip_coef,
            "learning_rate": args.learning_rate,
            "final_learning_rate": args.final_learning_rate,
            "learning_rate_schedule": "linear_over_curriculum_steps",
            "vf_coef": args.vf_coef,
            "entropy": args.ent_coef,
            "final_entropy": args.final_ent_coef,
            "entropy_schedule": "linear_over_curriculum_steps",
            "target_kl": args.target_kl,
            "max_grad_norm": args.max_grad_norm,
            "batch_size": args.batch_size,
            "epochs": args.update_epochs,
            "decision_dt": 0.1,
            "physics_dt": 0.025,
        },
        "curriculum": {
            "schedule_total_timesteps": args.curriculum_total_timesteps,
            "vehicle_pool_active_from_step_zero": True,
            "difficulty_sampling": "integrated_curriculum_transition_deficit",
            "family_sampling": "minimum_accumulated_decision_steps_within_difficulty",
            "vehicle_sampling": "minimum_accumulated_decision_steps_per_difficulty_family",
            "L0_end": 0.20,
            "L1_end": 0.60,
            "difficulty_weights": {
                "L0": {"nominal": 1.0, "challenging": 0.0, "boundary": 0.0},
                "L1_end": {"nominal": 0.30, "challenging": 0.50, "boundary": 0.20},
                "L2_end": {"nominal": 0.20, "challenging": 0.40, "boundary": 0.40},
            },
            "transitions": "linear",
        },
        "reward": {
            "formula": "1.5 - euclidean_tracking_error_m",
            "tracking_error_termination_m": 1.5,
            "terminal_failure_reward": -1.5,
            "terminal_failures": [
                "tracking_error", "static_collision", "rollover", "stuck_0.5s"
            ],
            "excluded": ["offroad", "lane", "traffic_light", "attack", "speed_floor", "waypoint_completion"],
        },
        "carla": {"no_rendering_mode": bool(args.carla_no_rendering)},
        "seed": args.seed,
        "training_vehicle_blueprints": list(split_payload.get("training", [])),
        "validation_vehicle_blueprints": list(split_payload.get("validation", [])),
        "held_out_vehicle_blueprints": list(split_payload.get("test_interpolation", []))
        + list(split_payload.get("test_extreme", [])),
        "scenario_bank": str(Path(args.scenario_bank).expanduser().resolve()),
        "route_bank_sha256": sha256_file(args.scenario_bank),
        "vehicle_split_manifest": str(
            Path(args.vehicle_split_manifest).expanduser().resolve()
        ),
        "vehicle_split_manifest_sha256": sha256_file(args.vehicle_split_manifest),
        "vehicle_dynamics_manifest": str(
            Path(args.vehicle_dynamics_manifest).expanduser().resolve()
        ),
        "dynamics_manifest_sha256": sha256_file(args.vehicle_dynamics_manifest),
        "training_route_template_ids": sorted(
            {item.route_template_id for item in scenarios if item.split == "train"}
        ),
        "validation_route_template_ids": sorted(
            {item.route_template_id for item in scenarios if item.split == "validation"}
        ),
        "critic_weights": checkpoint_name,
        "calibration": {
            "calibrated_with_formal_executor": False,
            "calibrated_with_behavior_agent": False,
            "value_mean": value_mean,
            "value_std": max(value_std, 1e-6),
            "T_B": 1.0,
            "T_V": 1.0,
            "selection_policy": "continuous_value_score_no_hard_gate",
            "route_score_gate_enabled": False,
        },
    }


def train(args: argparse.Namespace) -> None:
    if args.pilot:
        args.total_timesteps = 200_000
    if args.learning_rate <= 0.0 or args.final_learning_rate <= 0.0:
        raise ValueError("learning rates must be positive")
    if args.ent_coef < 0.0 or args.final_ent_coef < 0.0:
        raise ValueError("entropy coefficients must be non-negative")
    if args.target_kl <= 0.0:
        raise ValueError("target_kl must be positive")
    if args.batch_size != 256 or args.update_epochs != 10:
        print("warning: the paper protocol fixes batch=256 and update_epochs=10")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    device = torch.device("cuda" if use_cuda else "cpu")
    print("Using shared PPO device: {0}".format(device))
    split_payload = json.loads(Path(args.vehicle_split_manifest).read_text(encoding="utf-8"))
    factory = _factory(args.env_factory)
    env_config = {
        "scenario_bank": args.scenario_bank,
        "vehicle_split_manifest": args.vehicle_split_manifest,
        "vehicle_dynamics_manifest": args.vehicle_dynamics_manifest,
        "host": args.host,
        "port": args.port,
        "seed": args.seed,
        "split": "train",
        "curriculum_total_steps": args.curriculum_total_timesteps,
        "no_rendering": bool(args.carla_no_rendering),
    }
    env = factory(env_config)
    progress_setter = getattr(env, "set_training_progress", None)
    if not callable(progress_setter):
        raise RuntimeError("shared PPO environment must implement set_training_progress")
    progress_setter(0, args.curriculum_total_timesteps)
    model = SharedWaypointPPO().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    episode_metrics_path = output / "training_episode_metrics.csv"
    episode_metric_fields = (
        "global_step",
        "episode_index",
        "episode_return",
        "episode_length",
        "mean_reward_per_step",
        "initial_critic_value",
        "realized_discounted_return",
        "initial_value_error",
        "route_complete",
        "final_tracking_error_m",
        "termination_reason",
        "blueprint",
        "route_template_id",
        "family",
        "difficulty",
        "curriculum_stage",
        "static_collision",
        "rollover",
        "stuck",
        "truncated",
    )
    episode_metrics_file = episode_metrics_path.open("w", encoding="utf-8", newline="")
    episode_metrics_writer = csv.DictWriter(
        episode_metrics_file, fieldnames=episode_metric_fields
    )
    episode_metrics_writer.writeheader()
    episode_metrics_file.flush()
    update_metrics_path = output / "ppo_update_metrics.csv"
    update_metric_fields = (
        "global_step",
        "update_index",
        "rollout_steps",
        "rollout_reward_mean",
        "rollout_reward_std",
        "completed_episodes",
        "episode_return_mean",
        "episode_return_std",
        "episode_length_mean",
        "completion_rate",
        "tracking_error_termination_rate",
        "collision_termination_rate",
        "rollover_termination_rate",
        "stuck_termination_rate",
        "truncation_rate",
        "policy_loss",
        "value_loss",
        "total_loss",
        "gaussian_entropy",
        "entropy_loss_contribution",
        "approx_kl",
        "clip_fraction",
        "explained_variance_before_update",
        "explained_variance_after_update",
        "gradient_norm",
        "learning_rate",
        "entropy_coefficient",
        "epochs_completed",
        "target_kl_early_stop",
        "steer_action_mean",
        "steer_action_std",
        "longitudinal_action_mean",
        "longitudinal_action_std",
        "value_mean",
        "value_std",
        "return_target_mean",
        "return_target_std",
        "curriculum_stage",
        "nominal_weight",
        "challenging_weight",
        "boundary_weight",
        "nominal_target_steps",
        "challenging_target_steps",
        "boundary_target_steps",
        "nominal_observed_steps",
        "challenging_observed_steps",
        "boundary_observed_steps",
        "steps_per_second",
        "elapsed_seconds",
    )
    update_metrics_file = update_metrics_path.open("w", encoding="utf-8", newline="")
    update_metrics_writer = csv.DictWriter(
        update_metrics_file, fieldnames=update_metric_fields
    )
    update_metrics_writer.writeheader()
    update_metrics_file.flush()
    print("Episode metrics: {0}".format(episode_metrics_path), flush=True)
    print("PPO update metrics: {0}".format(update_metrics_path), flush=True)
    obs = _apply_ablation(_reset(env), args.no_dynamics_conditioning)
    global_step = 0
    next_save = args.save_interval
    recent_initial_values = []
    realized_discounted_returns = []
    training_stats: Dict[str, Dict[str, Dict[str, float]]] = {
        "vehicle": {},
        "family": {},
        "difficulty": {},
        "stage": {},
    }
    episode_return = 0.0
    episode_length = 0
    episode_index = 0
    episode_initial_value = None
    episode_discounted_return = 0.0
    episode_discount = 1.0
    rollout_episode_records = []
    training_started_at = time.monotonic()
    update_index = 0

    def record_episode(info: Dict[str, Any]) -> None:
        nonlocal episode_index
        episode_index += 1
        dimensions = {
            "vehicle": str(info.get("blueprint", "unknown")),
            "family": str(info.get("family", "unknown")),
            "difficulty": str(info.get("difficulty", "unknown")),
            "stage": str(info.get("curriculum_stage", "unknown")),
        }
        for dimension, key in dimensions.items():
            bucket = training_stats[dimension].setdefault(
                key,
                {"episodes": 0.0, "decision_steps": 0.0, "return_sum": 0.0, "completed": 0.0},
            )
            bucket["episodes"] += 1.0
            bucket["decision_steps"] += float(episode_length)
            bucket["return_sum"] += float(episode_return)
            bucket["completed"] += float(bool(info.get("route_complete", False)))
        episode_metrics_writer.writerow(
            {
                "global_step": int(global_step),
                "episode_index": int(episode_index),
                "episode_return": float(episode_return),
                "episode_length": int(episode_length),
                "mean_reward_per_step": float(episode_return / max(episode_length, 1)),
                "initial_critic_value": float(
                    episode_initial_value if episode_initial_value is not None else float("nan")
                ),
                "realized_discounted_return": float(episode_discounted_return),
                "initial_value_error": float(
                    (episode_initial_value - episode_discounted_return)
                    if episode_initial_value is not None else float("nan")
                ),
                "route_complete": int(bool(info.get("route_complete", False))),
                "final_tracking_error_m": float(info.get("tracking_error_m", 0.0)),
                "termination_reason": str(info.get("termination_reason", "unknown")),
                "blueprint": str(info.get("blueprint", "unknown")),
                "route_template_id": str(info.get("route_template_id", "unknown")),
                "family": str(info.get("family", "unknown")),
                "difficulty": str(info.get("difficulty", "unknown")),
                "curriculum_stage": str(info.get("curriculum_stage", "unknown")),
                "static_collision": int(bool(info.get("static_collision", False))),
                "rollover": int(bool(info.get("rollover", False))),
                "stuck": int(bool(info.get("stuck", False))),
                "truncated": int(bool(info.get("truncated", False))),
            }
        )
        # Persist each completed episode so an interrupted CARLA run still has
        # a usable, exact reward history.
        episode_metrics_file.flush()
        if episode_initial_value is not None:
            recent_initial_values.append(float(episode_initial_value))
            realized_discounted_returns.append(float(episode_discounted_return))
        rollout_episode_records.append(
            {
                "return": float(episode_return),
                "length": int(episode_length),
                "complete": float(bool(info.get("route_complete", False))),
                "termination_reason": str(info.get("termination_reason", "unknown")),
            }
        )

    def summarized_training_stats() -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for dimension, buckets in training_stats.items():
            result[dimension] = {}
            for key, bucket in buckets.items():
                episodes = max(float(bucket["episodes"]), 1.0)
                result[dimension][key] = {
                    "episodes": int(bucket["episodes"]),
                    "decision_steps": int(bucket["decision_steps"]),
                    "mean_return": float(bucket["return_sum"] / episodes),
                    "completion_rate": float(bucket["completed"] / episodes),
                }
        return result
    try:
        while global_step < args.total_timesteps:
            update_started_at = time.monotonic()
            update_index += 1
            rollout_episode_records.clear()
            count = min(args.rollout_steps, args.total_timesteps - global_step)
            observations = torch.empty((count, INPUT_DIM), dtype=torch.float32, device=device)
            actions = torch.empty((count, 2), dtype=torch.float32, device=device)
            old_logprobs = torch.empty(count, dtype=torch.float32, device=device)
            rewards = torch.empty(count, dtype=torch.float32, device=device)
            dones = torch.empty(count, dtype=torch.float32, device=device)
            values = torch.empty(count, dtype=torch.float32, device=device)
            for index in range(count):
                observation = torch.as_tensor(obs, dtype=torch.float32, device=device)
                observations[index] = observation
                with torch.no_grad():
                    action, logprob = model.actor.sample(observation)
                    value = model.critic(observation)
                if episode_length == 0:
                    episode_initial_value = float(value.item())
                actions[index] = action
                old_logprobs[index] = logprob
                values[index] = value
                next_obs, reward, done, step_info = _step(env, action.cpu().numpy())
                next_obs = _apply_ablation(next_obs, args.no_dynamics_conditioning)
                rewards[index] = reward
                dones[index] = float(done)
                global_step += 1
                episode_return += reward
                episode_discounted_return += episode_discount * reward
                episode_discount *= args.gamma
                episode_length += 1
                if done:
                    record_episode(step_info)
                    progress_setter(global_step, args.curriculum_total_timesteps)
                    obs = _apply_ablation(_reset(env), args.no_dynamics_conditioning)
                    episode_return = 0.0
                    episode_length = 0
                    episode_initial_value = None
                    episode_discounted_return = 0.0
                    episode_discount = 1.0
                else:
                    obs = next_obs
            with torch.no_grad():
                next_value = model.critic(torch.as_tensor(obs, dtype=torch.float32, device=device))
            raw_advantages, returns = compute_gae(
                rewards, values, dones, next_value, args.gamma, args.gae_lambda
            )
            advantages = (
                raw_advantages - raw_advantages.mean()
            ) / (raw_advantages.std(unbiased=False) + 1e-8)
            target_variance = returns.var(unbiased=False)
            if float(target_variance.item()) > 1e-12:
                explained_variance_before = float(
                    (1.0 - (returns - values).var(unbiased=False) / target_variance).item()
                )
            else:
                explained_variance_before = float("nan")
            schedule_progress = float(
                np.clip(
                    float(global_step) / float(max(args.curriculum_total_timesteps, 1)),
                    0.0,
                    1.0,
                )
            )
            current_learning_rate = (
                args.learning_rate
                + schedule_progress * (args.final_learning_rate - args.learning_rate)
            )
            current_ent_coef = (
                args.ent_coef
                + schedule_progress * (args.final_ent_coef - args.ent_coef)
            )
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = current_learning_rate
            indices = np.arange(count)
            diagnostics = {
                "policy_loss": [],
                "value_loss": [],
                "total_loss": [],
                "entropy": [],
                "entropy_loss": [],
                "approx_kl": [],
                "clip_fraction": [],
                "gradient_norm": [],
            }
            epochs_completed = 0
            target_kl_early_stop = False
            for epoch in range(args.update_epochs):
                np.random.shuffle(indices)
                epoch_approx_kls = []
                for start in range(0, count, args.batch_size):
                    mb = torch.as_tensor(indices[start : start + args.batch_size], device=device)
                    new_logprob, entropy = model.actor.evaluate_actions(observations[mb], actions[mb])
                    new_value = model.critic(observations[mb])
                    logratio = new_logprob - old_logprobs[mb]
                    ratio = logratio.exp()
                    policy_loss = torch.maximum(
                        -advantages[mb] * ratio,
                        -advantages[mb] * ratio.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef),
                    ).mean()
                    value_loss = 0.5 * (new_value - returns[mb]).square().mean()
                    entropy_mean = entropy.mean()
                    entropy_loss = -current_ent_coef * entropy_mean
                    loss = policy_loss + args.vf_coef * value_loss + entropy_loss
                    optimizer.zero_grad()
                    loss.backward()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )
                    optimizer.step()
                    with torch.no_grad():
                        diagnostics["policy_loss"].append(float(policy_loss.item()))
                        diagnostics["value_loss"].append(float(value_loss.item()))
                        diagnostics["total_loss"].append(float(loss.item()))
                        diagnostics["entropy"].append(float(entropy_mean.item()))
                        diagnostics["entropy_loss"].append(float(entropy_loss.item()))
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                        diagnostics["approx_kl"].append(approx_kl)
                        epoch_approx_kls.append(approx_kl)
                        diagnostics["clip_fraction"].append(
                            float(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                        )
                        diagnostics["gradient_norm"].append(float(gradient_norm.item()))
                epochs_completed = epoch + 1
                if epoch_approx_kls and float(np.mean(epoch_approx_kls)) > args.target_kl:
                    target_kl_early_stop = True
                    break
            with torch.no_grad():
                updated_values = model.critic(observations)
            if float(target_variance.item()) > 1e-12:
                explained_variance_after = float(
                    (
                        1.0
                        - (returns - updated_values).var(unbiased=False) / target_variance
                    ).item()
                )
            else:
                explained_variance_after = float("nan")

            episode_returns = np.asarray(
                [item["return"] for item in rollout_episode_records], dtype=np.float64
            )
            episode_lengths = np.asarray(
                [item["length"] for item in rollout_episode_records], dtype=np.float64
            )
            episode_completions = np.asarray(
                [item["complete"] for item in rollout_episode_records], dtype=np.float64
            )
            termination_reasons = [
                str(item["termination_reason"]) for item in rollout_episode_records
            ]
            completed_count = len(rollout_episode_records)
            curriculum_weights = dict(step_info.get("curriculum_weights", {}))
            curriculum_targets = dict(
                step_info.get("curriculum_target_decision_steps", {})
            )
            observed_difficulty_steps = dict(
                step_info.get("difficulty_decision_steps", {})
            )
            update_elapsed = max(time.monotonic() - update_started_at, 1e-9)

            def _diagnostic_mean(name: str) -> float:
                values_for_metric = diagnostics[name]
                return float(np.mean(values_for_metric)) if values_for_metric else float("nan")

            def _termination_rate(name: str) -> float:
                if not completed_count:
                    return float("nan")
                return float(sum(item == name for item in termination_reasons) / completed_count)

            update_row = {
                "global_step": int(global_step),
                "update_index": int(update_index),
                "rollout_steps": int(count),
                "rollout_reward_mean": float(rewards.mean().item()),
                "rollout_reward_std": float(rewards.std(unbiased=False).item()),
                "completed_episodes": int(completed_count),
                "episode_return_mean": float(episode_returns.mean()) if completed_count else float("nan"),
                "episode_return_std": float(episode_returns.std()) if completed_count else float("nan"),
                "episode_length_mean": float(episode_lengths.mean()) if completed_count else float("nan"),
                "completion_rate": float(episode_completions.mean()) if completed_count else float("nan"),
                "tracking_error_termination_rate": _termination_rate("tracking_error"),
                "collision_termination_rate": _termination_rate("static_collision"),
                "rollover_termination_rate": _termination_rate("rollover"),
                "stuck_termination_rate": _termination_rate("stuck"),
                "truncation_rate": _termination_rate("max_episode_steps"),
                "policy_loss": _diagnostic_mean("policy_loss"),
                "value_loss": _diagnostic_mean("value_loss"),
                "total_loss": _diagnostic_mean("total_loss"),
                "gaussian_entropy": _diagnostic_mean("entropy"),
                "entropy_loss_contribution": _diagnostic_mean("entropy_loss"),
                "approx_kl": _diagnostic_mean("approx_kl"),
                "clip_fraction": _diagnostic_mean("clip_fraction"),
                "explained_variance_before_update": explained_variance_before,
                "explained_variance_after_update": explained_variance_after,
                "gradient_norm": _diagnostic_mean("gradient_norm"),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "entropy_coefficient": float(current_ent_coef),
                "epochs_completed": int(epochs_completed),
                "target_kl_early_stop": int(target_kl_early_stop),
                "steer_action_mean": float(actions[:, 0].mean().item()),
                "steer_action_std": float(actions[:, 0].std(unbiased=False).item()),
                "longitudinal_action_mean": float(actions[:, 1].mean().item()),
                "longitudinal_action_std": float(actions[:, 1].std(unbiased=False).item()),
                "value_mean": float(values.mean().item()),
                "value_std": float(values.std(unbiased=False).item()),
                "return_target_mean": float(returns.mean().item()),
                "return_target_std": float(returns.std(unbiased=False).item()),
                "curriculum_stage": str(step_info.get("curriculum_stage", "unknown")),
                "nominal_weight": float(curriculum_weights.get("nominal", float("nan"))),
                "challenging_weight": float(curriculum_weights.get("challenging", float("nan"))),
                "boundary_weight": float(curriculum_weights.get("boundary", float("nan"))),
                "nominal_target_steps": float(curriculum_targets.get("nominal", float("nan"))),
                "challenging_target_steps": float(curriculum_targets.get("challenging", float("nan"))),
                "boundary_target_steps": float(curriculum_targets.get("boundary", float("nan"))),
                "nominal_observed_steps": int(observed_difficulty_steps.get("nominal", 0)),
                "challenging_observed_steps": int(observed_difficulty_steps.get("challenging", 0)),
                "boundary_observed_steps": int(observed_difficulty_steps.get("boundary", 0)),
                "steps_per_second": float(count / update_elapsed),
                "elapsed_seconds": float(time.monotonic() - training_started_at),
            }
            update_metrics_writer.writerow(update_row)
            update_metrics_file.flush()
            print(
                "step={step} reward/step={reward:.3f} ep_return={ep_return:.2f} "
                "completion={completion:.3f} policy_loss={policy:.4f} "
                "value_loss={value:.4f} entropy={entropy:.4f} kl={kl:.5f} "
                "clipfrac={clipfrac:.3f} EV={ev:.3f} epochs={epochs} "
                "kl_stop={kl_stop} lr={lr:.2e} SPS={sps:.2f}".format(
                    step=global_step,
                    reward=update_row["rollout_reward_mean"],
                    ep_return=update_row["episode_return_mean"],
                    completion=update_row["completion_rate"],
                    policy=update_row["policy_loss"],
                    value=update_row["value_loss"],
                    entropy=update_row["gaussian_entropy"],
                    kl=update_row["approx_kl"],
                    clipfrac=update_row["clip_fraction"],
                    ev=update_row["explained_variance_after_update"],
                    epochs=update_row["epochs_completed"],
                    kl_stop=update_row["target_kl_early_stop"],
                    lr=update_row["learning_rate"],
                    sps=update_row["steps_per_second"],
                ),
                flush=True,
            )
            if global_step >= next_save or global_step >= args.total_timesteps:
                split_setter = getattr(env, "set_split", None)
                if not callable(split_setter):
                    raise RuntimeError("shared PPO environment must support validation split evaluation")
                split_setter("validation")
                evaluation = evaluate_policy(
                    env,
                    model,
                    device,
                    no_dynamics_conditioning=args.no_dynamics_conditioning,
                )
                split_setter("train")
                progress_setter(global_step, args.curriculum_total_timesteps)
                obs = _apply_ablation(_reset(env), args.no_dynamics_conditioning)
                episode_return = 0.0
                episode_length = 0
                episode_initial_value = None
                episode_discounted_return = 0.0
                episode_discount = 1.0
                name = "shared_ppo_step_{0}.pt".format(global_step)
                torch.save(
                    {
                        "actor_state_dict": model.actor.state_dict(),
                        "critic_state_dict": model.critic.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "global_step": global_step,
                    },
                    str(output / name),
                )
                value_mean = float(np.mean(recent_initial_values)) if recent_initial_values else 0.0
                value_std = float(np.std(recent_initial_values)) if recent_initial_values else 1.0
                manifest = _manifest(args, name, split_payload, value_mean, value_std)
                manifest["evaluation"] = evaluation
                manifest["training_breakdown"] = summarized_training_stats()
                manifest["training_episode_metrics"] = episode_metrics_path.name
                manifest["ppo_update_metrics"] = update_metrics_path.name
                if (
                    len(recent_initial_values) >= 2
                    and float(np.std(recent_initial_values)) > 1e-8
                    and float(np.std(realized_discounted_returns)) > 1e-8
                ):
                    value_return_correlation = float(
                        np.corrcoef(recent_initial_values, realized_discounted_returns)[0, 1]
                    )
                else:
                    value_return_correlation = float("nan")
                manifest["critic_training_diagnostics"] = {
                    "completed_episodes": len(recent_initial_values),
                    "initial_value_vs_discounted_return_pearson": value_return_correlation,
                    "initial_value_mae": float(
                        np.mean(
                            np.abs(
                                np.asarray(recent_initial_values)
                                - np.asarray(realized_discounted_returns)
                            )
                        )
                    ) if recent_initial_values else float("nan"),
                }
                (output / "shared_ppo_manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                next_save += args.save_interval
                print("step={0} checkpoint={1}".format(global_step, output / name))
    finally:
        episode_metrics_file.close()
        update_metrics_file.close()
        close = getattr(env, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    train(parse_args())
