"""Collect real CARLA return targets for one dynamics-conditioned vehicle.

Run this command once per *training* blueprint.  The resulting NPZ files are
pooled by ``train_unified_critic.py``; no vehicle-specific critic is trained or
loaded by this collector.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .offline_dataset import (
    ROLLOUT_SOURCE,
    discounted_returns,
    load_manifest_dynamics,
    write_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect unified-critic targets from real CARLA waypoint rollouts."
    )
    parser.add_argument("--vehicle-blueprint", required=True)
    parser.add_argument("--vehicle-label", required=True)
    parser.add_argument("--vehicle-dynamics-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scenario-file")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--town", default="Town03")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--steer-noise-std", type=float, default=0.12)
    parser.add_argument("--longitudinal-noise-std", type=float, default=0.10)
    parser.add_argument("--noise-persistence", type=float, default=0.85)
    parser.add_argument("--target-speed-scale", type=float, default=1.0)
    return parser.parse_args()


def controller_action(
    obs4: np.ndarray,
    *,
    target_speed_mps: float,
    rng: np.random.Generator,
    previous_noise: np.ndarray,
    steer_noise_std: float,
    longitudinal_noise_std: float,
    noise_persistence: float,
) -> tuple[np.ndarray, np.ndarray]:
    """A reproducibly perturbed route follower that explores failure margins."""
    nx, ny, nyaw, nspeed = [float(value) for value in obs4]
    del nx  # Forward waypoint distance does not need a direct steering term.
    persistence = float(np.clip(noise_persistence, 0.0, 0.999))
    innovation_scale = float(np.sqrt(max(1.0 - persistence * persistence, 0.0)))
    innovation = np.asarray(
        [
            rng.normal(0.0, float(steer_noise_std)),
            rng.normal(0.0, float(longitudinal_noise_std)),
        ],
        dtype=np.float32,
    )
    noise = persistence * previous_noise + innovation_scale * innovation

    # Observation contract: target position/yaw are expressed in the vehicle
    # local frame and speed is normalized by 30 m/s.
    base_steer = 1.7 * nyaw + 0.65 * ny
    target_speed_norm = float(np.clip(target_speed_mps / 30.0, 0.0, 1.0))
    base_longitudinal = 3.0 * (target_speed_norm - nspeed)
    action = np.asarray(
        [
            np.clip(base_steer + float(noise[0]), -1.0, 1.0),
            np.clip(base_longitudinal + float(noise[1]), -1.0, 1.0),
        ],
        dtype=np.float32,
    )
    return action, noise


def _load_rollout_environment() -> Any:
    # Import lazily: this legacy environment imports CARLA, Gym and Ray.  Pure
    # dataset utilities and tests therefore remain usable without those stacks.
    try:
        from .train_tesla_waypoint_ppo import CarlaWaypointFollowEnv
    except ImportError as exc:
        raise RuntimeError(
            "CARLA rollout dependencies are unavailable. Run this collector in "
            "the same Python environment used by train_tesla_waypoint_ppo.py."
        ) from exc
    return CarlaWaypointFollowEnv


def main() -> None:
    args = parse_args()
    if args.episodes <= 0 or args.max_episode_steps <= 0:
        raise ValueError("episodes and max-episode-steps must be positive")
    if not 0.0 <= args.gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if args.steer_noise_std < 0.0 or args.longitudinal_noise_std < 0.0:
        raise ValueError("noise standard deviations must be non-negative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dynamics_vector, physical_dynamics = load_manifest_dynamics(
        args.vehicle_dynamics_manifest,
        args.vehicle_blueprint,
    )
    if dynamics_vector.shape != (5,):
        raise ValueError("resolved vehicle dynamics vector must have shape [5]")

    environment_type = _load_rollout_environment()
    env = environment_type(
        host=args.host,
        port=args.port,
        town=args.town,
        vehicle_bp_name=args.vehicle_blueprint,
        dt=args.dt,
        max_episode_steps=args.max_episode_steps,
        scenario_file=args.scenario_file,
        enable_gg_log=False,
    )
    observations: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    episode_summaries: list[dict[str, Any]] = []
    try:
        for episode_index in range(args.episodes):
            obs = np.asarray(env.reset(), dtype=np.float32)
            spawned_blueprint = str(getattr(getattr(env, "vehicle", None), "type_id", ""))
            if spawned_blueprint != args.vehicle_blueprint:
                raise RuntimeError(
                    "CARLA spawned blueprint {!r}, expected {!r}; refusing to label "
                    "the dataset with the wrong vehicle".format(
                        spawned_blueprint, args.vehicle_blueprint
                    )
                )
            episode_obs: list[np.ndarray] = []
            episode_rewards: list[float] = []
            done = False
            info: dict[str, Any] = {}
            noise = np.zeros(2, dtype=np.float32)
            while not done and len(episode_rewards) < args.max_episode_steps:
                target_speed = float(
                    getattr(env, "active_scenario", {}).get(
                        "target_speed", physical_dynamics["speed_max"]
                    )
                )
                target_speed = min(
                    target_speed * args.target_speed_scale,
                    physical_dynamics["speed_max"],
                )
                action, noise = controller_action(
                    obs,
                    target_speed_mps=target_speed,
                    rng=rng,
                    previous_noise=noise,
                    steer_noise_std=args.steer_noise_std,
                    longitudinal_noise_std=args.longitudinal_noise_std,
                    noise_persistence=args.noise_persistence,
                )
                episode_obs.append(obs.copy())
                next_obs, reward, done, info = env.step(action)
                episode_rewards.append(float(reward))
                obs = np.asarray(next_obs, dtype=np.float32)
            if not episode_obs:
                raise RuntimeError(f"episode {episode_index} produced no samples")
            observations.extend(episode_obs)
            targets.append(discounted_returns(episode_rewards, gamma=args.gamma))
            episode_summaries.append(
                {
                    "episode": episode_index,
                    "steps": len(episode_rewards),
                    "return": float(np.sum(episode_rewards)),
                    "termination_reason": str(info.get("reason", "unknown")),
                    "scenario": str(info.get("scenario", "unknown")),
                }
            )
            print(
                json.dumps(
                    episode_summaries[-1], ensure_ascii=False, sort_keys=True
                ),
                flush=True,
            )
    finally:
        env.close()

    obs4 = np.stack(observations).astype(np.float32, copy=False)
    target_array = np.concatenate(targets).astype(np.float32, copy=False)
    dynamics = np.broadcast_to(dynamics_vector, (len(obs4), 5)).copy()
    metadata = {
        "data_source": ROLLOUT_SOURCE,
        "vehicle_label": args.vehicle_label,
        "vehicle_blueprint": args.vehicle_blueprint,
        "dynamics_vector": dynamics_vector.tolist(),
        "dynamics_manifest": str(Path(args.vehicle_dynamics_manifest).resolve()),
        "scenario_file": str(Path(args.scenario_file).resolve()) if args.scenario_file else None,
        "town": args.town,
        "host": args.host,
        "port": args.port,
        "dt": args.dt,
        "gamma": args.gamma,
        "seed": args.seed,
        "episodes": args.episodes,
        "controller": "perturbed_route_follower_v1",
        "steer_noise_std": args.steer_noise_std,
        "longitudinal_noise_std": args.longitudinal_noise_std,
        "noise_persistence": args.noise_persistence,
        "episode_summaries": episode_summaries,
    }
    output, sidecar = write_dataset(
        args.output,
        obs4=obs4,
        dynamics=dynamics,
        targets=target_array,
        metadata=metadata,
    )
    print(json.dumps({"output": str(output), "metadata": str(sidecar), "samples": len(obs4)}))


if __name__ == "__main__":
    main()
