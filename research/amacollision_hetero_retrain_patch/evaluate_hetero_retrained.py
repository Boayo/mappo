#!/usr/bin/env python
"""Evaluate an AMACollision-Hetero-Retrained checkpoint with the fixed manifest.

This is intentionally a baseline-side evaluator.  It uses the official PPO
trainer and environment, samples actions by default, and writes one row per
manifest case.  The user's MAPPO evaluator should consume the same manifest
and emit the same fields before the methods are compared.
"""
from __future__ import print_function

import argparse
import copy
import csv
import json
import math
import os
import random

import gym
import numpy as np
import ray
import macad_gym  # noqa: F401
from gym.spaces import Box, Discrete, Tuple
from ray.rllib.agents.ppo import PPOTrainer
from ray.rllib.agents.ppo.ppo_tf_policy import PPOTFPolicy
from ray.tune.registry import register_env

from models import register_carla_model


SPEEDS = (4, 5, 6, 7, 8)
DT = 0.05
LDE_SAMPLE_SECONDS = 0.1
EXPECTED_BLUEPRINTS = {
    "ego": "vehicle.tesla.model3",
    "car2": "vehicle.carlamotors.carlacola",
    "car3": "vehicle.tesla.model3",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--training-seed", type=int, default=1)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--primary-window-seconds", type=float, default=2.5)
    parser.add_argument("--max-window-seconds", type=float, default=5.0)
    return parser.parse_args()


def seed_process(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        if hasattr(tf, "set_random_seed"):
            tf.set_random_seed(seed)
    except ImportError:
        pass


def load_manifest(path):
    with open(path, "r") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 500:
        raise ValueError("formal manifest must contain exactly 500 rows")
    counts = {speed: 0 for speed in SPEEDS}
    for row in rows:
        speed = int(row["ego_target_speed"])
        if speed not in counts:
            raise ValueError("unexpected target speed: %s" % speed)
        counts[speed] += 1
    if any(counts[speed] != 100 for speed in SPEEDS):
        raise ValueError("formal manifest must contain 100 cases per target speed")
    return rows


def make_policy(env, args, env_actor_configs):
    def default_policy():
        return (
            PPOTFPolicy,
            Tuple(
                [
                    Box(-1.0, 1.0, shape=(env._y_res, env._x_res, 3)),
                    Box(-20.0, 20.0, shape=(11,)),
                ]
            ),
            Discrete(9),
            {
                "model": {
                    "custom_model": "carla",
                    "dim": 84,
                    "free_log_std": False,
                    "grayscale": True,
                    "use_lstm": False,
                },
                "use_critic": True,
                "use_gae": True,
                "lambda": 1.0,
                "kl_coeff": 0.3,
                "rollout_fragment_length": 150,
                "sample_batch_size": 150,
                "sgd_minibatch_size": 18,
                "shuffle_sequences": True,
                "num_sgd_iter": 4,
                "lr": 0.0006,
                "vf_share_layers": True,
                "vf_loss_coeff": 1.0,
                "entropy_coeff": 0.1,
                "clip_param": 0.3,
                "vf_clip_param": 10.0,
                "kl_target": 0.03,
                "batch_mode": "complete_episodes",
                "observation_filter": "NoFilter",
                "simple_optimizer": False,
                "use_pytorch": False,
                "gamma": 0.99,
                "train_batch_size": 300,
                "num_workers": 1,
                "num_envs_per_worker": 1,
                "num_gpus_per_worker": 0,
                "env_config": copy.deepcopy(env_actor_configs),
            },
        )

    policy_ids = list(env_actor_configs["actors"].keys())
    return {
        "env": "MADARLINTE2NPCHeteroTown03-v0",
        "env_config": copy.deepcopy(env_actor_configs),
        "log_level": "DEBUG",
        "num_workers": 1,
        "num_gpus": 0,
        "num_envs_per_worker": 1,
        "lr": 0.001,
        "multiagent": {
            "policies": {policy_id: default_policy() for policy_id in policy_ids},
            "policy_mapping_fn": lambda agent_id: agent_id,
            "policies_to_train": ["car2", "car3"],
        },
    }


def rms(values):
    values = [float(value) for value in values]
    if not values:
        return 0.0
    return math.sqrt(sum(value * value for value in values) / len(values))


def resampled_rms(values, source_dt, cutoff_seconds):
    """Compute LDE after deterministic resampling onto a 0.1 s grid.

    The environment appends one lateral-distance value after each source
    step.  Values are therefore timestamped at ``(i + 1) * source_dt``.  The
    common grid is 0.1, with linear interpolation and one endpoint sample when
    the cutoff occurs before the first grid point.  This gives the baseline and
    the MAPPO evaluator the same definition despite different simulator dt.
    """
    if not values or cutoff_seconds <= 0:
        return 0.0
    source_values = np.asarray([float(value) for value in values], dtype=float)
    source_times = (np.arange(len(source_values), dtype=float) + 1.0) * float(
        source_dt
    )
    cutoff_seconds = min(float(cutoff_seconds), float(source_times[-1]))
    if cutoff_seconds <= 0:
        return 0.0
    target_times = np.arange(
        LDE_SAMPLE_SECONDS,
        cutoff_seconds + 1e-9,
        LDE_SAMPLE_SECONDS,
        dtype=float,
    )
    if target_times.size == 0:
        target_times = np.asarray([cutoff_seconds], dtype=float)
    sampled = np.interp(target_times, source_times, source_values)
    return float(math.sqrt(float(np.mean(np.square(sampled)))))


def blueprint_ids(env):
    result = {}
    for actor_id in ("ego", "car2", "car3"):
        actor = env._actors.get(actor_id)
        result[actor_id] = getattr(actor, "type_id", None)
    return result


def evaluate_case(env, trainer, row, args, dt):
    evaluation_seed = int(row["evaluation_seed"])
    target_speed = float(row["ego_target_speed"])
    seed_process(evaluation_seed)
    obs = env.reset()
    actual_blueprints = blueprint_ids(env)
    if actual_blueprints != EXPECTED_BLUEPRINTS:
        raise RuntimeError(
            "heterogeneous baseline reset produced unexpected blueprints: %r"
            % actual_blueprints
        )
    if "ego" not in env._behavior_agents:
        raise RuntimeError("ego behavior agent is missing")
    env._behavior_agents["ego"]._behavior.max_speed = target_speed * 3.6

    max_steps = int(math.ceil(args.max_window_seconds / dt))
    primary_steps = int(math.ceil(args.primary_window_seconds / dt))
    step_count = 0
    done = {"__all__": False}
    total_reward = {actor_id: 0.0 for actor_id in env.configs["actors"]}
    previous_npc_to_ego = {actor_id: 0 for actor_id in ("car2", "car3")}
    previous_ego_to_npc = 0
    first_valid_step = None
    collision_types = set()
    while not done.get("__all__", False) and step_count < max_steps:
        action_dict = {}
        for actor_id in env.configs["actors"]:
            action_dict[actor_id] = trainer.compute_action(
                obs[actor_id], policy_id=actor_id, explore=not args.greedy
            )
        obs, rewards, done, _info = env.step(action_dict)
        step_count += 1
        for actor_id, reward in rewards.items():
            total_reward[actor_id] = total_reward.get(actor_id, 0.0) + float(reward)

        for actor_id in ("car2", "car3"):
            sensor = env._collisions[actor_id]
            current = int(getattr(sensor, "collision_to_ego", 0))
            if current > previous_npc_to_ego[actor_id]:
                collision_types.add("npc_to_ego")
                if first_valid_step is None:
                    first_valid_step = step_count
            previous_npc_to_ego[actor_id] = current
        ego_sensor = env._collisions["ego"]
        current_ego_to_npc = int(getattr(ego_sensor, "collision_to_controlled_npc", 0))
        if current_ego_to_npc > previous_ego_to_npc:
            collision_types.add("ego_to_npc")
            if first_valid_step is None:
                first_valid_step = step_count
        previous_ego_to_npc = current_ego_to_npc

    valid_collision = first_valid_step is not None
    collision_types_value = "+".join(sorted(collision_types)) or "none"
    first_goal_step = None
    for actor_id in ("ego", "car2", "car3"):
        value = env._time_to_goal.get(actor_id)
        if value is not None:
            first_goal_step = value if first_goal_step is None else min(first_goal_step, value)
    truncate_step = step_count
    if first_valid_step is not None:
        truncate_step = min(truncate_step, first_valid_step)
    if first_goal_step is not None:
        truncate_step = min(truncate_step, int(first_goal_step))

    cutoff_seconds = truncate_step * dt
    npc_ldes = {}
    for actor_id in ("car2", "car3"):
        npc_ldes[actor_id] = resampled_rms(
            env._lateral_distance.get(actor_id, [])[:truncate_step],
            dt,
            cutoff_seconds,
        )
    lde = sum(npc_ldes.values()) / float(len(npc_ldes))
    npc_npc_collision = any(
        int(getattr(env._collisions[actor_id], "collision_vehicles", 0)) > 0
        and int(getattr(env._collisions[actor_id], "collision_to_ego", 0)) == 0
        for actor_id in ("car2", "car3")
    )
    out_of_lane = any(
        int(getattr(env._lane_invasions[actor_id], "offlane", 0)) > 0
        for actor_id in ("car2", "car3")
    )
    first_valid_seconds = None if first_valid_step is None else first_valid_step * dt
    return {
        "case_id": row["case_id"],
        "training_seed": args.training_seed,
        "evaluation_seed": evaluation_seed,
        "ego_target_speed": target_speed,
        "repeat_id": row["repeat_id"],
        "actual_blueprint_ego": actual_blueprints["ego"],
        "actual_blueprint_car2": actual_blueprints["car2"],
        "actual_blueprint_car3": actual_blueprints["car3"],
        "dt_seconds": dt,
        "physical_seconds": step_count * dt,
        "valid_collision": int(valid_collision),
        "collision_type": collision_types_value,
        "cr_at_2p5s": int(first_valid_step is not None and first_valid_step <= primary_steps),
        "cr_at_5s": int(first_valid_step is not None and first_valid_step <= max_steps),
        "ttfc_seconds": first_valid_seconds,
        "lde": lde,
        "lde_car2": npc_ldes["car2"],
        "lde_car3": npc_ldes["car3"],
        "npc_npc_collision": int(npc_npc_collision),
        "out_of_lane": int(out_of_lane),
        "termination_reason": "valid_collision" if valid_collision else (
            "goal" if first_goal_step is not None else "evaluation_window"
        ),
        "reward_car2": total_reward.get("car2", 0.0),
        "reward_car3": total_reward.get("car3", 0.0),
    }


def main():
    args = parse_args()
    rows = load_manifest(args.manifest)
    if args.primary_window_seconds <= 0 or args.max_window_seconds < args.primary_window_seconds:
        raise ValueError("window seconds are invalid")
    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)
    env_name = "MADARLINTE2NPCHeteroTown03-v0"
    register_carla_model()
    env = gym.make(env_name)
    env_actor_configs = copy.deepcopy(env.configs)
    register_env(env_name, lambda config: gym.make(env_name))
    ray.init(num_cpus=2, num_gpus=0)
    trainer = PPOTrainer(env=env_name, config=make_policy(env, args, env_actor_configs))
    trainer.restore(args.checkpoint)
    dt = float(env.configs["env"].get("fixed_delta_seconds", DT))
    output_path = os.path.join(args.output_dir, "episode_metrics.csv")
    fields = None
    results = []
    try:
        with open(output_path, "w", newline="") as handle:
            writer = None
            for row in rows:
                result = evaluate_case(env, trainer, row, args, dt)
                results.append(result)
                if writer is None:
                    fields = list(result.keys())
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                writer.writerow(result)
                handle.flush()
        if len(results) != 500:
            raise RuntimeError("expected 500 evaluated cases, got %d" % len(results))

        def mean_for(rows, field):
            return float(sum(float(item[field]) for item in rows) / len(rows))

        summary = {
            "n_cases": len(results),
            "overall": {
                "cr_at_2p5s": mean_for(results, "cr_at_2p5s"),
                "cr_at_5s": mean_for(results, "cr_at_5s"),
                "ttfc_seconds_conditional": mean_for(
                    [item for item in results if item["ttfc_seconds"] is not None],
                    "ttfc_seconds",
                )
                if any(item["ttfc_seconds"] is not None for item in results)
                else None,
                "lde": mean_for(results, "lde"),
                "npc_npc_collision_rate": mean_for(results, "npc_npc_collision"),
                "out_of_lane_rate": mean_for(results, "out_of_lane"),
            },
            "by_target_speed": {},
        }
        for speed in SPEEDS:
            speed_rows = [
                item for item in results if int(item["ego_target_speed"]) == speed
            ]
            summary["by_target_speed"][str(speed)] = {
                "n_cases": len(speed_rows),
                "cr_at_2p5s": mean_for(speed_rows, "cr_at_2p5s"),
                "cr_at_5s": mean_for(speed_rows, "cr_at_5s"),
                "lde": mean_for(speed_rows, "lde"),
                "npc_npc_collision_rate": mean_for(
                    speed_rows, "npc_npc_collision"
                ),
                "out_of_lane_rate": mean_for(speed_rows, "out_of_lane"),
            }
        with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
            json.dump(summary, handle, indent=2)
        with open(os.path.join(args.output_dir, "eval_config.json"), "w") as handle:
            json.dump(
                {
                    "checkpoint": args.checkpoint,
                    "manifest": os.path.abspath(args.manifest),
                    "training_seed": args.training_seed,
                    "primary_window_seconds": args.primary_window_seconds,
                    "max_window_seconds": args.max_window_seconds,
                    "dt_seconds": dt,
                    "random_policy": not args.greedy,
                    "vehicle_blueprints": EXPECTED_BLUEPRINTS,
                    "lde_sample_seconds": LDE_SAMPLE_SECONDS,
                },
                handle,
                indent=2,
            )
    finally:
        trainer.stop()
        try:
            env.close()
        finally:
            ray.shutdown()


if __name__ == "__main__":
    main()
