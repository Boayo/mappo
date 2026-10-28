#!/usr/bin/env python
"""Two-stage PPO retraining for the fixed Tesla/CarlaCola/Tesla baseline.

This entry point deliberately uses the legacy RLlib PPO trainer used by the
official AMACollision script. Stage 1 starts from scratch with the normal-
driving ``corl2017`` reward; stage 2 restores the complete stage-1 trainer
checkpoint and continues with ``madarl``. ``--stop-timesteps`` is a cumulative
``timesteps_total`` target.
"""
from __future__ import print_function

import argparse
import copy
import datetime
import json
import os
import random

import gym
import numpy as np
import ray
import macad_gym  # noqa: F401  (registers the environment IDs)
from gym.spaces import Box, Discrete, Tuple
from ray.rllib.agents.ppo import PPOTrainer
from ray.rllib.agents.ppo.ppo_tf_policy import PPOTFPolicy
from ray.tune.registry import register_env

from models import register_carla_model


# Explicit right-click defaults. The formal baseline uses one fixed training
# seed; evaluation cases retain their separate fixed evaluation seeds.
DEFAULT_STAGE = 1
FIXED_TRAINING_SEED = 1
STAGE_REWARD_FUNCTIONS = {1: "corl2017", 2: "madarl"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        type=int,
        choices=(1, 2),
        default=DEFAULT_STAGE,
        help="1=normal-driving cooperative reward, 2=adversarial reward",
    )
    parser.add_argument(
        "--stop-timesteps",
        type=int,
        default=None,
        help=(
            "cumulative RLlib timesteps_total target; defaults to 280000 for "
            "stage 1 and 800000 for stage 2"
        ),
    )
    parser.add_argument(
        "--resume-checkpoint",
        default=None,
        help="stage-1 final checkpoint; required for stage 2",
    )
    parser.add_argument(
        "--resume-base-timesteps",
        type=int,
        default=280000,
        help="minimum cumulative timesteps expected after restoring stage 1",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for JSONL logs, metadata, and checkpoints",
    )
    parser.add_argument(
        "--checkpoint-milestones",
        default="200000,400000,600000,800000",
        help="cumulative timesteps at which a checkpoint is saved",
    )
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--num-gpus", type=int, default=0)
    parser.add_argument("--envs-per-worker", type=int, default=1)
    parser.add_argument("--sample-bs-per-worker", type=int, default=150)
    parser.add_argument("--train-bs", type=int, default=300)
    return parser.parse_args()


def parse_milestones(value):
    milestones = sorted(set(int(item.strip()) for item in value.split(",") if item.strip()))
    if not milestones or any(item <= 0 for item in milestones):
        raise ValueError("checkpoint milestones must be positive integers")
    return milestones


def write_json(path, value):
    with open(path, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def write_jsonl(handle, value):
    handle.write(json.dumps(value, sort_keys=True, default=str) + "\n")
    handle.flush()


def seed_process(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        if hasattr(tf, "set_random_seed"):
            tf.set_random_seed(seed)
    except ImportError:
        pass


def main():
    args = parse_args()
    args.seed = FIXED_TRAINING_SEED
    seed_process(args.seed)

    target_timesteps = args.stop_timesteps
    if target_timesteps is None:
        target_timesteps = 280000 if args.stage == 1 else 800000
    if target_timesteps <= 0:
        raise ValueError("--stop-timesteps must be positive")
    if args.stage == 2 and not args.resume_checkpoint:
        raise ValueError("stage 2 requires --resume-checkpoint")
    if args.stage == 1 and args.resume_checkpoint:
        raise ValueError("stage 1 must start from scratch")
    if args.resume_checkpoint and not os.path.exists(args.resume_checkpoint):
        raise IOError("checkpoint does not exist: %s" % args.resume_checkpoint)

    milestones = parse_milestones(args.checkpoint_milestones)
    env_name = (
        "MADARLINTE2NPCHeteroTown03Stage1-v0"
        if args.stage == 1
        else "MADARLINTE2NPCHeteroTown03-v0"
    )
    reward_name = STAGE_REWARD_FUNCTIONS[args.stage]
    if args.output_dir is None:
        args.output_dir = os.path.join(
            "ray_results", "AMACollision-Hetero-Retrained", "seed%d" % args.seed,
            "stage%d" % args.stage,
        )
    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)

    register_carla_model()
    debug_env = gym.make(env_name)
    env_actor_configs = copy.deepcopy(debug_env.configs)
    try:
        debug_env.close()
    except Exception:
        # Some legacy Gym wrappers do not expose a close method cleanly.
        pass

    def env_creator(_config):
        env = gym.make(env_name)
        if hasattr(env, "seed"):
            env.seed(args.seed)
        return env

    register_env(env_name, env_creator)

    def default_policy():
        return (
            PPOTFPolicy,
            Tuple(
                [
                    Box(-1.0, 1.0, shape=(debug_env._y_res, debug_env._x_res, 3)),
                    Box(-20.0, 20.0, shape=(11,)),
                ]
            ),
            Discrete(9),
            {
                "model": {
                    "custom_model": "carla",
                    "custom_options": {"notes": {"seed": args.seed, "stage": args.stage}},
                    "dim": 84,
                    "free_log_std": False,
                    "grayscale": True,
                    "use_lstm": False,
                },
                "use_critic": True,
                "use_gae": True,
                "lambda": 1.0,
                "kl_coeff": 0.3,
                "rollout_fragment_length": args.sample_bs_per_worker,
                "sample_batch_size": args.sample_bs_per_worker,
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
                "train_batch_size": args.train_bs,
                "num_workers": args.num_workers,
                "num_envs_per_worker": args.envs_per_worker,
                "num_gpus_per_worker": 0,
                "env_config": copy.deepcopy(env_actor_configs),
            },
        )

    policy_ids = list(env_actor_configs["actors"].keys())
    config = {
        "env": env_name,
        "env_config": copy.deepcopy(env_actor_configs),
        "log_level": "DEBUG",
        "seed": args.seed,
        "num_workers": args.num_workers,
        "num_gpus": args.num_gpus,
        "num_envs_per_worker": args.envs_per_worker,
        "sample_batch_size": args.sample_bs_per_worker,
        "train_batch_size": args.train_bs,
        "lr": 0.001,
        "multiagent": {
            "policies": {policy_id: default_policy() for policy_id in policy_ids},
            "policy_mapping_fn": lambda agent_id: agent_id,
            "policies_to_train": ["car2", "car3"],
        },
    }

    # Ray 0.6/0.8 accepts the same PPOTrainer API used by the official script.
    ray.init(num_cpus=max(1, args.num_workers + 1), num_gpus=args.num_gpus)
    trainer = None
    log_path = os.path.join(args.output_dir, "training_results.jsonl")
    run_metadata = {
        "created_at": datetime.datetime.now().isoformat(),
        "stage": args.stage,
        "reward_function": reward_name,
        "seed": args.seed,
        "env_name": env_name,
        "target_timesteps_total": target_timesteps,
        "checkpoint_milestones": milestones,
        "resume_checkpoint": args.resume_checkpoint,
        "resume_base_timesteps": args.resume_base_timesteps,
        "policy_ids": policy_ids,
        "policies_to_train": ["car2", "car3"],
        "vehicle_blueprints": {
            "ego": "vehicle.tesla.model3",
            "car2": "vehicle.carlamotors.carlacola",
            "car3": "vehicle.tesla.model3",
        },
    }
    write_json(os.path.join(args.output_dir, "run_config.json"), run_metadata)

    try:
        trainer = PPOTrainer(env=env_name, config=config)
        if args.resume_checkpoint:
            trainer.restore(args.resume_checkpoint)

        policy_audit = {"policy_ids": policy_ids, "independent_car2_car3": None}
        try:
            policy_map = trainer.workers.local_worker().policy_map
            policy_audit["independent_car2_car3"] = (
                id(policy_map["car2"]) != id(policy_map["car3"])
            )
            policy_audit["policy_object_ids"] = {
                "car2": id(policy_map["car2"]),
                "car3": id(policy_map["car3"]),
            }
        except Exception as exc:
            policy_audit["audit_error"] = repr(exc)
        write_json(os.path.join(args.output_dir, "policy_audit.json"), policy_audit)
        if policy_audit.get("independent_car2_car3") is False:
            raise RuntimeError("car2 and car3 unexpectedly share a policy object")

        current_timesteps = -1
        first_result = True
        saved_milestones = set(
            milestone
            for milestone in milestones
            if args.stage == 2 and milestone <= args.resume_base_timesteps
        )
        with open(log_path, "w") as log_handle:
            while current_timesteps < target_timesteps:
                result = trainer.train()
                if "timesteps_total" not in result:
                    raise RuntimeError(
                        "RLlib result has no timesteps_total; do not infer the budget "
                        "from training_iteration"
                    )
                current_timesteps = int(result["timesteps_total"])
                if (
                    first_result
                    and args.stage == 2
                    and current_timesteps < args.resume_base_timesteps
                ):
                    raise RuntimeError(
                        "stage-2 restore did not preserve the stage-1 timestep "
                        "counter: got %d, expected at least %d"
                        % (current_timesteps, args.resume_base_timesteps)
                    )
                first_result = False
                record = {
                    "stage": args.stage,
                    "reward_function": reward_name,
                    "training_iteration": result.get("training_iteration"),
                    "timesteps_total": current_timesteps,
                    "agent_timesteps_total": result.get("agent_timesteps_total"),
                    "episodes_total": result.get("episodes_total"),
                    "episode_reward_mean": result.get("episode_reward_mean"),
                    "episode_len_mean": result.get("episode_len_mean"),
                }
                write_jsonl(log_handle, record)

                for milestone in milestones:
                    if milestone in saved_milestones or current_timesteps < milestone:
                        continue
                    checkpoint_dir = os.path.join(
                        args.output_dir, "checkpoints", "t%07d" % milestone
                    )
                    if not os.path.isdir(checkpoint_dir):
                        os.makedirs(checkpoint_dir)
                    checkpoint_path = trainer.save(checkpoint_dir)
                    metadata = dict(record)
                    metadata.update(
                        {
                            "requested_milestone": milestone,
                            "checkpoint_path": checkpoint_path,
                        }
                    )
                    write_json(
                        os.path.join(
                            args.output_dir, "checkpoint_t%07d.json" % milestone
                        ),
                        metadata,
                    )
                    saved_milestones.add(milestone)

            final_dir = os.path.join(args.output_dir, "final")
            if not os.path.isdir(final_dir):
                os.makedirs(final_dir)
            final_checkpoint = trainer.save(final_dir)
            write_json(
                os.path.join(args.output_dir, "final_checkpoint.json"),
                {
                    "stage": args.stage,
                    "reward_function": reward_name,
                    "timesteps_total": current_timesteps,
                    "checkpoint_path": final_checkpoint,
                    "resume_checkpoint": args.resume_checkpoint,
                },
            )
            print("final checkpoint:", final_checkpoint)
            print("timesteps_total:", current_timesteps)
    finally:
        if trainer is not None:
            trainer.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
