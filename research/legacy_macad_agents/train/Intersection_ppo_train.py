#!/bin/env python
'''
cnn model :mnih15, not mnih15_shared_weights
"vf_share_layers": False,
rewardFunction: advrs
除了使用 LSTM，您还可以使用 "preprocessor_pref": "deepmind" 来启用帧堆叠。
'''
import gym
import argparse
import os
import sys
from pathlib import Path
from pprint import pprint

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = PROJECT_ROOT / "src"
TRAIN_DIR = Path(__file__).resolve().parent
for candidate in (str(SRC_ROOT), str(TRAIN_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import macad_gym  # noqa F401

import cv2
import numpy as np
import ray
import ray.tune as tune
from gym.spaces import Box, Discrete, Tuple, Dict
# from env_wrappers import wrap_deepmind
from models import register_mnih15_net, register_mnih15_shared_weights_net, register_carla_model, register_carla_imitation_model

from ray.rllib.agents.ppo.ppo_tf_policy import PPOTFPolicy  # 0.8.5
from ray.rllib.agents.callbacks import DefaultCallbacks
from ray.rllib.models.catalog import ModelCatalog
from ray.rllib.models.preprocessors import Preprocessor
from ray.tune import register_env
from ray.tune import CLIReporter
import time
# import tensorflow as tf
# from tensorboardX import SummaryWriter

import datetime

start_time = datetime.datetime.now()
print("start-time", start_time)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--env",
    default="Town03I3C2_measure_continuous-v0",
    help="Name Gym env. Used only in debug mode. Default=PongNoFrameskip-v4")
parser.add_argument(
    "--disable-comet",
    action="store_true",
    help="Disables comet logging. Used for local smoke tests")
parser.add_argument(
    "--num-workers",
    default=1,  # 2 #fix
    type=int,
    help="Num workers (CPU cores) to use")
parser.add_argument(
    "--num-gpus", default=0, type=int, help="Number of gpus to use. Default=2")
parser.add_argument(
    "--sample-bs-per-worker",  # one iteration
    default=120,
    type=int,
    help="Number of samples in a batch per worker. Default=50")
parser.add_argument(
    "--train-bs",
    default=240,
    type=int,
    help="Train batch size. Use as per available GPU mem. Default=500")
parser.add_argument(
    "--envs-per-worker",
    default=1,
    type=int,
    help="Number of env instances per worker. Default=10")
parser.add_argument(
    "--notes",
    default=None,
    help="Custom experiment description to be added to comet logs")
parser.add_argument(
    "--model-arch",
    default="carla_imitation_model",
    help="Model architecture to use. Default=carla")
parser.add_argument(
    "--num-steps",
    default=1000000,
    type=int,
    help="Number of steps to train. Default=20M")
parser.add_argument(
    "--num-iters",
    default=1024,
    type=int,
    help="Number of training iterations. Default=20")
parser.add_argument(
    "--log-graph",
    action="store_true",
    help="Write TF graph on Tensorboard for debugging", default=True)
parser.add_argument(
    "--num-framestack",
    type=int,
    default=4,
    help="Number of obs frames to stack")
parser.add_argument(
    "--debug", action="store_true", help="Run in debug-friendly mode", default=False)
parser.add_argument(
    "--redis-address",
    default=None,
    help="Address of ray head node. Be sure to start ray with"
         "ray start --redis-address <...> --num-gpus<.> before running this script")
parser.add_argument(
    "--use-lstm", action="store_true", help="Append a LSTM cell to the model", default=True)

args = parser.parse_args()

model_name = "carla_imitation_model"
register_carla_imitation_model()
# Used only in debug mode
env_name = 'Town03I4C2B1P4-v0'
env = gym.make(env_name)

env_actor_configs = env.configs
num_framestack = args.num_framestack
# env_config["env"]["render"] = False


def env_creator(env_config):
    project_root = Path(__file__).resolve().parents[4]
    src_root = project_root / "src"
    train_dir = Path(__file__).resolve().parent
    for candidate in (str(src_root), str(train_dir)):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)

    import macad_gym
    env = gym.make("Town03I4C2B1P4-v0")

    # Apply wrappers to: convert to Grayscale, resize to 84 x 84,
    # stack frames & some more op

    return env


register_env(env_name, lambda config: env_creator(config))

METRIC_GUIDE = [
    ("custom_metrics/car1_total_blocks_mean", "Lower is better: how often car1 is fully blocked by Phase 3 in one episode."),
    ("custom_metrics/car2_total_blocks_mean", "Lower is better: how often car2 is fully blocked by Phase 3 in one episode."),
    ("custom_metrics/car3_total_blocks_mean", "Lower is better: how often car3 is fully blocked by Phase 3 in one episode."),
    ("custom_metrics/car1_collision_to_ego_mean", "Lower is better: cumulative car1-to-ego collisions at episode end."),
    ("custom_metrics/car2_collision_to_ego_mean", "Lower is better: cumulative car2-to-ego collisions at episode end."),
    ("custom_metrics/car3_collision_to_ego_mean", "Lower is better: cumulative car3-to-ego collisions at episode end."),
    ("custom_metrics/car1_goal_reached_mean", "Higher is better: whether car1 reached its route goal this episode."),
    ("custom_metrics/car2_goal_reached_mean", "Higher is better: whether car2 reached its route goal this episode."),
    ("custom_metrics/car3_goal_reached_mean", "Higher is better: whether car3 reached its route goal this episode."),
    ("custom_metrics/car1_distance_to_goal_mean", "Lower is better: final remaining distance for car1."),
    ("custom_metrics/car2_distance_to_goal_mean", "Lower is better: final remaining distance for car2."),
    ("custom_metrics/car3_distance_to_goal_mean", "Lower is better: final remaining distance for car3."),
]


class HierarchicalTrainingCallbacks(DefaultCallbacks):
    """Collect per-agent convergence metrics for heterogeneous adversaries."""

    ADVERSARY_IDS = ("car1", "car2", "car3")

    @staticmethod
    def _episode_from_args(args, kwargs):
        if kwargs:
            return kwargs.get("episode")
        if args:
            info = args[0]
            if isinstance(info, dict):
                return info.get("episode")
        return None

    def on_episode_start(self, *args, **kwargs):
        episode = self._episode_from_args(args, kwargs)
        if episode is None:
            return
        episode.user_data["blocks"] = {agent_id: 0 for agent_id in self.ADVERSARY_IDS}
        episode.user_data["aeb_triggers"] = {agent_id: 0 for agent_id in self.ADVERSARY_IDS}

    def on_episode_step(self, *args, **kwargs):
        episode = self._episode_from_args(args, kwargs)
        if episode is None:
            return
        for agent_id in self.ADVERSARY_IDS:
            try:
                info = episode.last_info_for(agent_id)
            except Exception:
                info = None
            if not isinstance(info, dict):
                continue
            interceptor = info.get("interceptor")
            if not isinstance(interceptor, dict):
                continue
            if bool(interceptor.get("all_blocked", False)):
                episode.user_data["blocks"][agent_id] += 1
            if bool(interceptor.get("aeb_triggered", False)):
                episode.user_data["aeb_triggers"][agent_id] += 1

    def on_episode_end(self, *args, **kwargs):
        episode = self._episode_from_args(args, kwargs)
        if episode is None:
            return

        for agent_id in self.ADVERSARY_IDS:
            info = None
            try:
                info = episode.last_info_for(agent_id)
            except Exception:
                info = None
            if not isinstance(info, dict):
                continue

            episode.custom_metrics[f"{agent_id}_total_blocks"] = float(episode.user_data["blocks"].get(agent_id, 0))
            episode.custom_metrics[f"{agent_id}_aeb_triggers"] = float(episode.user_data["aeb_triggers"].get(agent_id, 0))
            episode.custom_metrics[f"{agent_id}_collision_to_ego"] = float(info.get("collision_to_ego", 0.0))
            episode.custom_metrics[f"{agent_id}_collision_vehicles"] = float(info.get("collision_vehicles", 0.0))
            episode.custom_metrics[f"{agent_id}_collision_other"] = float(info.get("collision_other", 0.0))
            episode.custom_metrics[f"{agent_id}_distance_to_goal"] = float(info.get("distance_to_goal", 0.0))
            episode.custom_metrics[f"{agent_id}_goal_reached"] = 1.0 if info.get("next_command") == "REACH_GOAL" else 0.0
            episode.custom_metrics[f"{agent_id}_reward"] = float(info.get("reward", 0.0))
            episode.custom_metrics[f"{agent_id}_road_completion"] = float(info.get("road_completion", 0.0))
            episode.custom_metrics[f"{agent_id}_lateral_distance"] = float(info.get("lateral_distance", 0.0))
            episode.custom_metrics[f"{agent_id}_offlane"] = float(info.get("intersection_offroad", 0.0)) + float(info.get("intersection_otherlane", 0.0))

            interceptor = info.get("interceptor")
            if isinstance(interceptor, dict):
                if interceptor.get("selected_weight") is not None:
                    episode.custom_metrics[f"{agent_id}_selected_weight"] = float(interceptor.get("selected_weight", 0.0))
                if interceptor.get("selected_route_score") is not None:
                    episode.custom_metrics[f"{agent_id}_selected_route_score"] = float(interceptor.get("selected_route_score", 0.0))
                if interceptor.get("selected_min_value") is not None:
                    episode.custom_metrics[f"{agent_id}_selected_min_value"] = float(interceptor.get("selected_min_value", 0.0))
                episode.custom_metrics[f"{agent_id}_interceptor_penalty"] = float(interceptor.get("penalty_applied", 0.0))


config = {
    # Model and preprocessor options.
    "model": {
        "custom_model": model_name,
        "custom_options": {
            # Custom notes for the experiment
            "notes": {
                "args": vars(args)
            },
        },
        # NOTE:Wrappers are applied by RLlib if custom_preproc is NOT specified
        # "custom_preprocessor": "sq_im_84",
        "dim": 88,
        "free_log_std": False,  # if args.discrete_actions else True,
        "grayscale": True,
    },

    "env_config": env_actor_configs
}


def default_policy():
    env_actor_configs["env"]["render"] = True
    config = {
        # Model and preprocessor options.
        "model": {
            "custom_model": model_name,
            "custom_options": {
                # Custom notes for the experiment
                "notes": {
                    "args": vars(args)
                },
            },
            # NOTE:Wrappers are applied by RLlib if custom_preproc is NOT specified
            # "custom_preprocessor": "sq_im_84",
            "dim": 84,
            "free_log_std": False,  # if args.discrete_actions else True,
            "grayscale": True,
            # conv_filters to be used with the custom CNN model.
            # "conv_filters": [[16, [4, 4], 2], [32, [3, 3], 2], [16, [3, 3], 2]]
            #use LSTM
            "use_lstm": True,
            "lstm_cell_size": 64,
            "lstm_use_prev_action_reward": True,
        },
        # Should use a critic as a baseline (otherwise don't use value baseline;
        # required for using GAE).
        "use_critic": True,
        # If true, use the Generalized Advantage Estimator (GAE)
        # with a value function, see https://arxiv.org/pdf/1506.02438.pdf.
        "use_gae": True,
        # The GAE(lambda) parameter.
        "lambda": 1.0,
        # Initial coefficient for KL divergence.
        "kl_coeff": 0.3,

        "rollout_fragment_length": args.sample_bs_per_worker,
        "sgd_minibatch_size": 18,
        # Whether to shuffle sequences in the batch when training (recommended).
        "shuffle_sequences": True,
        # Number of SGD iterations in each outer loop (i.e., number of epochs to
        # execute per train batch).
        "num_sgd_iter": 4,
        # Stepsize of SGD.
        # tune.grid_search([0.01, 0.001, 0.0001])
        "lr": 0.0005,
        # Learning rate schedule.
        # "lr_schedule": None,
        # Share layers for value function. If you set this to True, it's important
        # to tune vf_loss_coeff.
        "vf_share_layers": True,
        # Coefficient of the value function loss. IMPORTANT: you must tune this if
        # you set vf_share_layers: True.
        "vf_loss_coeff": 1.0,
        # Coefficient of the entropy regularizer.
        "entropy_coeff": 0.1,
        # Decay schedule for the entropy regularizer.
        "entropy_coeff_schedule": None,
        # PPO clip parameter.
        "clip_param": 0.3,
        # Clip param for the value function. Note that this is sensitive to the
        # scale of the rewards. If your expected V is large, increase this.
        "vf_clip_param": 10.0,
        # If specified, clip the global norm of use_lstmgradients by this amount.
        "grad_clip": None,
        # Target value for KL divergence.
        "kl_target": 0.03,
        # Whether to rollout "complete_episodes" or "truncate_episodes".
        "batch_mode": "complete_episodes",
        # Which observation filter to apply to the observation.
        "observation_filter": "NoFilter",
        # Uses the sync samples optimizer instead of the multi-gpu one. This is
        # usually slower, but you might want to try it if you run into issues with
        # the default optimizer.
        "simple_optimizer": False,
        # Use PyTorch as framework?
        "use_pytorch": False,

        # Discount factor of the MDP.
        "gamma": 0.99,
        # Number of steps after which the episode is forced to terminate. Defaults
        # to `env.spec.max_episode_steps` (if present) for Gym envs.
        "horizon": 512,
        "sample_batch_size":
            args.sample_bs_per_worker,
        "train_batch_size":
            args.train_bs,
        # "rollout_fragment_length": 128,
        "num_workers":
            args.num_workers,
        # Number of environments to evaluate vectorwise per worker.
        "num_envs_per_worker":
            args.envs_per_worker,
        # "num_cpus_per_worker":
        #     1,
        "num_gpus_per_worker":
            0,
        "env_config": env_actor_configs
    }

    # pprint (config)
    return (PPOTFPolicy,
            Tuple(
                [
                    Box(0.0,1.0,shape=(512,)),  # image feature
                    Box(-20.0, 20.0, shape=(11,)),  # forward_speed, dist to ego, direction to ego(x/y axis),
                ]
            ),
            Discrete(9),
            config)


# pprint (args.checkpoint_path)
# pprint(os.path.isfile(args.checkpoint_path))

checkpoint_path="/home/ubuntu22/ray_results/Intersection_ppo_LSTM_advr5_Dec14/PPO_Town03I4C2B1P4-v0_0_2026-03-12_15-44-273ql4qp0z/checkpoint_200/checkpoint-200"

if "# restore=checkpoint_path," in Path(__file__).read_text():
    print("[INFO] Training mode: from scratch (restore disabled)")
else:
    print(f"[INFO] Training mode: restore from {checkpoint_path}")

print("[INFO] Hierarchical training metrics to watch:")
for metric_name, metric_hint in METRIC_GUIDE:
    print(f"  - {metric_name}: {metric_hint}")

progress_reporter = CLIReporter(
    metric_columns=[
        "training_iteration",
        "timesteps_total",
        "episode_reward_mean",
        "custom_metrics/car1_total_blocks_mean",
        "custom_metrics/car2_total_blocks_mean",
        "custom_metrics/car3_total_blocks_mean",
        "custom_metrics/car1_collision_to_ego_mean",
        "custom_metrics/car2_collision_to_ego_mean",
        "custom_metrics/car3_collision_to_ego_mean",
        "custom_metrics/car1_goal_reached_mean",
        "custom_metrics/car2_goal_reached_mean",
        "custom_metrics/car3_goal_reached_mean",
    ]
)

analysis = tune.run(
    "PPO",
    name="Intersection_ppo_LSTM_advr5_Dec14",
    stop={
        "training_iteration": 10000,
        "timesteps_total": 5000000,
        "episodes_total": 5000,
    },
    config={
        "env":env_name,
        "log_level": "DEBUG",
        # "num_sgd_iter": 10,  # Enables Experience Replay
        "multiagent": {
            "policies": {
                id: default_policy()
                for id in env_actor_configs["actors"].keys() #if id != "ego"
            },
            "policy_mapping_fn":
                tune.function(lambda agent_id: agent_id ),
            "policies_to_train": ["car1", "car2", "car3"],
        },
        "env_config": env_actor_configs,
        "callbacks": HierarchicalTrainingCallbacks,
        "num_workers": 1,
        "num_gpus": 0,#args.num_gpus,
        "num_envs_per_worker": args.envs_per_worker,
        "sample_batch_size": args.sample_bs_per_worker,
        "train_batch_size": args.train_bs,
        # "horizon": 512,
        "lr": 0.0005
        # "lr": tune.grid_search([0.01, 0.001, 0.0001]),
        # "horizon": 512, #yet to be fixed
        # "framework": "tf"
    },
    checkpoint_freq=50,
    checkpoint_at_end=True,
    # restore=checkpoint_path,
    progress_reporter=progress_reporter,
)

best_trial = None
best_score = None
for trial in getattr(analysis, "trials", []):
    result = getattr(trial, "last_result", {}) or {}
    custom_metrics = result.get("custom_metrics", {}) or {}
    score_components = {}
    convergence_score = 0.0
    for agent_id in HierarchicalTrainingCallbacks.ADVERSARY_IDS:
        agent_components = {
            "road_completion": float(custom_metrics.get(f"{agent_id}_road_completion_mean", 0.0)),
            "blocks": float(custom_metrics.get(f"{agent_id}_total_blocks_mean", 0.0)),
            "aeb": float(custom_metrics.get(f"{agent_id}_aeb_triggers_mean", 0.0)),
            "collision_to_ego": float(custom_metrics.get(f"{agent_id}_collision_to_ego_mean", 0.0)),
        }
        score_components[agent_id] = agent_components
        convergence_score += (
            agent_components["road_completion"]
            - 0.2 * agent_components["blocks"]
            - 0.1 * agent_components["aeb"]
            - 0.25 * agent_components["collision_to_ego"]
        )
    if best_score is None or convergence_score > best_score:
        best_score = convergence_score
        best_trial = (trial, result, score_components, convergence_score)

if best_trial is not None:
    trial, result, score_components, convergence_score = best_trial
    print("[INFO] Best-checkpoint reference rule:")
    print("  score = sum_i(road_completion_i - 0.2*blocks_i - 0.1*aeb_i - 0.25*collision_to_ego_i)")
    print(f"[INFO] Best trial id: {getattr(trial, 'trial_id', 'unknown')}")
    print(f"[INFO] Best trial logdir: {getattr(trial, 'logdir', 'unknown')}")
    print(f"[INFO] Best convergence score: {convergence_score:.6f}")
    for agent_id in HierarchicalTrainingCallbacks.ADVERSARY_IDS:
        agent_components = score_components[agent_id]
        print(f"[INFO]   {agent_id}_road_completion_mean={agent_components['road_completion']:.6f}")
        print(f"[INFO]   {agent_id}_total_blocks_mean={agent_components['blocks']:.6f}")
        print(f"[INFO]   {agent_id}_aeb_triggers_mean={agent_components['aeb']:.6f}")
        print(f"[INFO]   {agent_id}_collision_to_ego_mean={agent_components['collision_to_ego']:.6f}")
    checkpoint_manager = getattr(trial, 'checkpoint_manager', None)
    best_checkpoint = None
    if checkpoint_manager is not None:
        best_checkpoint = getattr(getattr(checkpoint_manager, 'newest_checkpoint', None), 'value', None)
    if best_checkpoint is None:
        best_checkpoint = result.get('checkpoint')
    if best_checkpoint is not None:
        print(f"[INFO] Reference checkpoint path: {best_checkpoint}")

end_time = datetime.datetime.now()
print("endtime:", end_time)

time_delta = end_time - start_time
hours = time_delta.total_seconds() / 3600
print("training time:", hours)

ray.shutdown()