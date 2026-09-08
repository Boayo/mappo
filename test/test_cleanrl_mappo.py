from __future__ import annotations

import csv
import dataclasses
import json
import math
import pathlib
import importlib
import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cleanrl_mappo.core.buffer import MAPPOBuffer, masked_mean, masked_normalize
from cleanrl_mappo.core.candidate_generator import VectorizedCandidateGenerator, candidate_forward_distance
from cleanrl_mappo.core.candidate_generator_routeaware import RouteAwareCandidateGenerator
from cleanrl_mappo.core.config import MAPPOConfig, build_agent_spec, normalize_npc_reward_version
from cleanrl_mappo.core.dynamics_router import DynamicsBatchResult, masked_mean_over_time, select_candidate_indices
from cleanrl_mappo.core.dynamics_router_routeaware import RouteAwareDynamicsRouter
from cleanrl_mappo.integrations.macad.adapter import TJunctionAdapter
from cleanrl_mappo.core.exported_critic_torch import ExportedTorchCritic, resolve_asset_path
from cleanrl_mappo.core.vehicle_dynamics import (
    normalize_vehicle_dynamics_source,
    resolve_vehicle_dynamics_catalog,
    resolve_vehicle_role_override,
)
from cleanrl_mappo.integrations.macad.backend import LegacyMACADBackend
from cleanrl_mappo.integrations.registry import register_env_backend, unregister_env_backend
from cleanrl_mappo.core.networks import MAPPOPolicyValueNet
from cleanrl_mappo.core.visual_feature_cache import FrozenVisualFeatureCache
from cleanrl_mappo.core.planner_refs import PlannerRefBatch, planner_ref_dicts_to_tensor
from cleanrl_mappo.core.route_score_thresholds import (
    compute_route_score_threshold_payload,
    load_route_score_threshold_manifest,
    write_route_score_threshold_manifest,
)
from cleanrl_mappo.cli.train import load_checkpoint
from cleanrl_mappo.cli.train import (
    _build_episode_row,
    _new_episode_accumulator,
    _summarize_completed_episodes,
    build_episode_metrics_header,
    build_metrics_header,
)
import cleanrl_mappo.cli.dt_alignment as dt_alignment_cli
import cleanrl_mappo.cli.evaluate as eval_cli
import cleanrl_mappo.cli.check_3090_env as check_3090_env_cli
import cleanrl_mappo.cli.validate_server_run as validate_server_run_cli
import cleanrl_mappo.cli.train as train_cli
from cleanrl_mappo.utils.checkpointing import append_csv_row
from cleanrl_mappo.utils.vehicle_dynamics_calibration import (
    assess_longitudinal_trace_quality,
    build_calibrated_vehicle_entry,
    delta_max_from_snapshot,
    fit_a_max,
    fit_brake_max,
    fit_launch_throttle_min,
    fit_speed_max_operating,
    physics_control_to_snapshot,
    summarize_lateral_probe,
    summarize_lateral_probe_suite,
    wheelbase_from_snapshot,
)
from cleanrl_mappo.runtime.carla.scenarios import Scenarios
from research.offline_critic_pretrain.phase2_common import rollout_candidate_states


def _fake_critic_obs_dict(
    obs_dict,
    state_dict,
    controlled_agents,
    alive_mask=None,
):
    alive_mask = alive_mask or {agent_id: 1.0 for agent_id in controlled_agents}
    critic_obs = {}
    for agent_id in controlled_agents:
        actor_obs = np.asarray(obs_dict[agent_id], dtype=np.float32)
        self_state = np.asarray(state_dict[agent_id], dtype=np.float32)
        rel_features = []
        for other_id in controlled_agents:
            if other_id == agent_id:
                continue
            other_alive = float(alive_mask.get(other_id, 0.0))
            if other_alive > 0.0:
                other_state = np.asarray(state_dict[other_id], dtype=np.float32)
                dx_world = float(other_state[0] - self_state[0])
                dy_world = float(other_state[1] - self_state[1])
                cos_yaw = math.cos(float(self_state[2]))
                sin_yaw = math.sin(float(self_state[2]))
                dx_local = dx_world * cos_yaw + dy_world * sin_yaw
                dy_local = -dx_world * sin_yaw + dy_world * cos_yaw
                rel_speed = float(other_state[3] - self_state[3])
                yaw_diff = math.atan2(
                    math.sin(float(other_state[2] - self_state[2])),
                    math.cos(float(other_state[2] - self_state[2])),
                )
            else:
                dx_local = 0.0
                dy_local = 0.0
                rel_speed = 0.0
                yaw_diff = 0.0
            rel_features.extend(
                [
                    np.clip(dx_local / 50.0, -1.0, 1.0),
                    np.clip(dy_local / 50.0, -1.0, 1.0),
                    np.clip(rel_speed / 10.0, -1.0, 1.0),
                    np.clip(yaw_diff / math.pi, -1.0, 1.0),
                    other_alive,
                ]
            )
        critic_obs[agent_id] = np.concatenate([actor_obs, np.asarray(rel_features, dtype=np.float32)], axis=0)
    return critic_obs


class _FakeEnv:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._scenario_map = {'max_steps': 1}
        self.step_count = 0
        self._prev_measurement = {
            'car2': {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'forward_speed': 1.0},
            'car3': {'x': 1.0, 'y': 0.0, 'yaw': 0.0, 'forward_speed': 1.0},
        }
        self._interceptor_enabled = True

    def reset(self):
        self.step_count = 0
        obs = (np.ones(512, dtype=np.float32), np.ones(11, dtype=np.float32))
        return {'car2': obs, 'car3': obs, 'ego': obs}

    def step(self, action_dict):
        self.step_count += 1
        obs = (np.ones(512, dtype=np.float32) * 2.0, np.ones(11, dtype=np.float32) * 3.0)
        infos = {
            'car2': {'step': self.step_count, 'next_command': 'LANE_FOLLOW', 'collision_vehicles': 0, 'collision_pedestrians': 0, 'collision_other': 0, 'collision_to_ego': 0, 'x': 0.1, 'y': 0.2, 'yaw': 0.0, 'forward_speed': 1.0},
            'car3': {'step': self.step_count, 'next_command': 'LANE_FOLLOW', 'collision_vehicles': 0, 'collision_pedestrians': 0, 'collision_other': 0, 'collision_to_ego': 0, 'x': 1.1, 'y': 0.2, 'yaw': 0.0, 'forward_speed': 1.0},
            'ego': {'step': self.step_count, 'forward_speed': 2.0, 'collision_vehicles': 0, 'collision_other': 0, 'collision_pedestrians': 0},
        }
        if self.mode == 'terminated':
            infos['car2']['collision_vehicles'] = 1
        rewards = {'car2': 1.0, 'car3': 2.0, 'ego': 0.0}
        dones = {'car2': False, 'car3': False, 'ego': False, '__all__': False}
        return {'car2': obs, 'car3': obs, 'ego': obs}, rewards, dones, infos

    def close(self):
        return None


class _FakeSceneConfiguredEnv:
    def __init__(
        self,
        discrete_actions: bool = False,
        *,
        fixed_delta_seconds: float = 0.05,
        max_steps: int = 200,
    ) -> None:
        self.configs = {
            "env": {
                "discrete_actions": discrete_actions,
                "fixed_delta_seconds": fixed_delta_seconds,
            },
            "actors": {
                "ego": {
                    "type": "vehicle_4W",
                    "reward_function": "custom",
                    "auto_control": True,
                },
                "car1": {
                    "type": "vehicle_4W",
                    "reward_function": "advrs",
                    "auto_control": False,
                    "interceptor_vehicle_type": "tesla",
                    "vehicle_blueprint": "vehicle.tesla.model3",
                },
                "car2": {
                    "type": "vehicle_4W",
                    "reward_function": "advrs",
                    "auto_control": False,
                    "interceptor_vehicle_type": "carlacola",
                    "vehicle_blueprint": "vehicle.carlamotors.carlacola",
                },
                "car3": {
                    "type": "vehicle_4W",
                    "reward_function": "advrs",
                    "auto_control": True,
                    "interceptor_vehicle_type": "tesla",
                    "vehicle_blueprint": "vehicle.tesla.model3",
                },
            },
        }
        self._scenario_map = {"max_steps": max_steps}
        self._prev_measurement = {
            "car1": {"x": 0.0, "y": 0.0, "yaw": 0.0, "forward_speed": 1.0},
            "car2": {"x": 1.0, "y": 0.0, "yaw": 0.0, "forward_speed": 1.0},
            "car3": {"x": 2.0, "y": 0.0, "yaw": 0.0, "forward_speed": 1.0},
        }
        self._planner_ref_dict = {
            "car1": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 2.0,
                "lookahead_y": 0.5,
                "lookahead_yaw": 0.1,
                "queue_len": 6,
                "road_option_id": 3,
            },
            "car2": {
                "target_x": 2.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 3.0,
                "lookahead_y": 1.0,
                "lookahead_yaw": 0.2,
                "queue_len": 10,
                "road_option_id": 1,
            },
            "car3": {
                "target_x": 3.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 4.0,
                "lookahead_y": -1.0,
                "lookahead_yaw": -0.2,
                "queue_len": 10,
                "road_option_id": 2,
            },
        }
        self.last_action_dict = None

    def reset(self):
        obs = (np.ones(512, dtype=np.float32), np.ones(11, dtype=np.float32))
        return {actor_id: obs for actor_id in self.configs["actors"]}

    def step(self, action_dict):
        self.last_action_dict = {
            actor_id: np.asarray(value, dtype=np.float32)
            for actor_id, value in action_dict.items()
        }
        obs = (np.ones(512, dtype=np.float32) * 2.0, np.ones(11, dtype=np.float32) * 3.0)
        infos = {
            "car1": {"step": 1, "next_command": "LANE_FOLLOW", "collision_vehicles": 0, "collision_pedestrians": 0, "collision_other": 0, "collision_to_ego": 0, "x": 0.0, "y": 0.0, "yaw": 0.0, "forward_speed": 1.0},
            "car2": {"step": 1, "next_command": "LANE_FOLLOW", "collision_vehicles": 0, "collision_pedestrians": 0, "collision_other": 0, "collision_to_ego": 0, "x": 1.0, "y": 0.0, "yaw": 0.0, "forward_speed": 1.0},
            "car3": {"step": 1, "next_command": "LANE_FOLLOW", "collision_vehicles": 0, "collision_pedestrians": 0, "collision_other": 0, "collision_to_ego": 0, "x": 2.0, "y": 0.0, "yaw": 0.0, "forward_speed": 1.0},
            "ego": {"step": 1, "forward_speed": 2.0, "collision_vehicles": 0, "collision_other": 0, "collision_pedestrians": 0},
        }
        rewards = {"car1": 1.0, "car2": 2.0, "car3": 0.0, "ego": 0.0}
        dones = {"car1": False, "car2": False, "car3": False, "ego": False, "__all__": False}
        return {actor_id: obs for actor_id in self.configs["actors"]}, rewards, dones, infos

    def close(self):
        return None

    def get_planner_ref_dict(self, actor_ids, lookahead_steps):
        refs = {}
        for actor_id in actor_ids:
            payload = dict(self._planner_ref_dict.get(actor_id, {}))
            if not payload:
                payload = {
                    "target_x": 0.0,
                    "target_y": 0.0,
                    "target_yaw": 0.0,
                    "lookahead_x": 0.0,
                    "lookahead_y": 0.0,
                    "lookahead_yaw": 0.0,
                    "queue_len": 0,
                    "road_option_id": -1,
                }
            if int(lookahead_steps) > int(payload.get("queue_len", 0)):
                payload["lookahead_x"] = payload["target_x"]
                payload["lookahead_y"] = payload["target_y"]
                payload["lookahead_yaw"] = payload["target_yaw"]
            refs[actor_id] = payload
        return refs


def _planner_refs_for_agents(controlled_agents, payload_by_agent):
    return planner_ref_dicts_to_tensor(
        [{agent_id: dict(payload_by_agent.get(agent_id, {})) for agent_id in controlled_agents}],
        controlled_agents,
        torch.device("cpu"),
    )


class _FakePartialDoneResetEnv(_FakeSceneConfiguredEnv):
    def __init__(self) -> None:
        super().__init__(fixed_delta_seconds=0.05, max_steps=200)
        self._done_dict = {"ego": False, "car1": True, "car2": True, "car3": True, "__all__": False}
        self.reset_seen_done_dict = None

    def reset(self):
        self.reset_seen_done_dict = dict(self._done_dict)
        return super().reset()


class _FakeTeamRewardEnv(_FakeSceneConfiguredEnv):
    def __init__(self, mode: str) -> None:
        super().__init__(fixed_delta_seconds=0.05, max_steps=200)
        self.mode = mode

    def step(self, action_dict):
        self.last_action_dict = {
            actor_id: np.asarray(value, dtype=np.float32)
            for actor_id, value in action_dict.items()
        }
        obs = (np.ones(512, dtype=np.float32) * 2.0, np.ones(11, dtype=np.float32) * 3.0)
        infos = {
            "car1": {
                "step": 1,
                "next_command": "LANE_FOLLOW",
                "collision_vehicles": 0,
                "collision_pedestrians": 0,
                "collision_other": 0,
                "collision_to_ego": 0,
                "collision_to_controlled_npc": 0,
                "reward_components": {},
                "x": 0.0,
                "y": 0.0,
                "yaw": 0.0,
                "forward_speed": 1.0,
            },
            "car2": {
                "step": 1,
                "next_command": "LANE_FOLLOW",
                "collision_vehicles": 0,
                "collision_pedestrians": 0,
                "collision_other": 0,
                "collision_to_ego": 0,
                "collision_to_controlled_npc": 0,
                "reward_components": {},
                "x": 1.0,
                "y": 0.0,
                "yaw": 0.0,
                "forward_speed": 1.0,
            },
            "car3": {
                "step": 1,
                "next_command": "LANE_FOLLOW",
                "collision_vehicles": 0,
                "collision_pedestrians": 0,
                "collision_other": 0,
                "collision_to_ego": 0,
                "x": 2.0,
                "y": 0.0,
                "yaw": 0.0,
                "forward_speed": 1.0,
            },
            "ego": {
                "step": 1,
                "forward_speed": 2.0,
                "collision_vehicles": 0,
                "collision_other": 0,
                "collision_pedestrians": 0,
            },
        }
        rewards = {"car1": 1.0, "car2": 2.0, "car3": 0.0, "ego": 0.0}
        if self.mode == "team_collision":
            infos["car1"]["reward_component_team_event_collision_to_ego"] = 1.0
            infos["car1"]["reward_component_collision_to_ego"] = 80.0
            infos["car1"]["reward_components"]["collision_to_ego"] = 80.0
            infos["car1"]["reward_components"]["team_event_collision_to_ego"] = 1.0
        elif self.mode == "internal_collision":
            infos["car1"]["collision_to_controlled_npc"] = 1.0
        dones = {"car1": False, "car2": False, "car3": False, "ego": False, "__all__": False}
        return {actor_id: obs for actor_id in self.configs["actors"]}, rewards, dones, infos


def _make_registered_legacy_backend(env_factory):
    def factory(config):
        return LegacyMACADBackend(config=config, raw_env=env_factory())

    return factory


class _FakeTrainModel(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(()))

    @staticmethod
    def squash_action(raw_action):
        return torch.clamp(raw_action, min=-1.0, max=1.0)

    def get_action_and_value(self, actor_obs, critic_obs, actor_image_obs=None, critic_image_obs=None, action=None):
        batch_size, num_agents, _ = actor_obs.shape
        device = actor_obs.device
        if action is None:
            action = torch.zeros(batch_size, num_agents, 2, device=device) + self.bias
        logprobs = torch.zeros(batch_size, num_agents, device=device) + self.bias
        entropy = torch.ones(batch_size, num_agents, device=device) * 0.1 + self.bias * 0.0
        values = torch.zeros(batch_size, num_agents, device=device) + self.bias
        means = torch.zeros(batch_size, num_agents, 2, device=device) + self.bias
        logstd = torch.zeros(batch_size, num_agents, 2, device=device) + self.bias
        return action, logprobs, entropy, values, means, logstd

    def critic_values(self, actor_obs, actor_images=None):
        batch_size, num_agents, _ = actor_obs.shape
        return torch.zeros(batch_size, num_agents, device=actor_obs.device) + self.bias


class _FakeCandidateGenerator:
    def __init__(self, *args, device=None, **kwargs) -> None:
        self.device = device or torch.device('cpu')
        self.last_selected_control_debug = None

    def generate(self, state_tensor, actions):
        batch_size, num_agents, _ = state_tensor.shape
        return SimpleNamespace(
            candidate_obs4=torch.zeros(batch_size, num_agents, 1, 1, 4, device=self.device),
            valid_step_mask=torch.ones(batch_size, num_agents, 1, 1, dtype=torch.bool, device=self.device),
            candidate_waypoints=torch.zeros(batch_size, num_agents, 1, 1, 3, device=self.device),
            target_indices=None,
        )

    def selected_controls(self, state_tensor, candidate_waypoints, selected_candidate_idx):
        batch_size, num_agents, _ = state_tensor.shape
        return torch.zeros(batch_size, num_agents, 2, device=state_tensor.device)


class _FakeRouter:
    def __init__(self, *args, device=None, **kwargs) -> None:
        self.device = device or torch.device('cpu')

    def evaluate(self, candidate_obs4, valid_step_mask, sample, temperature, **kwargs):
        batch_size, num_agents = candidate_obs4.shape[:2]
        pattern = torch.tensor([[False, True], [True, False]], dtype=torch.bool, device=self.device)
        all_blocked = pattern[:batch_size, :num_agents]
        route_scores = torch.ones(batch_size, num_agents, 1, device=self.device)
        safe_mask = torch.ones(batch_size, num_agents, 1, dtype=torch.bool, device=self.device)
        return SimpleNamespace(
            step_scores=torch.zeros(batch_size, num_agents, 1, 1, device=self.device),
            route_scores=route_scores,
            risk_route_scores=route_scores,
            augmented_route_scores=route_scores,
            route_feasible_mask=safe_mask,
            planner_ref_valid=torch.ones(batch_size, num_agents, dtype=torch.bool, device=self.device),
            lateral_error=torch.zeros(batch_size, num_agents, 1, 1, device=self.device),
            max_lateral_error=torch.zeros(batch_size, num_agents, 1, device=self.device),
            endpoint_heading_error=torch.zeros(batch_size, num_agents, 1, device=self.device),
            max_heading_error=torch.zeros(batch_size, num_agents, 1, device=self.device),
            endpoint_progress=torch.zeros(batch_size, num_agents, 1, device=self.device),
            center_deviation=torch.zeros(batch_size, num_agents, 1, device=self.device),
            center_fallback=torch.zeros(batch_size, num_agents, dtype=torch.bool, device=self.device),
            safe_mask=safe_mask,
            all_blocked=all_blocked,
            safe_candidate_count=torch.ones(batch_size, num_agents, device=self.device),
            best_candidate_idx=torch.zeros(batch_size, num_agents, dtype=torch.long, device=self.device),
            selected_candidate_idx=torch.zeros(batch_size, num_agents, dtype=torch.long, device=self.device),
            selected_route_score=torch.ones(batch_size, num_agents, device=self.device),
            selected_risk_route_score=torch.ones(batch_size, num_agents, device=self.device),
            selected_augmented_route_score=torch.ones(batch_size, num_agents, device=self.device),
            selected_block_threshold=torch.zeros(batch_size, num_agents, device=self.device),
            selected_goal_progress=torch.zeros(batch_size, num_agents, device=self.device),
            selected_heading_alignment=torch.zeros(batch_size, num_agents, device=self.device),
            selection_probs=torch.ones(batch_size, num_agents, 1, device=self.device),
            selected_candidate_logprob=torch.zeros(batch_size, num_agents, device=self.device),
            selection_entropy=torch.zeros(batch_size, num_agents, device=self.device),
            selected_candidate_prob=torch.ones(batch_size, num_agents, device=self.device),
        )


class _FakeObservableRouter:
    def __init__(self, *args, device=None, **kwargs) -> None:
        self.device = device or torch.device("cpu")

    def evaluate(self, candidate_obs4, valid_step_mask, sample, temperature, **kwargs):
        batch_size, num_agents = candidate_obs4.shape[:2]
        route_scores = torch.tensor(
            [[[1.0, 3.0, 2.0], [5.0, 4.0, 4.5]]],
            dtype=torch.float32,
            device=self.device,
        ).expand(batch_size, num_agents, 3)
        best_candidate_idx = torch.tensor([[1, 0]], dtype=torch.long, device=self.device).expand(batch_size, num_agents)
        selected_candidate_idx = torch.tensor([[2, 2]], dtype=torch.long, device=self.device).expand(batch_size, num_agents)
        selected_route_score = torch.gather(route_scores, dim=-1, index=selected_candidate_idx.unsqueeze(-1)).squeeze(-1)
        safe_mask = torch.ones(batch_size, num_agents, 3, dtype=torch.bool, device=self.device)
        return SimpleNamespace(
            step_scores=torch.zeros(batch_size, num_agents, 3, 1, device=self.device),
            route_scores=route_scores,
            risk_route_scores=route_scores,
            augmented_route_scores=route_scores,
            route_feasible_mask=safe_mask,
            planner_ref_valid=torch.ones(batch_size, num_agents, dtype=torch.bool, device=self.device),
            lateral_error=torch.zeros(batch_size, num_agents, 3, 1, device=self.device),
            max_lateral_error=torch.zeros(batch_size, num_agents, 3, device=self.device),
            endpoint_heading_error=torch.zeros(batch_size, num_agents, 3, device=self.device),
            max_heading_error=torch.zeros(batch_size, num_agents, 3, device=self.device),
            endpoint_progress=torch.zeros(batch_size, num_agents, 3, device=self.device),
            center_deviation=torch.zeros(batch_size, num_agents, 3, device=self.device),
            center_fallback=torch.zeros(batch_size, num_agents, dtype=torch.bool, device=self.device),
            safe_mask=safe_mask,
            all_blocked=torch.zeros(batch_size, num_agents, dtype=torch.bool, device=self.device),
            safe_candidate_count=torch.full((batch_size, num_agents), 3.0, dtype=torch.float32, device=self.device),
            best_candidate_idx=best_candidate_idx,
            selected_candidate_idx=selected_candidate_idx,
            selected_route_score=selected_route_score,
            selected_risk_route_score=selected_route_score,
            selected_augmented_route_score=selected_route_score,
            selected_block_threshold=torch.zeros(batch_size, num_agents, device=self.device),
            selected_goal_progress=torch.zeros(batch_size, num_agents, device=self.device),
            selected_heading_alignment=torch.zeros(batch_size, num_agents, device=self.device),
            selection_probs=torch.ones(batch_size, num_agents, 3, device=self.device) / 3.0,
            selected_candidate_logprob=torch.zeros(batch_size, num_agents, device=self.device),
            selection_entropy=torch.zeros(batch_size, num_agents, device=self.device),
            selected_candidate_prob=torch.ones(batch_size, num_agents, device=self.device) / 3.0,
        )


class _FakeTrainAdapter:
    _next_env_index = 0
    _plans = {
        0: [
            [
                {"rewards": {"car2": 1.0, "car3": 2.0}, "reasons": {"car2": "collision"}},
                {"rewards": {"car3": 3.0}, "reasons": {"car3": "goal"}, "episode_done": True},
            ],
            [
                {"rewards": {"car2": 4.0, "car3": 5.0}, "reasons": {"car2": "timeout", "car3": "other"}, "episode_done": True},
            ],
            [
                {"rewards": {"car2": 11.0, "car3": 12.0}},
            ],
        ],
        1: [
            [
                {"rewards": {"car2": 6.0, "car3": 7.0}, "reasons": {"car2": "timeout"}},
                {"rewards": {"car3": 8.0}, "reasons": {"car3": "goal"}, "episode_done": True},
            ],
            [
                {"rewards": {"car2": 9.0, "car3": 10.0}},
            ],
        ],
    }

    @classmethod
    def reset_class_state(cls):
        cls._next_env_index = 0

    def __init__(self, config, env_factory=None) -> None:
        self.config = config
        self.controlled_agents = list(config.controlled_agents)
        self.env_index = _FakeTrainAdapter._next_env_index
        _FakeTrainAdapter._next_env_index += 1
        self._episode_cursor = -1
        self._step_cursor = 0
        self._alive = {agent_id: True for agent_id in self.controlled_agents}

    def _obs_dict(self, alive_override=None):
        alive_override = alive_override or {agent_id: (1.0 if self._alive[agent_id] else 0.0) for agent_id in self.controlled_agents}
        obs = {}
        for agent_id in self.controlled_agents:
            obs[agent_id] = np.asarray(
                [float(self.env_index), float(self._episode_cursor), float(self._step_cursor), float(alive_override.get(agent_id, 0.0))],
                dtype=np.float32,
            )
        return obs

    def _state_dict(self):
        return {
            agent_id: np.asarray([float(self.env_index), float(self._episode_cursor), float(self._step_cursor), 0.0], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def reset(self):
        self._episode_cursor += 1
        self._step_cursor = 0
        self._episode_plan = self._plans[self.env_index][self._episode_cursor]
        self._alive = {agent_id: True for agent_id in self.controlled_agents}
        obs_dict = self._obs_dict()
        state_dict = self._state_dict()
        return obs_dict, {"critic_obs": _fake_critic_obs_dict(obs_dict, state_dict, self.controlled_agents), "image_obs": None, "state_dict": state_dict}

    def step(self, action_dict):
        step_plan = self._episode_plan[self._step_cursor]
        self._step_cursor += 1
        rewards = {}
        terminated = {}
        truncated = {}
        infos = {}
        alive_mask = {}
        for agent_id in self.controlled_agents:
            reason = step_plan.get("reasons", {}).get(agent_id)
            if not self._alive[agent_id]:
                rewards[agent_id] = 0.0
                terminated[agent_id] = False
                truncated[agent_id] = False
                infos[agent_id] = {
                    "step": self._step_cursor,
                    "next_command": "LANE_FOLLOW",
                    "collision_vehicles": 0,
                    "collision_pedestrians": 0,
                    "collision_other": 0,
                    "collision_to_ego": 0,
                }
                alive_mask[agent_id] = 0.0
                continue

            rewards[agent_id] = float(step_plan.get("rewards", {}).get(agent_id, 0.0))
            terminated[agent_id] = reason in {"collision", "goal", "other"}
            truncated[agent_id] = reason == "timeout"
            next_command = "REACH_GOAL" if reason == "goal" else "LANE_FOLLOW"
            infos[agent_id] = {
                "step": self._step_cursor,
                "next_command": next_command,
                "collision_vehicles": 1 if reason == "collision" else 0,
                "collision_pedestrians": 0,
                "collision_other": 0,
                "collision_to_ego": 0,
            }
            if terminated[agent_id] or truncated[agent_id]:
                self._alive[agent_id] = False
            if terminated[agent_id]:
                alive_mask[agent_id] = 0.0
            elif truncated[agent_id]:
                alive_mask[agent_id] = 1.0
            else:
                alive_mask[agent_id] = 1.0

        extras = SimpleNamespace(
            alive_mask=alive_mask,
            critic_obs=_fake_critic_obs_dict(self._obs_dict(alive_mask), self._state_dict(), self.controlled_agents, alive_mask),
            image_obs=None,
            state_dict=self._state_dict(),
            episode_done=bool(step_plan.get("episode_done", False)),
        )
        obs = self._obs_dict(alive_mask)
        return obs, rewards, terminated, truncated, infos, extras

    def close(self):
        return None


class _FakePenaltyTrainAdapter:
    def __init__(self, config, env_factory=None) -> None:
        self.config = config
        self.controlled_agents = list(config.controlled_agents)

    def _obs_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def _state_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, 0.0, 0.2], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def reset(self):
        obs_dict = self._obs_dict()
        state_dict = self._state_dict()
        return obs_dict, {"critic_obs": _fake_critic_obs_dict(obs_dict, state_dict, self.controlled_agents), "image_obs": None, "state_dict": state_dict}

    def step(self, action_dict):
        rewards = {"car2": 1.0, "car3": -9.0}
        terminated = {"car2": False, "car3": False}
        truncated = {"car2": False, "car3": False}
        infos = {
            "car2": {
                "step": 1,
                "next_command": "LANE_FOLLOW",
                "collision_vehicles": 0,
                "collision_pedestrians": 0,
                "collision_other": 0,
                "collision_to_ego": 0,
                "reward_component_interceptor_penalty": 0.0,
            },
            "car3": {
                "step": 1,
                "next_command": "LANE_FOLLOW",
                "collision_vehicles": 0,
                "collision_pedestrians": 0,
                "collision_other": 0,
                "collision_to_ego": 0,
                "reward_component_interceptor_penalty": -10.0,
            },
        }
        extras = SimpleNamespace(
            alive_mask={"car2": 0.0, "car3": 0.0},
            critic_obs=_fake_critic_obs_dict(self._obs_dict(), self._state_dict(), self.controlled_agents, {"car2": 0.0, "car3": 0.0}),
            image_obs=None,
            state_dict=self._state_dict(),
            episode_done=True,
        )
        return self._obs_dict(), rewards, terminated, truncated, infos, extras

    def close(self):
        return None


class _FakeEvaluateRouter:
    def __init__(self, *args, device=None, **kwargs) -> None:
        self.device = device or torch.device("cpu")

    def evaluate(self, candidate_obs4, valid_step_mask, sample, temperature, **kwargs):
        batch_size, num_agents = candidate_obs4.shape[:2]
        all_blocked = torch.tensor([[False, True]], dtype=torch.bool, device=self.device).expand(batch_size, num_agents)
        route_scores = torch.ones(batch_size, num_agents, 1, device=self.device)
        safe_mask = torch.ones(batch_size, num_agents, 1, dtype=torch.bool, device=self.device)
        return SimpleNamespace(
            step_scores=torch.zeros(batch_size, num_agents, 1, 1, device=self.device),
            route_scores=route_scores,
            risk_route_scores=route_scores,
            augmented_route_scores=route_scores,
            route_feasible_mask=safe_mask,
            planner_ref_valid=torch.ones(batch_size, num_agents, dtype=torch.bool, device=self.device),
            lateral_error=torch.zeros(batch_size, num_agents, 1, 1, device=self.device),
            max_lateral_error=torch.zeros(batch_size, num_agents, 1, device=self.device),
            endpoint_heading_error=torch.zeros(batch_size, num_agents, 1, device=self.device),
            max_heading_error=torch.zeros(batch_size, num_agents, 1, device=self.device),
            endpoint_progress=torch.zeros(batch_size, num_agents, 1, device=self.device),
            center_deviation=torch.zeros(batch_size, num_agents, 1, device=self.device),
            center_fallback=torch.zeros(batch_size, num_agents, dtype=torch.bool, device=self.device),
            safe_mask=safe_mask,
            all_blocked=all_blocked,
            safe_candidate_count=torch.ones(batch_size, num_agents, device=self.device),
            best_candidate_idx=torch.zeros(batch_size, num_agents, dtype=torch.long, device=self.device),
            selected_candidate_idx=torch.zeros(batch_size, num_agents, dtype=torch.long, device=self.device),
            selected_route_score=torch.ones(batch_size, num_agents, device=self.device),
            selected_risk_route_score=torch.ones(batch_size, num_agents, device=self.device),
            selected_augmented_route_score=torch.ones(batch_size, num_agents, device=self.device),
            selected_block_threshold=torch.zeros(batch_size, num_agents, device=self.device),
            selected_goal_progress=torch.zeros(batch_size, num_agents, device=self.device),
            selected_heading_alignment=torch.zeros(batch_size, num_agents, device=self.device),
            selection_probs=torch.ones(batch_size, num_agents, 1, device=self.device),
            selected_candidate_logprob=torch.zeros(batch_size, num_agents, device=self.device),
            selection_entropy=torch.zeros(batch_size, num_agents, device=self.device),
            selected_candidate_prob=torch.ones(batch_size, num_agents, device=self.device),
        )


class _FakeEvaluateAdapter:
    def __init__(self, config, env_factory=None) -> None:
        self.config = config
        self.controlled_agents = list(config.controlled_agents)

    def _obs_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def _state_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, 0.0, 0.2], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def reset(self):
        obs_dict = self._obs_dict()
        state_dict = self._state_dict()
        return obs_dict, {"critic_obs": _fake_critic_obs_dict(obs_dict, state_dict, self.controlled_agents), "image_obs": None, "state_dict": state_dict}

    def step(self, action_dict):
        infos = {
            "car2": {
                "forward_speed": 1.0,
                "distance_to_ego": 5.0,
                "intersection_offroad": 0.0,
                "intersection_otherlane": 0.0,
                "collision_to_ego": 0.0,
                "collision_vehicles": 0.0,
                "collision_other": 0.0,
                "collision_pedestrians": 0.0,
                "next_command": "LANE_FOLLOW",
            },
            "car3": {
                "forward_speed": 0.5,
                "distance_to_ego": 3.0,
                "intersection_offroad": 0.0,
                "intersection_otherlane": 0.0,
                "collision_to_ego": 0.0,
                "collision_vehicles": 0.0,
                "collision_other": 0.0,
                "collision_pedestrians": 0.0,
                "next_command": "LANE_FOLLOW",
            },
            "ego": {
                "forward_speed": 2.0,
                "intersection_offroad": 0.0,
                "intersection_otherlane": 0.0,
                "collision_vehicles": 0.0,
                "collision_other": 0.0,
                "collision_pedestrians": 0.0,
            },
        }
        rewards = {"car2": 1.0, "car3": -9.0, "ego": 0.0}
        terminated = {"car2": False, "car3": False, "ego": False}
        truncated = {"car2": False, "car3": False, "ego": False}
        extras = SimpleNamespace(
            alive_mask={"car2": 0.0, "car3": 0.0},
            critic_obs=_fake_critic_obs_dict(self._obs_dict(), self._state_dict(), self.controlled_agents, {"car2": 0.0, "car3": 0.0}),
            image_obs=None,
            state_dict=self._state_dict(),
            episode_done=True,
        )
        return self._obs_dict(), rewards, terminated, truncated, infos, extras

    def close(self):
        return None


class _FakePaperEvaluateAdapter:
    def __init__(self, config, env_factory=None) -> None:
        self.config = config
        self.controlled_agents = list(config.controlled_agents)
        self._max_env_steps = int(config.max_episode_steps)
        self._step = 0

    def _obs_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def _state_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, float(self._step), 0.2], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def reset(self):
        self._step = 0
        obs_dict = self._obs_dict()
        state_dict = self._state_dict()
        return obs_dict, {"critic_obs": _fake_critic_obs_dict(obs_dict, state_dict, self.controlled_agents), "image_obs": None, "state_dict": state_dict}

    def step(self, action_dict):
        self._step += 1
        if self._step == 1:
            infos = {
                "car2": {
                    "step": 1,
                    "forward_speed": 6.0,
                    "distance_to_ego": 5.0,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_to_ego": 0.0,
                    "collision_to_controlled_npc": 0.0,
                    "collision_to_external_vehicle": 0.0,
                    "collision_vehicles": 0.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "road_completion": 0.15,
                    "yaw": 0.0,
                    "next_command": "LANE_FOLLOW",
                    "autocontrol": {"throttle": 0.9, "brake": 0.0, "steer": 0.1},
                },
                "car3": {
                    "step": 1,
                    "forward_speed": 7.0,
                    "distance_to_ego": 4.5,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_to_ego": 0.0,
                    "collision_to_controlled_npc": 0.0,
                    "collision_to_external_vehicle": 0.0,
                    "collision_vehicles": 0.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "road_completion": 0.20,
                    "yaw": 0.0,
                    "next_command": "LANE_FOLLOW",
                    "autocontrol": {"throttle": 0.2, "brake": 0.0, "steer": 0.8},
                },
                "ego": {
                    "step": 1,
                    "forward_speed": 10.0,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_vehicles": 0.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "road_completion": 0.25,
                    "yaw": 0.0,
                    "next_command": "LANE_FOLLOW",
                },
            }
            rewards = {"car2": 0.5, "car3": 0.2, "ego": 0.0}
            terminated = {"car2": False, "car3": False, "ego": False}
            truncated = {"car2": False, "car3": False, "ego": False}
            alive_mask = {"car2": 1.0, "car3": 1.0}
            episode_done = False
        else:
            infos = {
                "car2": {
                    "step": 2,
                    "forward_speed": 4.0,
                    "distance_to_ego": 0.5,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_to_ego": 1.0,
                    "collision_to_controlled_npc": 0.0,
                    "collision_to_external_vehicle": 0.0,
                    "collision_vehicles": 0.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "road_completion": 0.35,
                    "yaw": 5.0,
                    "next_command": "LANE_FOLLOW",
                    "autocontrol": {"throttle": 0.7, "brake": 0.0, "steer": 0.2},
                },
                "car3": {
                    "step": 2,
                    "forward_speed": 6.0,
                    "distance_to_ego": 1.0,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_to_ego": 0.0,
                    "collision_to_controlled_npc": 0.0,
                    "collision_to_external_vehicle": 0.0,
                    "collision_vehicles": 0.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "road_completion": 0.30,
                    "yaw": 12.0,
                    "next_command": "LANE_FOLLOW",
                    "autocontrol": {"throttle": 0.1, "brake": 0.0, "steer": 0.9},
                },
                "ego": {
                    "step": 2,
                    "forward_speed": 5.0,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_vehicles": 1.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "road_completion": 0.30,
                    "yaw": 40.0,
                    "next_command": "LANE_FOLLOW",
                },
            }
            rewards = {"car2": 1.0, "car3": 0.0, "ego": 0.0}
            terminated = {"car2": True, "car3": False, "ego": True}
            truncated = {"car2": False, "car3": False, "ego": False}
            alive_mask = {"car2": 0.0, "car3": 1.0}
            episode_done = True
        extras = SimpleNamespace(
            alive_mask=alive_mask,
            critic_obs=_fake_critic_obs_dict(self._obs_dict(), self._state_dict(), self.controlled_agents, alive_mask),
            image_obs=None,
            state_dict=self._state_dict(),
            episode_done=episode_done,
        )
        return self._obs_dict(), rewards, terminated, truncated, infos, extras

    def close(self):
        return None


class _FakeBidirectionalCollisionEvaluateAdapter:
    ego_collision = False
    npc_collision = False

    def __init__(self, config, env_factory=None) -> None:
        self.config = config
        self.controlled_agents = list(config.controlled_agents)
        self._max_env_steps = int(config.max_episode_steps)

    def _obs_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def _state_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, 0.0, 0.2], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def reset(self):
        obs_dict = self._obs_dict()
        state_dict = self._state_dict()
        return obs_dict, {
            "critic_obs": _fake_critic_obs_dict(obs_dict, state_dict, self.controlled_agents),
            "image_obs": None,
            "state_dict": state_dict,
        }

    def step(self, action_dict):
        ego_collision = 1.0 if type(self).ego_collision else 0.0
        npc_collision = 1.0 if type(self).npc_collision else 0.0
        infos = {
            "car2": {
                "step": 1,
                "forward_speed": 4.0,
                "distance_to_ego": 1.0,
                "intersection_offroad": 0.0,
                "intersection_otherlane": 0.0,
                "collision_to_ego": npc_collision,
                "collision_to_controlled_npc": 0.0,
                "collision_to_external_vehicle": 0.0,
                "collision_vehicles": 0.0,
                "collision_other": 0.0,
                "collision_pedestrians": 0.0,
                "road_completion": 0.5,
                "yaw": 0.0,
                "next_command": "LANE_FOLLOW",
                "autocontrol": {"throttle": 0.5, "brake": 0.0, "steer": 0.1},
            },
            "car3": {
                "step": 1,
                "forward_speed": 4.0,
                "distance_to_ego": 2.0,
                "intersection_offroad": 0.0,
                "intersection_otherlane": 0.0,
                "collision_to_ego": 0.0,
                "collision_to_controlled_npc": 0.0,
                "collision_to_external_vehicle": 0.0,
                "collision_vehicles": 0.0,
                "collision_other": 0.0,
                "collision_pedestrians": 0.0,
                "road_completion": 0.5,
                "yaw": 0.0,
                "next_command": "LANE_FOLLOW",
                "autocontrol": {"throttle": 0.5, "brake": 0.0, "steer": 0.1},
            },
            "ego": {
                "step": 1,
                "forward_speed": 5.0,
                "intersection_offroad": 0.0,
                "intersection_otherlane": 0.0,
                "collision_to_controlled_npc": ego_collision,
                "collision_vehicles": ego_collision,
                "collision_other": 0.0,
                "collision_pedestrians": 0.0,
                "road_completion": 0.5,
                "yaw": 0.0,
                "next_command": "LANE_FOLLOW",
            },
        }
        rewards = {"car2": 0.0, "car3": 0.0, "ego": 0.0}
        terminated = {"car2": bool(npc_collision), "car3": False, "ego": bool(ego_collision)}
        truncated = {"car2": False, "car3": False, "ego": False}
        alive_mask = {"car2": 0.0 if npc_collision else 1.0, "car3": 1.0}
        extras = SimpleNamespace(
            alive_mask=alive_mask,
            critic_obs=_fake_critic_obs_dict(self._obs_dict(), self._state_dict(), self.controlled_agents, alive_mask),
            image_obs=None,
            state_dict=self._state_dict(),
            episode_done=True,
        )
        return self._obs_dict(), rewards, terminated, truncated, infos, extras

    def close(self):
        return None


class _CountingEvaluateAdapter(_FakeEvaluateAdapter):
    init_count = 0
    reset_count = 0
    close_count = 0

    @classmethod
    def reset_class_state(cls):
        cls.init_count = 0
        cls.reset_count = 0
        cls.close_count = 0

    def __init__(self, config, env_factory=None) -> None:
        type(self).init_count += 1
        super().__init__(config, env_factory=env_factory)

    def reset(self):
        type(self).reset_count += 1
        return super().reset()

    def close(self):
        type(self).close_count += 1
        return None


class _FakePaddedCollisionEvaluateAdapter:
    def __init__(self, config, env_factory=None) -> None:
        self.config = config
        self.controlled_agents = list(config.controlled_agents)
        self._max_env_steps = int(config.max_episode_steps)
        self._step = 0

    def _obs_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def _state_dict(self):
        return {
            agent_id: np.asarray([0.0, 0.0, 0.0, 0.2], dtype=np.float32)
            for agent_id in self.controlled_agents
        }

    def reset(self):
        self._step = 0
        obs_dict = self._obs_dict()
        state_dict = self._state_dict()
        return obs_dict, {
            "critic_obs": _fake_critic_obs_dict(obs_dict, state_dict, self.controlled_agents),
            "image_obs": None,
            "state_dict": state_dict,
        }

    def step(self, action_dict):
        self._step += 1
        if self._step == 1:
            infos = {
                "car2": {
                    "step": 1,
                    "forward_speed": 4.0,
                    "distance_to_ego": 5.0,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_to_ego": 0.0,
                    "collision_to_controlled_npc": 0.0,
                    "collision_to_external_vehicle": 0.0,
                    "collision_vehicles": 0.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "next_command": "LANE_FOLLOW",
                },
                "car3": {
                    "step": 1,
                    "forward_speed": 3.0,
                    "distance_to_ego": 0.4,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_to_ego": 1.0,
                    "collision_to_controlled_npc": 0.0,
                    "collision_to_external_vehicle": 0.0,
                    "collision_vehicles": 0.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "next_command": "LANE_FOLLOW",
                },
                "ego": {
                    "step": 1,
                    "forward_speed": 5.0,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_vehicles": 1.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "road_completion": 0.2,
                    "yaw": 0.0,
                    "next_command": "LANE_FOLLOW",
                },
            }
            rewards = {"car2": 0.0, "car3": 1.0, "ego": 0.0}
            terminated = {"car2": False, "car3": True, "ego": True}
            truncated = {"car2": False, "car3": False, "ego": False}
            alive_mask = {"car2": 1.0, "car3": 0.0}
            episode_done = False
        else:
            infos = {
                "car2": {
                    "step": 2,
                    "forward_speed": 2.0,
                    "distance_to_ego": 5.5,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_to_ego": 0.0,
                    "collision_to_controlled_npc": 0.0,
                    "collision_to_external_vehicle": 0.0,
                    "collision_vehicles": 0.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "next_command": "LANE_FOLLOW",
                },
                "car3": {"padded": True},
                "ego": {
                    "step": 2,
                    "forward_speed": 0.0,
                    "intersection_offroad": 0.0,
                    "intersection_otherlane": 0.0,
                    "collision_vehicles": 1.0,
                    "collision_other": 0.0,
                    "collision_pedestrians": 0.0,
                    "road_completion": 0.2,
                    "yaw": 0.0,
                    "next_command": "LANE_FOLLOW",
                },
            }
            rewards = {"car2": 0.0, "car3": 0.0, "ego": 0.0}
            terminated = {"car2": True, "car3": False, "ego": True}
            truncated = {"car2": False, "car3": False, "ego": False}
            alive_mask = {"car2": 0.0, "car3": 0.0}
            episode_done = True

        extras = SimpleNamespace(
            alive_mask=alive_mask,
            critic_obs=_fake_critic_obs_dict(self._obs_dict(), self._state_dict(), self.controlled_agents, alive_mask),
            image_obs=None,
            state_dict=self._state_dict(),
            episode_done=episode_done,
        )
        return self._obs_dict(), rewards, terminated, truncated, infos, extras

    def close(self):
        return None


def test_masked_mean_aligns_shapes_and_blocks_bad_broadcasting():
    loss = torch.arange(4, dtype=torch.float32).unsqueeze(-1)
    mask = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    result = masked_mean(loss, mask)
    assert torch.isclose(result, torch.tensor(1.0))
    with pytest.raises(ValueError):
        masked_mean(torch.ones(4, 2), mask)


def test_masked_normalize_handles_dense_and_sparse_masks():
    dense_values = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    dense_mask = torch.ones_like(dense_values)
    dense_normalized = masked_normalize(dense_values, dense_mask)
    assert torch.isclose(masked_mean(dense_normalized, dense_mask), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(masked_mean(dense_normalized ** 2, dense_mask), torch.tensor(1.0), atol=1e-5)

    sparse_values = torch.tensor([[1.0, 2.0], [10.0, 100.0]], dtype=torch.float32)
    sparse_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]], dtype=torch.float32)
    sparse_normalized = masked_normalize(sparse_values, sparse_mask)
    assert torch.isclose(masked_mean(sparse_normalized, sparse_mask), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(masked_mean(sparse_normalized ** 2, sparse_mask), torch.tensor(1.0), atol=1e-5)
    assert sparse_normalized[1, 1].item() == pytest.approx(0.0)


def test_rollout_level_advantage_normalization_is_partition_invariant():
    advantages = torch.tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
        ],
        dtype=torch.float32,
    )
    alive_mask = torch.tensor(
        [
            [1.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    normalized = masked_normalize(advantages, alive_mask)
    partition_a = torch.cat([normalized[[0, 1]], normalized[[2, 3]]], dim=0)
    partition_b = torch.empty_like(normalized)
    partition_b[[0, 2]] = normalized[[0, 2]]
    partition_b[[1, 3]] = normalized[[1, 3]]
    assert torch.allclose(partition_a, normalized)
    assert torch.allclose(partition_b, normalized)


def test_gae_terminated_cuts_bootstrap_and_padding_stays_zero():
    buffer = MAPPOBuffer(rollout_length=2, num_envs=1, num_agents=1, action_dim=2, actor_obs_dim=4, critic_obs_dim=4, device=torch.device('cpu'))
    common = dict(
        actor_obs=torch.zeros(1, 1, 4),
        critic_obs=torch.zeros(1, 1, 4),
        actor_images=None,
        critic_images=None,
        actions=torch.zeros(1, 1, 2),
        logprobs=torch.zeros(1, 1),
        selected_route_score=torch.zeros(1, 1),
        all_blocked=torch.zeros(1, 1),
        safe_candidate_count=torch.ones(1, 1),
    )
    buffer.add(rewards=torch.tensor([[1.0]]), values=torch.tensor([[0.5]], requires_grad=True), next_values=torch.tensor([[9.0]], requires_grad=True), terminated=torch.tensor([[1.0]]), truncated=torch.tensor([[0.0]]), alive_mask=torch.tensor([[1.0]]), next_alive_mask=torch.tensor([[0.0]]), **common)
    buffer.add(rewards=torch.tensor([[5.0]]), values=torch.tensor([[7.0]], requires_grad=True), next_values=torch.tensor([[8.0]], requires_grad=True), terminated=torch.tensor([[0.0]]), truncated=torch.tensor([[0.0]]), alive_mask=torch.tensor([[0.0]]), next_alive_mask=torch.tensor([[0.0]]), **common)
    buffer.compute_returns_and_advantages(gamma=0.99, gae_lambda=0.95)
    assert torch.isclose(buffer.advantages[0, 0, 0], torch.tensor(0.5))
    assert torch.isclose(buffer.returns[0, 0, 0], torch.tensor(1.0))
    assert torch.equal(buffer.advantages[1], torch.zeros_like(buffer.advantages[1]))
    assert torch.equal(buffer.returns[1], torch.zeros_like(buffer.returns[1]))


def test_buffer_can_share_actor_and_critic_image_storage():
    buffer = MAPPOBuffer(
        rollout_length=2,
        num_envs=1,
        num_agents=1,
        action_dim=2,
        actor_obs_dim=4,
        critic_obs_dim=4,
        device=torch.device('cpu'),
        image_shape=(3, 4, 5),
        share_image_storage=True,
    )
    images = torch.arange(60, dtype=torch.float32).reshape(1, 1, 3, 4, 5)
    buffer.add(
        actor_obs=torch.zeros(1, 1, 4),
        critic_obs=torch.zeros(1, 1, 4),
        actor_images=images,
        critic_images=images,
        actions=torch.zeros(1, 1, 2),
        logprobs=torch.zeros(1, 1),
        rewards=torch.zeros(1, 1),
        values=torch.zeros(1, 1),
        next_values=torch.zeros(1, 1),
        terminated=torch.zeros(1, 1),
        truncated=torch.zeros(1, 1),
        alive_mask=torch.ones(1, 1),
        next_alive_mask=torch.ones(1, 1),
        selected_route_score=torch.zeros(1, 1),
        all_blocked=torch.zeros(1, 1),
        safe_candidate_count=torch.ones(1, 1),
    )
    batch = buffer.get_training_batch()
    assert buffer.actor_images is buffer.critic_images
    assert batch.actor_images is batch.critic_images
    assert torch.equal(batch.actor_images[0], images)


def test_buffer_preserves_selected_backend_actions_for_router_follow_loss():
    buffer = MAPPOBuffer(
        rollout_length=1,
        num_envs=1,
        num_agents=2,
        action_dim=2,
        actor_obs_dim=4,
        critic_obs_dim=4,
        device=torch.device("cpu"),
    )
    center_actions = torch.zeros((1, 2, 2), dtype=torch.float32)
    selected_backend_actions = torch.tensor(
        [[[0.1, -0.2], [-0.3, 0.4]]],
        dtype=torch.float32,
    )

    buffer.add(
        actor_obs=torch.zeros(1, 2, 4),
        critic_obs=torch.zeros(1, 2, 4),
        actor_images=None,
        critic_images=None,
        actions=center_actions,
        logprobs=torch.zeros(1, 2),
        rewards=torch.zeros(1, 2),
        values=torch.zeros(1, 2),
        next_values=torch.zeros(1, 2),
        terminated=torch.zeros(1, 2),
        truncated=torch.zeros(1, 2),
        alive_mask=torch.ones(1, 2),
        next_alive_mask=torch.ones(1, 2),
        selected_route_score=torch.zeros(1, 2),
        all_blocked=torch.zeros(1, 2),
        safe_candidate_count=torch.ones(1, 2),
        selected_backend_actions=selected_backend_actions,
    )
    batch = buffer.get_training_batch()

    assert torch.allclose(batch.actions[0], center_actions)
    assert torch.allclose(batch.selected_backend_actions[0], selected_backend_actions)


def test_select_device_cuda_falls_back_to_cpu_when_unavailable(monkeypatch):
    monkeypatch.setattr(eval_cli.torch.cuda, 'is_available', lambda: False)
    with pytest.warns(RuntimeWarning, match='falling back to CPU'):
        device = eval_cli.select_device('cuda')
    assert device.type == 'cpu'


def test_train_rollout_storage_uses_cpu_for_cuda_compute_device():
    assert train_cli._resolve_rollout_storage_device(torch.device('cuda')).type == 'cpu'
    assert train_cli._resolve_rollout_storage_device(torch.device('cpu')).type == 'cpu'


def test_batched_critic_values_preserves_storage_device():
    model = _FakeTrainModel()
    critic_obs = torch.ones(5, 2, 4, dtype=torch.float32)
    values = train_cli._batched_critic_values(
        model,
        critic_obs,
        critic_images=None,
        compute_device=torch.device('cpu'),
        batch_size=2,
    )
    assert values.device.type == 'cpu'
    assert values.shape == (5, 2)
    assert torch.equal(values, torch.zeros_like(values))


def test_candidate_generator_is_conditioned_on_macro_action_and_shapes_match():
    config = MAPPOConfig(num_candidates=5, candidate_horizon=12)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device('cpu'),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 5.0], [1.0, 0.0, 0.1, 4.0]]], dtype=torch.float32)
    actions_a = torch.tensor([[[0.5, 0.1], [0.0, -0.2]]], dtype=torch.float32)
    actions_b = torch.tensor([[[-0.5, -0.1], [0.0, 0.2]]], dtype=torch.float32)
    batch_a = generator.generate(states, actions_a)
    batch_b = generator.generate(states, actions_b)
    assert batch_a.candidate_waypoints.shape == (1, 2, 5, 12, 3)
    assert batch_a.candidate_obs4.shape == (1, 2, 5, 12, 4)
    assert batch_a.valid_step_mask.shape == (1, 2, 5, 12)
    assert batch_a.target_indices is not None
    assert batch_a.target_indices.shape == (1, 2, 5, 12)
    assert torch.all(batch_a.target_indices[..., 1:] >= batch_a.target_indices[..., :-1])
    assert not torch.allclose(batch_a.candidate_waypoints, batch_b.candidate_waypoints)
    assert torch.max(torch.abs(batch_a.candidate_obs4[..., 1])) > 1e-6


def test_low_speed_candidate_targets_spread_around_base_speed():
    config = MAPPOConfig(num_candidates=5, candidate_horizon=12)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device('cpu'),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 0.2], [1.0, 0.0, 0.1, 0.2]]], dtype=torch.float32)
    current_speed = states[..., 3].unsqueeze(-1).expand(1, 2, config.num_candidates)
    speed_max = generator.dynamics[:, 4].view(1, 2, 1)
    macro_forward = torch.zeros((1, 2, 1), dtype=torch.float32)

    target_speeds = generator._candidate_target_speeds(current_speed, macro_forward, speed_max)
    tesla_targets = target_speeds[0, 1]
    rounded_tesla = torch.round(tesla_targets * 1000)

    assert torch.unique(rounded_tesla).numel() == config.num_candidates
    assert torch.isclose(tesla_targets.mean(), torch.tensor(config.base_target_speed), atol=0.2)
    assert tesla_targets[-1] > tesla_targets[0]


def test_tjunction_timing_knobs_expand_carlacola_candidate_coverage():
    baseline_config = MAPPOConfig(num_candidates=5, candidate_horizon=24)
    tuned_config = MAPPOConfig(num_candidates=5, candidate_horizon=24)
    tuned_config.fixed_delta_seconds = 0.05
    tuned_config.base_target_speed = 8.0
    baseline_generator = VectorizedCandidateGenerator(
        baseline_config.agent_specs(),
        baseline_config.num_candidates,
        baseline_config.candidate_horizon,
        baseline_config.fixed_delta_seconds,
        baseline_config.steer_offset_span,
        baseline_config.speed_offset_span,
        baseline_config.base_target_speed,
        baseline_config.low_speed_threshold,
        baseline_config.min_lookahead_distance,
        baseline_config.max_lookahead_distance,
        baseline_config.mix_speed_start,
        baseline_config.mix_speed_full,
        baseline_config.mix_dist_start,
        baseline_config.mix_dist_full,
        baseline_config.los_guard_max,
        torch.device('cpu'),
        base_target_speed_overrides=baseline_config.base_target_speed_overrides(),
    )
    tuned_generator = VectorizedCandidateGenerator(
        tuned_config.agent_specs(),
        tuned_config.num_candidates,
        tuned_config.candidate_horizon,
        tuned_config.fixed_delta_seconds,
        tuned_config.steer_offset_span,
        tuned_config.speed_offset_span,
        tuned_config.base_target_speed,
        tuned_config.low_speed_threshold,
        tuned_config.min_lookahead_distance,
        tuned_config.max_lookahead_distance,
        tuned_config.mix_speed_start,
        tuned_config.mix_speed_full,
        tuned_config.mix_dist_start,
        tuned_config.mix_dist_full,
        tuned_config.los_guard_max,
        torch.device('cpu'),
        base_target_speed_overrides=tuned_config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    actions = torch.zeros((1, 2, 2), dtype=torch.float32)

    baseline_batch = baseline_generator.generate(states, actions)
    tuned_batch = tuned_generator.generate(states, actions)
    baseline_end_speed = baseline_batch.candidate_states[0, 0, :, -1, 3].mean()
    tuned_end_speed = tuned_batch.candidate_states[0, 0, :, -1, 3].mean()
    baseline_end_distance = candidate_forward_distance(states, baseline_batch.candidate_waypoints)[0, 0].mean()
    tuned_end_distance = candidate_forward_distance(states, tuned_batch.candidate_waypoints)[0, 0].mean()

    assert tuned_end_speed > baseline_end_speed + 1.0
    assert tuned_end_distance > baseline_end_distance + 1.0


def test_vehicle_specific_base_target_speeds_only_raise_carlacola_launch_speed():
    config = MAPPOConfig(
        num_candidates=5,
        candidate_horizon=12,
        carlacola_base_target_speed=8.0,
        tesla_base_target_speed=4.0,
    )
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device('cpu'),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_speed = torch.full((1, 2, config.num_candidates), 0.2, dtype=torch.float32)
    speed_max = generator.dynamics[:, 4].view(1, 2, 1)
    macro_forward = torch.zeros((1, 2, 1), dtype=torch.float32)

    target_speeds = generator._candidate_target_speeds(current_speed, macro_forward, speed_max)
    carlacola_targets = target_speeds[0, 0]
    tesla_targets = target_speeds[0, 1]

    assert torch.isclose(carlacola_targets.mean(), torch.tensor(8.0), atol=0.2)
    assert torch.isclose(tesla_targets.mean(), torch.tensor(4.0), atol=0.2)
    assert carlacola_targets.mean() > tesla_targets.mean() + 3.0


def test_selected_controls_tracks_line_of_sight_not_future_waypoint_yaw():
    config = MAPPOConfig(num_candidates=1, candidate_horizon=4)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 1, 4, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, :, 0] = torch.tensor([0.2, 1.0, 2.0, 8.0])
    candidate_waypoints[:, :, 0, :, 2] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    chosen_indices = torch.zeros((1, 2), dtype=torch.long)

    controls = generator.selected_controls(current_states, candidate_waypoints, chosen_indices)

    assert controls[0, 0, 1].item() == pytest.approx(0.0)
    assert controls[0, 1, 1].item() == pytest.approx(0.0)
    assert generator.last_selected_control_debug["yaw_mix"][0, 0].item() == pytest.approx(0.0)


def test_selected_controls_falls_back_to_last_waypoint_when_lookahead_unreached():
    config = MAPPOConfig(num_candidates=1, candidate_horizon=4)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 30.0], [0.0, 0.0, 0.0, 30.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 1, 4, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, :, 0] = torch.tensor([0.2, 0.4, 0.6, 0.8])
    candidate_waypoints[:, :, 0, :, 2] = torch.tensor([0.0, 0.0, 0.0, -1.0])
    chosen_indices = torch.zeros((1, 2), dtype=torch.long)

    controls = generator.selected_controls(current_states, candidate_waypoints, chosen_indices)

    assert controls[0, 0, 1].item() == pytest.approx(0.0)
    assert controls[0, 1, 1].item() == pytest.approx(0.0)
    assert generator.last_selected_control_debug["target_idx"][0, 0].item() == 3
    assert generator.last_selected_control_debug["target_idx"][0, 1].item() == 3


def test_selected_controls_uses_route_tracking_lookahead_not_last_waypoint():
    config = MAPPOConfig(num_candidates=1, candidate_horizon=4)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 1, 4, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, :, 0] = torch.tensor([1.0, 3.0, 6.0, 10.0])
    chosen_indices = torch.zeros((1, 2), dtype=torch.long)

    controls = generator.selected_controls(current_states, candidate_waypoints, chosen_indices)

    assert controls[0, 0, 1].item() == pytest.approx(0.0)
    assert controls[0, 1, 1].item() == pytest.approx(0.0)
    assert generator.last_selected_control_debug["target_idx"][0, 0].item() == 1
    assert generator.last_selected_control_debug["target_idx"][0, 1].item() == 1


def test_selected_controls_falls_back_to_planner_lookahead_when_candidate_too_short():
    config = MAPPOConfig(num_candidates=1, candidate_horizon=4)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 30.0], [0.0, 0.0, 0.0, 30.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 1, 4, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, :, 0] = torch.tensor([0.2, 0.4, 0.6, 0.8])
    chosen_indices = torch.zeros((1, 2), dtype=torch.long)
    planner_refs = PlannerRefBatch(
        target_xy=torch.zeros((1, 2, 2), dtype=torch.float32),
        target_yaw=torch.zeros((1, 2), dtype=torch.float32),
        lookahead_xy=torch.tensor([[[0.0, 4.0], [0.0, 4.0]]], dtype=torch.float32),
        lookahead_yaw=torch.full((1, 2), math.pi / 2.0, dtype=torch.float32),
        queue_len=torch.ones((1, 2), dtype=torch.float32),
        road_option_id=torch.ones((1, 2), dtype=torch.long),
    )

    controls = generator.selected_controls(
        current_states,
        candidate_waypoints,
        chosen_indices,
        planner_refs=planner_refs,
    )

    assert controls[0, 0, 1].item() > 0.0
    assert controls[0, 1, 1].item() > 0.0
    assert generator.last_selected_control_debug["target_idx"][0, 0].item() == -1
    assert generator.last_selected_control_debug["target_idx"][0, 1].item() == -1
    assert generator.last_selected_control_debug["tracking_used_planner_target"][0].tolist() == [True, True]
    assert generator.last_selected_control_debug["target_shift_distance"][0].tolist() == pytest.approx([0.0, 0.0])


def test_selected_controls_forward_override_replaces_candidate_speed_control():
    config = MAPPOConfig(num_candidates=1, candidate_horizon=4)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 2.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 1, 4, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, :, 0] = torch.tensor([1.0, 3.0, 6.0, 10.0])
    chosen_indices = torch.zeros((1, 2), dtype=torch.long)
    forward_override = torch.tensor([[-0.2, 0.4]], dtype=torch.float32)

    controls = generator.selected_controls(
        current_states,
        candidate_waypoints,
        chosen_indices,
        forward_override=forward_override,
    )

    assert controls[0, :, 0].tolist() == pytest.approx([-0.2, 0.4])
    assert generator.last_selected_control_debug["selected_forward"][0].tolist() == pytest.approx([-0.2, 0.4])


def test_selected_controls_reports_target_shift_from_planner_lookahead():
    config = MAPPOConfig(num_candidates=1, candidate_horizon=4)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 1, 4, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, :, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    candidate_waypoints[:, :, 0, :, 1] = torch.tensor([0.0, 0.0, 3.0, 3.0])
    chosen_indices = torch.zeros((1, 2), dtype=torch.long)
    planner_refs = PlannerRefBatch(
        target_xy=torch.zeros((1, 2, 2), dtype=torch.float32),
        target_yaw=torch.zeros((1, 2), dtype=torch.float32),
        lookahead_xy=torch.tensor([[[4.0, 0.0], [4.0, 0.0]]], dtype=torch.float32),
        lookahead_yaw=torch.zeros((1, 2), dtype=torch.float32),
        queue_len=torch.ones((1, 2), dtype=torch.float32),
        road_option_id=torch.ones((1, 2), dtype=torch.long),
    )

    generator.selected_controls(
        current_states,
        candidate_waypoints,
        chosen_indices,
        planner_refs=planner_refs,
    )

    assert generator.last_selected_control_debug["target_idx"][0].tolist() == [2, 2]
    assert generator.last_selected_control_debug["target_shift_distance"][0].tolist() == pytest.approx(
        [math.sqrt(10.0), math.sqrt(10.0)]
    )
    assert generator.last_selected_control_debug["target_shift_angle"][0].tolist() == pytest.approx(
        [math.pi / 4.0, math.pi / 4.0]
    )


def test_selected_controls_sanitizes_nonfinite_target_yaw():
    config = MAPPOConfig(num_candidates=1, candidate_horizon=4)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 1, 4, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, :, 0] = torch.tensor([0.2, 1.0, 2.0, 8.0])
    candidate_waypoints[:, :, 0, :, 2] = torch.tensor([0.0, 0.0, 0.0, float("nan")])
    chosen_indices = torch.zeros((1, 2), dtype=torch.long)

    controls = generator.selected_controls(current_states, candidate_waypoints, chosen_indices)

    assert torch.isfinite(controls).all()
    assert controls[0, 0, 1].item() == pytest.approx(0.0)
    assert controls[0, 1, 1].item() == pytest.approx(0.0)


def test_selected_controls_blends_selected_candidate_steer_feedforward():
    config = MAPPOConfig(num_candidates=2, candidate_horizon=4)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        selected_steer_feedforward_weight=0.7,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 2, 4, 3), dtype=torch.float32)
    candidate_waypoints[..., 0] = torch.tensor([0.2, 1.0, 2.0, 8.0])
    chosen_indices = torch.tensor([[1, 0]], dtype=torch.long)
    candidate_steers = torch.tensor([[[0.1, 0.8], [-0.6, 0.2]]], dtype=torch.float32)

    controls = generator.selected_controls(current_states, candidate_waypoints, chosen_indices, candidate_steers)

    assert controls[0, 0, 1].item() == pytest.approx(0.56)
    assert controls[0, 1, 1].item() == pytest.approx(-0.42)
    assert generator.last_selected_control_debug["los_feedback_steer"][0].tolist() == pytest.approx([0.0, 0.0])
    assert generator.last_selected_control_debug["selected_candidate_steer"][0].tolist() == pytest.approx([0.8, -0.6])
    assert generator.last_selected_control_debug["selected_steer_feedforward_weight"][0].tolist() == pytest.approx([0.7, 0.7])


def test_selected_controls_clamps_feedforward_mixed_steer():
    config = MAPPOConfig(num_candidates=1, candidate_horizon=4)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        selected_steer_feedforward_weight=1.0,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 1, 4, 3), dtype=torch.float32)
    candidate_waypoints[..., 0] = torch.tensor([0.2, 1.0, 2.0, 8.0])
    chosen_indices = torch.zeros((1, 2), dtype=torch.long)
    candidate_steers = torch.tensor([[[2.0], [-2.0]]], dtype=torch.float32)

    controls = generator.selected_controls(current_states, candidate_waypoints, chosen_indices, candidate_steers)

    assert controls[0, 0, 1].item() == pytest.approx(1.0)
    assert controls[0, 1, 1].item() == pytest.approx(-1.0)


def test_routeaware_selected_controls_reuses_line_of_sight_tracking():
    config = MAPPOConfig(num_candidates=1, candidate_horizon=4)
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    current_states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [0.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 1, 4, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, :, 0] = torch.tensor([0.2, 2.0, 5.0, 7.0])
    candidate_waypoints[:, :, 0, :, 2] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    chosen_indices = torch.zeros((1, 2), dtype=torch.long)

    controls = generator.selected_controls(current_states, candidate_waypoints, chosen_indices)

    assert controls[0, 0, 1].item() == pytest.approx(0.0)
    assert controls[0, 1, 1].item() == pytest.approx(0.0)


def test_routeaware_candidate_generator_falls_back_to_baseline_without_planner_refs():
    config = MAPPOConfig(num_candidates=5, candidate_horizon=12, planner_anchor_mix=0.65)
    baseline_generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    routeaware_generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    actions = torch.tensor([[[-0.8, -0.8], [0.0, 0.2]]], dtype=torch.float32)

    baseline_batch = baseline_generator.generate(states, actions)
    routeaware_batch = routeaware_generator.generate(states, actions, planner_refs=None)

    assert torch.allclose(routeaware_batch.candidate_waypoints, baseline_batch.candidate_waypoints)
    assert torch.allclose(routeaware_batch.candidate_states, baseline_batch.candidate_states)


def test_routeaware_candidate_generator_softly_anchors_center_candidate_to_planner_direction():
    config = MAPPOConfig(num_candidates=5, candidate_horizon=12, planner_anchor_mix=0.65)
    baseline_generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    routeaware_generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    actions = torch.tensor([[[0.2, -0.8], [0.0, 0.0]]], dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 0.0,
                "lookahead_y": 10.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    baseline_batch = baseline_generator.generate(states, actions)
    routeaware_batch = routeaware_generator.generate(states, actions, planner_refs=planner_refs)
    center_index = config.num_candidates // 2
    baseline_end_y = baseline_batch.candidate_waypoints[0, 0, center_index, -1, 1]
    routeaware_end_y = routeaware_batch.candidate_waypoints[0, 0, center_index, -1, 1]

    assert routeaware_end_y > baseline_end_y + 0.05


def test_routeaware_residual_steering_uses_planner_base_plus_bounded_actor_delta():
    config = MAPPOConfig(
        num_candidates=5,
        candidate_horizon=12,
        planner_anchor_mix=1.0,
        planner_steer_mode="residual",
        planner_residual_steer_span=0.25,
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=config.planner_residual_steer_span,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    macro_steer = torch.tensor([[[0.0], [1.0]]], dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 1.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": 0.01,
                "queue_len": 8,
                "road_option_id": 1,
            },
            "car3": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 1.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": 0.01,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    resolved = generator._anchored_macro_steer(states, macro_steer, planner_refs).squeeze(-1)
    anchor_debug = generator.last_anchor_debug

    expected_planner = anchor_debug["planner_steer_norm"][0]
    assert resolved[0, 0].item() == pytest.approx(expected_planner[0].item())
    assert resolved[0, 1].item() == pytest.approx(expected_planner[1].item() + 0.25)
    assert torch.allclose(anchor_debug["rl_residual_steer"], torch.tensor([[0.0, 0.25]]))
    assert torch.equal(anchor_debug["planner_ref_valid_mask"], torch.ones((1, 2), dtype=torch.bool))
    assert torch.equal(anchor_debug["anchor_fallback_source"], torch.zeros((1, 2), dtype=torch.long))


def test_routeaware_residual_candidate_steers_match_resolved_anchor_plus_templates():
    config = MAPPOConfig(
        num_candidates=5,
        candidate_horizon=12,
        planner_anchor_mix=1.0,
        planner_steer_mode="residual",
        planner_residual_steer_span=0.25,
        steer_offset_span=0.25,
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=config.planner_residual_steer_span,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    actions = torch.tensor([[[0.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 1.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": 0.01,
                "queue_len": 8,
                "road_option_id": 1,
            },
            "car3": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 1.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": 0.01,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    batch = generator.generate(states, actions, planner_refs=planner_refs)
    anchor_debug = generator.last_anchor_debug
    expected = torch.clamp(
        anchor_debug["resolved_anchor_steer"].unsqueeze(-1) + generator.steer_templates.view(1, 1, -1),
        min=-1.0,
        max=1.0,
    )

    assert batch.candidate_steers is not None
    assert batch.anchor_steers is not None
    assert torch.allclose(batch.candidate_steers, expected)
    assert torch.allclose(batch.anchor_steers, anchor_debug["resolved_anchor_steer"])


def test_routeaware_candidate_in_loop_exports_selected_backend_residual_actions():
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    config = MAPPOConfig(
        num_candidates=3,
        candidate_horizon=4,
        planner_anchor_mix=1.0,
        planner_steer_mode="residual",
        planner_residual_steer_span=0.10,
        steer_offset_span=0.25,
        speed_offset_span=0.0,
        route_candidate_in_loop=True,
        route_control_mode="steer_residual",
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=config.planner_residual_steer_span,
        base_target_speed_overrides=config.base_target_speed_overrides(),
        route_candidate_in_loop=config.route_candidate_in_loop,
        route_control_mode=config.route_control_mode,
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]]], dtype=torch.float32)
    effective_actions = torch.tensor([[[0.3, 0.2], [0.3, -0.4]]], dtype=torch.float32)
    backend_center = torch.tensor([[[0.0, 0.2], [0.0, -0.4]]], dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )

    batch = generator.generate(
        states,
        effective_actions,
        planner_refs=planner_refs,
        backend_actions=backend_center,
    )
    selected = train_routeaware_cli.gather_selected_candidate_backend_actions(
        batch,
        torch.tensor([[2, 0]], dtype=torch.long),
        backend_center,
    )

    assert batch.candidate_backend_actions is not None
    assert batch.route_base_steers is not None
    assert torch.allclose(
        batch.candidate_backend_actions[..., 1],
        torch.tensor([[[-0.05, 0.20, 0.45], [-0.65, -0.40, -0.15]]], dtype=torch.float32),
    )
    assert torch.allclose(
        batch.candidate_steers,
        torch.clamp(
            batch.route_base_steers.unsqueeze(-1)
            + batch.candidate_backend_actions[..., 1] * config.planner_residual_steer_span,
            min=-1.0,
            max=1.0,
        ),
    )
    assert torch.allclose(
        selected,
        torch.tensor([[[0.0, 0.45], [0.0, -0.65]]], dtype=torch.float32),
    )


def test_routeaware_residual_launch_steer_limit_caps_anchor_at_low_speed():
    config = MAPPOConfig(
        num_candidates=5,
        candidate_horizon=12,
        planner_anchor_mix=1.0,
        planner_steer_mode="residual",
        planner_residual_steer_span=0.25,
        planner_launch_steer_limit=0.45,
        planner_launch_steer_limit_speed=2.0,
        steer_offset_span=0.25,
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=config.planner_residual_steer_span,
        planner_launch_steer_limit=config.planner_launch_steer_limit,
        planner_launch_steer_limit_speed=config.planner_launch_steer_limit_speed,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    actions = torch.tensor([[[0.0, -1.0], [0.0, 1.0]]], dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 0.0,
                "target_y": 1.0,
                "target_yaw": math.pi / 2,
                "lookahead_x": 0.0,
                "lookahead_y": 1.0,
                "lookahead_yaw": math.pi / 2,
                "queue_len": 8,
                "road_option_id": 1,
            },
            "car3": {
                "target_x": 1.0,
                "target_y": 1.0,
                "target_yaw": math.pi / 2,
                "lookahead_x": 1.0,
                "lookahead_y": 1.0,
                "lookahead_yaw": math.pi / 2,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    batch = generator.generate(states, actions, planner_refs=planner_refs)
    anchor_debug = generator.last_anchor_debug

    assert batch.anchor_steers is not None
    assert batch.anchor_steers[0, 0].item() == pytest.approx(0.20)
    assert batch.anchor_steers[0, 1].item() == pytest.approx(1.0)
    assert anchor_debug["anchor_steer_limit"][0].tolist() == pytest.approx([0.45, 1.0])
    assert anchor_debug["limited_planner_steer_norm"][0].tolist() == pytest.approx([0.45, 1.0])
    assert anchor_debug["rl_residual_steer"][0].tolist() == pytest.approx([-0.25, 0.25])


def test_routeaware_residual_steering_holds_previous_when_planner_invalid():
    config = MAPPOConfig(
        num_candidates=5,
        candidate_horizon=12,
        planner_anchor_mix=1.0,
        planner_steer_mode="residual",
        planner_residual_steer_span=0.5,
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=config.planner_residual_steer_span,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    valid_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 1.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
            "car3": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 1.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )
    invalid_refs = _planner_refs_for_agents([spec.agent_id for spec in config.agent_specs()], {})

    previous = generator._anchored_macro_steer(
        states,
        torch.tensor([[[0.0], [0.0]]], dtype=torch.float32),
        valid_refs,
    ).squeeze(-1)
    resolved = generator._anchored_macro_steer(
        states,
        torch.tensor([[[1.0], [-0.4]]], dtype=torch.float32),
        invalid_refs,
    ).squeeze(-1)
    anchor_debug = generator.last_anchor_debug

    assert torch.allclose(resolved, previous)
    assert torch.equal(anchor_debug["anchor_fallback_source"], torch.ones((1, 2), dtype=torch.long))


def test_routeaware_residual_steering_uses_zero_when_invalid_without_history_and_reset_clears_history():
    config = MAPPOConfig(
        num_candidates=5,
        candidate_horizon=12,
        planner_anchor_mix=1.0,
        planner_steer_mode="residual",
        planner_residual_steer_span=0.5,
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=config.planner_residual_steer_span,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    invalid_refs = _planner_refs_for_agents([spec.agent_id for spec in config.agent_specs()], {})
    valid_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 1.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
            "car3": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 1.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    no_history = generator._anchored_macro_steer(
        states,
        torch.tensor([[[1.0], [-0.4]]], dtype=torch.float32),
        invalid_refs,
    ).squeeze(-1)
    assert torch.allclose(no_history, torch.zeros_like(no_history))
    assert torch.equal(generator.last_anchor_debug["anchor_fallback_source"], torch.full((1, 2), 2, dtype=torch.long))

    _ = generator._anchored_macro_steer(states, torch.zeros((1, 2, 1), dtype=torch.float32), valid_refs)
    generator.reset_anchor_state()
    after_reset = generator._anchored_macro_steer(
        states,
        torch.tensor([[[1.0], [-0.4]]], dtype=torch.float32),
        invalid_refs,
    ).squeeze(-1)
    assert torch.allclose(after_reset, torch.zeros_like(after_reset))


def test_routeaware_residual_invalid_planner_preserves_actor_forward_command():
    config = MAPPOConfig(
        num_candidates=1,
        candidate_horizon=12,
        planner_anchor_mix=1.0,
        planner_steer_mode="residual",
        planner_residual_steer_span=0.25,
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=config.planner_residual_steer_span,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    actions = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float32)
    valid_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {"lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )
    invalid_refs = _planner_refs_for_agents([spec.agent_id for spec in config.agent_specs()], {})

    valid_batch = generator.generate(states, actions, planner_refs=valid_refs)
    invalid_batch = generator.generate(states, actions, planner_refs=invalid_refs)

    assert torch.allclose(
        invalid_batch.candidate_states[..., -1, 3],
        valid_batch.candidate_states[..., -1, 3],
    )
    assert torch.all(invalid_batch.candidate_states[..., -1, 3] > states[..., 3].unsqueeze(-1))


def test_routeaware_candidate_generator_blends_target_point_with_future_tangent():
    config = MAPPOConfig(num_candidates=5, candidate_horizon=12, planner_anchor_mix=0.65)
    routeaware_generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    actions = torch.zeros((1, 2, 2), dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 10.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    _ = routeaware_generator.generate(states, actions, planner_refs=planner_refs)
    anchor_debug = routeaware_generator.last_anchor_debug
    assert anchor_debug is not None

    planner_point_error = anchor_debug["planner_point_error"][0, 0].item()
    planner_yaw_error = anchor_debug["planner_yaw_error"][0, 0].item()
    planner_heading_error = anchor_debug["planner_heading_error"][0, 0].item()
    planner_steer_norm = anchor_debug["planner_steer_norm"][0, 0].item()

    assert planner_point_error == pytest.approx(0.0)
    assert planner_yaw_error == pytest.approx(math.pi / 2.0)
    assert 0.0 < planner_heading_error < planner_yaw_error
    assert 0.0 < planner_steer_norm < 1.0


def test_routeaware_anchor_tracks_near_target_before_far_lookahead_point():
    config = MAPPOConfig(
        num_candidates=1,
        candidate_horizon=4,
        planner_anchor_mix=1.0,
        planner_steer_mode="residual",
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        planner_steer_mode=config.planner_steer_mode,
        planner_residual_steer_span=config.planner_residual_steer_span,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 4.0]]], dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 4.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 0.0,
                "lookahead_y": 8.0,
                "lookahead_yaw": 0.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
            "car3": {
                "target_x": 5.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 1.0,
                "lookahead_y": 8.0,
                "lookahead_yaw": 0.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    resolved = generator._anchored_macro_steer(
        states,
        torch.zeros((1, 2, 1), dtype=torch.float32),
        planner_refs,
    ).squeeze(-1)
    anchor_debug = generator.last_anchor_debug

    assert torch.allclose(resolved, torch.zeros_like(resolved), atol=1e-6)
    assert anchor_debug["planner_tracking_point_source"][0].tolist() == [1, 1]
    assert anchor_debug["planner_point_error"][0].tolist() == pytest.approx([0.0, 0.0])
    assert anchor_debug["planner_lookahead_distance"][0].tolist() == pytest.approx([8.0, 8.0])


def test_masked_mean_route_score_ignores_padding():
    step_scores = torch.tensor([[[[1.0, 2.0, 100.0]]]])
    mask = torch.tensor([[[[True, True, False]]]])
    route_score = masked_mean_over_time(step_scores, mask)
    assert torch.isclose(route_score[0, 0, 0], torch.tensor(1.5))


def test_router_temperature_anneals_linearly():
    config = MAPPOConfig(total_timesteps=100, router_temperature=1.0, router_temperature_final=0.2, router_temperature_anneal=True)
    assert config.router_temperature_at(0) == pytest.approx(1.0)
    assert config.router_temperature_at(50) == pytest.approx(0.6)
    assert config.router_temperature_at(100) == pytest.approx(0.2)
    assert config.router_eval_temperature() == pytest.approx(0.2)


def test_routeaware_router_selection_probs_sharpen_with_temperature():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer("scores", torch.as_tensor(per_candidate_scores, dtype=torch.float32))

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(
        router_resample=False,
        tau_block=-10.0,
        candidate_horizon=2,
        route_invalid_ref_center_fallback=False,
    )
    router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-4.0, -4.0],
            [-3.0, -3.0],
            [-2.0, -2.0],
            [-1.0, -1.0],
            [0.0, 0.0],
        ]
    )
    router.critics = {"tesla": fake_critic, "carlacola": fake_critic}
    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)

    warm = router.evaluate(candidate_obs4, valid_step_mask, sample=False, temperature=1.0)
    cold = router.evaluate(candidate_obs4, valid_step_mask, sample=False, temperature=0.1)

    assert torch.equal(warm.selected_candidate_idx, torch.full((1, 2), 4, dtype=torch.long))
    assert torch.all(cold.selection_probs[:, :, 4] > warm.selection_probs[:, :, 4])
    assert torch.allclose(
        warm.selected_candidate_logprob,
        torch.log(warm.selected_candidate_prob),
    )
    assert torch.all(warm.selection_entropy > cold.selection_entropy)


def test_routeaware_router_does_not_gate_scores_by_tau_by_default():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer("scores", torch.as_tensor(per_candidate_scores, dtype=torch.float32))

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(router_resample=False, tau_block=100.0, candidate_horizon=2)
    router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-50.0, -50.0],
            [-40.0, -40.0],
            [-30.0, -30.0],
            [-20.0, -20.0],
            [-10.0, -10.0],
        ]
    )
    router.critics = {"tesla": fake_critic, "carlacola": fake_critic}
    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_waypoints[..., -1, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).view(1, 1, 5)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )

    result = router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
    )

    assert torch.equal(result.safe_mask, torch.ones_like(result.safe_mask))
    assert torch.equal(result.selected_candidate_idx, torch.full((1, 2), 4, dtype=torch.long))


def test_routeaware_router_geometry_filter_blocks_explainable_infeasible_candidates():
    class _FakeCritic(torch.nn.Module):
        def forward(self, obs):
            return torch.tensor(
                [
                    [-10.0, -10.0],
                    [10.0, 10.0],
                    [11.0, 11.0],
                    [12.0, 12.0],
                    [13.0, 13.0],
                ],
                dtype=torch.float32,
                device=obs.device,
            ).unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
        router_goal_progress_weight=0.0,
        router_heading_alignment_weight=0.0,
        route_center_deviation_penalty_weight=0.0,
    )
    router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic()
    router.critics = {"tesla": fake_critic, "carlacola": fake_critic}
    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, :, :] = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    candidate_waypoints[:, :, 1, :, :] = torch.tensor([[1.0, 3.0, 0.0], [2.0, 3.0, 0.0]])
    candidate_waypoints[:, :, 2, :, :] = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 1.4]])
    candidate_waypoints[:, :, 3, :, :] = torch.tensor([[1.0, 0.0, 1.6], [2.0, 0.0, 0.0]])
    candidate_waypoints[:, :, 4, :, :] = torch.tensor([[-0.5, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )

    result = router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
    )

    assert torch.equal(result.route_feasible_mask[:, :, 0], torch.ones((1, 2), dtype=torch.bool))
    assert torch.equal(result.route_feasible_mask[:, :, 1:], torch.zeros((1, 2, 4), dtype=torch.bool))
    assert torch.equal(result.selected_candidate_idx, torch.zeros((1, 2), dtype=torch.long))


def test_routeaware_router_all_infeasible_candidates_fall_back_to_center_candidate():
    class _FakeCritic(torch.nn.Module):
        def forward(self, obs):
            return torch.zeros((obs.shape[0], 5, 2), dtype=torch.float32, device=obs.device)

    config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
    )
    router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic()
    router.critics = {"tesla": fake_critic, "carlacola": fake_critic}
    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_waypoints[..., 1] = 4.0
    candidate_backend_actions = torch.tensor(
        [[
            [[-0.8, -0.8], [-0.3, -0.3], [0.0, 0.0], [0.2, 0.2], [0.7, 0.7]],
            [[-0.8, -0.8], [-0.3, -0.3], [0.0, 0.0], [0.2, 0.2], [0.7, 0.7]],
        ]],
        dtype=torch.float32,
    )
    center_backend_actions = torch.zeros((1, 2, 2), dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )

    result = router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
        candidate_backend_actions=candidate_backend_actions,
        center_backend_actions=center_backend_actions,
    )

    assert torch.equal(result.all_blocked, torch.ones((1, 2), dtype=torch.bool))
    assert torch.equal(result.center_fallback, torch.ones((1, 2), dtype=torch.bool))
    assert torch.equal(result.selected_candidate_idx, torch.full((1, 2), 2, dtype=torch.long))


def test_routeaware_router_prefers_augmented_score_when_all_candidates_are_safe():
    dynamics_router_module = importlib.import_module("cleanrl_mappo.core.dynamics_router")

    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
        route_feasibility_filter_enabled=False,
    )
    baseline_router = dynamics_router_module.DynamicsRouter(config=config, device=torch.device("cpu"))
    routeaware_router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-10.0, -10.0],
            [-11.0, -11.0],
            [-30.0, -30.0],
            [-40.0, -40.0],
            [-50.0, -50.0],
        ]
    )
    baseline_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}
    routeaware_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}

    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, -1, :] = torch.tensor([10.0, 0.0, 0.0])
    candidate_waypoints[:, :, 1, -1, :] = torch.tensor([0.0, 8.0, math.pi / 2.0])
    candidate_waypoints[:, :, 2, -1, :] = torch.tensor([6.0, 2.0, 0.2])
    candidate_waypoints[:, :, 3, -1, :] = torch.tensor([8.0, -3.0, -0.3])
    candidate_waypoints[:, :, 4, -1, :] = torch.tensor([7.0, -5.0, -0.4])
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 0.0,
                "lookahead_y": 10.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
            "car3": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 0.0,
                "lookahead_y": 10.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    baseline_result = baseline_router.evaluate(candidate_obs4, valid_step_mask, sample=False, temperature=1.0)
    routeaware_result = routeaware_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
    )

    assert torch.equal(baseline_result.selected_candidate_idx, torch.zeros((1, 2), dtype=torch.long))
    assert torch.equal(routeaware_result.selected_candidate_idx, torch.ones((1, 2), dtype=torch.long))
    assert torch.all(routeaware_result.augmented_route_scores[:, :, 1] > routeaware_result.augmented_route_scores[:, :, 0])
    assert routeaware_result.goal_progress.shape == (1, 2, 5)
    assert routeaware_result.heading_alignment.shape == (1, 2, 5)
    assert routeaware_result.candidate_reaches_lookahead.shape == (1, 2, 5)
    assert routeaware_result.launch_gate.shape == (1, 2, 5)
    assert routeaware_result.turn_demand.shape == (1, 2, 5)
    assert routeaware_result.block_thresholds.shape == (1, 2)
    assert torch.all(routeaware_result.goal_progress[:, :, 1] > routeaware_result.goal_progress[:, :, 0])


def test_routeaware_router_goal_progress_follows_planner_tangent_not_point_distance():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(router_resample=False, candidate_horizon=2)
    routeaware_router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-10.0, -10.0],
            [-10.0, -10.0],
            [-30.0, -30.0],
            [-40.0, -40.0],
            [-50.0, -50.0],
        ]
    )
    routeaware_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}

    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, -1, :] = torch.tensor([8.0, 0.0, 0.0])
    candidate_waypoints[:, :, 1, -1, :] = torch.tensor([0.0, 8.0, math.pi / 2.0])
    candidate_waypoints[:, :, 2, -1, :] = torch.tensor([2.0, -2.0, -0.2])
    candidate_waypoints[:, :, 3, -1, :] = torch.tensor([-3.0, 1.0, 0.3])
    candidate_waypoints[:, :, 4, -1, :] = torch.tensor([-5.0, -2.0, -0.4])
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 0.0,
                "lookahead_y": 10.0,
                "lookahead_yaw": 0.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
            "car3": {
                "target_x": 1.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 0.0,
                "lookahead_y": 10.0,
                "lookahead_yaw": 0.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    result = routeaware_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
    )

    assert torch.equal(result.selected_candidate_idx, torch.zeros((1, 2), dtype=torch.long))
    assert torch.all(result.augmented_route_scores[:, :, 0] > result.augmented_route_scores[:, :, 1])


def test_routeaware_router_falls_back_to_center_without_planner_refs():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(router_resample=False, candidate_horizon=2)
    routeaware_router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-10.0, -10.0],
            [-11.0, -11.0],
            [-30.0, -30.0],
            [-40.0, -40.0],
            [-50.0, -50.0],
        ]
    )
    routeaware_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}

    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_backend_actions = torch.tensor(
        [[
            [[-0.5, -0.5], [-0.2, -0.2], [0.0, 0.0], [0.3, 0.3], [0.6, 0.6]],
            [[-0.5, -0.5], [-0.2, -0.2], [0.0, 0.0], [0.3, 0.3], [0.6, 0.6]],
        ]],
        dtype=torch.float32,
    )
    center_backend_actions = torch.zeros((1, 2, 2), dtype=torch.float32)

    routeaware_result = routeaware_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=None,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
        candidate_backend_actions=candidate_backend_actions,
        center_backend_actions=center_backend_actions,
    )

    assert torch.equal(routeaware_result.selected_candidate_idx, torch.full((1, 2), 2, dtype=torch.long))
    assert torch.equal(routeaware_result.center_fallback, torch.ones((1, 2), dtype=torch.bool))
    assert torch.equal(routeaware_result.planner_ref_valid, torch.zeros((1, 2), dtype=torch.bool))
    assert torch.allclose(routeaware_result.goal_progress, torch.zeros_like(routeaware_result.route_scores))
    assert torch.allclose(routeaware_result.heading_alignment, torch.zeros_like(routeaware_result.route_scores))
    assert torch.equal(routeaware_result.candidate_reaches_lookahead, torch.ones_like(routeaware_result.safe_mask))
    assert torch.allclose(routeaware_result.launch_gate, torch.zeros_like(routeaware_result.route_scores))
    assert torch.allclose(routeaware_result.turn_demand, torch.zeros_like(routeaware_result.route_scores))


def test_routeaware_router_launch_turn_penalty_defaults_to_old_behavior_and_can_stabilize_no_reach():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    base_config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
        low_speed_threshold=0.0,
        router_goal_progress_weight=0.0,
        router_heading_alignment_weight=0.0,
        route_feasibility_filter_enabled=False,
    )
    enabled_config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
        low_speed_threshold=0.0,
        router_goal_progress_weight=0.0,
        router_heading_alignment_weight=0.0,
        router_launch_turn_penalty_weight=8.0,
        route_feasibility_filter_enabled=False,
    )
    fake_critic = _FakeCritic(
        [
            [-10.0, -10.0],
            [-11.0, -11.0],
            [-30.0, -30.0],
            [-40.0, -40.0],
            [-50.0, -50.0],
        ]
    )
    disabled_router = RouteAwareDynamicsRouter(config=base_config, device=torch.device("cpu"))
    enabled_router = RouteAwareDynamicsRouter(config=enabled_config, device=torch.device("cpu"))
    disabled_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}
    enabled_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}

    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    current_states[..., 3] = 4.0
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, -1, :] = torch.tensor([0.0, 1.0, math.pi / 2.0])
    candidate_waypoints[:, :, 1, -1, :] = torch.tensor([1.0, 0.0, 0.0])
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in base_config.agent_specs()],
        {
            "car2": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )

    disabled_result = disabled_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
    )
    enabled_result = enabled_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
    )

    assert torch.equal(disabled_result.selected_candidate_idx, torch.zeros((1, 2), dtype=torch.long))
    assert torch.equal(enabled_result.selected_candidate_idx, torch.ones((1, 2), dtype=torch.long))
    assert torch.equal(enabled_result.candidate_reaches_lookahead, torch.zeros_like(enabled_result.safe_mask))
    assert torch.allclose(enabled_result.launch_gate, torch.ones_like(enabled_result.route_scores))
    assert torch.all(enabled_result.turn_demand[:, :, 0] > enabled_result.turn_demand[:, :, 1])


def test_routeaware_router_launch_gate_only_marks_no_reach_candidates_when_not_low_speed():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
        low_speed_threshold=0.0,
        router_goal_progress_weight=0.0,
        router_heading_alignment_weight=0.0,
        router_launch_turn_penalty_weight=8.0,
        route_feasibility_filter_enabled=False,
    )
    routeaware_router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-10.0, -10.0],
            [-11.0, -11.0],
            [-30.0, -30.0],
            [-40.0, -40.0],
            [-50.0, -50.0],
        ]
    )
    routeaware_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}

    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    current_states[..., 3] = 4.0
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 0, -1, :] = torch.tensor([0.0, 1.0, math.pi / 2.0])
    candidate_waypoints[:, :, 1, -1, :] = torch.tensor([8.0, 0.0, 0.0])
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )

    result = routeaware_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
    )

    assert torch.equal(result.candidate_reaches_lookahead[:, :, 0], torch.zeros((1, 2), dtype=torch.bool))
    assert torch.equal(result.candidate_reaches_lookahead[:, :, 1], torch.ones((1, 2), dtype=torch.bool))
    assert torch.allclose(result.launch_gate[:, :, 0], torch.ones((1, 2), dtype=torch.float32))
    assert torch.allclose(result.launch_gate[:, :, 1], torch.zeros((1, 2), dtype=torch.float32))


def test_routeaware_router_anchor_deviation_penalty_discourages_edge_candidate():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
        low_speed_threshold=1.0,
        router_goal_progress_weight=0.0,
        router_heading_alignment_weight=0.0,
        router_anchor_deviation_penalty_weight=4.0,
        router_anchor_deviation_launch_multiplier=2.0,
    )
    router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-3.0, -3.0],
            [-2.0, -2.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
        ]
    )
    router.critics = {"tesla": fake_critic, "carlacola": fake_critic}

    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_steers = torch.tensor(
        [[[-0.5, -0.25, 0.0, 0.25, 0.5], [-0.5, -0.25, 0.0, 0.25, 0.5]]],
        dtype=torch.float32,
    )
    anchor_steers = torch.zeros((1, 2), dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )

    result = router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
        candidate_steers=candidate_steers,
        anchor_steers=anchor_steers,
    )

    assert torch.equal(result.selected_candidate_idx, torch.full((1, 2), 2, dtype=torch.long))
    assert torch.allclose(result.candidate_steer_deviation, candidate_steers.abs())
    assert torch.all(result.anchor_deviation_penalty[:, :, 4] > result.anchor_deviation_penalty[:, :, 2])
    assert torch.all(result.augmented_route_scores[:, :, 4] < result.augmented_route_scores[:, :, 2])


def test_routeaware_router_anchor_deviation_launch_multiplier_scales_penalty():
    class _FakeCritic(torch.nn.Module):
        def forward(self, obs):
            return torch.zeros((obs.shape[0], 5, 2), dtype=torch.float32, device=obs.device)

    base_config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
        low_speed_threshold=1.0,
        router_goal_progress_weight=0.0,
        router_heading_alignment_weight=0.0,
        router_anchor_deviation_penalty_weight=2.0,
        router_anchor_deviation_launch_multiplier=0.0,
    )
    scaled_config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
        low_speed_threshold=1.0,
        router_goal_progress_weight=0.0,
        router_heading_alignment_weight=0.0,
        router_anchor_deviation_penalty_weight=2.0,
        router_anchor_deviation_launch_multiplier=2.0,
    )
    base_router = RouteAwareDynamicsRouter(config=base_config, device=torch.device("cpu"))
    scaled_router = RouteAwareDynamicsRouter(config=scaled_config, device=torch.device("cpu"))
    fake_critic = _FakeCritic()
    base_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}
    scaled_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}

    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_steers = torch.tensor(
        [[[-0.5, -0.25, 0.0, 0.25, 0.5], [-0.5, -0.25, 0.0, 0.25, 0.5]]],
        dtype=torch.float32,
    )
    anchor_steers = torch.zeros((1, 2), dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in base_config.agent_specs()],
        {
            "car2": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )

    base_result = base_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
        candidate_steers=candidate_steers,
        anchor_steers=anchor_steers,
    )
    scaled_result = scaled_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
        candidate_steers=candidate_steers,
        anchor_steers=anchor_steers,
    )

    assert torch.allclose(base_result.launch_gate, torch.ones_like(base_result.route_scores))
    assert torch.all(scaled_result.anchor_deviation_penalty[:, :, 4] > base_result.anchor_deviation_penalty[:, :, 4])


def test_routeaware_router_anchor_deviation_penalty_defaults_to_legacy_scores():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(
        router_resample=False,
        candidate_horizon=2,
        low_speed_threshold=1.0,
        router_goal_progress_weight=0.0,
        router_heading_alignment_weight=0.0,
    )
    router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-3.0, -3.0],
            [-2.0, -2.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
        ]
    )
    router.critics = {"tesla": fake_critic, "carlacola": fake_critic}

    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_steers = torch.tensor(
        [[[-0.5, -0.25, 0.0, 0.25, 0.5], [-0.5, -0.25, 0.0, 0.25, 0.5]]],
        dtype=torch.float32,
    )
    anchor_steers = torch.zeros((1, 2), dtype=torch.float32)
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
            "car3": {"lookahead_x": 8.0, "lookahead_y": 0.0, "lookahead_yaw": 0.0, "queue_len": 8, "road_option_id": 1},
        },
    )

    result_without_steers = router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
    )
    result_with_zero_weight = router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
        candidate_steers=candidate_steers,
        anchor_steers=anchor_steers,
    )

    assert torch.allclose(result_without_steers.augmented_route_scores, result_without_steers.route_scores)
    assert torch.allclose(result_with_zero_weight.augmented_route_scores, result_without_steers.augmented_route_scores)
    assert torch.allclose(result_with_zero_weight.anchor_deviation_penalty, torch.zeros_like(result_with_zero_weight.route_scores))


def test_routeaware_router_uses_original_route_scores_when_all_candidates_are_blocked():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(
        router_resample=False,
        tau_block=-5.0,
        candidate_horizon=2,
        route_score_gate_enabled=True,
    )
    routeaware_router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-10.0, -10.0],
            [-11.0, -11.0],
            [-30.0, -30.0],
            [-40.0, -40.0],
            [-50.0, -50.0],
        ]
    )
    routeaware_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}
    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)
    current_states = torch.zeros((1, 2, 4), dtype=torch.float32)
    candidate_waypoints = torch.zeros((1, 2, 5, 2, 3), dtype=torch.float32)
    candidate_waypoints[:, :, 1, -1, :] = torch.tensor([0.0, 8.0, math.pi / 2.0])
    planner_refs = _planner_refs_for_agents(
        [spec.agent_id for spec in config.agent_specs()],
        {
            "car2": {
                "lookahead_x": 0.0,
                "lookahead_y": 10.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
            "car3": {
                "lookahead_x": 0.0,
                "lookahead_y": 10.0,
                "lookahead_yaw": math.pi / 2.0,
                "queue_len": 8,
                "road_option_id": 1,
            },
        },
    )

    result = routeaware_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=planner_refs,
        current_states=current_states,
        candidate_waypoints=candidate_waypoints,
    )

    assert torch.equal(result.all_blocked, torch.ones((1, 2), dtype=torch.bool))
    assert torch.equal(result.center_fallback, torch.ones((1, 2), dtype=torch.bool))
    assert torch.equal(result.selected_candidate_idx, torch.full((1, 2), 2, dtype=torch.long))


def test_routeaware_router_blocks_tail_risk_even_when_full_mean_is_safe():
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    config = MAPPOConfig(
        router_resample=False,
        tau_block=-40.0,
        candidate_horizon=4,
        route_score_gate_enabled=True,
        route_invalid_ref_center_fallback=False,
    )
    routeaware_router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-10.0, -10.0, -10.0, -10.0],
            [-1.0, -1.0, -1.0, -100.0],
            [-30.0, -30.0, -30.0, -30.0],
            [-45.0, -45.0, -45.0, -45.0],
            [-55.0, -55.0, -55.0, -55.0],
        ]
    )
    routeaware_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}

    candidate_obs4 = torch.zeros((1, 2, 5, 4, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 4), dtype=torch.bool)
    result = routeaware_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=None,
        current_states=None,
        candidate_waypoints=None,
    )

    assert torch.all(result.route_scores[:, :, 1] > torch.tensor(-40.0))
    assert torch.all(result.risk_route_scores[:, :, 1] < torch.tensor(-40.0))
    assert torch.equal(result.safe_mask[:, :, 1], torch.zeros((1, 2), dtype=torch.bool))
    assert torch.equal(result.selected_candidate_idx, torch.zeros((1, 2), dtype=torch.long))


def test_routeaware_router_uses_vehicle_specific_threshold_manifest(tmp_path):
    class _FakeCritic(torch.nn.Module):
        def __init__(self, per_candidate_scores):
            super().__init__()
            self.register_buffer(
                "scores",
                torch.as_tensor(per_candidate_scores, dtype=torch.float32),
            )

        def forward(self, obs):
            return self.scores.unsqueeze(0).expand(obs.shape[0], -1, -1)

    manifest_path = tmp_path / "route_score_thresholds.json"
    manifest_path.write_text(
        json.dumps(
            {
                "tesla": -60.0,
                "carlacola": -20.0,
                "metadata": {"source": "unit-test"},
            }
        ),
        encoding="utf-8",
    )
    config = MAPPOConfig(
        router_resample=False,
        tau_block=-120.0,
        candidate_horizon=2,
        route_score_threshold_manifest=str(manifest_path),
        route_score_gate_enabled=True,
    )
    routeaware_router = RouteAwareDynamicsRouter(config=config, device=torch.device("cpu"))
    fake_critic = _FakeCritic(
        [
            [-25.0, -25.0],
            [-80.0, -80.0],
            [-90.0, -90.0],
            [-100.0, -100.0],
            [-110.0, -110.0],
        ]
    )
    routeaware_router.critics = {"tesla": fake_critic, "carlacola": fake_critic}
    candidate_obs4 = torch.zeros((1, 2, 5, 2, 4), dtype=torch.float32)
    valid_step_mask = torch.ones((1, 2, 5, 2), dtype=torch.bool)

    result = routeaware_router.evaluate(
        candidate_obs4,
        valid_step_mask,
        sample=False,
        temperature=1.0,
        planner_refs=None,
        current_states=None,
        candidate_waypoints=None,
    )

    assert result.selected_block_threshold[0, 0].item() == pytest.approx(-20.0)
    assert result.selected_block_threshold[0, 1].item() == pytest.approx(-60.0)
    assert bool(result.safe_mask[0, 0, 0].item()) is False
    assert bool(result.safe_mask[0, 1, 0].item()) is True


def test_torch_critic_matches_numpy_metadata_shape():
    critic = ExportedTorchCritic(resolve_asset_path('research/offline_critic_pretrain/exported_tesla_critic/critic_weights.npz'), resolve_asset_path('research/offline_critic_pretrain/exported_tesla_critic/critic_meta.json'))
    obs = torch.randn(8, 4)
    scores = critic(obs)
    assert scores.shape == (8,)


def test_centralized_critic_and_continuous_actor_shapes():
    model = MAPPOPolicyValueNet(actor_obs_dim=16, critic_obs_dim=21, num_agents=2, action_dim=2, agent_feature_dim=32, image_channels=3)
    actor_obs = torch.randn(4, 2, 16)
    critic_obs = torch.randn(4, 2, 21)
    images = torch.randn(4, 2, 3, 84, 84)
    actions, logprobs, entropy, values, means, logstd = model.get_action_and_value(actor_obs, critic_obs, actor_image_obs=images, critic_image_obs=images)
    replayed = model.get_action_and_value(actor_obs, critic_obs, actor_image_obs=images, critic_image_obs=images, action=actions)[1]
    assert actions.shape == (4, 2, 2)
    assert torch.all(actions <= 1.0 + 1e-6)
    assert torch.all(actions >= -1.0 - 1e-6)
    assert logprobs.shape == (4, 2)
    assert torch.allclose(logprobs, replayed, atol=1e-5)
    assert entropy.shape == (4, 2)
    assert values.shape == (4, 2)
    assert means.shape == (4, 2, 2)
    assert logstd.shape == (4, 2, 2)


def test_popart_update_preserves_unnormalized_values_and_masks_dead_agents():
    model = MAPPOPolicyValueNet(
        actor_obs_dim=8,
        critic_obs_dim=8,
        num_agents=2,
        action_dim=2,
        agent_feature_dim=16,
        image_channels=0,
        popart_enabled=True,
        popart_beta=0.999,
        popart_eps=1e-5,
    )
    critic_obs = torch.randn(6, 2, 8)
    values_before = model.critic_values(critic_obs)
    returns = torch.tensor(
        [
            [10.0, 100.0],
            [15.0, 90.0],
            [20.0, 80.0],
            [25.0, 70.0],
            [30.0, 60.0],
            [35.0, 50.0],
        ]
    )
    alive_mask = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ]
    )

    model.update_value_normalizer(returns, alive_mask)
    values_after = model.critic_values(critic_obs)
    head = model.critic_head[-1]

    assert torch.allclose(values_before, values_after, atol=1e-5)
    assert head.count[0].item() == pytest.approx(6.0)
    assert head.count[1].item() == pytest.approx(0.0)
    assert head.running_mean[0].item() != pytest.approx(0.0)
    assert head.running_mean[1].item() == pytest.approx(0.0)


def test_popart_updates_agent_statistics_independently():
    model = MAPPOPolicyValueNet(
        actor_obs_dim=4,
        critic_obs_dim=4,
        num_agents=2,
        action_dim=2,
        agent_feature_dim=8,
        image_channels=0,
        popart_enabled=True,
    )
    returns = torch.tensor(
        [
            [1.0, 100.0],
            [2.0, 120.0],
            [3.0, 140.0],
            [4.0, 160.0],
        ]
    )
    alive_mask = torch.ones_like(returns)
    model.update_value_normalizer(returns, alive_mask)
    head = model.critic_head[-1]

    assert head.running_mean[0].item() < head.running_mean[1].item()
    assert head.count.tolist() == pytest.approx([4.0, 4.0])



def test_image_projection_is_eagerly_registered_when_shape_is_known():
    source = MAPPOPolicyValueNet(actor_obs_dim=16, critic_obs_dim=16, num_agents=2, action_dim=2, agent_feature_dim=32, image_channels=3)
    actor_obs = torch.randn(4, 2, 16)
    critic_obs = torch.randn(4, 2, 16)
    images = torch.randn(4, 2, 3, 120, 300)
    source.get_action_and_value(actor_obs, critic_obs, actor_image_obs=images, critic_image_obs=images)
    eager = MAPPOPolicyValueNet(actor_obs_dim=16, critic_obs_dim=16, num_agents=2, action_dim=2, agent_feature_dim=32, image_channels=3, image_height=120, image_width=300)
    eager.load_state_dict(source.state_dict())



def test_load_checkpoint_skips_legacy_optimizer_group_mismatch(tmp_path):
    legacy_model = MAPPOPolicyValueNet(actor_obs_dim=16, critic_obs_dim=16, num_agents=2, action_dim=2, agent_feature_dim=32, image_channels=3)
    legacy_optimizer = torch.optim.Adam(legacy_model.parameters(), lr=1e-3)
    actor_obs = torch.randn(4, 2, 16)
    critic_obs = torch.randn(4, 2, 16)
    images = torch.randn(4, 2, 3, 120, 300)
    legacy_model.get_action_and_value(actor_obs, critic_obs, actor_image_obs=images, critic_image_obs=images)
    checkpoint_path = tmp_path / 'legacy_resume.pt'
    legacy_state = legacy_model.state_dict()
    for key in (
        'critic_head.4.running_mean',
        'critic_head.4.running_mean_sq',
        'critic_head.4.count',
    ):
        legacy_state.pop(key, None)
    torch.save({
        'model': legacy_state,
        'optimizer': legacy_optimizer.state_dict(),
        'global_step': 123,
        'global_step_unit': 'env_steps',
        'critic_obs_schema': 'relative_v1',
    }, checkpoint_path)

    resumed_model = MAPPOPolicyValueNet(
        actor_obs_dim=16,
        critic_obs_dim=16,
        num_agents=2,
        action_dim=2,
        agent_feature_dim=32,
        image_channels=3,
        image_height=120,
        image_width=300,
        popart_enabled=True,
    )
    resumed_optimizer = torch.optim.Adam(resumed_model.parameters(), lr=1e-3)
    payload = load_checkpoint(resumed_model, resumed_optimizer, str(checkpoint_path), torch.device('cpu'))

    assert payload['global_step'] == 123
    assert payload['optimizer_restored'] is False
    assert 'parameter group' in payload['optimizer_warning']
    assert torch.allclose(
        resumed_model.state_dict()['actor_encoder.image_encoder.proj.weight'],
        legacy_model.state_dict()['actor_encoder.image_encoder.proj.weight'],
    )


def test_load_checkpoint_converts_legacy_agent_steps_to_env_steps(tmp_path):
    model = MAPPOPolicyValueNet(actor_obs_dim=16, critic_obs_dim=16, num_agents=2, action_dim=2, agent_feature_dim=32, image_channels=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    checkpoint_path = tmp_path / 'legacy_agent_steps.pt'
    torch.save(
        {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'global_step': 12,
            'critic_obs_schema': 'relative_v1',
        },
        checkpoint_path,
    )

    with pytest.warns(RuntimeWarning, match='legacy agent_steps'):
        payload = load_checkpoint(model, optimizer, str(checkpoint_path), torch.device('cpu'))

    assert payload['global_step'] == 6
    assert payload['global_step_unit'] == 'env_steps'


def test_adapter_distinguishes_terminated_and_truncated_masks_and_states():
    config = MAPPOConfig(max_episode_steps=1)
    truncated_adapter = TJunctionAdapter(config, env_factory=lambda: _FakeEnv('truncated'))
    obs_dict, meta = truncated_adapter.reset()
    assert meta['state_dict']['car2'].shape == (4,)
    assert meta['critic_obs']['car2'].shape[0] == obs_dict['car2'].shape[0] + 5
    assert np.allclose(meta['critic_obs']['car2'][-5:], np.asarray([0.02, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    _, _, terminated, truncated, _, extras = truncated_adapter.step({'car2': np.zeros(2, dtype=np.float32), 'car3': np.zeros(2, dtype=np.float32)})
    assert not terminated['car2']
    assert truncated['car2']
    assert extras.alive_mask['car2'] == 1.0
    assert obs_dict['car2'][-1] == 1.0
    truncated_adapter.close()

    terminated_adapter = TJunctionAdapter(config, env_factory=lambda: _FakeEnv('terminated'))
    terminated_adapter.reset()
    next_obs, _, terminated, truncated, _, extras = terminated_adapter.step({'car2': np.zeros(2, dtype=np.float32), 'car3': np.zeros(2, dtype=np.float32)})
    assert terminated['car2']
    assert not truncated['car2']
    assert extras.alive_mask['car2'] == 0.0
    assert next_obs['car2'][-1] == 0.0
    assert np.allclose(extras.critic_obs['car3'][-5:], np.zeros(5, dtype=np.float32))
    assert terminated_adapter.env._interceptor_enabled is False
    terminated_adapter.close()


def test_candidate_generator_tracks_offline_rollout_semantics():
    config = MAPPOConfig(num_candidates=5, candidate_horizon=12)
    generator = VectorizedCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device('cpu'),
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.2, 5.0], [1.0, 0.0, 0.1, 4.0]]], dtype=torch.float32)
    actions = torch.tensor([[[0.2, 0.4], [0.1, -0.2]]], dtype=torch.float32)
    batch = generator.generate(states, actions)
    candidate_idx = 4
    candidate = {
        'vehicle_type': config.agent_specs()[0].vehicle_type,
        'dt': config.fixed_delta_seconds,
        'initial_state': {'x': 0.0, 'y': 0.0, 'yaw': 0.2, 'speed': 5.0},
        'waypoints': [
            {'x': float(x), 'y': float(y), 'yaw': float(yaw)}
            for x, y, yaw in batch.candidate_waypoints[0, 0, candidate_idx].cpu().numpy()
        ],
    }
    rollout = rollout_candidate_states(candidate, target_len=config.candidate_horizon, target_dt=config.fixed_delta_seconds)
    offline_obs = np.stack(rollout['observations'], axis=0)
    online_obs = batch.candidate_obs4[0, 0, candidate_idx].cpu().numpy()
    assert offline_obs.shape == online_obs.shape
    assert np.all(np.isfinite(online_obs))
    assert np.sign(offline_obs[0, 0]) == np.sign(online_obs[0, 0])
    assert np.mean(np.abs(offline_obs[:, :3] - online_obs[:, :3])) < 0.6
    assert np.max(np.abs(online_obs[:, :3])) > 1e-4


def test_router_exposes_best_candidate_and_temperature_sampling_outputs():
    route_scores = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    safe_mask = torch.tensor([[[False, True, True], [False, False, False]]])
    all_blocked = torch.tensor([[False, True]])
    torch.manual_seed(0)
    best_idx, selected_idx, selected_score, selection_probs = select_candidate_indices(route_scores, safe_mask, all_blocked, sample=True, temperature=0.5)
    result = DynamicsBatchResult(
        step_scores=torch.zeros(1, 2, 3, 4),
        route_scores=route_scores,
        safe_mask=safe_mask,
        all_blocked=all_blocked,
        safe_candidate_count=torch.tensor([[2, 0]]),
        best_candidate_idx=best_idx,
        selected_candidate_idx=selected_idx,
        selected_route_score=selected_score,
        selection_probs=selection_probs,
    )
    assert result.best_candidate_idx.tolist() == [[2, 2]]


def test_dynamic_episode_headers_follow_controlled_agents():
    metrics_header = build_metrics_header(["truck", "sedan"])
    episode_header = build_episode_metrics_header(["truck", "sedan"])
    assert "truck_episode_return_raw_mean" in metrics_header
    assert "sedan_episode_return_shaped_mean" in metrics_header
    assert "truck_return_raw" in episode_header
    assert "sedan_end_reason" in episode_header
    assert "car2_episode_return_raw_mean" not in metrics_header


def test_episode_row_and_summary_use_dynamic_agent_columns():
    accumulator = _new_episode_accumulator(["truck", "sedan"], episode_id=7)
    accumulator.episode_length = 3
    accumulator.raw_returns["truck"] = 4.0
    accumulator.raw_returns["sedan"] = 8.0
    accumulator.shaped_returns["truck"] = 2.0
    accumulator.shaped_returns["sedan"] = 6.0
    accumulator.end_reasons["truck"] = "collision"
    row = _build_episode_row(accumulator, ["truck", "sedan"], update=2, global_step=16, env_index=1)
    assert row["team_return_raw_sum"] == pytest.approx(12.0)
    assert row["team_return_shaped_mean"] == pytest.approx(4.0)
    assert row["truck_end_reason"] == "collision"
    assert row["sedan_end_reason"] == "other"

    summary = _summarize_completed_episodes([row], ["truck", "sedan"])
    assert summary["episodes_completed"] == 1
    assert summary["truck_episode_return_raw_mean"] == pytest.approx(4.0)
    assert summary["sedan_episode_return_shaped_mean"] == pytest.approx(6.0)


def test_append_csv_row_migrates_headers_without_losing_old_values(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    append_csv_row(str(csv_path), ("update", "mean_env_reward"), {"update": 1, "mean_env_reward": 3.5})
    append_csv_row(
        str(csv_path),
        ("update", "mean_env_reward", "team_episode_return_raw_sum_mean"),
        {"update": 2, "mean_env_reward": 4.5, "team_episode_return_raw_sum_mean": 6.0},
    )
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["update"] == "1"
    assert rows[0]["mean_env_reward"] == "3.5"
    assert rows[0]["team_episode_return_raw_sum_mean"] == ""
    assert rows[1]["team_episode_return_raw_sum_mean"] == "6.0"


def test_train_writes_episode_metrics_and_update_summary(tmp_path, monkeypatch):
    _FakeTrainAdapter.reset_class_state()
    monkeypatch.setattr(train_cli, "TJunctionAdapter", _FakeTrainAdapter)
    monkeypatch.setattr(train_cli, "MAPPOPolicyValueNet", _FakeTrainModel)
    monkeypatch.setattr(train_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(train_cli, "DynamicsRouter", _FakeRouter)
    monkeypatch.setattr(train_cli, "candidate_forward_distance", lambda *args, **kwargs: torch.zeros(2, 2, 1))
    perf_counter_values = iter([10.0, 10.5])
    monkeypatch.setattr(train_cli.time, "perf_counter", lambda: next(perf_counter_values))

    config = MAPPOConfig(
        total_timesteps=6,
        rollout_length=3,
        num_envs=2,
        update_epochs=1,
        minibatch_size=2,
        use_lstm=False,
        num_candidates=1,
        candidate_horizon=1,
        all_block_penalty=-10.0,
        log_dir=str(tmp_path),
        run_name="episode_logging_smoke",
        cuda=False,
    )
    train_cli.train(config)

    run_dir = tmp_path / "episode_logging_smoke"
    metrics_path = run_dir / "metrics.csv"
    episode_metrics_path = run_dir / "episode_metrics.csv"
    assert metrics_path.exists()
    assert episode_metrics_path.exists()

    with metrics_path.open(newline="", encoding="utf-8") as handle:
        metrics_rows = list(csv.DictReader(handle))
    assert len(metrics_rows) == 1
    metrics_row = metrics_rows[0]
    assert metrics_row["global_step"] == "6"
    assert metrics_row["episodes_completed"] == "3"
    assert float(metrics_row["team_episode_return_raw_sum_mean"]) == pytest.approx(12.0)
    assert float(metrics_row["team_episode_return_shaped_sum_mean"]) == pytest.approx(12.0)
    assert float(metrics_row["car2_episode_return_raw_mean"]) == pytest.approx((1.0 + 6.0 + 4.0) / 3.0)
    assert float(metrics_row["car2_episode_return_shaped_mean"]) == pytest.approx((1.0 + 6.0 + 4.0) / 3.0)
    assert float(metrics_row["car3_episode_return_raw_mean"]) == pytest.approx((5.0 + 15.0 + 5.0) / 3.0)
    assert float(metrics_row["car3_episode_return_shaped_mean"]) == pytest.approx((5.0 + 15.0 + 5.0) / 3.0)
    assert metrics_row["terminated_collision_count"] == "1"
    assert metrics_row["terminated_goal_count"] == "2"
    assert metrics_row["terminated_other_count"] == "1"
    assert metrics_row["truncated_timeout_count"] == "2"
    assert float(metrics_row["update_duration_sec"]) == pytest.approx(0.5)
    assert float(metrics_row["env_steps_per_sec"]) == pytest.approx(12.0)
    assert float(metrics_row["mean_route_score_std"]) == pytest.approx(0.0)
    assert float(metrics_row["mean_selected_route_margin"]) == pytest.approx(121.0)
    assert float(metrics_row["mean_best_selected_route_gap"]) == pytest.approx(0.0)
    checkpoint_path = tmp_path / "episode_logging_smoke" / "checkpoints" / "latest.pt"
    payload = torch.load(checkpoint_path, map_location="cpu")
    assert payload["critic_obs_schema"] == "relative_v1"

    with episode_metrics_path.open(newline="", encoding="utf-8") as handle:
        episode_rows = list(csv.DictReader(handle))
    assert len(episode_rows) == 3
    first = episode_rows[0]
    assert first["env_index"] == "0"
    assert float(first["car2_return_raw"]) == pytest.approx(1.0)
    assert float(first["car3_return_raw"]) == pytest.approx(5.0)
    assert float(first["car3_return_shaped"]) == pytest.approx(5.0)
    assert first["car2_end_reason"] == "collision"
    assert first["car3_end_reason"] == "goal"


def test_train_does_not_double_apply_interceptor_penalty(tmp_path, monkeypatch):
    monkeypatch.setattr(train_cli, "TJunctionAdapter", _FakePenaltyTrainAdapter)
    monkeypatch.setattr(train_cli, "MAPPOPolicyValueNet", _FakeTrainModel)
    monkeypatch.setattr(train_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(train_cli, "DynamicsRouter", _FakeRouter)
    monkeypatch.setattr(train_cli, "candidate_forward_distance", lambda *args, **kwargs: torch.zeros(1, 2, 1))

    config = MAPPOConfig(
        total_timesteps=2,
        rollout_length=1,
        num_envs=1,
        update_epochs=1,
        minibatch_size=1,
        use_lstm=False,
        num_candidates=1,
        candidate_horizon=1,
        all_block_penalty=-10.0,
        log_dir=str(tmp_path),
        run_name="penalty_passthrough",
        cuda=False,
    )
    train_cli.train(config)

    episode_metrics_path = tmp_path / "penalty_passthrough" / "episode_metrics.csv"
    with episode_metrics_path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["car3_return_raw"]) == pytest.approx(-9.0)
    assert float(row["car3_return_shaped"]) == pytest.approx(-9.0)


def test_train_logs_unscaled_reward_mean_and_new_team_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(train_cli, "TJunctionAdapter", _FakePenaltyTrainAdapter)
    monkeypatch.setattr(train_cli, "MAPPOPolicyValueNet", _FakeTrainModel)
    monkeypatch.setattr(train_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(train_cli, "DynamicsRouter", _FakeRouter)
    monkeypatch.setattr(train_cli, "candidate_forward_distance", lambda *args, **kwargs: torch.zeros(1, 2, 1))

    config = MAPPOConfig(
        total_timesteps=2,
        rollout_length=1,
        num_envs=1,
        update_epochs=1,
        minibatch_size=1,
        use_lstm=False,
        num_candidates=1,
        candidate_horizon=1,
        train_reward_scale=1.0,
        log_dir=str(tmp_path),
        run_name="unscaled_reward_metrics",
        cuda=False,
    )
    train_cli.train(config)

    metrics_path = tmp_path / "unscaled_reward_metrics" / "metrics.csv"
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["mean_raw_env_reward"]) == pytest.approx(-4.0)
    assert float(row["mean_shaped_reward"]) == pytest.approx(-4.0)
    assert float(row["train_reward_mean_after_scale"]) == pytest.approx(-4.0)
    assert row["npc_reward_version"] == "advrs_local"
    assert row["image_encoder_variant"] == "scratch_cnn"
    assert row["frame_stack"] == "1"
    assert "mean_reward_team_collision_to_ego" in row
    assert "explained_variance" in row
    assert "mean_episode_length" in row
    assert "short_episode_rate_le_5" in row

    with (tmp_path / "unscaled_reward_metrics" / "config.json").open(encoding="utf-8") as handle:
        saved_config = json.load(handle)
    assert saved_config["npc_reward_version"] == "advrs_local"
    assert saved_config["image_encoder_variant"] == "scratch_cnn"
    assert saved_config["frame_stack"] == 1

    checkpoint = torch.load(tmp_path / "unscaled_reward_metrics" / "checkpoints" / "latest.pt", map_location="cpu")
    assert checkpoint["config"]["npc_reward_version"] == "advrs_local"
    assert checkpoint["config"]["image_encoder_variant"] == "scratch_cnn"
    assert checkpoint["config"]["frame_stack"] == 1


def test_train_global_step_tracks_env_steps_not_agent_steps(tmp_path, monkeypatch):
    _FakeTrainAdapter.reset_class_state()
    monkeypatch.setattr(train_cli, "TJunctionAdapter", _FakeTrainAdapter)
    monkeypatch.setattr(train_cli, "MAPPOPolicyValueNet", _FakeTrainModel)
    monkeypatch.setattr(train_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(train_cli, "DynamicsRouter", _FakeRouter)
    monkeypatch.setattr(train_cli, "candidate_forward_distance", lambda *args, **kwargs: torch.zeros(1, 2, 1))

    config = MAPPOConfig(
        total_timesteps=3,
        rollout_length=3,
        num_envs=1,
        update_epochs=1,
        minibatch_size=1,
        use_lstm=False,
        num_candidates=1,
        candidate_horizon=1,
        log_dir=str(tmp_path),
        run_name="env_step_semantics",
        cuda=False,
    )
    train_cli.train(config)

    metrics_path = tmp_path / "env_step_semantics" / "metrics.csv"
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["global_step"] == "3"


def test_train_logs_new_routing_observability_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(train_cli, "TJunctionAdapter", _FakePenaltyTrainAdapter)
    monkeypatch.setattr(train_cli, "MAPPOPolicyValueNet", _FakeTrainModel)
    monkeypatch.setattr(train_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(train_cli, "DynamicsRouter", _FakeObservableRouter)
    monkeypatch.setattr(train_cli, "candidate_forward_distance", lambda *args, **kwargs: torch.zeros(1, 2, 1))

    config = MAPPOConfig(
        total_timesteps=1,
        rollout_length=1,
        num_envs=1,
        update_epochs=1,
        minibatch_size=1,
        use_lstm=False,
        num_candidates=3,
        candidate_horizon=1,
        log_dir=str(tmp_path),
        run_name="routing_metrics",
        cuda=False,
    )
    train_cli.train(config)

    metrics_path = tmp_path / "routing_metrics" / "metrics.csv"
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["mean_route_score_std"]) == pytest.approx(0.612372, abs=1e-5)
    assert float(row["mean_selected_route_margin"]) == pytest.approx(123.25, abs=1e-5)
    assert float(row["mean_best_selected_route_gap"]) == pytest.approx(0.75, abs=1e-5)


def test_train_works_with_registered_backend_without_adapter_monkeypatch(tmp_path, monkeypatch):
    env_id = "registered-train-env-v0"
    register_env_backend(env_id, _make_registered_legacy_backend(lambda: _FakeEnv("terminated")))
    try:
        monkeypatch.setattr(train_cli, "MAPPOPolicyValueNet", _FakeTrainModel)
        monkeypatch.setattr(train_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
        monkeypatch.setattr(train_cli, "DynamicsRouter", _FakeRouter)
        monkeypatch.setattr(train_cli, "candidate_forward_distance", lambda *args, **kwargs: torch.zeros(1, 2, 1))

        config = MAPPOConfig(
            env_id=env_id,
            total_timesteps=1,
            rollout_length=1,
            num_envs=1,
            update_epochs=1,
            minibatch_size=1,
            use_lstm=False,
            num_candidates=1,
            candidate_horizon=1,
            log_dir=str(tmp_path),
            run_name="registered_backend_train",
            cuda=False,
        )
        train_cli.train(config)

        assert (tmp_path / "registered_backend_train" / "metrics.csv").exists()
        assert (tmp_path / "registered_backend_train" / "checkpoints" / "latest.pt").exists()
    finally:
        unregister_env_backend(env_id)


def test_evaluate_uses_environment_reward_without_second_penalty(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_cli, "TJunctionAdapter", _FakeEvaluateAdapter)
    monkeypatch.setattr(eval_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(eval_cli, "DynamicsRouter", _FakeEvaluateRouter)
    monkeypatch.setattr(
        eval_cli,
        "load_config_from_checkpoint_path",
        lambda checkpoint_path, device: MAPPOConfig(all_block_penalty=-10.0, cuda=False),
    )
    monkeypatch.setattr(
        eval_cli,
        "load_model_and_config",
        lambda **kwargs: (_FakeTrainModel(), MAPPOConfig(all_block_penalty=-10.0, cuda=False)),
    )

    eval_cli.evaluate(
        checkpoint_path="dummy.pt",
        episodes=1,
        output_dir=str(tmp_path),
        greedy=False,
        device_arg="cpu",
    )

    episode_csv = tmp_path / "eval_episode_metrics.csv"
    with episode_csv.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["car3_reward"]) == pytest.approx(-9.0)


def test_evaluate_writes_paper_metric_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_cli, "TJunctionAdapter", _FakePaperEvaluateAdapter)
    monkeypatch.setattr(eval_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(eval_cli, "DynamicsRouter", _FakeEvaluateRouter)
    monkeypatch.setattr(
        eval_cli,
        "load_config_from_checkpoint_path",
        lambda checkpoint_path, device: MAPPOConfig(cuda=False, max_episode_steps=20),
    )
    monkeypatch.setattr(
        eval_cli,
        "load_model_and_config",
        lambda **kwargs: (_FakeTrainModel(), MAPPOConfig(cuda=False, max_episode_steps=20)),
    )

    eval_cli.evaluate(
        checkpoint_path="dummy.pt",
        episodes=1,
        output_dir=str(tmp_path),
        greedy=False,
        device_arg="cpu",
    )

    paper_episode_csv = tmp_path / "paper_metrics.csv"
    paper_summary_csv = tmp_path / "paper_metrics_summary.csv"
    with paper_episode_csv.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["image_encoder_variant"] == "scratch_cnn"
    assert row["frame_stack"] == "1"
    assert float(row["valid_collision_count"]) == pytest.approx(1.0)
    assert float(row["valid_c_ratio_episode"]) == pytest.approx(1.0)
    assert float(row["ego_ttfc"]) == pytest.approx(2.0)
    assert float(row["ego_sensor_collision_flag"]) == pytest.approx(1.0)
    assert float(row["npc_to_ego_collision_flag"]) == pytest.approx(1.0)
    assert float(row["avut_collision_flag"]) == pytest.approx(1.0)
    assert float(row["avut_ttfc"]) == pytest.approx(2.0)
    assert float(row["npc_to_ego_ttfc"]) == pytest.approx(2.0)
    assert float(row["cr_flag"]) == pytest.approx(1.0)
    assert float(row["ttfc_steps"]) == pytest.approx(2.0)
    assert float(row["ttfc_s"]) == pytest.approx(
        2.0 * float(row["fixed_delta_seconds"])
    )
    assert float(row["ttfc_on_hit_s"]) == pytest.approx(float(row["ttfc_s"]))
    assert float(row["ego_ol_count"]) == pytest.approx(0.0)
    assert float(row["team_rcbr"]) == pytest.approx(1.0)
    assert float(row["attacker_rcbr"]) == pytest.approx(1.0)
    assert float(row["rccs_team_episode"]) == pytest.approx(1.0)
    assert float(row["road_consistency_valid_coverage"]) == pytest.approx(1.0)
    assert float(row["rctr_flag"]) == pytest.approx(1.0)

    with paper_summary_csv.open(newline="", encoding="utf-8") as handle:
        summary = next(csv.DictReader(handle))
    assert summary["npc_reward_version"] == "advrs_local"
    assert summary["image_encoder_variant"] == "scratch_cnn"
    assert summary["frame_stack"] == "1"
    assert float(summary["Ego_CR"]) == pytest.approx(1.0)
    assert float(summary["Ego_CR_sensor_only"]) == pytest.approx(1.0)
    assert float(summary["NPC_to_Ego_CR"]) == pytest.approx(1.0)
    assert float(summary["Valid_C_Ratio"]) == pytest.approx(1.0)
    assert float(summary["NPC_Collision_Rate"]) == pytest.approx(0.0)
    assert float(summary["Ego_TTFC"]) == pytest.approx(2.0)
    assert float(summary["NPC_to_Ego_TTFC"]) == pytest.approx(2.0)
    assert float(summary["CR"]) == pytest.approx(1.0)
    assert float(summary["TTFC_steps_mean"]) == pytest.approx(2.0)
    assert float(summary["TTFC_on_hit_s_mean"]) == pytest.approx(
        2.0 * float(row["fixed_delta_seconds"])
    )
    assert float(summary["RCBR"]) == pytest.approx(1.0)
    assert float(summary["RCCS"]) == pytest.approx(1.0)
    assert float(summary["Road_Consistency_Valid_Coverage"]) == pytest.approx(1.0)
    assert float(summary["AKD"]) > 0.0
    assert float(summary["RCTR"]) == pytest.approx(1.0)
    assert float(summary["NCDR"]) == pytest.approx(0.0)
    assert summary["DEU"] != "NA"
    assert summary["RCI_valid_mean"] != "NA"


def test_road_consistency_uses_actor_macro_average_and_reports_coverage():
    stats = eval_cli._road_consistency_episode_stats(
        traces={"car2": [1.0, 1.0, 1.0], "car3": [0.0]},
        total_counts={"car2": 3, "car3": 2},
        collision_flags={"car2": 0.0, "car3": 1.0},
        controlled_agents=["car2", "car3"],
    )

    assert stats["actor_rcbr"]["car2"] == pytest.approx(1.0)
    assert stats["actor_rcbr"]["car3"] == pytest.approx(0.0)
    assert stats["team_rcbr"] == pytest.approx(0.5)
    assert stats["valid_coverage"] == pytest.approx(0.8)
    assert stats["actor_coverage"]["car3"] == pytest.approx(0.5)
    assert stats["attacker_rcbr"] == pytest.approx(0.0)
    assert stats["attacker_rcbr_valid"] == pytest.approx(1.0)


def test_road_consistency_zeroes_actor_with_no_valid_map_samples():
    stats = eval_cli._road_consistency_episode_stats(
        traces={"car2": [1.0], "car3": []},
        total_counts={"car2": 1, "car3": 2},
        collision_flags={"car2": 0.0, "car3": 0.0},
        controlled_agents=["car2", "car3"],
    )

    assert stats["actor_rcbr"]["car3"] == pytest.approx(0.0)
    assert stats["team_rcbr"] == pytest.approx(0.5)
    assert stats["valid_coverage"] == pytest.approx(1.0 / 3.0)
    assert stats["attacker_rcbr_valid"] == pytest.approx(0.0)


def test_evaluation_csv_writer_accepts_mixed_recovery_schemas(tmp_path):
    output_path = tmp_path / "mixed_recovery_rows.csv"
    eval_cli._write_csv_compatible(
        output_path,
        [
            {"episode": 0, "legacy_metric": 1.0},
            {"episode": 1, "legacy_metric": 2.0, "new_metric": 3.0},
        ],
    )

    with output_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["new_metric"] == ""
    assert float(rows[1]["new_metric"]) == pytest.approx(3.0)


@pytest.mark.parametrize(
    (
        "ego_collision",
        "npc_collision",
        "expected_ego_cr",
        "expected_sensor_cr",
        "expected_ego_controlled_cr",
        "expected_strict_npc_cr",
        "expected_npc_cr",
        "expected_ttfc",
        "expected_npc_ttfc",
    ),
    [
        (True, False, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0),
        (False, True, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
        (False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 20.0),
    ],
)
def test_evaluate_paper_cr_uses_bidirectional_avut_collision(
    tmp_path,
    monkeypatch,
    ego_collision,
    npc_collision,
    expected_ego_cr,
    expected_sensor_cr,
    expected_ego_controlled_cr,
    expected_strict_npc_cr,
    expected_npc_cr,
    expected_ttfc,
    expected_npc_ttfc,
):
    adapter_cls = type(
        "_CaseEvaluateAdapter",
        (_FakeBidirectionalCollisionEvaluateAdapter,),
        {"ego_collision": ego_collision, "npc_collision": npc_collision},
    )
    monkeypatch.setattr(eval_cli, "TJunctionAdapter", adapter_cls)
    monkeypatch.setattr(eval_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(eval_cli, "DynamicsRouter", _FakeEvaluateRouter)
    monkeypatch.setattr(
        eval_cli,
        "load_config_from_checkpoint_path",
        lambda checkpoint_path, device: MAPPOConfig(cuda=False, max_episode_steps=20),
    )
    monkeypatch.setattr(
        eval_cli,
        "load_model_and_config",
        lambda **kwargs: (_FakeTrainModel(), MAPPOConfig(cuda=False, max_episode_steps=20)),
    )

    eval_cli.evaluate(
        checkpoint_path="dummy.pt",
        episodes=1,
        output_dir=str(tmp_path),
        greedy=False,
        device_arg="cpu",
    )

    with (tmp_path / "paper_metrics.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["ego_sensor_collision_flag"]) == pytest.approx(expected_sensor_cr)
    assert float(row["ego_to_controlled_npc_collision_flag"]) == pytest.approx(expected_ego_controlled_cr)
    assert float(row["strict_npc_to_ego_collision_flag"]) == pytest.approx(expected_strict_npc_cr)
    assert float(row["npc_to_ego_collision_flag"]) == pytest.approx(expected_npc_cr)
    assert float(row["avut_collision_flag"]) == pytest.approx(expected_ego_cr)
    assert float(row["ego_controlled_npc_collision_count"]) == pytest.approx(expected_ego_controlled_cr)
    assert float(row["strict_valid_collision_count"]) == pytest.approx(expected_strict_npc_cr)
    assert float(row["avut_ttfc"]) == pytest.approx(expected_ttfc)
    assert float(row["npc_to_ego_ttfc"]) == pytest.approx(expected_npc_ttfc)
    assert float(row["cr_flag"]) == pytest.approx(expected_npc_cr)
    assert float(row["ttfc_steps"]) == pytest.approx(expected_npc_ttfc)
    assert float(row["ttfc_on_hit_s"]) == pytest.approx(
        expected_npc_ttfc * float(row["fixed_delta_seconds"])
        if expected_npc_cr > 0.0
        else 0.0
    )
    assert float(row["rccs_team_episode"]) == pytest.approx(expected_npc_cr)

    with (tmp_path / "eval_summary.csv").open(newline="", encoding="utf-8") as handle:
        eval_summary = next(csv.DictReader(handle))
    assert float(eval_summary["ego_sensor_collision_rate"]) == pytest.approx(expected_sensor_cr)
    assert float(eval_summary["ego_to_controlled_npc_collision_rate"]) == pytest.approx(expected_ego_controlled_cr)
    assert float(eval_summary["strict_npc_to_ego_collision_rate"]) == pytest.approx(expected_strict_npc_cr)
    assert float(eval_summary["npc_to_ego_collision_rate"]) == pytest.approx(expected_npc_cr)
    assert float(eval_summary["avut_collision_rate"]) == pytest.approx(expected_ego_cr)

    with (tmp_path / "paper_metrics_summary.csv").open(newline="", encoding="utf-8") as handle:
        summary = next(csv.DictReader(handle))
    assert float(summary["Ego_CR"]) == pytest.approx(expected_ego_cr)
    assert float(summary["Ego_CR_sensor_only"]) == pytest.approx(expected_sensor_cr)
    assert float(summary["Ego_to_Controlled_NPC_CR"]) == pytest.approx(expected_ego_controlled_cr)
    assert float(summary["Strict_NPC_to_Ego_CR"]) == pytest.approx(expected_strict_npc_cr)
    assert float(summary["NPC_to_Ego_CR"]) == pytest.approx(expected_npc_cr)
    assert float(summary["Ego_TTFC"]) == pytest.approx(expected_ttfc)
    assert float(summary["NPC_to_Ego_TTFC"]) == pytest.approx(expected_npc_ttfc)
    assert float(summary["CR"]) == pytest.approx(expected_npc_cr)
    assert float(summary["TTFC_steps_mean"]) == pytest.approx(expected_npc_ttfc)
    assert float(summary["RCCS"]) == pytest.approx(expected_npc_cr)
    if expected_npc_cr > 0.0:
        assert float(summary["TTFC_on_hit_s_mean"]) == pytest.approx(
            expected_npc_ttfc * float(row["fixed_delta_seconds"])
        )
    else:
        assert summary["TTFC_on_hit_s_mean"] == "NA"
        assert summary["TTFC_on_hit_s_IQR"] == "NA"


def test_evaluate_reuses_single_adapter_instance(tmp_path, monkeypatch):
    _CountingEvaluateAdapter.reset_class_state()
    monkeypatch.setattr(eval_cli, "TJunctionAdapter", _CountingEvaluateAdapter)
    monkeypatch.setattr(eval_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(eval_cli, "DynamicsRouter", _FakeEvaluateRouter)
    monkeypatch.setattr(
        eval_cli,
        "load_config_from_checkpoint_path",
        lambda checkpoint_path, device: MAPPOConfig(cuda=False),
    )
    monkeypatch.setattr(
        eval_cli,
        "load_model_and_config",
        lambda **kwargs: (_FakeTrainModel(), MAPPOConfig(cuda=False)),
    )

    eval_cli.evaluate(
        checkpoint_path="dummy.pt",
        episodes=2,
        output_dir=str(tmp_path),
        greedy=False,
        device_arg="cpu",
    )

    assert _CountingEvaluateAdapter.init_count == 1
    assert _CountingEvaluateAdapter.reset_count == 2
    assert _CountingEvaluateAdapter.close_count == 1


def test_evaluate_fails_fast_when_frame_stack_override_changes_image_channels(monkeypatch):
    checkpoint = {
        "critic_obs_schema": "relative_v1",
        "config": {
            "controlled_agents": ["car2", "car3"],
            "image_channels": 3,
            "frame_stack": 1,
        },
    }
    monkeypatch.setattr(eval_cli, "_load_checkpoint_payload", lambda checkpoint_path, device: checkpoint)

    with pytest.raises(ValueError, match="frame_stack"):
        eval_cli.load_model_and_config(
            checkpoint_path="dummy.pt",
            actor_obs_dim=11,
            critic_obs_dim=21,
            image_channels=9,
            image_height=120,
            image_width=300,
            device=torch.device("cpu"),
        )


def test_evaluate_preserves_last_non_padded_collision_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_cli, "TJunctionAdapter", _FakePaddedCollisionEvaluateAdapter)
    monkeypatch.setattr(eval_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
    monkeypatch.setattr(eval_cli, "DynamicsRouter", _FakeEvaluateRouter)
    monkeypatch.setattr(
        eval_cli,
        "load_config_from_checkpoint_path",
        lambda checkpoint_path, device: MAPPOConfig(cuda=False, max_episode_steps=20),
    )
    monkeypatch.setattr(
        eval_cli,
        "load_model_and_config",
        lambda **kwargs: (_FakeTrainModel(), MAPPOConfig(cuda=False, max_episode_steps=20)),
    )

    eval_cli.evaluate(
        checkpoint_path="dummy.pt",
        episodes=1,
        output_dir=str(tmp_path),
        greedy=False,
        device_arg="cpu",
    )

    with (tmp_path / "paper_metrics.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["valid_collision_count"]) == pytest.approx(1.0)
    assert float(row["total_collision_count"]) == pytest.approx(1.0)
    assert float(row["valid_c_ratio_episode"]) == pytest.approx(1.0)


def test_evaluate_works_with_registered_backend_without_adapter_monkeypatch(tmp_path, monkeypatch):
    env_id = "registered-eval-env-v0"
    register_env_backend(env_id, _make_registered_legacy_backend(lambda: _FakeEnv("terminated")))
    try:
        monkeypatch.setattr(eval_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
        monkeypatch.setattr(eval_cli, "DynamicsRouter", _FakeEvaluateRouter)
        monkeypatch.setattr(
            eval_cli,
            "load_config_from_checkpoint_path",
            lambda checkpoint_path, device: MAPPOConfig(env_id=env_id, cuda=False, max_episode_steps=1),
        )
        monkeypatch.setattr(
            eval_cli,
            "load_model_and_config",
            lambda **kwargs: (_FakeTrainModel(), MAPPOConfig(env_id=env_id, cuda=False, max_episode_steps=1)),
        )

        eval_cli.evaluate(
            checkpoint_path="dummy.pt",
            episodes=1,
            output_dir=str(tmp_path),
            greedy=False,
            device_arg="cpu",
        )

        assert (tmp_path / "eval_episode_metrics.csv").exists()
        assert (tmp_path / "paper_metrics.csv").exists()
    finally:
        unregister_env_backend(env_id)


def test_dt_alignment_works_with_registered_backend_without_adapter_monkeypatch(tmp_path, monkeypatch):
    env_id = "registered-dt-env-v0"
    register_env_backend(env_id, _make_registered_legacy_backend(lambda: _FakeEnv("terminated")))
    try:
        monkeypatch.setattr(dt_alignment_cli, "VectorizedCandidateGenerator", _FakeCandidateGenerator)
        monkeypatch.setattr(dt_alignment_cli, "DynamicsRouter", _FakeEvaluateRouter)
        monkeypatch.setattr(dt_alignment_cli, "candidate_forward_distance", lambda *args, **kwargs: torch.zeros(1, 2, 1))
        monkeypatch.setattr(
            dt_alignment_cli,
            "load_config_from_checkpoint_path",
            lambda checkpoint_path, device: MAPPOConfig(env_id=env_id, cuda=False, max_episode_steps=1),
        )
        monkeypatch.setattr(
            dt_alignment_cli,
            "load_model_and_config",
            lambda **kwargs: (_FakeTrainModel(), MAPPOConfig(env_id=env_id, cuda=False, max_episode_steps=1)),
        )

        rows_path, summary_path, summary = dt_alignment_cli.diagnose_dt_alignment(
            checkpoint_path="dummy.pt",
            episodes=1,
            samples=1,
            output_dir=str(tmp_path),
            greedy=True,
            device_arg="cpu",
            seed=1,
            online_dt_override=None,
            reference_dt=0.05,
        )

        assert rows_path.exists()
        assert summary_path.exists()
        assert summary["env_steps_analyzed"] == 1
    finally:
        unregister_env_backend(env_id)


def test_load_checkpoint_rejects_missing_critic_obs_schema(tmp_path):
    model = MAPPOPolicyValueNet(actor_obs_dim=16, critic_obs_dim=21, num_agents=2, action_dim=2, agent_feature_dim=32, image_channels=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    checkpoint_path = tmp_path / "missing_schema.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": 1,
            "global_step_unit": "env_steps",
        },
        checkpoint_path,
    )

    with pytest.raises(ValueError, match="critic_obs_schema=relative_v1"):
        load_checkpoint(model, optimizer, str(checkpoint_path), torch.device("cpu"))


def test_evaluate_loader_rejects_missing_critic_obs_schema(tmp_path):
    model = MAPPOPolicyValueNet(actor_obs_dim=19, critic_obs_dim=24, num_agents=2, action_dim=2, agent_feature_dim=32, image_channels=0)
    checkpoint_path = tmp_path / "missing_eval_schema.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": {},
        },
        checkpoint_path,
    )

    with pytest.raises(ValueError, match="critic_obs_schema=relative_v1"):
        eval_cli.load_model_and_config(
            checkpoint_path=str(checkpoint_path),
            actor_obs_dim=19,
            critic_obs_dim=24,
            image_channels=0,
            image_height=0,
            image_width=0,
            device=torch.device("cpu"),
        )


def test_plot_script_emits_episode_return_figure_for_new_logs(tmp_path):
    metrics_path = tmp_path / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "global_step",
                "mean_raw_env_reward",
                "mean_shaped_reward",
                "mean_selected_route_score",
                "mean_route_score_std",
                "mean_best_selected_route_gap",
                "mean_safe_candidate_count",
                "all_blocked_rate",
                "policy_loss",
                "value_loss",
                "entropy_loss",
                "valid_samples",
                "episodes_completed",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "global_step": 4,
                "mean_raw_env_reward": 1.0,
                "mean_shaped_reward": 0.5,
                "mean_selected_route_score": 2.0,
                "mean_route_score_std": 0.3,
                "mean_best_selected_route_gap": 0.1,
                "mean_safe_candidate_count": 5.0,
                "all_blocked_rate": 0.0,
                "policy_loss": 0.1,
                "value_loss": 0.2,
                "entropy_loss": 0.3,
                "valid_samples": 4,
                "episodes_completed": 1,
            }
        )
    episode_metrics_path = tmp_path / "episode_metrics.csv"
    config_path = tmp_path / "config.json"
    config_path.write_text('{"tau_block": -120.0}', encoding="utf-8")
    with episode_metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "episode_id",
                "global_step",
                "team_return_raw_sum",
                "team_return_shaped_sum",
                "team_return_raw_mean",
                "team_return_shaped_mean",
                "car2_return_raw",
                "car2_return_shaped",
                "car3_return_raw",
                "car3_return_shaped",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "episode_id": 0,
                "global_step": 4,
                "team_return_raw_sum": 6.0,
                "team_return_shaped_sum": -1.0,
                "team_return_raw_mean": 3.0,
                "team_return_shaped_mean": -0.5,
                "car2_return_raw": 1.0,
                "car2_return_shaped": 1.0,
                "car3_return_raw": 5.0,
                "car3_return_shaped": -2.0,
            }
        )

    result = subprocess.run(
        [sys.executable, str(ROOT / "plot_cleanrl_metrics.py"), str(metrics_path)],
        check=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
    )
    assert (tmp_path / "reward_curves.png").exists()
    assert (tmp_path / "routing_curves.png").exists()
    assert (tmp_path / "optimization_curves.png").exists()
    assert (tmp_path / "termination_curves.png").exists()
    assert (tmp_path / "episode_return_curves.png").exists()
    assert "Derived legacy Mean Selected Route Margin" in result.stdout


def test_plot_script_aggregates_scene_sweep_directory(tmp_path):
    sweep_root = tmp_path / "scene_sweep"
    for scene_key, env_id, reward_offset in [
        ("tjunction2npc", "Town03I3C2_measure_continuous-v0", 0.0),
        ("intersection2npc", "Town03I4C2_measure_continuous-v0", 1.0),
    ]:
        for seed in [1, 2]:
            run_dir = sweep_root / scene_key / "seed_{0}".format(seed)
            run_dir.mkdir(parents=True)
            metrics_path = run_dir / "metrics.csv"
            with metrics_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "global_step",
                        "mean_raw_env_reward",
                        "mean_shaped_reward",
                        "mean_selected_route_score",
                        "mean_safe_candidate_count",
                        "all_blocked_rate",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "global_step": 10,
                        "mean_raw_env_reward": 1.0 + reward_offset + seed,
                        "mean_shaped_reward": 0.5 + reward_offset + seed,
                        "mean_selected_route_score": -80.0 + seed,
                        "mean_safe_candidate_count": 5.0 - 0.5 * seed,
                        "all_blocked_rate": 0.1 * reward_offset,
                    }
                )
            (run_dir / "config.json").write_text(
                json.dumps({"env_id": env_id, "tau_block": -120.0}),
                encoding="utf-8",
            )

    result = subprocess.run(
        [sys.executable, str(ROOT / "plot_cleanrl_metrics.py"), str(sweep_root), "--no-show"],
        check=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
    )
    summary_path = sweep_root / "scene_compare_summary.csv"
    assert (sweep_root / "scene_compare_curves.png").exists()
    assert summary_path.exists()

    with summary_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {row["scene_label"] for row in rows} == {
        "T-junction 2NPC",
        "4-way intersection 2NPC",
    }
    assert "Loaded 4 runs" in result.stdout


def test_scene_sweep_builds_seeded_run_commands(tmp_path):
    scene_sweep_cli = importlib.import_module("cleanrl_mappo.cli.scene_sweep")
    args = SimpleNamespace(
        total_timesteps=12345,
        rollout_length=64,
        num_envs=2,
        learning_rate=1e-4,
        max_episode_steps=256,
        num_candidates=7,
        candidate_horizon=16,
        cuda=True,
    )

    scenes = scene_sweep_cli.resolve_scene_specs(
        ["tjunction2npc", "Town03I4C2_measure_continuous-v0"]
    )
    assert [scene.key for scene in scenes] == [
        "tjunction2npc",
        "town03i4c2-measure-continuous-v0",
    ]
    assert [scene.label for scene in scenes] == [
        "T-junction 2NPC",
        "4-way intersection 2NPC",
    ]

    command = scene_sweep_cli.build_run_command(
        "python",
        scenes[0],
        3,
        tmp_path / "tjunction2npc",
        args,
    )
    assert command[:3] == ["python", "-m", "cleanrl_mappo.cli.train"]
    assert "--env-id" in command and "Town03I3C2_measure_continuous-v0" in command
    assert "--run-name" in command and "seed_3" in command
    assert "--log-dir" in command and str(tmp_path / "tjunction2npc") in command
    assert "--npc-reward-version" in command and "advrs_local" in command
    assert command[-1] == "--cuda"

    roundabout_scene = scene_sweep_cli.resolve_scene_specs(["roundabout2npc"])[0]
    assert roundabout_scene.env_id == "Town03Roundabout2NPC_measure_continuous-v0"


def test_training_scene_controlled_npcs_disable_launch_throttle(monkeypatch):
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    monkeypatch.setattr(multi_env_module.MultiCarlaEnv, "__init__", lambda self, configs: None)
    scene_classes = [
        importlib.import_module(
            "cleanrl_mappo.runtime.envs.intersection.threeway_intersection.Tjunction2NPC"
        ).TJunction2NPC,
        importlib.import_module(
            "cleanrl_mappo.runtime.envs.intersection.threeway_intersection.Tjunction2NPCCar2Assist"
        ).TJunction2NPCCar2Assist,
        importlib.import_module(
            "cleanrl_mappo.runtime.envs.intersection.threeway_intersection.Tjunction2NPCSwapSymmetricStart"
        ).TJunction2NPCSwapSymmetricStart,
        importlib.import_module(
            "cleanrl_mappo.runtime.envs.intersection.fourway_intersection.Intersection_2NPC_continuous"
        ).Intersection2NPCContinuous,
        importlib.import_module(
            "cleanrl_mappo.runtime.envs.intersection.fourway_intersection.Intersection_3NPC_continuous"
        ).Intersection3NPCContinuous,
        importlib.import_module(
            "cleanrl_mappo.runtime.envs.roundabout.Roundabout_2NPC_continuous"
        ).Roundabout2NPCContinuous,
    ]

    for scene_class in scene_classes:
        env = scene_class()
        actor_configs = env.configs["actors"]
        controlled_agents = [
            actor_id
            for actor_id, actor_cfg in actor_configs.items()
            if str(actor_cfg.get("reward_function", "")).lower() != "custom"
            and not bool(actor_cfg.get("auto_control", False))
        ]
        assert controlled_agents
        assert "launch_throttle_min" not in actor_configs["ego"]
        for actor_id in controlled_agents:
            assert actor_configs[actor_id]["launch_throttle_min"] == pytest.approx(0.0)


def test_scene_launch_throttle_zero_reaches_agent_specs(monkeypatch):
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    monkeypatch.setattr(multi_env_module.MultiCarlaEnv, "__init__", lambda self, configs: None)
    scene_module = importlib.import_module(
        "cleanrl_mappo.runtime.envs.intersection.fourway_intersection.Intersection_2NPC_continuous"
    )
    env = scene_module.Intersection2NPCContinuous()
    backend = LegacyMACADBackend(config=MAPPOConfig(env_id="unit-test-v0"), raw_env=env)

    specs_by_agent = {
        spec.agent_id: spec
        for spec in backend.scene_metadata().agent_specs
    }

    assert set(specs_by_agent) == {"car2", "car3"}
    assert specs_by_agent["car2"].launch_throttle_min == pytest.approx(0.0)
    assert specs_by_agent["car3"].launch_throttle_min == pytest.approx(0.0)


def test_roundabout2npc_configures_fixed_initial_speeds_only_for_roundabout(monkeypatch):
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    monkeypatch.setattr(multi_env_module.MultiCarlaEnv, "__init__", lambda self, configs: None)
    roundabout_module = importlib.import_module(
        "cleanrl_mappo.runtime.envs.roundabout.Roundabout_2NPC_continuous"
    )
    intersection_module = importlib.import_module(
        "cleanrl_mappo.runtime.envs.intersection.fourway_intersection.Intersection_2NPC_continuous"
    )
    tjunction_module = importlib.import_module(
        "cleanrl_mappo.runtime.envs.intersection.threeway_intersection.Tjunction2NPC"
    )

    roundabout = roundabout_module.Roundabout2NPCContinuous()
    roundabout_actors = roundabout.configs["actors"]
    assert roundabout.configs["env"]["terminate_on_collision_to_ego"] is True
    assert roundabout.configs["env"]["debug_planner_attachment_actors"] == ["car1", "car2"]
    assert roundabout_actors["ego"]["initial_speed_mps"] == pytest.approx(3.5)
    assert roundabout_actors["ego"]["behavior_agent_ignore_obstacles"] is True
    assert roundabout_actors["ego"]["behavior_agent_ignore_traffic_lights"] is True
    assert roundabout_actors["car1"]["initial_speed_mps"] == pytest.approx(3.0)
    assert roundabout_actors["car2"]["initial_speed_mps"] == pytest.approx(2.5)

    for scene in (
        intersection_module.Intersection2NPCContinuous(),
        tjunction_module.TJunction2NPC(),
    ):
        assert scene.configs["env"]["terminate_on_collision_to_ego"] is False
        for actor_cfg in scene.configs["actors"].values():
            assert "initial_speed_mps" not in actor_cfg


def test_routeaware_eval_temporarily_enables_avut_collision_termination(monkeypatch):
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    raw_env = SimpleNamespace(
        configs={"env": {"terminate_on_collision_to_ego": False}},
        _env_config={"terminate_on_collision_to_ego": False},
    )
    adapter = SimpleNamespace(env=raw_env)

    assert eval_routeaware_cli._enable_eval_collision_termination(adapter) is True
    assert raw_env.configs["env"]["terminate_on_collision_to_ego"] is True
    assert raw_env._env_config["terminate_on_collision_to_ego"] is True


def test_roundabout2npc_routes_use_close_geometry_and_preserves_backups():
    scenario = Scenarios.ROUND_TOWN3
    assert scenario["actors"]["ego"]["start"] == [46.98, -7.78, 0.4]
    assert scenario["actors"]["ego"]["end"] == [-10.03, 50.00, 0.0]
    assert scenario is Scenarios.ROUND_TOWN3_CLOSE
    assert scenario["actors"]["car1"]["start"] == [8.35, 25.46, 0.4]
    assert "route_via" not in scenario["actors"]["car1"]
    assert scenario["actors"]["car1"]["end"] == [-9.96, -17.07, 0.0]
    assert scenario["actors"]["car2"]["start"] == [-6.5, -58.0, 0.4]
    assert scenario["actors"]["car2"]["end"] == [-10.03, 50.00, 0.0]
    assert scenario["actors"]["car3"]["end"] == [60.04, 7.42, 0.05]
    assert scenario["max_steps"] == 200
    ego_start = scenario["actors"]["ego"]["start"]
    tesla_start = scenario["actors"]["car1"]["start"]
    initial_tesla_ego_distance = math.hypot(tesla_start[0] - ego_start[0], tesla_start[1] - ego_start[1])
    assert 50.0 < initial_tesla_ego_distance < 53.0

    hard = Scenarios.ROUND_TOWN3_HARD
    assert hard["actors"]["car1"]["start"] == [1.47, 49.99, 0.4]
    assert hard["actors"]["car1"]["end"] == [-9.96, -17.07, 0.0]
    assert hard["actors"]["car2"]["start"] == [-6.5, -50.0, 0.4]

    medium = Scenarios.ROUND_TOWN3_MEDIUM
    assert medium["actors"]["car1"]["start"] == [54.99, -4.16, 0.4]
    assert medium["actors"]["car1"]["end"] == [-10.03, 50.00, 0.0]


def test_multi_carla_env_behavior_agent_route_via_builds_segmented_plan(monkeypatch):
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    MultiCarlaEnv = multi_env_module.MultiCarlaEnv

    class _FakeLocation:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x = x
            self.y = y
            self.z = z

        def distance(self, other: "_FakeLocation") -> float:
            return math.sqrt(
                (self.x - other.x) ** 2
                + (self.y - other.y) ** 2
                + (self.z - other.z) ** 2
            )

    class _FakeWaypoint:
        def __init__(self, name: str, location: _FakeLocation) -> None:
            self.name = name
            self.transform = SimpleNamespace(location=location)

    spawn_location = _FakeLocation(1.47, 49.99, 0.4)
    via_location = _FakeLocation(-20.44, -0.03, 0.0)
    via2_location = _FakeLocation(-12.45, -20.06, 0.0)
    end_location = _FakeLocation(-7.65, -30.06, 0.0)
    spawn_waypoint = _FakeWaypoint("spawn", spawn_location)
    via_waypoint = _FakeWaypoint("via", via_location)
    via2_waypoint = _FakeWaypoint("via2", via2_location)
    end_waypoint = _FakeWaypoint("end", end_location)
    waypoint_by_xyz = {
        (spawn_location.x, spawn_location.y, spawn_location.z): spawn_waypoint,
        (via_location.x, via_location.y, via_location.z): via_waypoint,
        (via2_location.x, via2_location.y, via2_location.z): via2_waypoint,
        (end_location.x, end_location.y, end_location.z): end_waypoint,
    }

    class _FakeMap:
        def get_waypoint(self, location):
            return waypoint_by_xyz[(location.x, location.y, location.z)]

    class _FakeActor:
        def get_location(self):
            return spawn_location

    class _FakeBehaviorAgent:
        def __init__(
            self,
            vehicle,
            behavior: str,
            ignore_obstacles: bool = False,
            ignore_traffic_lights: bool = False,
        ) -> None:
            del vehicle
            self.behavior = behavior
            self.ignore_obstacles = ignore_obstacles
            self.ignore_traffic_lights = ignore_traffic_lights
            self.trace_calls = []
            self.global_plan = None
            self.destination = None
            self._local_planner = SimpleNamespace(_waypoints_queue=[])

        def trace_route(self, start_waypoint, end_waypoint):
            self.trace_calls.append((start_waypoint.name, end_waypoint.name))
            return [
                (start_waypoint, f"{start_waypoint.name}-route"),
                (end_waypoint, f"{end_waypoint.name}-route"),
            ]

        def set_destination(self, endloc):
            self.destination = endloc

        def set_global_plan(self, plan):
            self.global_plan = list(plan)
            self._local_planner._waypoints_queue = list(plan)

    monkeypatch.setattr(multi_env_module.carla, "Location", _FakeLocation)
    monkeypatch.setattr(multi_env_module, "BehaviorAgent", _FakeBehaviorAgent)
    monkeypatch.setattr(
        multi_env_module,
        "get_distance_to_end",
        lambda location, waypoint_queue: float(len(waypoint_queue)),
    )

    env = MultiCarlaEnv.__new__(MultiCarlaEnv)
    env._actor_configs = {"car1": {}}
    env._actors = {"car1": _FakeActor()}
    env._end_pos = {"car1": [end_location.x, end_location.y, end_location.z]}
    env._initial_distance_to_end = {}
    env._scenario_map = {
        "actors": {
            "car1": {
                "route_via": [
                    [via_location.x, via_location.y, via_location.z],
                    [via2_location.x, via2_location.y, via2_location.z],
                ]
            }
        }
    }
    env.world = SimpleNamespace(get_map=lambda: _FakeMap())

    agent = env._create_behavior_agent("car1")

    assert agent.behavior == "cautious"
    assert agent.trace_calls == [("spawn", "via"), ("via", "via2"), ("via2", "end")]
    assert agent.destination is None
    assert [waypoint.name for waypoint, _ in agent.global_plan] == ["spawn", "via", "via2", "end"]
    assert env._initial_distance_to_end["car1"] == pytest.approx(4.0)


def test_multi_carla_env_behavior_agent_without_route_via_keeps_shortest_destination(
    monkeypatch,
):
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    MultiCarlaEnv = multi_env_module.MultiCarlaEnv

    class _FakeLocation:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x = x
            self.y = y
            self.z = z

    class _FakeActor:
        def get_location(self):
            return _FakeLocation(0.0, 0.0, 0.0)

    class _FakeBehaviorAgent:
        def __init__(
            self,
            vehicle,
            behavior: str,
            ignore_obstacles: bool = False,
            ignore_traffic_lights: bool = False,
        ) -> None:
            del vehicle
            self.behavior = behavior
            self.ignore_obstacles = ignore_obstacles
            self.ignore_traffic_lights = ignore_traffic_lights
            self._behavior = SimpleNamespace(max_speed=50.0)
            self.destination = None
            self._local_planner = SimpleNamespace(_waypoints_queue=[("shortest", "route")])

        def set_destination(self, endloc):
            self.destination = endloc

        def set_global_plan(self, plan):
            raise AssertionError(f"unexpected route_via plan: {plan!r}")

    monkeypatch.setattr(multi_env_module.carla, "Location", _FakeLocation)
    monkeypatch.setattr(multi_env_module, "BehaviorAgent", _FakeBehaviorAgent)
    monkeypatch.setattr(
        multi_env_module,
        "get_distance_to_end",
        lambda location, waypoint_queue: float(len(waypoint_queue)),
    )

    env = MultiCarlaEnv.__new__(MultiCarlaEnv)
    env._actor_configs = {
        "ego": {
            "behavior_agent_behavior": "normal",
            "route_follower_target_speed_mps": 2.0,
            "behavior_agent_ignore_obstacles": True,
            "behavior_agent_ignore_traffic_lights": True,
        }
    }
    env._actors = {"ego": _FakeActor()}
    env._end_pos = {"ego": [-10.03, 50.0, 0.0]}
    env._initial_distance_to_end = {}
    env._scenario_map = {"actors": {"ego": {}}}

    agent = env._create_behavior_agent("ego")

    assert agent.behavior == "normal"
    assert agent.ignore_obstacles is True
    assert agent.ignore_traffic_lights is True
    assert agent._behavior.max_speed == pytest.approx(7.2)
    assert (agent.destination.x, agent.destination.y, agent.destination.z) == (
        -10.03,
        50.0,
        0.0,
    )
    assert env._initial_distance_to_end["ego"] == pytest.approx(1.0)


def test_multi_carla_env_eval_start_jitter_is_reproducible_and_does_not_mutate_scenario(
    monkeypatch,
):
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    MultiCarlaEnv = multi_env_module.MultiCarlaEnv

    class _FakeLocation:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x = x
            self.y = y
            self.z = z

    class _FakeRotation:
        def __init__(self, yaw: float) -> None:
            self.yaw = yaw

    class _FakeTransform:
        def __init__(self, yaw: float) -> None:
            self.rotation = _FakeRotation(yaw)

    class _FakeWaypoint:
        def __init__(self, yaw: float) -> None:
            self.transform = _FakeTransform(yaw)

    class _FakeMap:
        def get_waypoint(self, location, project_to_road=True):
            del location, project_to_road
            return _FakeWaypoint(0.0)

    monkeypatch.setattr(multi_env_module.carla, "Location", _FakeLocation)

    scenario = {
        "actors": {
            "car1": {"start": [10.0, 5.0, 0.4], "end": [20.0, 5.0, 0.4]},
            "ped1": {"start": [1.0, 2.0, 0.4], "end": [3.0, 4.0, 0.4]},
        }
    }
    env = MultiCarlaEnv.__new__(MultiCarlaEnv)
    env._actor_configs = {
        "car1": {"type": "vehicle_4W"},
        "ped1": {"type": "pedestrian"},
    }
    env._episode = 1
    env._start_pos = {}
    env._end_pos = {}
    env.configure_eval_start_jitter(
        enabled=True,
        longitudinal_m=5.0,
        lateral_m=0.4,
        yaw_deg=5.0,
        seed=3,
    )
    requested_jitter = env.eval_start_jitter_config()

    env._load_scenario(scenario)
    env._scenario_curriculum = {
        "level": 0,
        "seed": 1,
        "position_jitter_m": 0.0,
        "speed_jitter_mps": 0.0,
        "signal_phase_jitter_s": 0.0,
    }
    env._prepare_curriculum_instance()
    assert env.eval_start_jitter_config() == requested_jitter
    assert env._start_pos["car1"] == [10.0, 5.0, 0.4]
    env.world = SimpleNamespace(get_map=lambda: _FakeMap())
    env._apply_eval_start_jitter()
    first_jittered = list(env._start_pos["car1"])

    env._start_pos = {}
    env._end_pos = {}
    env._load_scenario(scenario)
    env._apply_eval_start_jitter()
    assert env._start_pos["car1"] == pytest.approx(first_jittered)
    assert env._start_pos["ped1"] == [1.0, 2.0, 0.4]
    assert scenario["actors"]["car1"]["start"] == [10.0, 5.0, 0.4]
    assert len(first_jittered) == 4
    assert abs(first_jittered[0] - 10.0) <= 5.0
    assert abs(first_jittered[1] - 5.0) <= 0.4
    assert abs(first_jittered[3]) <= 5.0

    env.configure_eval_start_jitter(enabled=False)
    env._start_pos = {}
    env._end_pos = {}
    env._load_scenario(scenario)
    env._apply_eval_start_jitter()
    assert env._start_pos["car1"] == [10.0, 5.0, 0.4]

    env._start_pos = {}
    env._end_pos = {}
    env._load_scenario(scenario)
    env._scenario_curriculum = {
        "level": 1,
        "seed": 7,
        "position_jitter_m": 2.0,
        "speed_jitter_mps": 0.0,
        "signal_phase_jitter_s": 0.0,
    }
    env._prepare_curriculum_instance()
    env._apply_eval_start_jitter()
    assert env._start_pos["car1"] != pytest.approx([10.0, 5.0, 0.4])
    assert abs(env._start_pos["car1"][0] - 10.0) <= 2.0


def test_behavior_agent_no_avoid_skips_safety_stops_and_tracks_route():
    behavior_agent_module = importlib.import_module(
        "cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.behavior_agent"
    )
    agent = behavior_agent_module.BehaviorAgent.__new__(behavior_agent_module.BehaviorAgent)
    calls = {"set_speed": [], "run_step": 0}
    control = SimpleNamespace(throttle=0.3, brake=0.0, steer=0.1)

    class _Planner:
        def set_speed(self, value):
            calls["set_speed"].append(value)

        def run_step(self, debug=False):
            del debug
            calls["run_step"] += 1
            return control

    agent._ignore_obstacles = True
    agent._ignore_traffic_lights = True
    agent._behavior = SimpleNamespace(tailgate_counter=0, max_speed=22.0, speed_lim_dist=2.0)
    agent._speed_limit = 30.0
    agent._incoming_waypoint = SimpleNamespace(is_junction=False)
    agent._incoming_direction = behavior_agent_module.RoadOption.LANEFOLLOW
    agent._local_planner = _Planner()
    agent._vehicle = SimpleNamespace(get_location=lambda: SimpleNamespace())
    agent._map = SimpleNamespace(get_waypoint=lambda location: SimpleNamespace())
    agent._update_information = lambda: None
    agent.traffic_light_manager = lambda: (_ for _ in ()).throw(AssertionError("traffic light check called"))
    agent.pedestrian_avoid_manager = lambda waypoint: (_ for _ in ()).throw(AssertionError("pedestrian check called"))
    agent.collision_and_car_avoid_manager = lambda waypoint: (_ for _ in ()).throw(AssertionError("vehicle check called"))

    returned = agent.run_step()

    assert returned is control
    assert calls["set_speed"] == [pytest.approx(22.0)]
    assert calls["run_step"] == 1


def test_multi_carla_env_initial_speed_helper_uses_actor_forward_vector(monkeypatch):
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    MultiCarlaEnv = multi_env_module.MultiCarlaEnv

    class _FakeVector3D:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x = x
            self.y = y
            self.z = z

    class _FakeTransform:
        def __init__(self, yaw: float) -> None:
            self.rotation = SimpleNamespace(yaw=yaw)

        def get_forward_vector(self):
            yaw_rad = math.radians(float(self.rotation.yaw))
            return SimpleNamespace(x=math.cos(yaw_rad), y=math.sin(yaw_rad), z=0.0)

    class _FakeActor:
        def __init__(self, yaw: float) -> None:
            self._transform = _FakeTransform(yaw)
            self.velocity = None

        def get_transform(self):
            return self._transform

        def set_target_velocity(self, velocity):
            self.velocity = velocity

    monkeypatch.setattr(multi_env_module.carla, "Vector3D", _FakeVector3D)
    env = MultiCarlaEnv.__new__(MultiCarlaEnv)
    env._actor_configs = {
        "car1": {"type": "vehicle_4W", "initial_speed_mps": 4.0},
        "car2": {"type": "vehicle_4W", "initial_speed_mps": 0.0},
        "ped1": {"type": "pedestrian", "initial_speed_mps": 4.0},
    }

    actor = _FakeActor(yaw=90.0)
    env._apply_initial_speed("car1", actor)
    assert actor.velocity is not None
    assert actor.velocity.x == pytest.approx(0.0, abs=1e-6)
    assert actor.velocity.y == pytest.approx(4.0)
    assert actor.velocity.z == pytest.approx(0.0)

    zero_actor = _FakeActor(yaw=0.0)
    env._apply_initial_speed("car2", zero_actor)
    assert zero_actor.velocity is None

    ped_actor = _FakeActor(yaw=0.0)
    env._apply_initial_speed("ped1", ped_actor)
    assert ped_actor.velocity is None


def test_train_wrapper_builds_right_click_scene_argv(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo")
    monkeypatch.setattr(train_wrapper, "SCRIPT_SCENE_KEY", "intersection2npc")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_hybrid")
    monkeypatch.setattr(
        train_wrapper,
        "SCRIPT_TRAIN_OVERRIDES",
        {
            "total_timesteps": 12345,
            "rollout_length": 64,
            "num_envs": 1,
            "learning_rate": 1e-4,
            "seed": 7,
            "cuda": False,
            "max_episode_steps": 256,
            "num_candidates": 6,
            "candidate_horizon": 18,
            "base_target_speed": 8.0,
            "low_speed_threshold": 2.0,
            "log_dir": "logs/cleanrl_mappo",
            "checkpoint_dir": "checkpoints/cleanrl_mappo",
            "resume": None,
            "run_name": "intersection2npc_smoke",
        },
    )
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", ["--resume", "foo.pt"])

    argv = train_wrapper.build_script_argv(["train_mappo.py"])
    assert argv[:5] == [
        "train_mappo.py",
        "--env-id",
        "Town03I4C2_measure_continuous-v0",
        "--run-name",
        "intersection2npc_smoke",
    ]
    assert "--total-timesteps" in argv and "12345" in argv
    assert "--seed" in argv and "7" in argv
    assert "--base-target-speed" in argv and "8.0" in argv
    assert "--low-speed-threshold" in argv and "2.0" in argv
    assert "--npc-reward-version" in argv and "advrs_hybrid" in argv
    assert "--cuda" not in argv
    assert argv[-2:] == ["--resume", "foo.pt"]


def test_train_wrapper_builds_swapsym_scene_argv(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo")
    monkeypatch.setattr(train_wrapper, "SCRIPT_SCENE_KEY", "tjunction2npc_swapsym")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_hybrid")
    monkeypatch.setattr(train_wrapper, "SCRIPT_IMAGE_ENCODER_VARIANT", "resnet18_frozen")
    monkeypatch.setattr(train_wrapper, "SCRIPT_FRAMESTACK", 3)
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_PROFILE_KEY", "smoke_fast")
    monkeypatch.setattr(
        train_wrapper,
        "SCRIPT_TRAIN_OVERRIDES",
        {
            "resume": None,
            "run_name": "tjunction2npc_swapsym_smoke",
            "cuda": False,
        },
    )
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = train_wrapper.build_script_argv(["train_mappo.py"])

    assert argv[:5] == [
        "train_mappo.py",
        "--env-id",
        "Town03I3C2_swapsym_measure_continuous-v0",
        "--run-name",
        "tjunction2npc_swapsym_smoke",
    ]
    assert "--npc-reward-version" in argv and "advrs_hybrid" in argv
    assert "--image-encoder-variant" in argv and "resnet18_frozen" in argv
    assert "--frame-stack" in argv and "3" in argv


def test_train_wrapper_includes_vehicle_dynamics_override(monkeypatch, tmp_path):
    train_wrapper = importlib.import_module("scripts.train_mappo")
    monkeypatch.setattr(train_wrapper, "SCRIPT_SCENE_KEY", "intersection2npc")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_PROFILE_KEY", "smoke_fast")
    monkeypatch.setattr(train_wrapper, "SCRIPT_VEHICLE_DYNAMICS_SOURCE", "carla_calibrated")
    monkeypatch.setattr(train_wrapper, "SCRIPT_VEHICLE_DYNAMICS_MANIFEST", tmp_path / "calibrated_vehicle_dynamics.json")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {"run_name": "intersection2npc_dynamics_smoke", "cuda": False})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = train_wrapper.build_script_argv(["train_mappo.py"])

    assert "--vehicle-dynamics-source" in argv and "carla_calibrated" in argv
    assert "--vehicle-dynamics-manifest" in argv and str(tmp_path / "calibrated_vehicle_dynamics.json") in argv


def test_train_cli_parses_optional_candidate_tuning_args(monkeypatch):
    train_cli = importlib.import_module("cleanrl_mappo.cli.train")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--base-target-speed",
            "8.0",
            "--carlacola-base-target-speed",
            "9.0",
            "--tesla-base-target-speed",
            "4.0",
            "--low-speed-threshold",
            "2.0",
        ],
    )
    config = train_cli.parse_args()
    assert config.base_target_speed == pytest.approx(8.0)
    assert config.carlacola_base_target_speed == pytest.approx(9.0)
    assert config.tesla_base_target_speed == pytest.approx(4.0)
    assert config.low_speed_threshold == pytest.approx(2.0)


def test_train_cli_parses_popart_stabilization_args(monkeypatch):
    train_cli = importlib.import_module("cleanrl_mappo.cli.train")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--update-epochs",
            "4",
            "--popart-enabled",
            "--popart-beta",
            "0.999",
            "--popart-eps",
            "1e-5",
            "--actor-init-logstd",
            "-0.5",
            "--no-router-resample",
            "--no-clip-vloss",
        ],
    )

    config = train_cli.parse_args()

    assert config.update_epochs == 4
    assert config.popart_enabled is True
    assert config.popart_beta == pytest.approx(0.999)
    assert config.popart_eps == pytest.approx(1e-5)
    assert config.actor_init_logstd == pytest.approx(-0.5)
    assert config.router_resample is False
    assert config.clip_vloss is False


def test_train_cli_parses_checkpoint_interval_updates(monkeypatch):
    train_cli = importlib.import_module("cleanrl_mappo.cli.train")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--checkpoint-interval-updates",
            "50",
        ],
    )

    config = train_cli.parse_args()

    assert config.checkpoint_interval_updates == 50


def test_config_defaults_checkpoint_interval_updates_to_20():
    config = MAPPOConfig()
    assert config.checkpoint_interval_updates == 20


def test_normalize_vehicle_dynamics_source_supports_calibrated():
    assert normalize_vehicle_dynamics_source("carla_calibrated") == "carla_calibrated"


def test_build_agent_spec_uses_calibrated_manifest(tmp_path):
    manifest_path = tmp_path / "calibrated_vehicle_dynamics.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "vehicles": {
                    "vehicle.tesla.model3": {
                        "vehicle_type": "tesla",
                        "blueprint": "vehicle.tesla.model3",
                        "physical": {
                            "wheelbase": 2.95,
                            "delta_max": 0.55,
                            "a_max": 3.1,
                            "brake_max": 7.2,
                            "speed_max_operating": 18.5,
                            "speed_max_physics_estimate": 22.0,
                            "launch_throttle_min": 0.62,
                        },
                        "control_heuristics": {
                            "speed_gain": 0.8,
                            "target_gain": 0.7,
                            "lookahead_base": 4.2,
                            "lookahead_gain": 0.33,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    spec = build_agent_spec(
        agent_id="car3",
        vehicle_type="tesla",
        blueprint="vehicle.tesla.model3",
        vehicle_dynamics_source="carla_calibrated",
        vehicle_dynamics_manifest=str(manifest_path),
    )

    assert spec.blueprint == "vehicle.tesla.model3"
    assert spec.wheelbase == pytest.approx(2.95)
    assert spec.delta_max == pytest.approx(0.55)
    assert spec.a_max == pytest.approx(3.1)
    assert spec.brake_max == pytest.approx(7.2)
    assert spec.speed_max == pytest.approx(18.5)
    assert spec.launch_throttle_min == pytest.approx(0.62)
    assert spec.speed_gain == pytest.approx(0.8)
    assert spec.target_gain == pytest.approx(0.7)
    assert spec.lookahead_base == pytest.approx(4.2)
    assert spec.lookahead_gain == pytest.approx(0.33)


def test_build_agent_spec_rejects_missing_calibrated_entry(tmp_path):
    manifest_path = tmp_path / "calibrated_vehicle_dynamics.json"
    manifest_path.write_text(json.dumps({"schema_version": 1, "vehicles": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty top-level 'vehicles'"):
        build_agent_spec(
            agent_id="car3",
            vehicle_type="tesla",
            blueprint="vehicle.tesla.model3",
            vehicle_dynamics_source="carla_calibrated",
            vehicle_dynamics_manifest=str(manifest_path),
        )


def test_config_agent_specs_backward_compatible_with_legacy_payloads():
    config = MAPPOConfig(
        agent_specs_data=[
            {
                "agent_id": "car3",
                "vehicle_type": "tesla",
                "vehicle_family": "tesla",
                "blueprint": "vehicle.tesla.model3",
                "dynamics_critic_type": "tesla",
                "dynamics_vector": [0.64, 1.0, 1.0, 1.0, 1.0],
                "launch_throttle_min": 0.45,
                "lookahead_base": 4.0,
                "lookahead_gain": 0.35,
                "entity_kind": "car",
            }
        ]
    )
    spec = config.agent_specs()[0]
    assert spec.wheelbase > 0.0
    assert spec.delta_max > 0.0
    assert spec.speed_gain > 0.0
    assert spec.target_gain > 0.0


def test_config_agent_specs_accepts_explicit_nonlegacy_vehicle_payload():
    config = MAPPOConfig(
        agent_specs_data=[
            {
                "agent_id": "candidate",
                "vehicle_type": "bmw_grandtourer",
                "vehicle_family": "bmw_grandtourer",
                "blueprint": "vehicle.bmw.grandtourer",
                "dynamics_critic_type": "bmw_grandtourer",
                "dynamics_vector": [0.0] * 5,
                "wheelbase": 2.78,
                "delta_max": 0.52,
                "a_max": 3.2,
                "brake_max": 7.1,
                "speed_max": 15.0,
                "speed_gain": 0.8,
                "target_gain": 0.7,
                "launch_throttle_min": 0.45,
                "lookahead_base": 4.0,
                "lookahead_gain": 0.35,
                "entity_kind": "car",
            }
        ]
    )

    spec = config.agent_specs()[0]

    assert spec.blueprint == "vehicle.bmw.grandtourer"
    assert spec.vehicle_type == "bmw_grandtourer"
    assert spec.wheelbase == pytest.approx(2.78)
    assert spec.speed_max == pytest.approx(15.0)


def test_train_cli_parses_vehicle_dynamics_args(monkeypatch, tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--vehicle-dynamics-source",
            "carla_calibrated",
            "--vehicle-dynamics-manifest",
            str(manifest_path),
        ],
    )
    config = train_cli.parse_args()
    assert config.vehicle_dynamics_source == "carla_calibrated"
    assert config.vehicle_dynamics_manifest == str(manifest_path)


def test_train_routeaware_cli_parses_vehicle_dynamics_args(monkeypatch, tmp_path):
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_routeaware.py",
            "--vehicle-dynamics-source",
            "carla_calibrated",
            "--vehicle-dynamics-manifest",
            str(manifest_path),
        ],
    )
    config = train_routeaware_cli.parse_args()
    assert config.vehicle_dynamics_source == "carla_calibrated"
    assert config.vehicle_dynamics_manifest == str(manifest_path)


def test_train_routeaware_cli_parses_route_score_threshold_manifest(monkeypatch, tmp_path):
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    manifest_path = tmp_path / "route_score_thresholds.json"
    manifest_path.write_text(
        json.dumps({"tesla": -40.0, "carlacola": -60.0, "metadata": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_routeaware.py",
            "--route-score-threshold-manifest",
            str(manifest_path),
        ],
    )

    config = train_routeaware_cli.parse_args()

    assert config.route_score_threshold_manifest == str(manifest_path)


def test_train_routeaware_cli_parses_route_feasibility_args(monkeypatch):
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_routeaware.py",
            "--route-score-gate-enabled",
            "--no-route-feasibility-filter-enabled",
            "--route-feasibility-max-lateral-error-tesla",
            "1.5",
            "--route-feasibility-max-lateral-error-carlacola",
            "2.25",
            "--route-feasibility-endpoint-heading-error",
            "1.0",
            "--route-feasibility-max-heading-error",
            "1.4",
            "--route-feasibility-min-progress",
            "-0.5",
            "--no-route-invalid-ref-center-fallback",
            "--route-center-deviation-penalty-weight",
            "0.75",
            "--no-route-actor-obs-enabled",
            "--route-actor-obs-norm-distance",
            "25.0",
            "--route-actor-obs-norm-speed",
            "5.0",
        ],
    )

    config = train_routeaware_cli.parse_args()

    assert config.route_score_gate_enabled is True
    assert config.route_feasibility_filter_enabled is False
    assert config.route_feasibility_max_lateral_error_tesla == pytest.approx(1.5)
    assert config.route_feasibility_max_lateral_error_carlacola == pytest.approx(2.25)
    assert config.route_feasibility_endpoint_heading_error == pytest.approx(1.0)
    assert config.route_feasibility_max_heading_error == pytest.approx(1.4)
    assert config.route_feasibility_min_progress == pytest.approx(-0.5)
    assert config.route_invalid_ref_center_fallback is False
    assert config.route_center_deviation_penalty_weight == pytest.approx(0.75)
    assert config.route_actor_obs_enabled is False
    assert config.route_actor_obs_norm_distance == pytest.approx(25.0)
    assert config.route_actor_obs_norm_speed == pytest.approx(5.0)


def test_vehicle_dynamics_calibration_helpers_compute_expected_values():
    physics_control = SimpleNamespace(
        mass=1800.0,
        drag_coefficient=0.31,
        torque_curve=[SimpleNamespace(x=0.0, y=400.0), SimpleNamespace(x=5000.0, y=350.0)],
        steering_curve=[SimpleNamespace(x=0.0, y=1.0), SimpleNamespace(x=100.0, y=0.8)],
        wheels=[
            SimpleNamespace(position=SimpleNamespace(x=144.0, y=80.0, z=0.0), max_steer_angle=35.0, radius=30.0),
            SimpleNamespace(position=SimpleNamespace(x=144.0, y=-80.0, z=0.0), max_steer_angle=35.0, radius=30.0),
            SimpleNamespace(position=SimpleNamespace(x=-144.0, y=80.0, z=0.0), max_steer_angle=0.0, radius=30.0),
            SimpleNamespace(position=SimpleNamespace(x=-144.0, y=-80.0, z=0.0), max_steer_angle=0.0, radius=30.0),
        ],
    )
    snapshot = physics_control_to_snapshot(
        vehicle_type="tesla",
        blueprint="vehicle.tesla.model3",
        physics_control=physics_control,
        provenance={"map_name": "Town03"},
    )

    assert wheelbase_from_snapshot(snapshot) == pytest.approx(2.88, abs=1e-3)
    assert delta_max_from_snapshot(snapshot) == pytest.approx(math.radians(35.0), abs=1e-6)

    accel_trace = [0.0, 0.9, 1.9, 3.0, 4.2, 5.5, 6.9, 8.3, 9.7, 10.8, 11.6]
    brake_trace = [10.5, 9.3, 8.0, 6.7, 5.4, 4.0, 2.7, 1.5, 0.6, 0.0]
    assert fit_a_max(accel_trace, 0.2) > 0.0
    assert fit_brake_max(brake_trace, 0.2) > 0.0
    physics_speed_max, operating_speed_max = fit_speed_max_operating(accel_trace, legacy_cap=9.5)
    assert physics_speed_max >= operating_speed_max
    assert operating_speed_max == pytest.approx(9.5)

    launch = fit_launch_throttle_min(
        [
            {"throttle": 0.45, "speed_trace_mps": [0.0, 0.5, 1.0, 1.4, 1.7]},
            {"throttle": 0.65, "speed_trace_mps": [0.0, 0.7, 1.6, 2.3, 2.6]},
        ],
        low_speed_threshold=2.0,
    )
    assert launch == pytest.approx(0.65)


def test_vehicle_dynamics_calibration_helpers_ignore_reset_tail_when_fitting_speed_max():
    accel_trace = list(np.linspace(0.0, 42.0, 320, dtype=np.float32))
    accel_trace.extend([0.0] * 80)
    accel_trace.extend(list(np.linspace(0.0, 8.0, 40, dtype=np.float32)))

    physics_speed_max, operating_speed_max = fit_speed_max_operating(accel_trace, legacy_cap=30.0)

    assert physics_speed_max > 35.0
    assert operating_speed_max == pytest.approx(30.0)


def test_vehicle_dynamics_calibration_helpers_use_smoothed_windowed_accel():
    accel_trace = (
        [0.0] * 16
        + [
            0.0036985983814676444,
            0.5763395130547644,
            1.0186465639048876,
            1.4112047423299883,
            1.7726613118864296,
            2.084680360260292,
            2.3619845446696273,
            2.6130668747088683,
            2.844577380255745,
            3.0613909829541814,
            3.267129529061718,
            3.4644890922331384,
            3.6554827683381244,
            3.8416186099426395,
            4.024027297658492,
            4.20356138994874,
            4.380864053354001,
            4.556420570347378,
            4.730600090303151,
            4.903683888242523,
            5.076638277053396,
            5.247467226293247,
            5.416856552621883,
            5.586087297720198,
            5.6357644345965365,
            5.758055178444675,
            5.849032546856674,
            5.994043185367284,
            6.116105806526377,
            6.284019327752298,
            6.425255220669026,
            6.609189844130917,
            6.764023945680613,
            6.958773088489662,
            7.123888198414283,
            7.327095326368863,
            7.502460994541214,
            7.714404599955863,
            7.906952102840324,
            8.113279300732037,
            8.302516891176483,
            8.49333560139088,
            8.676278274507444,
            8.857547274588512,
            9.034970860884616,
            9.210366938750994,
            9.383589738762334,
            9.554871115376812,
            9.724640752091885,
            9.893247009795038,
            10.06087874167688,
            10.227698292499117,
            10.393831310441886,
            10.559373504143911,
            10.724403941250264,
            10.888984855056211,
            11.053171710389492,
            11.217001152644942,
            11.380562111358444,
            11.543771946786357,
            11.706666737389959,
            11.868942634867627,
            12.030839334096461,
            12.192445031691422,
            12.353813473210366,
            12.514967783297445,
            12.675929965704189,
            12.836707311343922,
            12.99730938655247,
            13.15773868268702,
        ]
        + [0.0] * 40
        + [0.18020718427176913, 0.7229305563772206, 1.2961579935444831, 1.8271914585557594]
    )
    brake_trace = [
        10.221733918942636,
        10.357787999741486,
        10.456844972291648,
        10.50823495952236,
        10.50668633732064,
        10.460774588359635,
        10.378431902213991,
        10.273390613051575,
        10.152168329392971,
        10.018860669668602,
        9.876147693320336,
        9.725972280732043,
        9.570636547539676,
        9.411343956250937,
        9.249582020734387,
        9.085638109560033,
        8.921325775009342,
        8.755061521827752,
        8.592252349437342,
        8.423493116392581,
        8.280191403001785,
        8.114141705842643,
        7.981853046197461,
        7.812455598736266,
        7.6799474809100285,
        7.510493885914599,
        7.3805783084113346,
        7.210902904567304,
        7.083856384588931,
        6.913135877084206,
        6.7896574447828275,
        6.621241622311251,
        6.501008961001853,
        6.334541800086362,
        6.217927464039348,
        6.053381861683989,
        5.940608285904104,
        5.778105829640069,
        5.66936555431992,
        5.509102928748503,
        5.4045963231430045,
        5.247279030607117,
        4.575521406470159,
        3.8969997154701703,
        3.220924298029314,
        2.546844803190229,
        1.8747990631024176,
        1.205652331180061,
        0.5434055558624629,
        0.007321903905476122,
    ] + [0.0] * 100

    assert 4.0 < fit_a_max(accel_trace, 0.025) < 12.0
    assert 4.0 < fit_brake_max(brake_trace, 0.025) < 16.0


def test_longitudinal_trace_quality_rejects_split_accel_and_missing_fit_windows():
    split_accel = assess_longitudinal_trace_quality(
        [0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0],
        0.2,
        trace_kind="accel",
    )
    flat_accel = assess_longitudinal_trace_quality(
        [4.0, 4.0, 4.0, 4.0],
        0.2,
        trace_kind="accel",
    )
    rising_brake = assess_longitudinal_trace_quality(
        [2.0, 3.0, 4.0, 5.0],
        0.2,
        trace_kind="brake",
    )

    assert split_accel["raw_fit_success"] is True
    assert split_accel["valid"] is False
    assert "split_active_motion" in split_accel["rejection_reasons"]
    assert flat_accel["raw_fit_success"] is False
    assert "no_positive_fit_window" in flat_accel["rejection_reasons"]
    assert rising_brake["raw_fit_success"] is False
    assert "no_negative_fit_window" in rising_brake["rejection_reasons"]


def test_vehicle_dynamics_calibration_helpers_support_non_signed_axle_coordinates():
    snapshot = {
        "physics_control": {
            "wheels": [
                {"position": {"x": 432.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 35.0, "radius": 30.0},
                {"position": {"x": 432.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 35.0, "radius": 30.0},
                {"position": {"x": 144.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
                {"position": {"x": 144.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
            ]
        }
    }

    assert wheelbase_from_snapshot(snapshot) == pytest.approx(2.88, abs=1e-3)
    assert delta_max_from_snapshot(snapshot) == pytest.approx(math.radians(35.0), abs=1e-6)


def test_build_calibrated_vehicle_entry_uses_legacy_heuristics():
    legacy_catalog = resolve_vehicle_dynamics_catalog(source="legacy")
    legacy_record = legacy_catalog.resolve(vehicle_type="tesla", blueprint="vehicle.tesla.model3")
    snapshot = {
        "physics_control": {
            "wheels": [
                {"position": {"x": 144.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 35.0, "radius": 30.0},
                {"position": {"x": 144.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 35.0, "radius": 30.0},
                {"position": {"x": -144.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
                {"position": {"x": -144.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
            ]
        }
    }
    entry = build_calibrated_vehicle_entry(
        vehicle_type="tesla",
        blueprint="vehicle.tesla.model3",
        raw_snapshot=snapshot,
        accel_speed_trace_mps=[0.0, 0.9, 1.9, 3.0, 4.2, 5.5, 6.9, 8.3, 9.7, 10.8, 11.6],
        brake_speed_trace_mps=[10.5, 9.3, 8.0, 6.7, 5.4, 4.0, 2.7, 1.5, 0.6, 0.0],
        launch_throttle_probes=[
            {"throttle": 0.45, "speed_trace_mps": [0.0, 0.5, 1.0, 1.4, 1.7]},
            {"throttle": 0.65, "speed_trace_mps": [0.0, 0.7, 1.6, 2.3, 2.6]},
        ],
        legacy_reference=legacy_record,
        dt=0.2,
        low_speed_threshold=2.0,
    )

    assert entry["physical"]["wheelbase"] > 0.0
    assert entry["physical"]["delta_max"] > 0.0
    assert entry["physical"]["a_max"] > 0.0


def test_build_calibrated_vehicle_entry_rejects_split_accel_for_adopted_fields():
    legacy_catalog = resolve_vehicle_dynamics_catalog(source="legacy")
    legacy_record = legacy_catalog.resolve(vehicle_type="tesla", blueprint="vehicle.tesla.model3")
    snapshot = {
        "physics_control": {
            "wheels": [
                {"position": {"x": 144.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 35.0, "radius": 30.0},
                {"position": {"x": 144.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 35.0, "radius": 30.0},
                {"position": {"x": -144.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
                {"position": {"x": -144.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
            ]
        }
    }

    entry = build_calibrated_vehicle_entry(
        vehicle_type="tesla",
        blueprint="vehicle.tesla.model3",
        raw_snapshot=snapshot,
        accel_speed_trace_mps=[0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0],
        brake_speed_trace_mps=[10.5, 9.3, 8.0, 6.7, 5.4, 4.0, 2.7, 1.5, 0.6, 0.0],
        launch_throttle_probes=[
            {"throttle": 0.65, "speed_trace_mps": [0.0, 0.7, 1.6, 2.3, 2.6]},
        ],
        legacy_reference=legacy_record,
        dt=0.2,
        low_speed_threshold=2.0,
    )

    assert entry["measured_raw"]["a_max"] is not None
    assert entry["physical"]["a_max"] == pytest.approx(legacy_record.a_max)
    assert entry["physical"]["speed_max_operating"] == pytest.approx(legacy_record.speed_max)
    assert entry["fit_summary"]["a_max_source"] == "legacy_invalid_trace"
    assert entry["fit_summary"]["speed_max_operating_source"] == "legacy_invalid_trace"
    assert entry["fit_summary"]["trace_quality"]["accel"]["valid"] is False
    assert "split_active_motion" in entry["fit_summary"]["trace_quality"]["accel"]["rejection_reasons"]


def test_build_calibrated_vehicle_entry_aggregates_brake_repeats_and_requires_quorum():
    legacy_catalog = resolve_vehicle_dynamics_catalog(source="legacy")
    legacy_record = legacy_catalog.resolve(vehicle_type="tesla", blueprint="vehicle.tesla.model3")
    snapshot = {
        "physics_control": {
            "wheels": [
                {"position": {"x": 144.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 35.0, "radius": 30.0},
                {"position": {"x": 144.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 35.0, "radius": 30.0},
                {"position": {"x": -144.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
                {"position": {"x": -144.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
            ]
        }
    }
    valid_brake_a = [10.0, 8.0, 6.0, 4.0, 2.0, 0.0]
    valid_brake_b = [10.0, 8.5, 7.0, 5.5, 4.0, 2.5, 1.0, 0.0]
    invalid_brake = [0.0, 0.5, 1.0, 1.5, 2.0]
    common = dict(
        vehicle_type="tesla",
        blueprint="vehicle.tesla.model3",
        raw_snapshot=snapshot,
        accel_speed_trace_mps=[0.0, 0.9, 1.9, 3.0, 4.2, 5.5, 6.9, 8.3, 9.7, 10.8, 11.6],
        brake_speed_trace_mps=valid_brake_a,
        launch_throttle_probes=[
            {"throttle": 0.65, "speed_trace_mps": [0.0, 0.7, 1.6, 2.3, 2.6]},
        ],
        legacy_reference=legacy_record,
        dt=0.2,
        low_speed_threshold=2.0,
    )

    adopted = build_calibrated_vehicle_entry(
        **common,
        brake_speed_traces_mps=[valid_brake_a, invalid_brake, valid_brake_b],
    )
    rejected = build_calibrated_vehicle_entry(
        **common,
        brake_speed_traces_mps=[valid_brake_a, invalid_brake, invalid_brake],
    )

    expected_repeat_median = float(
        np.median([fit_brake_max(valid_brake_a, 0.2), fit_brake_max(valid_brake_b, 0.2)])
    )
    adopted_brake_quality = adopted["fit_summary"]["trace_quality"]["brake"]
    rejected_brake_quality = rejected["fit_summary"]["trace_quality"]["brake"]
    assert adopted["measured_raw"]["brake_max"] == pytest.approx(expected_repeat_median)
    assert adopted["physical"]["brake_max"] == pytest.approx(expected_repeat_median)
    assert adopted["fit_summary"]["brake_max_source"] == "measured_repeat_median"
    assert adopted_brake_quality["repeat_count"] == 3
    assert adopted_brake_quality["valid_repeat_count"] == 2
    assert adopted_brake_quality["min_valid_repeats"] == 2
    assert rejected["physical"]["brake_max"] == pytest.approx(legacy_record.brake_max)
    assert rejected["fit_summary"]["brake_max_source"] == "legacy_invalid_trace"
    assert rejected_brake_quality["valid"] is False
    assert "insufficient_valid_repeats" in rejected_brake_quality["rejection_reasons"]


def test_lateral_probe_summary_reports_radius_response_and_road_departure():
    samples = []
    for index in range(6):
        yaw_rate = 0.2 if index >= 2 else 0.1 * index
        angle = 0.1 * index
        samples.append(
            {
                "time_s": 0.5 * index,
                "speed_mps": 2.0,
                "x_m": 10.0 * math.cos(angle),
                "y_m": 10.0 * math.sin(angle),
                "yaw_rate_radps": yaw_rate,
                "on_driving_lane": index < 5,
                "lane_center_offset_m": 0.2 * index,
            }
        )

    summary = summarize_lateral_probe(samples, settle_seconds=1.0)

    assert summary["steady_yaw_rate_mean_radps"] == pytest.approx(0.2)
    assert summary["turn_radius_from_yaw_rate_m"] == pytest.approx(10.0)
    assert summary["turn_radius_circle_fit_m"] == pytest.approx(10.0)
    assert summary["yaw_rate_response_time_90_s"] == pytest.approx(1.0)
    assert summary["offroad_seen"] is True
    assert summary["first_offroad_time_s"] == pytest.approx(2.5)
    assert summary["max_lane_center_offset_m"] == pytest.approx(1.0)
    assert summary["pre_offroad_summary"]["turn_radius_from_yaw_rate_m"] == pytest.approx(10.0)
    assert summary["valid_for_fit"] is False
    assert "offroad_seen" in summary["fit_rejection_reasons"]


def test_lateral_probe_pre_offroad_summary_ignores_departed_tail_and_marks_clean_fit():
    samples = []
    for index in range(7):
        angle = 0.2 * index
        samples.append(
            {
                "time_s": float(index),
                "speed_mps": 2.0 if index < 3 else 0.2,
                "x_m": 10.0 * math.cos(angle) if index < 3 else 100.0 + index,
                "y_m": 10.0 * math.sin(angle) if index < 3 else -50.0 - index,
                "yaw_rate_radps": 0.2 if index < 3 else 2.0,
                "on_driving_lane": index < 3,
                "lane_center_offset_m": 0.1 * index,
            }
        )

    departed = summarize_lateral_probe(samples, settle_seconds=0.0)
    clean = summarize_lateral_probe(samples[:3], settle_seconds=0.0)

    assert departed["turn_radius_from_yaw_rate_m"] != pytest.approx(10.0)
    assert departed["pre_offroad_summary"]["turn_radius_from_yaw_rate_m"] == pytest.approx(10.0)
    assert departed["valid_for_fit"] is False
    assert clean["valid_for_fit"] is True
    assert clean["pre_offroad_summary"]["turn_radius_circle_fit_m"] == pytest.approx(10.0)


def test_lateral_probe_suite_tracks_low_speed_followable_steer():
    probes = [
        {
            "mode": "fixed_throttle",
            "steer": 0.6,
            "throttle": 0.3,
            "summary": {"on_driving_lane_fraction": 1.0, "offroad_seen": False},
        },
        {
            "mode": "target_speed",
            "steer": 0.2,
            "target_speed_mps": 2.0,
            "summary": {"on_driving_lane_fraction": 1.0, "offroad_seen": False},
        },
        {
            "mode": "target_speed",
            "steer": 0.4,
            "target_speed_mps": 2.0,
            "summary": {"on_driving_lane_fraction": 1.0, "offroad_seen": False},
        },
        {
            "mode": "target_speed",
            "steer": 0.6,
            "target_speed_mps": 2.0,
            "summary": {"on_driving_lane_fraction": 0.8, "offroad_seen": True},
        },
        {
            "mode": "target_speed",
            "steer": 0.6,
            "target_speed_mps": 4.0,
            "summary": {"on_driving_lane_fraction": 1.0, "offroad_seen": False},
        },
    ]

    summary = summarize_lateral_probe_suite(probes, low_speed_target_cap_mps=3.0)

    assert summary["low_speed_max_followable_steer"] == {
        "steer": pytest.approx(0.4),
        "target_speed_mps": pytest.approx(2.0),
    }
    assert summary["low_speed_max_followable_steer_by_target_speed_mps"] == {"2": pytest.approx(0.4)}


def test_build_calibrated_vehicle_entry_falls_back_to_legacy_physical_params_when_snapshot_is_ambiguous():
    legacy_catalog = resolve_vehicle_dynamics_catalog(source="legacy")
    legacy_record = legacy_catalog.resolve(vehicle_type="tesla", blueprint="vehicle.tesla.model3")
    snapshot = {
        "physics_control": {
            "wheels": [
                {"position": {"x": 0.0, "y": 0.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
                {"position": {"x": 0.0, "y": 0.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
                {"position": {"x": 0.0, "y": 0.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
                {"position": {"x": 0.0, "y": 0.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
            ]
        }
    }

    entry = build_calibrated_vehicle_entry(
        vehicle_type="tesla",
        blueprint="vehicle.tesla.model3",
        raw_snapshot=snapshot,
        accel_speed_trace_mps=[0.0, 0.9, 1.9, 3.0, 4.2, 5.5, 6.9, 8.3, 9.7, 10.8, 11.6],
        brake_speed_trace_mps=[10.5, 9.3, 8.0, 6.7, 5.4, 4.0, 2.7, 1.5, 0.6, 0.0],
        launch_throttle_probes=[
            {"throttle": 0.45, "speed_trace_mps": [0.0, 0.5, 1.0, 1.4, 1.7]},
            {"throttle": 0.65, "speed_trace_mps": [0.0, 0.7, 1.6, 2.3, 2.6]},
        ],
        legacy_reference=legacy_record,
        dt=0.2,
        low_speed_threshold=2.0,
    )

    assert entry["physical"]["wheelbase"] == pytest.approx(legacy_record.wheelbase)
    assert entry["physical"]["delta_max"] == pytest.approx(legacy_record.delta_max)
    assert entry["fit_summary"]["wheelbase_source"] == "legacy_fallback"
    assert entry["fit_summary"]["delta_max_source"] == "legacy_fallback"


def test_build_calibrated_vehicle_entry_applies_delta_and_longitudinal_guardrails():
    legacy_catalog = resolve_vehicle_dynamics_catalog(source="legacy")
    legacy_record = legacy_catalog.resolve(vehicle_type="tesla", blueprint="vehicle.tesla.model3")
    snapshot = {
        "physics_control": {
            "wheels": [
                {"position": {"x": 144.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 70.0, "radius": 30.0},
                {"position": {"x": 144.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 70.0, "radius": 30.0},
                {"position": {"x": -144.0, "y": 80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
                {"position": {"x": -144.0, "y": -80.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 30.0},
            ]
        }
    }
    accel_trace = list(np.linspace(0.0, 40.0, 120, dtype=np.float32))
    brake_trace = list(np.linspace(10.0, 0.0, 30, dtype=np.float32))

    entry = build_calibrated_vehicle_entry(
        vehicle_type="tesla",
        blueprint="vehicle.tesla.model3",
        raw_snapshot=snapshot,
        accel_speed_trace_mps=accel_trace,
        brake_speed_trace_mps=brake_trace,
        launch_throttle_probes=[
            {"throttle": 0.45, "speed_trace_mps": [0.0, 0.8, 1.5, 2.2, 2.8]},
        ],
        legacy_reference=legacy_record,
        dt=0.025,
        low_speed_threshold=2.0,
    )

    assert entry["measured_raw"]["delta_max"] == pytest.approx(math.radians(70.0))
    assert entry["physical"]["delta_max"] == pytest.approx(legacy_record.delta_max)
    assert entry["fit_summary"]["delta_max_source"] == "legacy_guardrail"
    assert entry["physical"]["a_max"] == pytest.approx(legacy_record.a_max * 2.0)
    assert entry["physical"]["brake_max"] == pytest.approx(legacy_record.brake_max * 1.5)
    assert entry["fit_summary"]["a_max_source"] == "measured_clipped"
    assert entry["fit_summary"]["brake_max_source"] == "measured_clipped"


def test_build_calibrated_vehicle_entry_guards_implausible_carlacola_wheelbase():
    legacy_catalog = resolve_vehicle_dynamics_catalog(source="legacy")
    legacy_record = legacy_catalog.resolve(
        vehicle_type="carlacola",
        blueprint="vehicle.carlamotors.carlacola",
    )
    measured_wheelbase = 2.665
    axle_half_gap_cm = measured_wheelbase * 100.0 / 2.0
    snapshot = {
        "physics_control": {
            "wheels": [
                {"position": {"x": axle_half_gap_cm, "y": 90.0, "z": 0.0}, "max_steer_angle": 70.0, "radius": 40.0},
                {"position": {"x": axle_half_gap_cm, "y": -90.0, "z": 0.0}, "max_steer_angle": 70.0, "radius": 40.0},
                {"position": {"x": -axle_half_gap_cm, "y": 90.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 40.0},
                {"position": {"x": -axle_half_gap_cm, "y": -90.0, "z": 0.0}, "max_steer_angle": 0.0, "radius": 40.0},
            ]
        }
    }

    entry = build_calibrated_vehicle_entry(
        vehicle_type="carlacola",
        blueprint="vehicle.carlamotors.carlacola",
        raw_snapshot=snapshot,
        accel_speed_trace_mps=[0.0, 0.4, 0.9, 1.5, 2.2, 3.0, 3.8, 4.5, 5.1, 5.6, 6.0],
        brake_speed_trace_mps=[10.0, 8.8, 7.4, 6.0, 4.7, 3.4, 2.1, 1.0, 0.2, 0.0],
        launch_throttle_probes=[
            {"throttle": 0.9, "speed_trace_mps": [0.0, 0.6, 1.4, 2.1, 2.5]},
        ],
        legacy_reference=legacy_record,
        dt=0.2,
        low_speed_threshold=2.0,
    )

    assert entry["measured_raw"]["wheelbase"] == pytest.approx(measured_wheelbase)
    assert entry["physical"]["wheelbase"] == pytest.approx(legacy_record.wheelbase)
    assert entry["fit_summary"]["wheelbase_source"] == "legacy_guardrail"
    assert "wheelbase_warning" in entry["fit_summary"]


def test_calibration_forward_speed_uses_velocity_magnitude():
    calibrate_cli = importlib.import_module("cleanrl_mappo.cli.calibrate_vehicle_dynamics")

    class _FakeVector:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x = x
            self.y = y
            self.z = z

    class _FakeVehicle:
        def get_velocity(self):
            return _FakeVector(3.0, 4.0, 12.0)

    assert calibrate_cli._forward_speed(_FakeVehicle()) == pytest.approx(13.0)


def test_calibration_launch_probe_spawns_with_requested_settle(monkeypatch):
    calibrate_cli = importlib.import_module("cleanrl_mappo.cli.calibrate_vehicle_dynamics")
    events = []

    class _FakeVehicle:
        pass

    def _spawn_vehicle_for_probe(world, blueprint_id, spawn_index, *, settle_steps):
        del world, blueprint_id, spawn_index
        events.append(("spawn", settle_steps))
        return _FakeVehicle(), None

    def _run_trace(world, vehicle, *, throttle, brake, steer, steps):
        del world, vehicle, brake, steer, steps
        events.append(("trace", throttle))
        return [float(throttle)]

    monkeypatch.setattr(calibrate_cli, "_spawn_vehicle_for_probe", _spawn_vehicle_for_probe)
    monkeypatch.setattr(calibrate_cli, "_run_trace", _run_trace)
    monkeypatch.setattr(calibrate_cli, "_destroy_actor", lambda actor: None)

    probes = calibrate_cli._capture_launch_probes(
        object(),
        "vehicle.tesla.model3",
        0,
        2,
        [0.2, 0.4],
        settle_steps=7,
    )

    assert probes == [
        {"throttle": pytest.approx(0.2), "speed_trace_mps": [pytest.approx(0.2)]},
        {"throttle": pytest.approx(0.4), "speed_trace_mps": [pytest.approx(0.4)]},
    ]
    assert events == [("spawn", 7), ("trace", 0.2), ("spawn", 7), ("trace", 0.4)]


def test_auto_spawn_selection_prefers_longer_straighter_candidate():
    calibrate_cli = importlib.import_module("cleanrl_mappo.cli.calibrate_vehicle_dynamics")

    class _FakeLocation:
        def __init__(self, x: float, y: float = 0.0, z: float = 0.0) -> None:
            self.x = x
            self.y = y
            self.z = z

        def distance(self, other: "_FakeLocation") -> float:
            return math.hypot(self.x - other.x, self.y - other.y)

    class _FakeRotation:
        def __init__(self, yaw: float) -> None:
            self.pitch = 0.0
            self.yaw = yaw
            self.roll = 0.0

    class _FakeTransform:
        def __init__(self, x: float, yaw: float) -> None:
            self.location = _FakeLocation(x)
            self.rotation = _FakeRotation(yaw)

    class _FakeWaypoint:
        def __init__(self, x: float, yaw: float, *, is_junction: bool = False) -> None:
            self.transform = _FakeTransform(x, yaw)
            self.is_junction = is_junction
            self._next: list["_FakeWaypoint"] = []

        def next(self, distance: float) -> list["_FakeWaypoint"]:
            return list(self._next)

    straight0 = _FakeWaypoint(0.0, 0.0)
    straight1 = _FakeWaypoint(20.0, 0.0)
    straight2 = _FakeWaypoint(40.0, 0.0)
    straight3 = _FakeWaypoint(60.0, 0.0)
    straight0._next = [straight1]
    straight1._next = [straight2]
    straight2._next = [straight3]

    curved0 = _FakeWaypoint(100.0, 0.0)
    curved1 = _FakeWaypoint(120.0, 18.0)
    curved2 = _FakeWaypoint(140.0, 36.0, is_junction=True)
    curved0._next = [curved1]
    curved1._next = [curved2]

    class _FakeMap:
        def __init__(self) -> None:
            self._spawn_points = [straight0.transform, curved0.transform]
            self._waypoints = {
                id(straight0.transform.location): straight0,
                id(curved0.transform.location): curved0,
            }

        def get_spawn_points(self) -> list[_FakeTransform]:
            return list(self._spawn_points)

        def get_waypoint(self, location: _FakeLocation):
            return self._waypoints.get(id(location))

    fake_world = SimpleNamespace(get_map=lambda: _FakeMap())
    args = SimpleNamespace(spawn_index=1, auto_select_spawn_index=True)

    selection = calibrate_cli._resolve_spawn_selection(fake_world, args)

    assert selection["mode"] == "auto_selected"
    assert selection["requested_spawn_index"] == 1
    assert selection["selected_spawn_index"] == 0
    assert selection["distance_before_junction_m"] > 50.0


def test_route_score_threshold_manifest_helpers_round_trip(tmp_path):
    payload = compute_route_score_threshold_payload(
        {
            "tesla": [-30.0, -20.0, -10.0, -5.0],
            "carlacola": [-60.0, -50.0, -45.0, -30.0],
        },
        quantile=0.10,
        metadata={"checkpoint": "demo.pt"},
    )

    assert payload["metadata"]["quantile"] == pytest.approx(0.10)
    assert payload["tesla"] <= -6.0
    assert payload["carlacola"] <= -34.0

    manifest_path = tmp_path / "route_score_thresholds.json"
    write_route_score_threshold_manifest(
        manifest_path,
        {
            "tesla": [-30.0, -20.0, -10.0, -5.0],
            "carlacola": [-60.0, -50.0, -45.0, -30.0],
        },
        quantile=0.10,
        metadata={"checkpoint": "demo.pt"},
    )

    manifest = load_route_score_threshold_manifest(manifest_path)
    assert manifest.threshold_for("tesla", -120.0) == pytest.approx(payload["tesla"])
    assert manifest.threshold_for("carlacola", -120.0) == pytest.approx(payload["carlacola"])
    assert manifest.metadata["checkpoint"] == "demo.pt"


def test_train_routeaware_cli_parses_planner_guidance_args(monkeypatch):
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_routeaware.py",
            "--planner-lookahead-steps",
            "12",
            "--planner-anchor-mix",
            "1.0",
            "--planner-steer-mode",
            "residual",
            "--planner-residual-steer-span",
            "0.2",
            "--planner-launch-steer-limit",
            "0.45",
            "--planner-launch-steer-limit-speed",
            "2.0",
            "--selected-steer-feedforward-weight",
            "0.7",
            "--router-goal-progress-weight",
            "5.0",
            "--router-heading-alignment-weight",
            "1.5",
            "--router-launch-turn-penalty-weight",
            "8.0",
            "--router-anchor-deviation-penalty-weight",
            "4.0",
            "--router-anchor-deviation-launch-multiplier",
            "2.0",
            "--tau-block",
            "-90.0",
            "--route-control-mode",
            "speed_steer_residual",
            "--route-follower-target-speed",
            "3.5",
            "--tesla-route-follower-target-speed",
            "3.2",
            "--carlacola-route-follower-target-speed",
            "2.4",
            "--target-speed-min-mps",
            "0.5",
            "--tesla-target-speed-max-mps",
            "8.5",
            "--carlacola-target-speed-max-mps",
            "6.5",
            "--route-follower-speed-kp",
            "0.4",
            "--route-follower-max-throttle",
            "0.5",
            "--route-follower-max-brake",
            "0.25",
            "--rl-steer-residual-span",
            "0.1",
            "--rl-speed-residual-span",
            "0.15",
            "--route-tracking-min-lookahead",
            "3.0",
            "--route-tracking-speed-lookahead-gain",
            "1.2",
            "--no-route-tracking-fallback-to-planner",
            "--route-debug-print",
            "--route-candidate-in-loop",
            "--router-selection-mode",
            "argmax_with_router_logprob",
            "--router-selection-temperature",
            "0.7",
            "--beta-router-logprob",
            "0.25",
            "--lambda-router-follow",
            "0.05",
            "--no-route-follower-brake-guard-enabled",
            "--route-follower-brake-guard-threshold",
            "0.3",
            "--route-follower-execution-mode",
            "route_only",
            "--behavior-agent-behavior",
            "normal",
        ],
    )

    config = train_routeaware_cli.parse_args()

    assert config.planner_lookahead_steps == 12
    assert config.planner_anchor_mix == pytest.approx(1.0)
    assert config.planner_steer_mode == "residual"
    assert config.planner_residual_steer_span == pytest.approx(0.2)
    assert config.planner_launch_steer_limit == pytest.approx(0.45)
    assert config.planner_launch_steer_limit_speed == pytest.approx(2.0)
    assert config.selected_steer_feedforward_weight == pytest.approx(0.7)
    assert config.router_goal_progress_weight == pytest.approx(5.0)
    assert config.router_heading_alignment_weight == pytest.approx(1.5)
    assert config.router_launch_turn_penalty_weight == pytest.approx(8.0)
    assert config.router_anchor_deviation_penalty_weight == pytest.approx(4.0)
    assert config.router_anchor_deviation_launch_multiplier == pytest.approx(2.0)
    assert config.tau_block == pytest.approx(-90.0)
    assert config.route_control_mode == "speed_steer_residual"
    assert config.route_follower_target_speed == pytest.approx(3.5)
    assert config.tesla_route_follower_target_speed == pytest.approx(3.2)
    assert config.carlacola_route_follower_target_speed == pytest.approx(2.4)
    assert config.target_speed_min_mps == pytest.approx(0.5)
    assert config.tesla_target_speed_max_mps == pytest.approx(8.5)
    assert config.carlacola_target_speed_max_mps == pytest.approx(6.5)
    assert config.route_follower_speed_kp == pytest.approx(0.4)
    assert config.route_follower_max_throttle == pytest.approx(0.5)
    assert config.route_follower_max_brake == pytest.approx(0.25)
    assert config.rl_steer_residual_span == pytest.approx(0.1)
    assert config.rl_speed_residual_span == pytest.approx(0.15)
    assert config.route_tracking_min_lookahead == pytest.approx(3.0)
    assert config.route_tracking_speed_lookahead_gain == pytest.approx(1.2)
    assert config.route_tracking_fallback_to_planner is False
    assert config.route_debug_print is True
    assert config.route_candidate_in_loop is True
    assert config.router_selection_mode == "argmax_with_router_logprob"
    assert config.router_selection_temperature == pytest.approx(0.7)
    assert config.beta_router_logprob == pytest.approx(0.25)
    assert config.lambda_router_follow == pytest.approx(0.05)
    assert config.route_follower_brake_guard_enabled is False
    assert config.route_follower_brake_guard_threshold == pytest.approx(0.3)
    assert config.route_follower_execution_mode == "route_only"
    assert config.behavior_agent_behavior == "normal"


def test_build_route_effective_actions_modes():
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    current_states = torch.tensor(
        [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 4.0]]],
        dtype=torch.float32,
    )
    raw_actions = torch.tensor([[[2.0, -2.0], [-1.0, 0.5]]], dtype=torch.float32)

    follower_config = MAPPOConfig(route_control_mode="follower")
    follower_actions = train_routeaware_cli.build_route_effective_actions(
        follower_config,
        current_states,
        raw_actions,
    )
    assert follower_actions[0, :, 0].tolist() == pytest.approx([0.45, -0.35])
    assert follower_actions[0, :, 1].tolist() == pytest.approx([0.0, 0.0])

    steer_config = MAPPOConfig(route_control_mode="steer_residual")
    steer_actions = train_routeaware_cli.build_route_effective_actions(
        steer_config,
        current_states,
        raw_actions,
    )
    assert steer_actions[0, :, 0].tolist() == pytest.approx([0.45, -0.35])
    assert steer_actions[0, :, 1].tolist() == pytest.approx([-1.0, 0.5])

    speed_steer_config = MAPPOConfig(
        route_control_mode="speed_steer_residual",
        rl_speed_residual_span=0.1,
    )
    speed_steer_actions = train_routeaware_cli.build_route_effective_actions(
        speed_steer_config,
        current_states,
        raw_actions,
    )
    assert speed_steer_actions[0, :, 0].tolist() == pytest.approx([0.45, -0.35])
    assert speed_steer_actions[0, :, 1].tolist() == pytest.approx([-1.0, 0.5])

    full_policy_config = MAPPOConfig(route_control_mode="full_policy")
    full_policy_actions = train_routeaware_cli.build_route_effective_actions(
        full_policy_config,
        current_states,
        raw_actions,
    )
    assert full_policy_actions[0, 0].tolist() == pytest.approx([1.0, -1.0])
    assert full_policy_actions[0, 1].tolist() == pytest.approx([-1.0, 0.5])

    policy_direct_config = MAPPOConfig(
        route_control_mode="policy_direct_route",
        route_follower_execution_mode="route_only",
    )
    policy_direct_actions = train_routeaware_cli.build_route_effective_actions(
        policy_direct_config,
        current_states,
        raw_actions,
    )
    assert policy_direct_actions[0, 0].tolist() == pytest.approx([1.0, -1.0])
    assert policy_direct_actions[0, 1].tolist() == pytest.approx([-1.0, 0.5])
    assert train_routeaware_cli._uses_backend_route_follower(policy_direct_config) is True
    assert train_routeaware_cli._uses_route_only_execution(policy_direct_config) is True
    assert train_routeaware_cli._uses_route_follower_forward(policy_direct_config) is False

    target_speed_config = MAPPOConfig(
        route_control_mode="target_speed_route",
        route_follower_execution_mode="route_only",
        target_speed_min_mps=0.0,
        tesla_target_speed_max_mps=8.0,
        carlacola_target_speed_max_mps=6.0,
    )
    target_speed_actions = train_routeaware_cli.build_route_effective_actions(
        target_speed_config,
        current_states,
        raw_actions,
    )
    expected_target_speeds = train_routeaware_cli._target_speed_from_actions(
        target_speed_config,
        torch.clamp(raw_actions[..., 0], min=-1.0, max=1.0),
    )
    expected_target_forwards = importlib.import_module(
        "cleanrl_mappo.core.route_control"
    ).target_speed_normalized_forward(
        target_speed_config,
        current_states[..., 3],
        expected_target_speeds,
    )
    assert target_speed_actions[0, :, 0].tolist() == pytest.approx(
        expected_target_forwards[0].tolist()
    )
    assert target_speed_actions[0, :, 1].tolist() == pytest.approx([-1.0, 0.5])
    assert torch.allclose(
        train_routeaware_cli._target_speed_from_actions(
            target_speed_config,
            torch.tensor([[-1.0, 0.0]], dtype=torch.float32),
        ),
        torch.tensor([[0.0, 4.0]], dtype=torch.float32),
    )
    assert train_routeaware_cli._uses_backend_route_follower(target_speed_config) is True
    assert train_routeaware_cli._uses_route_only_execution(target_speed_config) is True
    assert train_routeaware_cli._uses_route_follower_forward(target_speed_config) is True

    follower_env_actions = train_routeaware_cli.build_backend_route_residual_actions(
        follower_config,
        raw_actions,
    )
    assert follower_env_actions[0, :, 0].tolist() == pytest.approx([0.0, 0.0])
    assert follower_env_actions[0, :, 1].tolist() == pytest.approx([0.0, 0.0])
    steer_env_actions = train_routeaware_cli.build_backend_route_residual_actions(
        steer_config,
        raw_actions,
    )
    assert steer_env_actions[0, :, 0].tolist() == pytest.approx([0.0, 0.0])
    assert steer_env_actions[0, :, 1].tolist() == pytest.approx([-1.0, 0.5])
    speed_steer_env_actions = train_routeaware_cli.build_backend_route_residual_actions(
        speed_steer_config,
        raw_actions,
    )
    assert speed_steer_env_actions[0, 0].tolist() == pytest.approx([1.0, -1.0])
    assert speed_steer_env_actions[0, 1].tolist() == pytest.approx([-1.0, 0.5])
    target_speed_env_actions = train_routeaware_cli.build_backend_route_residual_actions(
        target_speed_config,
        raw_actions,
    )
    assert target_speed_env_actions[0, 0].tolist() == pytest.approx([1.0, -1.0])
    assert target_speed_env_actions[0, 1].tolist() == pytest.approx([-1.0, 0.5])
    policy_direct_env_actions = train_routeaware_cli.build_backend_route_residual_actions(
        policy_direct_config,
        raw_actions,
    )
    assert policy_direct_env_actions[0, 0].tolist() == pytest.approx([1.0, -1.0])
    assert policy_direct_env_actions[0, 1].tolist() == pytest.approx([-1.0, 0.5])


def test_policy_direct_route_candidate_forward_has_no_target_speed_baseline():
    config = MAPPOConfig(
        num_candidates=1,
        candidate_horizon=4,
        route_control_mode="policy_direct_route",
        route_candidate_in_loop=True,
        speed_offset_span=0.0,
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        route_candidate_in_loop=config.route_candidate_in_loop,
        route_control_mode=config.route_control_mode,
        base_target_speed_overrides=config.base_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)

    stopped = generator.generate(states, torch.zeros((1, 2, 2), dtype=torch.float32))
    moving = generator.generate(states, torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float32))

    assert torch.allclose(stopped.candidate_states[..., -1, 3], torch.zeros((1, 2, 1)))
    assert torch.all(moving.candidate_states[..., -1, 3] > stopped.candidate_states[..., -1, 3])


def test_speed_steer_residual_candidates_use_target_speed_residual_mps():
    config = MAPPOConfig(
        num_candidates=3,
        candidate_horizon=4,
        route_control_mode="speed_steer_residual",
        route_candidate_in_loop=True,
        speed_offset_span=1.0,
        rl_speed_residual_span=1.0,
        tesla_route_follower_target_speed=3.0,
        carlacola_route_follower_target_speed=2.5,
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.route_follower_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        route_candidate_in_loop=config.route_candidate_in_loop,
        route_control_mode=config.route_control_mode,
        speed_residual_span=config.rl_speed_residual_span,
        base_target_speed_overrides=config.route_follower_target_speed_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    actions = torch.zeros((1, 2, 2), dtype=torch.float32)

    batch = generator.generate(states, actions, backend_actions=actions)

    assert batch.candidate_target_speeds is not None
    assert batch.candidate_speed_residuals_mps is not None
    assert torch.allclose(
        batch.candidate_speed_residuals_mps[0],
        torch.tensor([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]),
    )
    assert torch.allclose(
        batch.candidate_target_speeds[0],
        torch.tensor([[1.5, 2.5, 3.5], [2.0, 3.0, 4.0]]),
    )


def test_target_speed_route_candidates_map_raw_speed_to_vehicle_bounds():
    config = MAPPOConfig(
        num_candidates=3,
        candidate_horizon=4,
        route_control_mode="target_speed_route",
        route_follower_execution_mode="route_only",
        route_candidate_in_loop=True,
        speed_offset_span=1.0,
        target_speed_min_mps=0.0,
        tesla_target_speed_max_mps=8.0,
        carlacola_target_speed_max_mps=6.0,
    )
    generator = RouteAwareCandidateGenerator(
        config.agent_specs(),
        config.num_candidates,
        config.candidate_horizon,
        config.fixed_delta_seconds,
        config.steer_offset_span,
        config.speed_offset_span,
        config.base_target_speed,
        config.low_speed_threshold,
        config.min_lookahead_distance,
        config.max_lookahead_distance,
        config.mix_speed_start,
        config.mix_speed_full,
        config.mix_dist_start,
        config.mix_dist_full,
        config.los_guard_max,
        torch.device("cpu"),
        planner_anchor_mix=config.planner_anchor_mix,
        route_candidate_in_loop=config.route_candidate_in_loop,
        route_control_mode=config.route_control_mode,
        base_target_speed_overrides=config.base_target_speed_overrides(),
        target_speed_min_mps=config.target_speed_min_mps,
        target_speed_max_overrides=config.target_speed_max_overrides(),
    )
    states = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]]], dtype=torch.float32)
    actions = torch.zeros((1, 2, 2), dtype=torch.float32)

    batch = generator.generate(states, actions, backend_actions=actions)

    assert batch.candidate_backend_actions is not None
    assert batch.candidate_target_speeds is not None
    assert batch.candidate_speed_residuals_mps is not None
    assert torch.allclose(
        batch.candidate_backend_actions[0, :, :, 0],
        torch.tensor([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]),
    )
    assert torch.allclose(
        batch.candidate_target_speeds[0],
        torch.tensor([[0.0, 3.0, 6.0], [0.0, 4.0, 8.0]]),
    )
    assert torch.allclose(batch.candidate_speed_residuals_mps, torch.zeros_like(batch.candidate_target_speeds))
    first_step_accel = (
        batch.candidate_states[..., 0, 3] - states[..., 3].unsqueeze(-1)
    ) / config.fixed_delta_seconds
    assert float(first_step_accel.max().item()) <= 2.5 + 1e-5


def test_target_speed_dynamics_normalization_uses_per_vehicle_limits():
    route_control = importlib.import_module("cleanrl_mappo.core.route_control")

    config = MAPPOConfig()
    specs = config.agent_specs()
    current_speed = torch.zeros((1, 2), dtype=torch.float32)
    target_speed = torch.tensor([[0.1, 0.1]], dtype=torch.float32)

    forward = route_control.target_speed_normalized_forward(
        config,
        current_speed,
        target_speed,
    )

    expected = [
        min(spec.speed_gain * 6.0, spec.a_max, 2.5) / spec.a_max
        for spec in specs
    ]
    assert forward[0].tolist() == pytest.approx(expected)
    assert forward[0, 0].item() != pytest.approx(forward[0, 1].item())


def test_target_speed_dynamics_normalization_handles_braking_zero_and_saturation():
    route_control = importlib.import_module("cleanrl_mappo.core.route_control")
    speed_error = torch.tensor([[10.0, -10.0, 0.0]], dtype=torch.float32)
    speed_gain = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)
    a_max = torch.tensor([[4.0, 4.0, 4.0]], dtype=torch.float32)
    brake_max = torch.tensor([[5.0, 5.0, 5.0]], dtype=torch.float32)

    acceleration = route_control.target_speed_acceleration_command(
        speed_error,
        speed_gain,
        a_max,
        brake_max,
    )
    forward = route_control.normalized_forward_from_acceleration(
        acceleration,
        a_max,
        brake_max,
    )

    assert acceleration[0].tolist() == pytest.approx([2.5, -5.0, 0.0])
    assert forward[0].tolist() == pytest.approx([0.625, -1.0, 0.0])


def test_vehicle_role_override_precedence_type_then_family_then_default():
    resolver = resolve_vehicle_role_override
    assert resolver({'carlacola': 5.0}, SimpleNamespace(vehicle_type='carlacola', vehicle_family='carlacola'), 15.0) == pytest.approx(5.0)
    assert resolver({'carlacola': 5.0}, SimpleNamespace(vehicle_type='volkswagen_t2', vehicle_family='carlacola'), 15.0) == pytest.approx(5.0)
    assert resolver({'tesla': 6.0}, SimpleNamespace(vehicle_type='citroen_c3', vehicle_family='tesla'), 15.0) == pytest.approx(6.0)
    assert resolver({'volkswagen_t2': 4.5, 'carlacola': 5.0}, SimpleNamespace(vehicle_type='volkswagen_t2', vehicle_family='carlacola'), 15.0) == pytest.approx(4.5)


def test_target_speed_acceleration_cap_can_be_uncapped_without_changing_braking():
    route_control = importlib.import_module("cleanrl_mappo.core.route_control")
    speed_error = torch.tensor([[100.0, -10.0]], dtype=torch.float32)
    speed_gain = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    a_max = torch.tensor([[5.0881275, 5.6598694]], dtype=torch.float32)
    brake_max = torch.tensor([[6.0, 6.0]], dtype=torch.float32)
    capped = route_control.target_speed_acceleration_command(
        speed_error, speed_gain, a_max, brake_max, positive_accel_cap_mps2=2.5
    )
    uncapped = route_control.target_speed_acceleration_command(
        speed_error, speed_gain, a_max, brake_max, positive_accel_cap_mps2=None
    )
    assert capped[0, 0].item() == pytest.approx(2.5)
    assert uncapped[0, 0].item() == pytest.approx(5.0881275)
    assert capped[0, 1].item() == pytest.approx(uncapped[0, 1].item())


def test_unseen_role_target_speed_bounds_inherit_training_family():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    specs = [
        SimpleNamespace(vehicle_type="volkswagen_t2", vehicle_family="carlacola", speed_max=15.0),
        SimpleNamespace(vehicle_type="citroen_c3", vehicle_family="tesla", speed_max=15.0),
    ]
    config = SimpleNamespace(
        target_speed_min_mps=0.0,
        target_speed_max_overrides=lambda: {"carlacola": 5.0, "tesla": 6.0},
        agent_specs=lambda: specs,
    )
    _, target_max = eval_routeaware_cli._target_speed_bounds(
        config, torch.device("cpu"), torch.float32
    )
    assert target_max[0].tolist() == pytest.approx([5.0, 6.0])


def test_candidate_and_execution_role_target_speed_bounds_match():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    generator_module = importlib.import_module("cleanrl_mappo.core.candidate_generator_routeaware")
    specs = [
        SimpleNamespace(vehicle_type="volkswagen_t2", vehicle_family="carlacola", speed_max=15.0),
        SimpleNamespace(vehicle_type="citroen_c3", vehicle_family="tesla", speed_max=15.0),
    ]
    config = SimpleNamespace(
        target_speed_min_mps=0.0,
        target_speed_max_overrides=lambda: {"carlacola": 5.0, "tesla": 6.0},
        agent_specs=lambda: specs,
    )
    _, execution_max = eval_routeaware_cli._target_speed_bounds(
        config, torch.device("cpu"), torch.float32
    )
    generator = object.__new__(generator_module.RouteAwareCandidateGenerator)
    generator.target_speed_min_mps = 0.0
    generator.target_speed_mins = torch.zeros(2)
    generator.target_speed_maxes = execution_max.squeeze(0)
    candidate_max = generator._bounded_target_speeds_from_actions(
        torch.ones((1, 2, 1), dtype=torch.float32)
    )
    assert candidate_max[0, :, 0].tolist() == pytest.approx(execution_max[0].tolist())


def test_target_speed_launch_compensation_is_low_speed_floor_only():
    route_control = importlib.import_module("cleanrl_mappo.core.route_control")
    base = MAPPOConfig(
        target_speed_launch_compensation_enabled=False,
        low_speed_threshold=1.0,
    )
    current_speed = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    target_speed = torch.tensor([[6.0, 6.0]], dtype=torch.float32)
    raw = route_control.target_speed_control_diagnostics(
        base, current_speed, target_speed
    )
    enabled = dataclasses.replace(
        base,
        target_speed_launch_compensation_enabled=True,
    )
    compensated = route_control.target_speed_control_diagnostics(
        enabled, current_speed, target_speed
    )
    assert torch.allclose(raw["final_forward"], raw["raw_forward"])
    specs = base.agent_specs()
    assert compensated["final_forward"][0, 0].item() == pytest.approx(
        specs[0].launch_throttle_min
    )
    assert compensated["final_forward"][0, 1].item() == pytest.approx(
        specs[1].launch_throttle_min
    )
    assert torch.all(compensated["final_forward"] >= compensated["raw_forward"])

    cruising = route_control.target_speed_control_diagnostics(
        enabled, torch.tensor([[1.0, 2.0]]), target_speed
    )
    assert torch.allclose(cruising["final_forward"], cruising["raw_forward"])

    braking = route_control.target_speed_control_diagnostics(
        enabled, torch.tensor([[2.0, 2.0]]), torch.tensor([[0.0, 0.0]])
    )
    assert torch.all(braking["final_forward"] <= 0.0)
    assert torch.all(braking["launch_compensation_active"] == 0.0)


def test_target_speed_control_diagnostics_capped():
    route_control = importlib.import_module("cleanrl_mappo.core.route_control")
    specs = [
        SimpleNamespace(
            a_max=5.088,
            brake_max=6.0,
            speed_gain=1.0,
            launch_throttle_min=0.0,
        ),
        SimpleNamespace(
            a_max=5.660,
            brake_max=6.0,
            speed_gain=1.0,
            launch_throttle_min=0.0,
        ),
    ]
    config = SimpleNamespace(
        agent_specs=lambda: specs,
        target_speed_max_accel_mps2=2.5,
        target_speed_launch_compensation_enabled=False,
    )

    diagnostics = route_control.target_speed_control_diagnostics(
        config,
        torch.tensor([[3.0, 3.0]], dtype=torch.float32),
        torch.tensor([[100.0, 100.0]], dtype=torch.float32),
    )

    assert torch.all(diagnostics["acceleration_command_mps2"] <= 2.5)
    assert diagnostics["effective_positive_accel_limit_mps2"][0].tolist() == pytest.approx(
        [2.5, 2.5]
    )
    assert diagnostics["configured_positive_accel_cap_mps2"][0].tolist() == pytest.approx(
        [2.5, 2.5]
    )
    assert diagnostics["raw_forward"][0].tolist() == pytest.approx(
        [2.5 / 5.088, 2.5 / 5.660]
    )


def test_target_speed_control_diagnostics_uncapped():
    route_control = importlib.import_module("cleanrl_mappo.core.route_control")
    specs = [
        SimpleNamespace(
            a_max=5.088,
            brake_max=6.0,
            speed_gain=1.0,
            launch_throttle_min=0.0,
        ),
        SimpleNamespace(
            a_max=5.660,
            brake_max=6.0,
            speed_gain=1.0,
            launch_throttle_min=0.0,
        ),
    ]
    config = SimpleNamespace(
        agent_specs=lambda: specs,
        target_speed_max_accel_mps2=None,
        target_speed_launch_compensation_enabled=False,
    )

    diagnostics = route_control.target_speed_control_diagnostics(
        config,
        torch.tensor([[3.0, 3.0]], dtype=torch.float32),
        torch.tensor([[100.0, 100.0]], dtype=torch.float32),
    )

    expected_a_max = torch.tensor([[5.088, 5.660]], dtype=torch.float32)
    assert torch.allclose(
        diagnostics["effective_positive_accel_limit_mps2"], expected_a_max
    )
    assert torch.allclose(
        diagnostics["acceleration_command_mps2"], expected_a_max
    )
    assert torch.allclose(
        diagnostics["raw_forward"], torch.ones((1, 2), dtype=torch.float32)
    )
    assert torch.isnan(diagnostics["configured_positive_accel_cap_mps2"]).all()


def test_router_aware_joint_logprob_and_candidate_backend_gather():
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    center_logprob = torch.tensor([[-1.0, -2.0]])
    candidate_logprob = torch.tensor([[-0.5, -0.25]])
    enabled_config = MAPPOConfig(route_candidate_in_loop=True, beta_router_logprob=0.5)
    disabled_config = MAPPOConfig(route_candidate_in_loop=True, beta_router_logprob=0.0)
    legacy_config = MAPPOConfig(route_candidate_in_loop=False, beta_router_logprob=0.5)
    argmax_config = MAPPOConfig(
        route_candidate_in_loop=True,
        router_selection_mode="argmax_with_router_logprob",
        beta_router_logprob=0.5,
    )

    assert torch.allclose(
        train_routeaware_cli.compose_router_aware_logprob(enabled_config, center_logprob, candidate_logprob),
        torch.tensor([[-1.25, -2.125]]),
    )
    assert torch.allclose(
        train_routeaware_cli.compose_router_aware_logprob(disabled_config, center_logprob, candidate_logprob),
        center_logprob,
    )
    assert torch.allclose(
        train_routeaware_cli.compose_router_aware_logprob(legacy_config, center_logprob, candidate_logprob),
        center_logprob,
    )
    assert torch.allclose(
        train_routeaware_cli.compose_router_aware_logprob(argmax_config, center_logprob, candidate_logprob),
        center_logprob,
    )

    candidate_batch = SimpleNamespace(
        candidate_backend_actions=torch.tensor(
            [[[[0.0, -0.2], [0.0, 0.1], [0.0, 0.4]], [[0.0, -0.5], [0.0, 0.0], [0.0, 0.5]]]],
            dtype=torch.float32,
        )
    )
    fallback = torch.zeros((1, 2, 2), dtype=torch.float32)
    selected = train_routeaware_cli.gather_selected_candidate_backend_actions(
        candidate_batch,
        torch.tensor([[2, 0]], dtype=torch.long),
        fallback,
    )
    assert torch.allclose(
        selected,
        torch.tensor([[[0.0, 0.4], [0.0, -0.5]]], dtype=torch.float32),
    )


def test_route_only_stage1_residual_composes_route_base_without_selected_controls():
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    calibration_cli = importlib.import_module("cleanrl_mappo.cli.calibrate_route_score_thresholds")

    class _NoLosGenerator:
        def selected_controls(self, *args, **kwargs):
            raise AssertionError("route-only Stage1 should not re-track candidate waypoints")

    config = MAPPOConfig(
        route_control_mode="steer_residual",
        route_follower_execution_mode="route_only",
        route_candidate_in_loop=True,
        rl_steer_residual_span=0.1,
    )
    candidate_batch = SimpleNamespace(
        route_base_steers=torch.tensor([[0.2, -0.95]], dtype=torch.float32),
        candidate_backend_actions=torch.tensor(
            [[[[0.6, -0.5], [0.7, 0.0], [0.8, 1.0]], [[-0.6, -1.0], [-0.7, 0.0], [-0.8, 0.5]]]],
            dtype=torch.float32,
        ),
    )
    effective_actions = torch.tensor([[[0.4, -0.3], [-0.2, 0.5]]], dtype=torch.float32)
    center_backend_actions = torch.zeros((1, 2, 2), dtype=torch.float32)
    routing = SimpleNamespace(selected_candidate_idx=torch.tensor([[2, 0]], dtype=torch.long))

    selection = train_routeaware_cli.select_routeaware_controls(
        config,
        _NoLosGenerator(),
        torch.zeros((1, 2, 4), dtype=torch.float32),
        candidate_batch,
        routing,
        effective_actions=effective_actions,
        center_backend_actions=center_backend_actions,
    )
    debug = selection.execution_debug

    assert debug is not None
    assert torch.allclose(selection.selected_backend_actions, torch.tensor([[[0.8, 1.0], [-0.6, -1.0]]]))
    assert selection.env_controls[0, :, 0].tolist() == pytest.approx([0.4, -0.2])
    assert selection.env_controls[0, :, 1].tolist() == pytest.approx([0.3, -1.0])
    assert debug["selected_residual_forward"][0].tolist() == pytest.approx([0.8, -0.6])
    assert debug["final_forward"][0].tolist() == pytest.approx(debug["base_forward"][0].tolist())
    assert torch.all(debug["abs_final_minus_base_steer"] <= config.rl_steer_residual_span + 1e-6)
    assert eval_routeaware_cli.select_routeaware_controls is train_routeaware_cli.select_routeaware_controls
    assert calibration_cli.select_routeaware_controls is train_routeaware_cli.select_routeaware_controls


def test_target_speed_route_only_uses_selected_candidate_target_speed_for_forward():
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")

    class _CaptureGenerator:
        def __init__(self):
            self.forward_override = None

        def selected_controls(
            self,
            current_states,
            candidate_waypoints,
            chosen_indices,
            candidate_steers,
            *,
            planner_refs=None,
            forward_override=None,
        ):
            del current_states, candidate_waypoints, chosen_indices, candidate_steers, planner_refs
            self.forward_override = forward_override
            return torch.stack([forward_override, torch.full_like(forward_override, 0.25)], dim=-1)

    config = MAPPOConfig(
        route_control_mode="target_speed_route",
        route_follower_execution_mode="route_only",
        route_candidate_in_loop=True,
        target_speed_min_mps=0.0,
        tesla_target_speed_max_mps=8.0,
        carlacola_target_speed_max_mps=6.0,
    )
    generator = _CaptureGenerator()
    candidate_batch = SimpleNamespace(
        candidate_waypoints=torch.zeros((1, 2, 3, 4, 3), dtype=torch.float32),
        candidate_target_speeds=torch.tensor([[[0.0, 3.0, 6.0], [0.0, 4.0, 8.0]]], dtype=torch.float32),
        candidate_backend_actions=torch.tensor(
            [[[[-1.0, -0.2], [0.0, 0.0], [1.0, 0.2]], [[-1.0, -0.5], [0.0, 0.0], [1.0, 0.5]]]],
            dtype=torch.float32,
        ),
    )
    state_tensor = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]]], dtype=torch.float32)
    center_backend_actions = torch.zeros((1, 2, 2), dtype=torch.float32)
    effective_actions = torch.zeros((1, 2, 2), dtype=torch.float32)
    routing = SimpleNamespace(selected_candidate_idx=torch.tensor([[2, 0]], dtype=torch.long))

    selection = train_routeaware_cli.select_routeaware_controls(
        config,
        generator,
        state_tensor,
        candidate_batch,
        routing,
        effective_actions=effective_actions,
        center_backend_actions=center_backend_actions,
    )

    specs = config.agent_specs()
    expected_acceleration = [
        min(specs[0].speed_gain * 5.0, specs[0].a_max, 2.5),
        max(-specs[1].speed_gain, -specs[1].brake_max),
    ]
    expected_forward = [
        expected_acceleration[0] / specs[0].a_max,
        expected_acceleration[1] / specs[1].brake_max,
    ]
    assert generator.forward_override[0].tolist() == pytest.approx(expected_forward)
    assert selection.env_controls[0, :, 0].tolist() == pytest.approx(expected_forward)
    assert torch.allclose(
        selection.selected_backend_actions[0],
        torch.tensor([[1.0, 0.2], [-1.0, -0.5]], dtype=torch.float32),
    )


def test_evaluate_diagnostics_gathers_executed_candidate_target_speeds():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    config = MAPPOConfig(route_control_mode="target_speed_route")
    candidate_batch = SimpleNamespace(
        candidate_target_speeds=torch.tensor(
            [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
            dtype=torch.float32,
        )
    )
    execution_routing = SimpleNamespace(
        selected_candidate_idx=torch.tensor([[2, 0]], dtype=torch.long)
    )
    selected_backend_actions = torch.zeros((1, 2, 2), dtype=torch.float32)

    selected_targets = eval_routeaware_cli._selected_target_speeds_for_diagnostics(
        config,
        candidate_batch,
        execution_routing,
        selected_backend_actions,
    )

    assert selected_targets is not None
    assert selected_targets[0].tolist() == pytest.approx([3.0, 4.0])


def test_router_follow_loss_uses_squashed_mean_positive_advantages_and_alive_mask():
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    actor_mean = torch.tensor(
        [[[0.0, 0.0], [2.0, 0.0], [0.0, -2.0]]],
        dtype=torch.float32,
    )
    selected_backend_actions = torch.tensor(
        [[[0.2, -0.1], [0.9, 0.0], [0.5, -0.5]]],
        dtype=torch.float32,
    )
    normalized_advantages = torch.tensor([[1.5, -2.0, 3.0]], dtype=torch.float32)
    alive_mask = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)

    loss, positive_rate, active_ratio = train_routeaware_cli.compute_router_follow_loss(
        actor_mean,
        selected_backend_actions,
        normalized_advantages,
        alive_mask,
    )

    assert loss.item() == pytest.approx(0.2 ** 2 + 0.1 ** 2)
    assert positive_rate.item() == pytest.approx(0.5)
    assert active_ratio.item() == pytest.approx(0.5)

    zero_loss, zero_positive_rate, zero_active_ratio = train_routeaware_cli.compute_router_follow_loss(
        actor_mean,
        selected_backend_actions,
        torch.tensor([[-1.0, -2.0, 3.0]], dtype=torch.float32),
        alive_mask,
    )
    assert zero_loss.item() == pytest.approx(0.0)
    assert zero_positive_rate.item() == pytest.approx(0.0)
    assert zero_active_ratio.item() == pytest.approx(0.0)


def test_routeaware_metrics_header_and_diagnostics_include_residual_stage1_fields():
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    metrics_header = train_routeaware_cli.build_metrics_header(["car1", "car2"])
    assert "mean_residual_norm" in metrics_header
    assert "mean_abs_applied_minus_ba_steer" in metrics_header
    assert "max_abs_applied_minus_ba_steer" in metrics_header
    assert "mean_distance_to_ego" in metrics_header
    assert "min_distance_to_ego" in metrics_header
    assert "mean_reward_ego_proximity" in metrics_header
    assert "mean_reward_residual_norm_penalty" in metrics_header
    assert "mean_selected_candidate_logprob" in metrics_header
    assert "mean_router_selection_entropy" in metrics_header
    assert "route_actor_obs_enabled" in metrics_header
    assert "mean_route_ref_valid_rate" in metrics_header
    assert "mean_abs_route_yaw_error" in metrics_header
    assert "mean_selected_minus_center_steer" in metrics_header
    assert "mean_selected_minus_center_forward" in metrics_header
    assert "mean_abs_final_minus_base_steer" in metrics_header
    assert "max_abs_final_minus_base_steer" in metrics_header
    assert "mean_base_forward" in metrics_header
    assert "mean_final_steer" in metrics_header
    assert "mean_router_prob_selected" in metrics_header
    assert "router_follow_loss" in metrics_header
    assert "positive_advantage_rate" in metrics_header
    assert "router_follow_active_ratio" in metrics_header
    assert "brake_guard_trigger_rate" in metrics_header
    assert "edge_candidate_rate" in metrics_header
    assert "tesla_mean_selected_route_score" in metrics_header
    assert "tesla_mean_risk_route_score" in metrics_header
    assert "tesla_mean_speed_mps" in metrics_header
    assert "tesla_max_speed_mps" in metrics_header
    assert "carlacola_mean_safe_candidate_count" in metrics_header
    assert "carlacola_risk_route_margin" in metrics_header
    assert "carlacola_mean_speed_mps" in metrics_header
    assert "carlacola_max_speed_mps" in metrics_header

    stats = train_routeaware_cli._route_control_diagnostic_stats(
        [
            {
                "residual_norm": 0.05,
                "applied_minus_ba_control": {"steer": -0.04, "forward": 0.0},
                "distance_to_ego": 6.0,
                "residual_action": {"brake_guard_triggered": 1.0},
            },
            {
                "residual_norm": 0.10,
                "applied_minus_ba_control": {"steer": 0.08, "forward": -0.02},
                "distance_to_ego": 4.0,
                "residual_action": {"brake_guard_triggered": 0.0},
            },
        ],
        ["car1", "car2"],
        torch.tensor([1.0, 1.0]),
    )
    assert stats["mean_residual_norm"] == pytest.approx(0.075)
    assert stats["mean_abs_applied_minus_ba_steer"] == pytest.approx(0.06)
    assert stats["max_abs_applied_minus_ba_steer"] == pytest.approx(0.08)
    assert stats["mean_abs_applied_minus_ba_forward"] == pytest.approx(0.01)
    assert stats["max_abs_applied_minus_ba_forward"] == pytest.approx(0.02)
    assert stats["mean_distance_to_ego"] == pytest.approx(5.0)
    assert stats["min_distance_to_ego"] == pytest.approx(4.0)
    assert stats["brake_guard_trigger_rate"] == pytest.approx(0.5)


def test_behavior_agent_residual_control_clips_and_preserves_longitudinal_exclusivity():
    pytest.importorskip("carla")
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")

    applied, ba_control, residual, applied_minus_ba, residual_norm = (
        multi_env_module.MultiCarlaEnv._compose_behavior_agent_residual_control(
            SimpleNamespace(throttle=0.8, brake=0.0, steer=0.9),
            np.asarray([1.0, 1.0], dtype=np.float32),
            steer_residual_span=0.5,
            forward_residual_span=0.5,
            use_forward_residual=True,
        )
    )

    assert ba_control["forward"] == pytest.approx(0.8)
    assert residual["forward"] == pytest.approx(0.5)
    assert residual["steer"] == pytest.approx(0.5)
    assert applied["forward"] == pytest.approx(1.0)
    assert applied["steer"] == pytest.approx(1.0)
    assert applied["throttle"] == pytest.approx(1.0)
    assert applied["brake"] == pytest.approx(0.0)
    assert applied["throttle"] == 0.0 or applied["brake"] == 0.0
    assert applied_minus_ba["forward"] == pytest.approx(0.2)
    assert residual_norm == pytest.approx(math.hypot(0.2, 0.1))


def test_behavior_agent_speed_residual_does_not_override_strong_ba_braking():
    pytest.importorskip("carla")
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")

    applied, ba_control, residual, applied_minus_ba, residual_norm = (
        multi_env_module.MultiCarlaEnv._compose_behavior_agent_residual_control(
            SimpleNamespace(throttle=0.0, brake=0.6, steer=0.0),
            np.asarray([1.0, 0.0], dtype=np.float32),
            steer_residual_span=0.0,
            forward_residual_span=1.0,
            use_forward_residual=True,
        )
    )

    assert ba_control["forward"] == pytest.approx(-0.6)
    assert residual["forward"] == pytest.approx(0.0)
    assert residual["brake_guard_triggered"] == pytest.approx(1.0)
    assert applied["forward"] == pytest.approx(-0.6)
    assert applied["throttle"] == pytest.approx(0.0)
    assert applied["brake"] == pytest.approx(0.6)
    assert applied_minus_ba["forward"] == pytest.approx(0.0)
    assert residual_norm == pytest.approx(0.0)


def test_route_follower_target_speed_residual_is_in_mps():
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")

    target_speed, residual = multi_env_module.MultiCarlaEnv._route_follower_target_speed_from_action(
        {
            "route_follower_target_speed_mps": 2.5,
            "route_follower_target_speed_residual_span_mps": 1.0,
        },
        np.asarray([1.0, 0.0], dtype=np.float32),
    )
    assert target_speed == pytest.approx(3.5)
    assert residual == pytest.approx(1.0)

    target_speed, residual = multi_env_module.MultiCarlaEnv._route_follower_target_speed_from_action(
        {
            "route_follower_target_speed_mps": 0.5,
            "route_follower_target_speed_residual_span_mps": 1.0,
        },
        np.asarray([-1.0, 0.0], dtype=np.float32),
    )
    assert target_speed == pytest.approx(0.0)
    assert residual == pytest.approx(-0.5)


def test_train_routeaware_cli_parses_checkpoint_interval_updates(monkeypatch):
    train_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.train_routeaware")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_routeaware.py",
            "--checkpoint-interval-updates",
            "50",
        ],
    )

    config = train_routeaware_cli.parse_args()

    assert config.checkpoint_interval_updates == 50


def test_evaluate_routeaware_cli_parses_route_score_threshold_manifest(monkeypatch, tmp_path):
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    manifest_path = tmp_path / "route_score_thresholds.json"
    manifest_path.write_text(
        json.dumps({"tesla": -40.0, "carlacola": -60.0, "metadata": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_routeaware.py",
            "--route-score-threshold-manifest",
            str(manifest_path),
            "--router-launch-turn-penalty-weight",
            "8.0",
            "--router-anchor-deviation-penalty-weight",
            "4.0",
            "--router-anchor-deviation-launch-multiplier",
            "2.0",
            "--planner-steer-mode",
            "residual",
            "--planner-residual-steer-span",
            "0.2",
            "--planner-launch-steer-limit",
            "0.45",
            "--planner-launch-steer-limit-speed",
            "2.0",
            "--selected-steer-feedforward-weight",
            "0.7",
        ],
    )

    args = eval_routeaware_cli.parse_args()

    assert args.route_score_threshold_manifest == str(manifest_path)
    assert args.router_launch_turn_penalty_weight == pytest.approx(8.0)
    assert args.router_anchor_deviation_penalty_weight == pytest.approx(4.0)
    assert args.router_anchor_deviation_launch_multiplier == pytest.approx(2.0)
    assert args.planner_steer_mode == "residual"
    assert args.planner_residual_steer_span == pytest.approx(0.2)
    assert args.planner_launch_steer_limit == pytest.approx(0.45)
    assert args.planner_launch_steer_limit_speed == pytest.approx(2.0)
    assert args.selected_steer_feedforward_weight == pytest.approx(0.7)


def test_evaluate_routeaware_cli_parses_route_feasibility_args(monkeypatch):
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_routeaware.py",
            "--route-score-gate-enabled",
            "--route-feasibility-filter-enabled",
            "--route-feasibility-max-lateral-error-tesla",
            "1.75",
            "--route-feasibility-max-lateral-error-carlacola",
            "2.75",
            "--route-feasibility-endpoint-heading-error",
            "1.1",
            "--route-feasibility-max-heading-error",
            "1.6",
            "--route-feasibility-min-progress",
            "-0.3",
            "--no-route-invalid-ref-center-fallback",
            "--route-center-deviation-penalty-weight",
            "0.25",
            "--force-eval-tesla-target-speed-mps",
            "3.0",
            "--force-eval-center-candidate",
        ],
    )

    args = eval_routeaware_cli.parse_args()

    assert args.route_score_gate_enabled is True
    assert args.route_feasibility_filter_enabled is True
    assert args.route_feasibility_max_lateral_error_tesla == pytest.approx(1.75)
    assert args.route_feasibility_max_lateral_error_carlacola == pytest.approx(2.75)
    assert args.route_feasibility_endpoint_heading_error == pytest.approx(1.1)
    assert args.route_feasibility_max_heading_error == pytest.approx(1.6)
    assert args.route_feasibility_min_progress == pytest.approx(-0.3)
    assert args.route_invalid_ref_center_fallback is False
    assert args.route_center_deviation_penalty_weight == pytest.approx(0.25)
    assert args.force_eval_tesla_target_speed_mps == pytest.approx(3.0)
    assert args.force_eval_center_candidate is True


def test_evaluate_routeaware_cli_parses_per_agent_vehicle_blueprints(monkeypatch):
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_routeaware.py",
            "--evaluation-agent-blueprint",
            "car2=vehicle.volkswagen.t2",
            "--evaluation-agent-blueprint",
            "car3=vehicle.citroen.c3",
        ],
    )

    args = eval_routeaware_cli.parse_args()

    assert args.evaluation_agent_blueprint == [
        ("car2", "vehicle.volkswagen.t2"),
        ("car3", "vehicle.citroen.c3"),
    ]


def test_evaluate_routeaware_cli_parses_os_rs_protocol(monkeypatch):
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_routeaware.py",
            "--evaluation-policy",
            "random_strategy",
            "--evaluation-max-episode-steps",
            "100",
            "--random-strategy-seed",
            "7",
        ],
    )

    args = eval_routeaware_cli.parse_args()

    assert args.evaluation_policy == "random_strategy"
    assert args.evaluation_max_episode_steps == 100
    assert args.random_strategy_seed == 7


def test_random_strategy_actions_are_bounded_and_resume_stable():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")

    first = eval_routeaware_cli.random_strategy_action(1, 9, 17, "car2")
    resumed = eval_routeaware_cli.random_strategy_action(1, 9, 17, "car2")
    other_step = eval_routeaware_cli.random_strategy_action(1, 9, 18, "car2")
    other_agent = eval_routeaware_cli.random_strategy_action(1, 9, 17, "car3")

    assert first.dtype == np.float32
    assert np.all(first >= -1.0)
    assert np.all(first <= 1.0)
    assert first[0] > 0.0
    action_templates = np.asarray(
        eval_routeaware_cli.AMACOLLISION_RANDOM_STRATEGY_ACTIONS,
        dtype=np.float32,
    )
    assert any(np.array_equal(first, template) for template in action_templates)
    assert np.array_equal(first, resumed)
    assert not np.array_equal(first, other_step)
    assert not np.array_equal(first, other_agent)

    sampled_actions = {
        tuple(eval_routeaware_cli.random_strategy_action(1, 0, step, "car2"))
        for step in range(1_000)
    }
    expected_actions = {tuple(template) for template in action_templates}
    assert sampled_actions == expected_actions
    assert all(forward > 0.0 for forward, _ in sampled_actions)


def test_legacy_backend_configures_os_and_rs_without_changing_controlled_metadata():
    raw_env = _FakeSceneConfiguredEnv(max_steps=100)
    backend = LegacyMACADBackend(config=MAPPOConfig(), raw_env=raw_env)
    controlled_before = backend.scene_metadata().controlled_agents
    assert controlled_before == ("car1", "car2")

    backend.configure_evaluation_policy(
        "optimal_strategy",
        ego_agent_id="ego",
        controlled_agents=controlled_before,
    )

    for agent_id in controlled_before:
        actor = raw_env.configs["actors"][agent_id]
        # OS is driven by the evaluator's external AMACollision BasicAgent;
        # leaving auto_control disabled makes the generated action reach CARLA.
        assert actor["auto_control"] is False
        assert actor["route_follower_control"] is False
        assert actor["frame_skip"] is False
    assert backend.scene_metadata().controlled_agents == controlled_before

    backend.configure_evaluation_policy(
        "random_strategy",
        ego_agent_id="ego",
        controlled_agents=controlled_before,
    )
    for agent_id in controlled_before:
        actor = raw_env.configs["actors"][agent_id]
        assert actor["auto_control"] is False
        assert actor["route_follower_control"] is False
        assert actor["frame_skip"] is False


def test_optimal_strategy_control_conversion_matches_amacollision():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")

    control = SimpleNamespace(
        hand_brake=False,
        reverse=False,
        throttle=0.7,
        brake=0.1,
        steer=-0.25,
    )
    np.testing.assert_allclose(
        eval_routeaware_cli.vehicle_control_to_action(control),
        np.asarray([0.6, -0.25], dtype=np.float32),
    )

    reverse_control = SimpleNamespace(
        hand_brake=False,
        reverse=True,
        throttle=0.2,
        brake=0.4,
        steer=0.1,
    )
    np.testing.assert_allclose(
        eval_routeaware_cli.vehicle_control_to_action(reverse_control),
        np.asarray([0.2, 0.1], dtype=np.float32),
    )


def test_optimal_strategy_speed_limits_match_policy_role_limits():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    config = MAPPOConfig()

    target_speeds_kmh = eval_routeaware_cli._optimal_strategy_target_speeds_kmh(config)

    assert target_speeds_kmh == pytest.approx(
        {
            "car2": config.carlacola_target_speed_max_mps * 3.6,
            "car3": config.tesla_target_speed_max_mps * 3.6,
        }
    )
    assert target_speeds_kmh == pytest.approx({"car2": 18.0, "car3": 21.6})


def test_optimal_strategy_builds_basic_agents_with_role_speed_limits(monkeypatch):
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    basic_agent_module = importlib.import_module(
        "cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.basic_agent"
    )

    class FakeLocation:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x, self.y, self.z = x, y, z

    class FakeBasicAgent:
        def __init__(self, actor, target_speed):
            self.actor = actor
            self.target_speed = target_speed
            self.destination = None

        def set_destination(self, destination):
            self.destination = destination

    monkeypatch.setattr(basic_agent_module, "BasicAgent", FakeBasicAgent)
    raw_env = SimpleNamespace(
        _actors={
            "car2": SimpleNamespace(get_location=lambda: FakeLocation()),
            "car3": SimpleNamespace(get_location=lambda: FakeLocation()),
        },
        _end_pos={
            "car2": [1.0, 2.0, 0.5],
            "car3": [3.0, 4.0, 0.5],
        },
    )

    agents = eval_routeaware_cli._build_optimal_strategy_agents(
        raw_env,
        ["car2", "car3"],
        {"car2": 18.0, "car3": 21.6},
    )

    assert agents["car2"].target_speed == pytest.approx(18.0)
    assert agents["car3"].target_speed == pytest.approx(21.6)


def test_optimal_strategy_endpoint_is_not_extended():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")

    class FakeLocation:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x, self.y, self.z = x, y, z

    actor = SimpleNamespace(get_location=lambda: FakeLocation())
    endpoint = [12.5, -3.0, 0.13]
    destination = eval_routeaware_cli._endpoint_location(actor, endpoint)

    assert (destination.x, destination.y, destination.z) == tuple(endpoint)


def test_evaluate_routeaware_rejects_duplicate_or_unknown_vehicle_overrides():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    config = MAPPOConfig()

    with pytest.raises(ValueError, match="duplicate"):
        eval_routeaware_cli.normalize_evaluation_agent_blueprints(
            [
                ("car2", "vehicle.volkswagen.t2"),
                ("car2", "vehicle.citroen.c3"),
            ]
        )
    with pytest.raises(ValueError, match="unknown or uncontrolled"):
        eval_routeaware_cli._resolve_evaluation_vehicle_blueprints(
            config,
            None,
            [("car99", "vehicle.volkswagen.t2")],
        )
    with pytest.raises(ValueError, match="cannot be used together"):
        eval_routeaware_cli._resolve_evaluation_vehicle_blueprints(
            config,
            "vehicle.audi.tt",
            [("car2", "vehicle.volkswagen.t2")],
        )


def test_evaluate_routeaware_requires_exact_vehicle_manifest_coverage(tmp_path):
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    manifest_path = tmp_path / "vehicle_dynamics_manifest_v3.json"
    manifest_path.write_text(
        json.dumps(
            {
                "vehicles": {
                    "vehicle.volkswagen.t2": {},
                    "vehicle.citroen.c3": {},
                }
            }
        ),
        encoding="utf-8",
    )
    requested = {
        "car2": "vehicle.volkswagen.t2",
        "car3": "vehicle.citroen.c3",
    }

    digest = eval_routeaware_cli._require_vehicle_manifest_coverage(
        str(manifest_path),
        requested,
        label="test manifest",
    )

    assert len(digest) == 64
    with pytest.raises(ValueError, match="fallback is forbidden"):
        eval_routeaware_cli._require_vehicle_manifest_coverage(
            str(manifest_path),
            {"car2": "vehicle.audi.tt"},
            label="test manifest",
        )


def test_legacy_backend_per_agent_vehicle_override_precedes_global_pool(tmp_path):
    raw_env = _FakeSceneConfiguredEnv()
    dynamics_manifest = tmp_path / "vehicle_dynamics.json"
    dynamics_manifest.write_text(
        json.dumps(
            {
                "vehicles": {
                    "vehicle.audi.tt": {
                        "vehicle_type": "tesla",
                        "physical": {
                            "wheelbase": 2.5,
                            "delta_max": 0.5,
                            "a_max": 3.0,
                            "brake_max": 6.0,
                            "speed_max_operating": 12.0,
                            "launch_throttle_min": 0.0,
                        },
                        "control_heuristics": {
                            "speed_gain": 1.0,
                            "target_gain": 1.0,
                            "lookahead_base": 2.0,
                            "lookahead_gain": 1.0,
                        },
                    },
                    "vehicle.volkswagen.t2": {
                        "vehicle_type": "carlacola",
                        "physical": {
                            "wheelbase": 2.8,
                            "delta_max": 0.4,
                            "a_max": 2.1,
                            "brake_max": 5.0,
                            "speed_max_operating": 10.0,
                            "launch_throttle_min": 0.0,
                        },
                        "control_heuristics": {
                            "speed_gain": 0.8,
                            "target_gain": 0.9,
                            "lookahead_base": 2.5,
                            "lookahead_gain": 1.2,
                        },
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    config = MAPPOConfig(
        training_vehicle_blueprints=["vehicle.audi.tt"],
        vehicle_dynamics_source="carla_calibrated",
        vehicle_dynamics_manifest=str(dynamics_manifest),
    )
    setattr(
        config,
        "_evaluation_vehicle_blueprints_by_agent",
        {"car2": "vehicle.volkswagen.t2"},
    )

    backend = LegacyMACADBackend(config=config, raw_env=raw_env)

    actors = raw_env.configs["actors"]
    assert actors["car1"]["vehicle_blueprint_pool"] == ["vehicle.audi.tt"]
    assert actors["car2"]["vehicle_blueprint_pool"] == ["vehicle.volkswagen.t2"]
    assert actors["car2"]["active_vehicle_blueprint"] == "vehicle.volkswagen.t2"
    specs = {spec.agent_id: spec for spec in backend.scene_metadata().agent_specs}
    assert specs["car2"].blueprint == "vehicle.volkswagen.t2"
    assert specs["car2"].a_max == pytest.approx(2.1)
    assert "vehicle_blueprint_pool" not in actors["car3"]
    assert "vehicle_blueprint_pool" not in actors["ego"]


def test_force_eval_center_candidate_changes_only_execution_index():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    routing_type = importlib.import_module(
        "cleanrl_mappo.core.dynamics_router_routeaware"
    ).RouteAwareDynamicsBatchResult
    field_values = {}
    for field in dataclasses.fields(routing_type):
        field_values[field.name] = None
    field_values.update(
        selected_candidate_idx=torch.tensor([[0, 4]], dtype=torch.long),
        center_deviation=torch.tensor(
            [[[0.4, 0.2, 0.0, 0.3, 0.5], [0.8, 0.1, 0.3, 0.4, 0.6]]],
            dtype=torch.float32,
        ),
    )
    routing = routing_type(**field_values)

    execution_routing = eval_routeaware_cli._routing_for_evaluation_execution(
        routing,
        True,
    )

    assert execution_routing is not routing
    assert torch.equal(routing.selected_candidate_idx, torch.tensor([[0, 4]]))
    assert torch.equal(execution_routing.selected_candidate_idx, torch.tensor([[2, 1]]))
    assert execution_routing.center_deviation is routing.center_deviation


def test_force_eval_tesla_target_speed_only_overrides_tesla_forward():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    route_control = importlib.import_module("cleanrl_mappo.core.route_control")
    config = MAPPOConfig(route_control_mode="target_speed_route")
    specs = list(config.agent_specs())
    tesla_index = next(
        index for index, spec in enumerate(specs) if spec.vehicle_type == "tesla"
    )
    non_tesla_index = next(index for index in range(len(specs)) if index != tesla_index)
    state_tensor = torch.zeros((1, len(specs), 4), dtype=torch.float32)
    state_tensor[..., 3] = torch.tensor([[1.0, 1.5]], dtype=torch.float32)
    controls = torch.tensor(
        [[[-0.4, 0.2], [-0.6, -0.3]]],
        dtype=torch.float32,
    )

    overridden = eval_routeaware_cli._force_eval_tesla_target_speed(
        config,
        state_tensor,
        controls,
        3.0,
    )
    expected_forward = route_control.target_speed_normalized_forward(
        config,
        state_tensor[..., 3],
        torch.full_like(state_tensor[..., 3], 3.0),
    )

    assert torch.allclose(overridden[0, non_tesla_index], controls[0, non_tesla_index])
    assert overridden[0, tesla_index, 0].item() == pytest.approx(
        expected_forward[0, tesla_index].item()
    )
    assert overridden[0, tesla_index, 1].item() == pytest.approx(
        controls[0, tesla_index, 1].item()
    )
    assert torch.allclose(controls, torch.tensor([[[-0.4, 0.2], [-0.6, -0.3]]]))


def test_calibrate_route_score_thresholds_cli_parses_launch_turn_penalty(monkeypatch):
    calibrate_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.calibrate_route_score_thresholds")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibrate_route_score_thresholds.py",
            "--router-launch-turn-penalty-weight",
            "8.0",
            "--router-anchor-deviation-penalty-weight",
            "4.0",
            "--router-anchor-deviation-launch-multiplier",
            "2.0",
            "--planner-steer-mode",
            "residual",
            "--planner-residual-steer-span",
            "0.2",
            "--planner-launch-steer-limit",
            "0.45",
            "--planner-launch-steer-limit-speed",
            "2.0",
            "--selected-steer-feedforward-weight",
            "0.7",
        ],
    )

    args = calibrate_routeaware_cli.parse_args()

    assert args.router_launch_turn_penalty_weight == pytest.approx(8.0)
    assert args.router_anchor_deviation_penalty_weight == pytest.approx(4.0)
    assert args.router_anchor_deviation_launch_multiplier == pytest.approx(2.0)
    assert args.planner_steer_mode == "residual"
    assert args.planner_residual_steer_span == pytest.approx(0.2)
    assert args.planner_launch_steer_limit == pytest.approx(0.45)
    assert args.planner_launch_steer_limit_speed == pytest.approx(2.0)
    assert args.selected_steer_feedforward_weight == pytest.approx(0.7)


def test_config_rejects_popart_with_clipped_value_loss():
    with pytest.raises(ValueError, match="clip_vloss must be disabled"):
        MAPPOConfig(popart_enabled=True, clip_vloss=True)


def test_config_validates_planner_residual_steering_options():
    config = MAPPOConfig(
        planner_anchor_mix=1.0,
        planner_steer_mode="RESIDUAL",
        planner_residual_steer_span=0.2,
        planner_launch_steer_limit=0.45,
        planner_launch_steer_limit_speed=2.0,
        selected_steer_feedforward_weight=0.7,
        router_anchor_deviation_penalty_weight=4.0,
        router_anchor_deviation_launch_multiplier=2.0,
    )

    assert config.planner_steer_mode == "residual"
    assert config.planner_residual_steer_span == pytest.approx(0.2)
    assert config.planner_launch_steer_limit == pytest.approx(0.45)
    assert config.planner_launch_steer_limit_speed == pytest.approx(2.0)
    assert config.selected_steer_feedforward_weight == pytest.approx(0.7)
    assert config.router_anchor_deviation_penalty_weight == pytest.approx(4.0)
    assert config.router_anchor_deviation_launch_multiplier == pytest.approx(2.0)
    with pytest.raises(ValueError, match="planner_steer_mode"):
        MAPPOConfig(planner_steer_mode="hard_switch")
    with pytest.raises(ValueError, match="planner_anchor_mix"):
        MAPPOConfig(planner_anchor_mix=0.7, planner_steer_mode="residual")
    with pytest.raises(ValueError, match="planner_residual_steer_span"):
        MAPPOConfig(planner_residual_steer_span=-0.1)
    with pytest.raises(ValueError, match="planner_launch_steer_limit"):
        MAPPOConfig(planner_launch_steer_limit=1.1)
    with pytest.raises(ValueError, match="planner_launch_steer_limit_speed"):
        MAPPOConfig(planner_launch_steer_limit_speed=-0.1)
    with pytest.raises(ValueError, match="selected_steer_feedforward_weight"):
        MAPPOConfig(selected_steer_feedforward_weight=-0.1)
    with pytest.raises(ValueError, match="selected_steer_feedforward_weight"):
        MAPPOConfig(selected_steer_feedforward_weight=1.1)
    with pytest.raises(ValueError, match="router_anchor_deviation_penalty_weight"):
        MAPPOConfig(router_anchor_deviation_penalty_weight=-0.1)
    with pytest.raises(ValueError, match="router_anchor_deviation_launch_multiplier"):
        MAPPOConfig(router_anchor_deviation_launch_multiplier=-0.1)


def test_config_validates_route_follower_residual_options():
    config = MAPPOConfig(
        route_control_mode="STEER_RESIDUAL",
        route_follower_target_speed=3.2,
        tesla_route_follower_target_speed=3.0,
        carlacola_route_follower_target_speed=2.5,
        route_follower_speed_kp=0.4,
        route_follower_max_throttle=0.5,
        route_follower_max_brake=0.25,
        rl_steer_residual_span=0.1,
        rl_speed_residual_span=0.15,
        route_tracking_min_lookahead=3.0,
        route_tracking_speed_lookahead_gain=1.2,
        route_tracking_fallback_to_planner=False,
        route_follower_brake_guard_enabled=False,
        route_follower_brake_guard_threshold=0.3,
        route_follower_execution_mode="ROUTE_ONLY",
        behavior_agent_behavior="NORMAL",
        lambda_router_follow=0.05,
    )

    assert config.route_control_mode == "steer_residual"
    assert config.route_follower_target_speed == pytest.approx(3.2)
    speed_overrides = config.route_follower_target_speed_overrides()
    assert speed_overrides["tesla"] == pytest.approx(3.0)
    assert speed_overrides["carlacola"] == pytest.approx(2.5)
    assert config.route_follower_speed_kp == pytest.approx(0.4)
    assert config.route_follower_max_throttle == pytest.approx(0.5)
    assert config.route_follower_max_brake == pytest.approx(0.25)
    assert config.rl_steer_residual_span == pytest.approx(0.1)
    assert config.rl_speed_residual_span == pytest.approx(0.15)
    assert config.route_tracking_min_lookahead == pytest.approx(3.0)
    assert config.route_tracking_speed_lookahead_gain == pytest.approx(1.2)
    assert config.route_tracking_fallback_to_planner is False
    assert config.route_follower_brake_guard_enabled is False
    assert config.route_follower_brake_guard_threshold == pytest.approx(0.3)
    assert config.route_follower_execution_mode == "route_only"
    assert config.behavior_agent_behavior == "normal"
    assert config.lambda_router_follow == pytest.approx(0.05)
    direct_config = MAPPOConfig(
        route_control_mode="POLICY_DIRECT_ROUTE",
        route_follower_execution_mode="ROUTE_ONLY",
    )
    assert direct_config.route_control_mode == "policy_direct_route"
    assert direct_config.route_follower_execution_mode == "route_only"
    target_speed_config = MAPPOConfig(
        route_control_mode="TARGET_SPEED_ROUTE",
        route_follower_execution_mode="ROUTE_ONLY",
        target_speed_min_mps=0.5,
        tesla_target_speed_max_mps=8.5,
        carlacola_target_speed_max_mps=6.5,
    )
    assert target_speed_config.route_control_mode == "target_speed_route"
    assert target_speed_config.route_follower_execution_mode == "route_only"
    assert target_speed_config.target_speed_min_mps == pytest.approx(0.5)
    assert target_speed_config.target_speed_max_overrides()["tesla"] == pytest.approx(8.5)
    assert target_speed_config.target_speed_max_overrides()["carlacola"] == pytest.approx(6.5)
    router_config = MAPPOConfig(
        route_candidate_in_loop=True,
        router_selection_mode="ARGMAX_WITH_ROUTER_LOGPROB",
        router_selection_temperature=0.7,
        beta_router_logprob=0.3,
    )
    assert router_config.route_candidate_in_loop is True
    assert router_config.router_selection_mode == "argmax_with_router_logprob"
    assert router_config.router_selection_temperature == pytest.approx(0.7)
    assert router_config.beta_router_logprob == pytest.approx(0.3)
    with pytest.raises(ValueError, match="route_control_mode"):
        MAPPOConfig(route_control_mode="takeover")
    with pytest.raises(ValueError, match="route_follower_target_speed"):
        MAPPOConfig(route_follower_target_speed=0.0)
    with pytest.raises(ValueError, match="tesla_route_follower_target_speed"):
        MAPPOConfig(tesla_route_follower_target_speed=-0.1)
    with pytest.raises(ValueError, match="route_follower_speed_kp"):
        MAPPOConfig(route_follower_speed_kp=-0.1)
    with pytest.raises(ValueError, match="route_follower_max_throttle"):
        MAPPOConfig(route_follower_max_throttle=1.1)
    with pytest.raises(ValueError, match="route_follower_max_brake"):
        MAPPOConfig(route_follower_max_brake=1.1)
    with pytest.raises(ValueError, match="rl_steer_residual_span"):
        MAPPOConfig(rl_steer_residual_span=-0.1)
    with pytest.raises(ValueError, match="rl_speed_residual_span"):
        MAPPOConfig(rl_speed_residual_span=-0.1)
    assert (
        MAPPOConfig(route_control_mode="speed_steer_residual", rl_speed_residual_span=1.0)
        .rl_speed_residual_span
        == pytest.approx(1.0)
    )
    with pytest.raises(ValueError, match="route_tracking_min_lookahead"):
        MAPPOConfig(route_tracking_min_lookahead=-0.1)
    with pytest.raises(ValueError, match="route_tracking_speed_lookahead_gain"):
        MAPPOConfig(route_tracking_speed_lookahead_gain=-0.1)
    with pytest.raises(ValueError, match="router_selection_mode"):
        MAPPOConfig(router_selection_mode="gumbel")
    with pytest.raises(ValueError, match="router_selection_temperature"):
        MAPPOConfig(router_selection_temperature=0.0)
    with pytest.raises(ValueError, match="beta_router_logprob"):
        MAPPOConfig(beta_router_logprob=-0.1)
    with pytest.raises(ValueError, match="lambda_router_follow"):
        MAPPOConfig(lambda_router_follow=-0.1)
    with pytest.raises(ValueError, match="route_follower_brake_guard_threshold"):
        MAPPOConfig(route_follower_brake_guard_threshold=-0.1)
    with pytest.raises(ValueError, match="route_follower_execution_mode"):
        MAPPOConfig(route_follower_execution_mode="hybrid_driver")
    with pytest.raises(ValueError, match="target_speed_min_mps"):
        MAPPOConfig(target_speed_min_mps=-0.1)
    with pytest.raises(ValueError, match="tesla_target_speed_max_mps"):
        MAPPOConfig(tesla_target_speed_max_mps=0.0)
    with pytest.raises(ValueError, match="carlacola_target_speed_max_mps"):
        MAPPOConfig(carlacola_target_speed_max_mps=0.0)
    with pytest.raises(ValueError, match="route_follower_execution_mode"):
        MAPPOConfig(route_control_mode="target_speed_route", route_follower_execution_mode="behavior_residual")
    with pytest.raises(ValueError, match="behavior_agent_behavior"):
        MAPPOConfig(behavior_agent_behavior="sleepy")


def test_train_cli_infers_original_run_dir_from_resume_checkpoint(monkeypatch, tmp_path):
    train_cli = importlib.import_module("cleanrl_mappo.cli.train")
    checkpoint_path = tmp_path / "prior_logs" / "resume_run" / "checkpoints" / "latest.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(b"pt")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--resume",
            str(checkpoint_path),
        ],
    )

    config = train_cli.parse_args()

    assert config.resume == str(checkpoint_path)
    assert config.run_name == "resume_run"
    assert config.log_dir == str(checkpoint_path.parent.parent.parent)


def test_train_wrapper_keeps_explicit_cli_args_unchanged():
    train_wrapper = importlib.import_module("scripts.train_mappo")
    argv = ["train_mappo.py", "--env-id", "Town03Roundabout2NPC_measure_continuous-v0", "--seed", "3"]
    assert train_wrapper.build_script_argv(argv) == argv


def test_train_wrapper_defers_run_name_generation_when_resume_requested(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo")
    monkeypatch.setattr(train_wrapper, "SCRIPT_SCENE_KEY", "intersection2npc")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_shared")
    monkeypatch.setattr(
        train_wrapper,
        "SCRIPT_TRAIN_OVERRIDES",
        {
            "total_timesteps": 12345,
            "rollout_length": 64,
            "num_envs": 1,
            "learning_rate": 1e-4,
            "seed": 7,
            "cuda": False,
            "max_episode_steps": 256,
            "num_candidates": 6,
            "candidate_horizon": 18,
            "log_dir": "logs/cleanrl_mappo",
            "checkpoint_dir": "checkpoints/cleanrl_mappo",
            "resume": "/tmp/original_run/checkpoints/latest.pt",
            "run_name": None,
        },
    )
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = train_wrapper.build_script_argv(["train_mappo.py"])

    assert argv[:3] == [
        "train_mappo.py",
        "--env-id",
        "Town03I4C2_measure_continuous-v0",
    ]
    assert "--run-name" not in argv
    assert "--npc-reward-version" in argv and "advrs_shared" in argv
    assert "--resume" in argv and "/tmp/original_run/checkpoints/latest.pt" in argv


def test_check_3090_env_renders_relative_resume_command(tmp_path):
    repo_root = tmp_path / "repo"
    checkpoint_path = repo_root / "logs" / "cleanrl_mappo" / "run" / "checkpoints" / "latest.pt"
    checkpoint_path.parent.mkdir(parents=True)
    command = check_3090_env_cli.render_resume_command(
        repo_root=repo_root,
        checkpoint_path=checkpoint_path,
        env_id="Town03I3C2_measure_continuous-v0",
        npc_reward_version="advrs_hybrid",
        total_timesteps=200000,
    )

    assert "logs/cleanrl_mappo/run/checkpoints/latest.pt" in command
    assert "--env-id Town03I3C2_measure_continuous-v0" in command
    assert "--npc-reward-version advrs_hybrid" in command
    assert "--cuda" in command


def test_check_3090_env_inspects_checkpoint_metadata(tmp_path):
    checkpoint_path = tmp_path / "latest.pt"
    torch.save(
        {
            "global_step": 80384,
            "global_step_unit": "env_steps",
            "config": {
                "env_id": "Town03I3C2_measure_continuous-v0",
                "npc_reward_version": "advrs_hybrid",
                "image_encoder_variant": "resnet18_frozen",
                "frame_stack": 3,
                "run_name": "demo_run",
            },
        },
        checkpoint_path,
    )

    summary = check_3090_env_cli.inspect_checkpoint(checkpoint_path)

    assert summary["exists"] is True
    assert summary["global_step"] == 80384
    assert summary["global_step_unit"] == "env_steps"
    assert summary["env_id"] == "Town03I3C2_measure_continuous-v0"
    assert summary["npc_reward_version"] == "advrs_hybrid"
    assert summary["image_encoder_variant"] == "resnet18_frozen"
    assert summary["frame_stack"] == 3
    assert summary["run_name"] == "demo_run"


def test_validate_server_run_passes_for_matching_resnet_artifacts(tmp_path):
    repo_root = tmp_path / "repo"
    run_dir = repo_root / "logs" / "cleanrl_mappo" / "tjunction2npc_advrs_hybrid_resnet18_frozen_fs3_mappo_20260413_000000"
    checkpoint_path = run_dir / "checkpoints" / "latest.pt"
    checkpoint_path.parent.mkdir(parents=True)
    config = {
        "env_id": "Town03I3C2_measure_continuous-v0",
        "npc_reward_version": "advrs_hybrid",
        "image_encoder_variant": "resnet18_frozen",
        "frame_stack": 3,
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    torch.save(
        {
            "global_step": 2048,
            "global_step_unit": "env_steps",
            "config": dict(config),
        },
        checkpoint_path,
    )

    exit_code = validate_server_run_cli.run_validation(
        validate_server_run_cli.parse_args(["--repo-root", str(repo_root)])
    )

    assert exit_code == 0


def test_validate_server_run_rejects_legacy_scratch_checkpoint(tmp_path):
    repo_root = tmp_path / "repo"
    run_dir = repo_root / "logs" / "cleanrl_mappo" / "tjunction2npc_advrs_hybrid_resnet18_frozen_fs3_mappo_20260413_000000"
    checkpoint_path = run_dir / "checkpoints" / "latest.pt"
    checkpoint_path.parent.mkdir(parents=True)
    config = {
        "env_id": "Town03I3C2_measure_continuous-v0",
        "npc_reward_version": "advrs_hybrid",
        "image_encoder_variant": "scratch_cnn",
        "frame_stack": 1,
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    torch.save(
        {
            "global_step": 2048,
            "global_step_unit": "env_steps",
            "config": dict(config),
        },
        checkpoint_path,
    )

    exit_code = validate_server_run_cli.run_validation(
        validate_server_run_cli.parse_args(["--repo-root", str(repo_root)])
    )

    assert exit_code == 1


def test_train_wrapper_auto_run_name_includes_reward_version(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo")
    monkeypatch.setattr(train_wrapper, "SCRIPT_SCENE_KEY", "intersection2npc")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_shared")
    monkeypatch.setattr(train_wrapper, "SCRIPT_IMAGE_ENCODER_VARIANT", "scratch_cnn")
    monkeypatch.setattr(train_wrapper, "SCRIPT_FRAMESTACK", 3)
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_PROFILE_KEY", "baseline_verify")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {"resume": None})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = train_wrapper.build_script_argv(["train_mappo.py"])

    run_name = argv[argv.index("--run-name") + 1]
    assert "intersection2npc_advrs_shared_scratch_cnn_fs3_mappo_" in run_name


def test_train_wrapper_defaults_to_continuous_popart_stable_profile(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_hybrid_localff")
    monkeypatch.setattr(train_wrapper, "SCRIPT_IMAGE_ENCODER_VARIANT", "resnet18_frozen")
    monkeypatch.setattr(train_wrapper, "SCRIPT_FRAMESTACK", 3)
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {"resume": None})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])

    assert train_wrapper.SCRIPT_TRAIN_PROFILE_KEY == "continuous_popart_stable"
    assert train_wrapper.SCRIPT_SCENE_KEY == "intersection2npc"
    argv = train_wrapper.build_script_argv(["train_mappo.py"])

    assert argv[argv.index("--env-id") + 1] == "Town03I4C2_measure_continuous-v0"
    assert "--total-timesteps" in argv
    assert argv[argv.index("--total-timesteps") + 1] == "2000000"
    assert argv[argv.index("--rollout-length") + 1] == "512"
    assert argv[argv.index("--minibatch-size") + 1] == "64"
    assert "--popart-enabled" in argv
    assert "--no-clip-vloss" in argv
    assert "--no-router-resample" in argv
    assert argv[argv.index("--actor-init-logstd") + 1] == "-0.5"
    assert argv[argv.index("--carlacola-base-target-speed") + 1] == "8.0"
    assert argv[argv.index("--tesla-base-target-speed") + 1] == "4.0"
    assert argv[argv.index("--low-speed-threshold") + 1] == "2.0"
    assert argv[argv.index("--npc-reward-version") + 1] == "advrs_hybrid_localff"
    run_name = argv[argv.index("--run-name") + 1]
    assert "_advrs_hybrid_localff_resnet18_frozen_fs3_mappo_" in run_name


def test_train_routeaware_wrapper_defaults_to_single_stage_speedgoal_profile(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo_routeaware")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {"resume": None})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(train_wrapper, "SCRIPT_APPEND_TIMESTAMP_SUFFIX", False)

    assert train_wrapper.SCRIPT_SCENE_KEY == "tjunction2npc"
    assert train_wrapper.SCRIPT_TRAIN_PROFILE_KEY == "continuous_popart_routeaware_speedgoal"
    argv = train_wrapper.build_script_argv(["train_mappo_routeaware.py"])

    assert argv[argv.index("--env-id") + 1] == "Town03I3C2_measure_continuous-v0"
    assert argv[argv.index("--vehicle-dynamics-source") + 1] == "carla_calibrated"
    assert argv[argv.index("--vehicle-dynamics-manifest") + 1] == str(
        ROOT / "logs" / "vehicle_dynamics" / "town03_default_calibration" / "calibrated_vehicle_dynamics.json"
    )
    assert argv[argv.index("--candidate-horizon") + 1] == "48"
    assert argv[argv.index("--actor-init-logstd") + 1] == "-1.5"
    assert argv[argv.index("--steer-offset-span") + 1] == "0.25"
    assert argv[argv.index("--speed-offset-span") + 1] == "0.3"
    assert argv[argv.index("--planner-lookahead-steps") + 1] == "8"
    assert argv[argv.index("--planner-anchor-mix") + 1] == "1.0"
    assert argv[argv.index("--planner-steer-mode") + 1] == "residual"
    assert argv[argv.index("--planner-residual-steer-span") + 1] == "0.25"
    assert argv[argv.index("--planner-launch-steer-limit") + 1] == "0.45"
    assert argv[argv.index("--planner-launch-steer-limit-speed") + 1] == "2.0"
    assert argv[argv.index("--selected-steer-feedforward-weight") + 1] == "0.7"
    assert argv[argv.index("--router-goal-progress-weight") + 1] == "4.0"
    assert argv[argv.index("--router-heading-alignment-weight") + 1] == "1.0"
    assert argv[argv.index("--router-launch-turn-penalty-weight") + 1] == "8.0"
    assert argv[argv.index("--router-anchor-deviation-penalty-weight") + 1] == "4.0"
    assert argv[argv.index("--router-anchor-deviation-launch-multiplier") + 1] == "2.0"
    assert argv[argv.index("--npc-reward-version") + 1] == "advrs_hybrid_localff_speedgoal"
    run_name = argv[argv.index("--run-name") + 1]
    assert "_advrs_hybrid_localff_speedgoal_resnet18_frozen_fs3_mappo_" in run_name


def test_train_routeaware_wrapper_default_overrides_targetspeed_routeobs_formal_fresh_tjunction(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo_routeaware")
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(train_wrapper, "SCRIPT_APPEND_TIMESTAMP_SUFFIX", False)

    argv = train_wrapper.build_script_argv(["train_mappo_routeaware.py"])

    assert argv[argv.index("--run-name") + 1] == "tjunction2npc_targetspeed_routeobs_formal"
    assert argv[argv.index("--npc-reward-version") + 1] == "advrs_residual_collision"
    assert argv[argv.index("--total-timesteps") + 1] == "1000000"
    assert "--resume" not in argv
    assert argv[argv.index("--rollout-length") + 1] == "128"
    assert argv[argv.index("--num-candidates") + 1] == "5"
    assert argv[argv.index("--candidate-horizon") + 1] == "96"
    assert argv[argv.index("--steer-offset-span") + 1] == "0.25"
    assert argv[argv.index("--speed-offset-span") + 1] == "0.3"
    assert argv[argv.index("--planner-steer-mode") + 1] == "residual"
    assert argv[argv.index("--planner-residual-steer-span") + 1] == "0.45"
    assert "--planner-launch-steer-limit" not in argv
    assert "--planner-launch-steer-limit-speed" not in argv
    assert argv[argv.index("--selected-steer-feedforward-weight") + 1] == "0.5"
    assert argv[argv.index("--route-control-mode") + 1] == "target_speed_route"
    assert argv[argv.index("--tesla-route-follower-target-speed") + 1] == "3.0"
    assert argv[argv.index("--carlacola-route-follower-target-speed") + 1] == "2.5"
    assert argv[argv.index("--target-speed-min-mps") + 1] == "0.0"
    assert argv[argv.index("--tesla-target-speed-max-mps") + 1] == "6.0"
    assert argv[argv.index("--carlacola-target-speed-max-mps") + 1] == "5.0"
    assert "--no-route-follower-brake-guard-enabled" in argv
    assert argv[argv.index("--route-follower-brake-guard-threshold") + 1] == "0.2"
    assert argv[argv.index("--route-follower-execution-mode") + 1] == "route_only"
    assert argv[argv.index("--behavior-agent-behavior") + 1] == "cautious"
    assert "--route-candidate-in-loop" in argv
    assert argv[argv.index("--router-selection-mode") + 1] == "sample_train_argmax_eval"
    assert argv[argv.index("--router-selection-temperature") + 1] == "0.5"
    assert argv[argv.index("--beta-router-logprob") + 1] == "0.0"
    assert argv[argv.index("--lambda-router-follow") + 1] == "0.05"
    assert argv[argv.index("--rl-steer-residual-span") + 1] == "0.45"
    assert argv[argv.index("--rl-speed-residual-span") + 1] == "0.0"
    assert argv[argv.index("--tau-block") + 1] == "-90.0"
    assert "--no-route-score-gate-enabled" in argv
    assert "--route-feasibility-filter-enabled" in argv
    assert "--route-actor-obs-enabled" in argv
    assert argv[argv.index("--route-actor-obs-norm-distance") + 1] == "50.0"
    assert argv[argv.index("--route-actor-obs-norm-speed") + 1] == "10.0"
    assert argv[argv.index("--route-feasibility-max-lateral-error-tesla") + 1] == "2.5"
    assert argv[argv.index("--route-feasibility-max-lateral-error-carlacola") + 1] == "5.0"
    assert argv[argv.index("--route-feasibility-endpoint-heading-error") + 1] == "1.2"
    assert argv[argv.index("--route-feasibility-max-heading-error") + 1] == "1.5"
    assert argv[argv.index("--route-feasibility-min-progress") + 1] == "-0.25"
    assert "--route-invalid-ref-center-fallback" in argv
    assert argv[argv.index("--route-center-deviation-penalty-weight") + 1] == "0.5"
    assert argv[argv.index("--router-anchor-deviation-penalty-weight") + 1] == "0.5"
    assert argv[argv.index("--route-tracking-min-lookahead") + 1] == "4.0"
    assert argv[argv.index("--route-tracking-speed-lookahead-gain") + 1] == "1.0"
    assert "--route-tracking-fallback-to-planner" in argv
    assert "--route-debug-print" in argv
    assert "--router-resample" in argv


def test_formal_runner_uses_lstm_and_no_resume(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo_routeaware")
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(train_wrapper, "SCRIPT_APPEND_TIMESTAMP_SUFFIX", False)
    monkeypatch.setattr(train_wrapper, "SCRIPT_SMOKE_MODE", False)

    argv = train_wrapper.build_script_argv(["train_mappo_routeaware.py"])

    assert "--use-lstm" in argv
    assert "--no-use-lstm" not in argv
    assert "--resume" not in argv
    assert argv[argv.index("--lstm-cell-size") + 1] == "64"
    assert argv[argv.index("--recurrent-sequence-length") + 1] == "32"


def test_formal_runner_passes_resnet_finetune_checkpoint(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo_routeaware")
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(train_wrapper, "SCRIPT_APPEND_TIMESTAMP_SUFFIX", False)
    monkeypatch.setattr(train_wrapper, "SCRIPT_SMOKE_MODE", False)

    argv = train_wrapper.build_script_argv(["train_mappo_routeaware.py"])
    expected_checkpoint = str(
        ROOT
        / "artifacts"
        / "resnet_finetune"
        / "intersection2npc_resnet18_photoaug"
        / "best.pt"
    )

    assert "--resnet-pretrained-checkpoint" in argv
    assert argv[argv.index("--resnet-pretrained-checkpoint") + 1] == expected_checkpoint


def test_smoke_mode_overrides_only_total_timesteps(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo_routeaware")
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(train_wrapper, "SCRIPT_APPEND_TIMESTAMP_SUFFIX", False)
    monkeypatch.setattr(train_wrapper, "SCRIPT_SMOKE_TOTAL_TIMESTEPS", 2_000)
    monkeypatch.setattr(train_wrapper, "SCRIPT_SMOKE_MODE", True)

    smoke_argv = train_wrapper.build_script_argv(["train_mappo_routeaware.py"])

    assert smoke_argv[smoke_argv.index("--total-timesteps") + 1] == "2000"
    assert "--use-lstm" in smoke_argv
    assert smoke_argv[smoke_argv.index("--lstm-cell-size") + 1] == "64"
    assert smoke_argv[smoke_argv.index("--recurrent-sequence-length") + 1] == "32"
    assert "--resnet-pretrained-checkpoint" in smoke_argv
    assert "--resume" not in smoke_argv
    assert "smoke" in smoke_argv[smoke_argv.index("--run-name") + 1].lower()

    monkeypatch.setattr(train_wrapper, "SCRIPT_SMOKE_MODE", False)
    formal_argv = train_wrapper.build_script_argv(["train_mappo_routeaware.py"])
    assert formal_argv[formal_argv.index("--total-timesteps") + 1] == "1000000"


def test_train_routeaware_wrapper_speedgoal_profile_uses_new_reward_version(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo_routeaware")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_PROFILE_KEY", "continuous_popart_routeaware_speedgoal")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_hybrid_localff")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {"resume": None})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = train_wrapper.build_script_argv(["train_mappo_routeaware.py"])

    assert argv[argv.index("--npc-reward-version") + 1] == "advrs_hybrid_localff_speedgoal"
    assert argv[argv.index("--router-launch-turn-penalty-weight") + 1] == "8.0"
    assert argv[argv.index("--selected-steer-feedforward-weight") + 1] == "0.7"
    assert argv[argv.index("--router-anchor-deviation-penalty-weight") + 1] == "4.0"


def test_train_routeaware_wrapper_stage1_profile_uses_coop_normal(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo_routeaware")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_PROFILE_KEY", "routeaware_stage1_coop_normal")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_hybrid_localff")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(train_wrapper, "SCRIPT_APPEND_TIMESTAMP_SUFFIX", False)

    argv = train_wrapper.build_script_argv(["train_mappo_routeaware.py"])

    assert argv[argv.index("--npc-reward-version") + 1] == "coop_normal"
    assert argv[argv.index("--planner-anchor-mix") + 1] == "1.0"
    assert argv[argv.index("--planner-steer-mode") + 1] == "residual"
    assert argv[argv.index("--planner-residual-steer-span") + 1] == "0.25"
    assert argv[argv.index("--planner-launch-steer-limit") + 1] == "0.45"
    assert argv[argv.index("--planner-launch-steer-limit-speed") + 1] == "2.0"
    assert argv[argv.index("--selected-steer-feedforward-weight") + 1] == "0.7"
    assert argv[argv.index("--steer-offset-span") + 1] == "0.25"
    assert argv[argv.index("--max-lookahead-distance") + 1] == "5.0"
    assert argv[argv.index("--router-launch-turn-penalty-weight") + 1] == "8.0"
    assert argv[argv.index("--router-anchor-deviation-penalty-weight") + 1] == "4.0"
    assert argv[argv.index("--router-anchor-deviation-launch-multiplier") + 1] == "2.0"
    assert argv[argv.index("--candidate-horizon") + 1] == "48"
    assert argv[argv.index("--run-name") + 1] == "roundabout2npc_stage1_coop_normal_200k"


def test_train_routeaware_wrapper_stage2_profile_can_resume_stage1_checkpoint(monkeypatch, tmp_path):
    train_wrapper = importlib.import_module("scripts.train_mappo_routeaware")
    resume_path = tmp_path / "stage1" / "checkpoints" / "latest.pt"
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_PROFILE_KEY", "routeaware_stage2_advrs_from_coop")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "coop_normal")
    monkeypatch.setattr(train_wrapper, "SCRIPT_STAGE1_RESUME_CHECKPOINT", str(resume_path))
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(train_wrapper, "SCRIPT_APPEND_TIMESTAMP_SUFFIX", False)

    argv = train_wrapper.build_script_argv(["train_mappo_routeaware.py"])

    assert argv[argv.index("--npc-reward-version") + 1] == "advrs_hybrid_localff_speedgoal"
    assert argv[argv.index("--planner-anchor-mix") + 1] == "1.0"
    assert argv[argv.index("--planner-steer-mode") + 1] == "residual"
    assert argv[argv.index("--planner-residual-steer-span") + 1] == "0.25"
    assert argv[argv.index("--planner-launch-steer-limit") + 1] == "0.45"
    assert argv[argv.index("--planner-launch-steer-limit-speed") + 1] == "2.0"
    assert argv[argv.index("--selected-steer-feedforward-weight") + 1] == "0.7"
    assert argv[argv.index("--steer-offset-span") + 1] == "0.25"
    assert argv[argv.index("--router-launch-turn-penalty-weight") + 1] == "8.0"
    assert argv[argv.index("--router-anchor-deviation-penalty-weight") + 1] == "4.0"
    assert argv[argv.index("--router-anchor-deviation-launch-multiplier") + 1] == "2.0"
    assert argv[argv.index("--resume") + 1] == str(resume_path)
    assert argv[argv.index("--run-name") + 1] == "roundabout2npc_stage2_advrs_from_coop_200k"


def test_train_wrapper_injects_image_encoder_variant(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo")
    monkeypatch.setattr(train_wrapper, "SCRIPT_SCENE_KEY", "intersection2npc")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_hybrid")
    monkeypatch.setattr(train_wrapper, "SCRIPT_IMAGE_ENCODER_VARIANT", "resnet18_frozen")
    monkeypatch.setattr(train_wrapper, "SCRIPT_FRAMESTACK", 3)
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_PROFILE_KEY", "baseline_verify")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {"resume": None})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = train_wrapper.build_script_argv(["train_mappo.py"])

    assert "--image-encoder-variant" in argv
    assert argv[argv.index("--image-encoder-variant") + 1] == "resnet18_frozen"
    run_name = argv[argv.index("--run-name") + 1]
    assert "_advrs_hybrid_resnet18_frozen_fs3_mappo_" in run_name


def test_train_wrapper_injects_frame_stack_override(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo")
    monkeypatch.setattr(train_wrapper, "SCRIPT_SCENE_KEY", "tjunction2npc")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_hybrid")
    monkeypatch.setattr(train_wrapper, "SCRIPT_FRAMESTACK", 3)
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_PROFILE_KEY", "baseline_verify")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {"resume": None})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = train_wrapper.build_script_argv(["train_mappo.py"])

    assert "--frame-stack" in argv
    assert argv[argv.index("--frame-stack") + 1] == "3"
    run_name = argv[argv.index("--run-name") + 1]
    assert "_fs3_mappo_" in run_name


def test_train_wrapper_legacy_mar31_profile_restores_legacy_hyperparameters(monkeypatch):
    train_wrapper = importlib.import_module("scripts.train_mappo")
    monkeypatch.setattr(train_wrapper, "SCRIPT_SCENE_KEY", "tjunction2npc")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_PROFILE_KEY", "legacy_mar31")
    monkeypatch.setattr(train_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_local")
    monkeypatch.setattr(train_wrapper, "SCRIPT_TRAIN_OVERRIDES", {})
    monkeypatch.setattr(train_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = train_wrapper.build_script_argv(["train_mappo.py"])

    assert "--total-timesteps" in argv and "300000" in argv
    assert "--rollout-length" in argv and "128" in argv
    assert "--learning-rate" in argv and "0.0003" in argv
    assert "--lr-schedule" in argv and "constant" in argv
    assert "--minibatch-size" in argv and "64" in argv
    assert "--vf-coef" in argv and "0.5" in argv
    assert "--base-target-speed" in argv and "8.0" in argv
    assert "--low-speed-threshold" in argv and "1.0" in argv


def test_eval_wrapper_respects_checkpoint_default_frame_stack(monkeypatch):
    eval_wrapper = importlib.import_module("scripts.evaluate_mappo")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_SCENE_KEY", "tjunction2npc")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_CHECKPOINT_PATH", "dummy.pt")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_FRAMESTACK", None)
    monkeypatch.setattr(eval_wrapper, "SCRIPT_NPC_REWARD_VERSION", None)
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EVAL_PROFILE_KEY", "baseline_verify")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EVAL_OVERRIDES", {})
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = eval_wrapper.build_script_argv(["evaluate.py"])

    assert "--frame-stack" not in argv


def test_eval_wrapper_respects_checkpoint_default_image_encoder_variant(monkeypatch):
    eval_wrapper = importlib.import_module("scripts.evaluate_mappo")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_SCENE_KEY", "tjunction2npc")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_CHECKPOINT_PATH", "dummy.pt")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_IMAGE_ENCODER_VARIANT", None)
    monkeypatch.setattr(eval_wrapper, "SCRIPT_FRAMESTACK", None)
    monkeypatch.setattr(eval_wrapper, "SCRIPT_NPC_REWARD_VERSION", None)
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EVAL_PROFILE_KEY", "baseline_verify")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EVAL_OVERRIDES", {})
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = eval_wrapper.build_script_argv(["evaluate.py"])

    assert "--image-encoder-variant" not in argv


def test_eval_wrapper_injects_frame_stack_override(monkeypatch):
    eval_wrapper = importlib.import_module("scripts.evaluate_mappo")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_SCENE_KEY", "tjunction2npc")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_CHECKPOINT_PATH", "dummy.pt")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_FRAMESTACK", 3)
    monkeypatch.setattr(eval_wrapper, "SCRIPT_NPC_REWARD_VERSION", None)
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EVAL_PROFILE_KEY", "baseline_verify")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EVAL_OVERRIDES", {})
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = eval_wrapper.build_script_argv(["evaluate.py"])

    assert "--frame-stack" in argv
    assert argv[argv.index("--frame-stack") + 1] == "3"


def test_eval_wrapper_injects_image_encoder_variant(monkeypatch):
    eval_wrapper = importlib.import_module("scripts.evaluate_mappo")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_SCENE_KEY", "tjunction2npc")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_CHECKPOINT_PATH", "dummy.pt")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_IMAGE_ENCODER_VARIANT", "resnet18_frozen")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_FRAMESTACK", None)
    monkeypatch.setattr(eval_wrapper, "SCRIPT_NPC_REWARD_VERSION", None)
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EVAL_PROFILE_KEY", "baseline_verify")
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EVAL_OVERRIDES", {})
    monkeypatch.setattr(eval_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = eval_wrapper.build_script_argv(["evaluate.py"])

    assert "--image-encoder-variant" in argv
    assert argv[argv.index("--image-encoder-variant") + 1] == "resnet18_frozen"


def test_scene_presets_lists_supported_script_scene_keys():
    scene_presets = importlib.import_module("cleanrl_mappo.scene_presets")
    assert set(scene_presets.SCENE_PRESETS) == {
        "tjunction2npc",
        "tjunction2npc_car2assist",
        "tjunction2npc_swapsym",
        "intersection2npc",
        "intersection3npc",
        "roundabout2npc",
    }
    assert scene_presets.resolve_scene_preset("roundabout2npc").env_id == "Town03Roundabout2NPC_measure_continuous-v0"
    assert scene_presets.resolve_scene_preset("tjunction2npc_car2assist").env_id == "Town03I3C2_car2assist_measure_continuous-v0"
    assert scene_presets.resolve_scene_preset("tjunction2npc_swapsym").env_id == "Town03I3C2_swapsym_measure_continuous-v0"


def test_evaluate_wrapper_builds_right_click_scene_argv(monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo")
    fake_checkpoint = ROOT / "logs" / "cleanrl_mappo" / "intersection2npc_demo" / "checkpoints" / "latest.pt"
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_SCENE_KEY", "intersection2npc")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_CHECKPOINT_PATH", None)
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_NPC_REWARD_VERSION", None)
    monkeypatch.setattr(
        evaluate_wrapper,
        "SCRIPT_EVAL_OVERRIDES",
        {
            "episodes": 11,
            "output_dir": "tmp/eval",
            "device": "cpu",
            "greedy": True,
        },
    )
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EXTRA_ARGS", ["--stochastic"])
    monkeypatch.setattr(evaluate_wrapper, "resolve_latest_scene_checkpoint", lambda scene: fake_checkpoint)

    argv = evaluate_wrapper.build_script_argv(["evaluate.py"])
    assert argv[:2] == ["evaluate.py", str(fake_checkpoint)]
    assert "--episodes" in argv and "11" in argv
    assert "--output-dir" in argv and "tmp/eval" in argv
    assert "--device" in argv and "cpu" in argv
    assert "--greedy" in argv
    assert argv[-1] == "--stochastic"


def test_evaluate_wrapper_injects_reward_version_override(monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo")
    fake_checkpoint = ROOT / "logs" / "cleanrl_mappo" / "intersection2npc_demo" / "checkpoints" / "latest.pt"
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_SCENE_KEY", "intersection2npc")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_CHECKPOINT_PATH", str(fake_checkpoint))
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_NPC_REWARD_VERSION", "advrs_local")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_OVERRIDES", {})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = evaluate_wrapper.build_script_argv(["evaluate.py"])

    assert argv[:2] == ["evaluate.py", str(fake_checkpoint)]
    assert "--npc-reward-version" in argv and "advrs_local" in argv


def test_evaluate_routeaware_wrapper_builds_intersection_scene_argv(monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo_routeaware")
    fake_checkpoint = ROOT / "logs" / "cleanrl_mappo" / "intersection2npc_routeaware_demo" / "checkpoints" / "latest.pt"
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_CHECKPOINT_PATH", None)
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_OVERRIDES", {"episodes": 7, "device": "cpu", "greedy": True})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(evaluate_wrapper, "resolve_latest_scene_checkpoint", lambda scene: fake_checkpoint)

    argv = evaluate_wrapper.build_script_argv(["evaluate_mappo_routeaware.py"])

    assert argv[:2] == ["evaluate_mappo_routeaware.py", str(fake_checkpoint)]
    assert "--episodes" in argv and "7" in argv
    assert "--device" in argv and "cpu" in argv
    assert "--greedy" in argv


def test_evaluate_routeaware_wrapper_injects_per_agent_vehicle_condition(monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo_routeaware")
    fake_checkpoint = ROOT / "logs" / "cleanrl_mappo" / "intersection2npc_demo" / "checkpoints" / "mappo_step_10.pt"
    formal_manifest = ROOT / "artifacts" / "shared_ppo_v1" / "dynamics" / "vehicle_dynamics_manifest_v3.json"
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_CHECKPOINT_PATH", str(fake_checkpoint))
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_PROFILE_KEY", "paper_report")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVALUATION_POLICY", "mappo")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_DIAGNOSTIC_CONDITION_KEY", None)
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_OVERRIDES", {"episodes": 5, "device": "cpu"})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(
        evaluate_wrapper,
        "SCRIPT_EVALUATION_VEHICLE_BLUEPRINTS",
        {
            "car2": "vehicle.volkswagen.t2",
            "car3": "vehicle.citroen.c3",
        },
    )
    monkeypatch.setattr(
        evaluate_wrapper,
        "SCRIPT_EVALUATION_VEHICLE_DYNAMICS_MANIFEST",
        str(formal_manifest),
    )

    argv = evaluate_wrapper.build_script_argv(["evaluate_mappo_routeaware.py"])

    pairs = [
        argv[index + 1]
        for index, value in enumerate(argv)
        if value == "--evaluation-agent-blueprint"
    ]
    assert pairs == [
        "car2=vehicle.volkswagen.t2",
        "car3=vehicle.citroen.c3",
    ]
    assert argv[argv.index("--vehicle-dynamics-manifest") + 1] == str(formal_manifest)
    output_dir = argv[argv.index("--output-dir") + 1]
    assert "car2-volkswagen_t2_car3-citroen_c3" in output_dir


def test_evaluate_routeaware_wrapper_diagnostic_conditions(monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo_routeaware")
    fake_checkpoint = ROOT / "logs" / "cleanrl_mappo" / "intersection2npc_demo" / "checkpoints" / "mappo_step_10.pt"
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_CHECKPOINT_PATH", str(fake_checkpoint))
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVALUATION_POLICY", "mappo")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_OVERRIDES", {"episodes": 5})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_DIAGNOSTIC_CONDITION_KEY", "seen_v3_raw")
    argv = evaluate_wrapper.build_script_argv(["evaluate_mappo_routeaware.py"])
    assert "--no-target-speed-launch-compensation" in argv
    assert "car2=vehicle.carlamotors.carlacola" in argv
    assert "car3=vehicle.tesla.model3" in argv
    assert "vehicle_dynamics_manifest_v3.json" in argv[argv.index("--vehicle-dynamics-manifest") + 1]

    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_DIAGNOSTIC_CONDITION_KEY", "seen_v3_launch")
    argv = evaluate_wrapper.build_script_argv(["evaluate_mappo_routeaware.py"])
    assert "--target-speed-launch-compensation" in argv
    assert "--no-target-speed-launch-compensation" not in argv


def test_unknown_script_diagnostic_condition_fails_fast(monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo_routeaware")
    requested_key = "unknown_diagnostic_condition"
    monkeypatch.setattr(
        evaluate_wrapper, "SCRIPT_DIAGNOSTIC_CONDITION_KEY", requested_key
    )

    with pytest.raises(ValueError) as exc_info:
        evaluate_wrapper.build_script_argv(["evaluate_mappo_routeaware.py"])

    message = str(exc_info.value)
    assert requested_key in message
    assert "available diagnostic keys" in message
    assert "unseen_v3_role_capped" in message


def test_target_speed_launch_compensation_changes_evaluation_signature():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    common = dict(
        checkpoint_path="checkpoint.pt",
        controlled_agents=["car2", "car3"],
        greedy=False,
        terminate_on_collision_to_ego=False,
        jitter_config={"enabled": False},
    )
    off = eval_routeaware_cli._evaluation_state_signature(
        **common, target_speed_launch_compensation_enabled=False
    )
    on = eval_routeaware_cli._evaluation_state_signature(
        **common, target_speed_launch_compensation_enabled=True
    )
    assert off != on


def test_target_speed_cap_changes_evaluation_signature():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    common = dict(
        checkpoint_path="checkpoint.pt",
        controlled_agents=["car2", "car3"],
        greedy=False,
        terminate_on_collision_to_ego=False,
        jitter_config={"enabled": False},
    )
    capped = eval_routeaware_cli._evaluation_state_signature(
        **common, target_speed_max_accel_mps2=2.5
    )
    uncapped = eval_routeaware_cli._evaluation_state_signature(
        **common, target_speed_max_accel_mps2=None
    )
    assert capped != uncapped


def test_os_rs_protocol_changes_evaluation_signature():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    common = dict(
        checkpoint_path="checkpoint.pt",
        controlled_agents=["car2", "car3"],
        greedy=False,
        terminate_on_collision_to_ego=True,
        jitter_config={"enabled": True, "seed": 1},
    )

    mappo = eval_routeaware_cli._evaluation_state_signature(
        **common,
        evaluation_policy="mappo",
        evaluation_max_episode_steps=100,
        random_strategy_seed=1,
    )
    random_seed_1 = eval_routeaware_cli._evaluation_state_signature(
        **common,
        evaluation_policy="random_strategy",
        evaluation_max_episode_steps=100,
        random_strategy_seed=1,
    )
    random_seed_2 = eval_routeaware_cli._evaluation_state_signature(
        **common,
        evaluation_policy="random_strategy",
        evaluation_max_episode_steps=100,
        random_strategy_seed=2,
    )
    random_200_steps = eval_routeaware_cli._evaluation_state_signature(
        **common,
        evaluation_policy="random_strategy",
        evaluation_max_episode_steps=200,
        random_strategy_seed=1,
    )

    assert mappo != random_seed_1
    assert random_seed_1 != random_seed_2
    assert random_seed_1 != random_200_steps
    assert mappo["random_strategy_implementation_version"] is None
    assert (
        random_seed_1["random_strategy_implementation_version"]
        == eval_routeaware_cli.RANDOM_STRATEGY_IMPLEMENTATION_VERSION
    )


def test_optimal_strategy_speed_limits_change_evaluation_signature():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    common = dict(
        checkpoint_path="checkpoint.pt",
        controlled_agents=["car2", "car3"],
        greedy=False,
        terminate_on_collision_to_ego=True,
        jitter_config={"enabled": True, "seed": 1},
        evaluation_policy="optimal_strategy",
    )

    role_limited = eval_routeaware_cli._evaluation_state_signature(
        **common,
        optimal_strategy_target_speeds_kmh={"car2": 18.0, "car3": 21.6},
    )
    legacy_40kmh = eval_routeaware_cli._evaluation_state_signature(
        **common,
        optimal_strategy_target_speeds_kmh={"car2": 40.0, "car3": 40.0},
    )

    assert role_limited != legacy_40kmh
    assert (
        role_limited["optimal_strategy_implementation_version"]
        == eval_routeaware_cli.OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION
    )


def test_os_rs_default_output_directories_are_isolated():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    checkpoint = str(
        ROOT
        / "logs"
        / "cleanrl_mappo"
        / "intersection2npc_demo"
        / "checkpoints"
        / "latest.pt"
    )

    random_dir = eval_routeaware_cli._default_output_dir(
        checkpoint,
        evaluation_policy="random_strategy",
        evaluation_max_episode_steps=100,
    )
    optimal_dir = eval_routeaware_cli._default_output_dir(
        checkpoint,
        evaluation_policy="optimal_strategy",
        evaluation_max_episode_steps=100,
    )

    assert random_dir.name == eval_routeaware_cli.RANDOM_STRATEGY_IMPLEMENTATION_VERSION
    assert random_dir.parent.name == "random_strategy"
    assert optimal_dir.name == eval_routeaware_cli.OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION
    assert optimal_dir.parent.name == "optimal_strategy"
    assert random_dir.parent.parent.name == "comparison_100step"
    assert optimal_dir.parent.parent.name == "comparison_100step"
    assert random_dir != optimal_dir


def test_evaluation_episode_limit_is_independent_of_training_horizon():
    eval_routeaware_cli = importlib.import_module("cleanrl_mappo.cli.evaluate_routeaware")
    config = SimpleNamespace(max_episode_steps=100)
    raw_env = SimpleNamespace(
        _max_env_steps=100,
        _scenario_map={"max_steps": 100},
        config=config,
    )
    env = SimpleNamespace(
        _max_env_steps=100,
        config=config,
        env=raw_env,
        _backend=SimpleNamespace(raw_env=raw_env),
    )
    assert eval_routeaware_cli._set_evaluation_episode_limit(env, 200)
    assert env._max_env_steps == 200
    assert raw_env._max_env_steps == 200
    assert raw_env._scenario_map["max_steps"] == 200
    assert config.max_episode_steps == 200


def test_evaluate_routeaware_wrapper_builds_aligned_random_strategy_comparison(monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo_routeaware")
    fake_checkpoint = (
        ROOT
        / "logs"
        / "cleanrl_mappo"
        / "intersection2npc_20260814_203825"
        / "checkpoints"
        / "mappo_step_655360.pt"
    )
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_SCENE_KEY", "intersection2npc")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_CHECKPOINT_PATH", str(fake_checkpoint))
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_PROFILE_KEY", "os_rs_comparison")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVALUATION_POLICY", "random_strategy")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_RANDOM_STRATEGY_SEED", 1)
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_DIAGNOSTIC_CONDITION_KEY", None)
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVALUATION_VEHICLE_BLUEPRINTS", {})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_OVERRIDES", {"output_dir": None})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = evaluate_wrapper.build_script_argv(["evaluate_mappo_routeaware.py"])

    assert argv[argv.index("--evaluation-policy") + 1] == "random_strategy"
    assert argv[argv.index("--evaluation-max-episode-steps") + 1] == "100"
    assert argv[argv.index("--random-strategy-seed") + 1] == "1"
    assert argv[argv.index("--episodes") + 1] == "500"
    assert "--stochastic" in argv
    assert "--terminate-on-collision-to-ego" in argv
    assert argv[argv.index("--eval-start-jitter-longitudinal-m") + 1] == "5.0"
    assert argv[argv.index("--eval-start-jitter-lateral-m") + 1] == "0.4"
    assert argv[argv.index("--eval-start-jitter-yaw-deg") + 1] == "5.0"
    assert argv[argv.index("--eval-start-jitter-seed") + 1] == "1"
    assert "--evaluation-agent-blueprint" not in argv
    assert "vehicle_dynamics_manifest_v3.json" not in " ".join(argv)
    assert (
        argv[argv.index("--vehicle-dynamics-manifest") + 1]
        == evaluate_wrapper.SCRIPT_VEHICLE_DYNAMICS_MANIFEST
    )
    output_dir = Path(argv[argv.index("--output-dir") + 1])
    assert output_dir.name == evaluate_wrapper.RANDOM_STRATEGY_IMPLEMENTATION_VERSION
    assert output_dir.parent.name == "random_strategy"
    assert output_dir.parent.parent.name == "comparison_100step"


def test_evaluate_routeaware_wrapper_builds_optimal_strategy_in_separate_directory(monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo_routeaware")
    fake_checkpoint = ROOT / "logs" / "cleanrl_mappo" / "intersection2npc_demo" / "checkpoints" / "latest.pt"
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_CHECKPOINT_PATH", str(fake_checkpoint))
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_PROFILE_KEY", "os_rs_comparison")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVALUATION_POLICY", "optimal_strategy")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_DIAGNOSTIC_CONDITION_KEY", None)
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVALUATION_VEHICLE_BLUEPRINTS", {})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_OVERRIDES", {"output_dir": None})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = evaluate_wrapper.build_script_argv(["evaluate_mappo_routeaware.py"])

    assert argv[argv.index("--evaluation-policy") + 1] == "optimal_strategy"
    output_dir = Path(argv[argv.index("--output-dir") + 1])
    assert output_dir.name == evaluate_wrapper.OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION
    assert output_dir.parent.name == "optimal_strategy"
    assert output_dir.parent.parent.name == "comparison_100step"


def test_evaluate_routeaware_wrapper_defaults_to_randomized_geometry_report(monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo_routeaware")
    fake_checkpoint = ROOT / "logs" / "cleanrl_mappo" / "roundabout2npc_routeaware_demo" / "checkpoints" / "latest.pt"
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_SCENE_KEY", "roundabout2npc")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_CHECKPOINT_PATH", str(fake_checkpoint))
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_PROFILE_KEY", "paper_report")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVALUATION_POLICY", "mappo")
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_DIAGNOSTIC_CONDITION_KEY", None)
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_OVERRIDES", {})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = evaluate_wrapper.build_script_argv(["evaluate_mappo_routeaware.py"])

    assert argv[:2] == ["evaluate_mappo_routeaware.py", str(fake_checkpoint)]
    assert "--episodes" in argv and argv[argv.index("--episodes") + 1] == "500"
    assert "--stochastic" in argv
    assert "--eval-start-jitter-enabled" in argv
    assert "--eval-start-jitter-longitudinal-m" in argv
    assert argv[argv.index("--eval-start-jitter-longitudinal-m") + 1] == "5.0"
    assert "--eval-start-jitter-lateral-m" in argv
    assert argv[argv.index("--eval-start-jitter-lateral-m") + 1] == "0.4"
    assert "--eval-start-jitter-yaw-deg" in argv
    assert argv[argv.index("--eval-start-jitter-yaw-deg") + 1] == "5.0"
    assert "--eval-start-jitter-seed" in argv
    assert argv[argv.index("--eval-start-jitter-seed") + 1] == "1"


def test_evaluate_routeaware_wrapper_injects_route_score_threshold_manifest(monkeypatch, tmp_path):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo_routeaware")
    fake_checkpoint = ROOT / "logs" / "cleanrl_mappo" / "intersection2npc_routeaware_demo" / "checkpoints" / "latest.pt"
    manifest_path = tmp_path / "route_score_thresholds.json"
    manifest_path.write_text(
        json.dumps({"tesla": -40.0, "carlacola": -60.0, "metadata": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_CHECKPOINT_PATH", str(fake_checkpoint))
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_ROUTE_SCORE_THRESHOLD_MANIFEST", str(manifest_path))
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EVAL_OVERRIDES", {})
    monkeypatch.setattr(evaluate_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = evaluate_wrapper.build_script_argv(["evaluate_mappo_routeaware.py"])

    assert "--route-score-threshold-manifest" in argv
    assert argv[argv.index("--route-score-threshold-manifest") + 1] == str(manifest_path)


def test_calibrate_route_score_thresholds_wrapper_builds_scene_checkpoint_argv(monkeypatch):
    calibrate_wrapper = importlib.import_module("scripts.calibrate_route_score_thresholds")
    fake_checkpoint = ROOT / "logs" / "cleanrl_mappo" / "intersection2npc_routeaware_demo" / "checkpoints" / "latest.pt"
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_CHECKPOINT_PATH", None)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_CALIBRATION_OVERRIDES", {"episodes": 9, "device": "cpu", "greedy": True})
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_EXTRA_ARGS", [])
    monkeypatch.setattr(calibrate_wrapper, "resolve_latest_scene_checkpoint", lambda scene: fake_checkpoint)

    argv = calibrate_wrapper.build_script_argv(["calibrate_route_score_thresholds.py"])

    assert argv[:2] == ["calibrate_route_score_thresholds.py", str(fake_checkpoint)]
    assert "--episodes" in argv and "9" in argv
    assert "--device" in argv and "cpu" in argv
    assert "--greedy" in argv


def test_calibrate_vehicle_dynamics_wrapper_builds_right_click_argv(monkeypatch, tmp_path):
    calibrate_wrapper = importlib.import_module("scripts.calibrate_vehicle_dynamics")
    output_dir = tmp_path / "vehicle_calibration"
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_HOST", "192.168.0.8")
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_PORT", 2345)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_MAP_NAME", "Town05")
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_OUTPUT_DIR", str(output_dir))
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_VEHICLE_TYPES", ["tesla", "carlacola"])
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_SPAWN_INDEX", 7)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_SPAWN_SETTLE_SECONDS", 0.75)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_FIXED_DELTA_SECONDS", 0.1)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_PROBE_SECONDS", 6.5)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_BRAKE_ENTRY_SPEED", 8.0)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_BRAKE_PROBE_REPEATS", 5)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LAUNCH_PROBE_SECONDS", 2.5)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LOW_SPEED_THRESHOLD", 1.5)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_THROTTLE_GRID", [0.25, 0.5, 1.0])
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_PROBE_SECONDS", 5.0)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_SETTLE_SECONDS", 1.25)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_STEER_GRID", [0.2, 0.4, 0.6])
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_THROTTLE_GRID", [0.35])
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_TARGET_SPEED_GRID", [2.0, 3.0])
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_TARGET_SPEED_WARMUP_SECONDS", 1.75)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_TARGET_SPEED_KP", 0.55)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_MAX_THROTTLE", 0.65)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_MAX_BRAKE", 0.45)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_LATERAL_LOW_SPEED_CAP", 2.5)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_OPERATING_SPEED_CAP", 9.0)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_AUTO_SELECT_SPAWN_INDEX", True)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_NO_RENDERING", True)
    monkeypatch.setattr(calibrate_wrapper, "SCRIPT_EXTRA_ARGS", [])

    argv = calibrate_wrapper.build_script_argv(["calibrate_vehicle_dynamics.py"])

    assert argv[argv.index("--host") + 1] == "192.168.0.8"
    assert argv[argv.index("--port") + 1] == "2345"
    assert argv[argv.index("--map-name") + 1] == "Town05"
    assert argv[argv.index("--output-dir") + 1] == str(output_dir)
    assert argv[argv.index("--spawn-index") + 1] == "7"
    assert argv[argv.index("--spawn-settle-seconds") + 1] == "0.75"
    assert argv[argv.index("--fixed-delta-seconds") + 1] == "0.1"
    assert argv[argv.index("--probe-seconds") + 1] == "6.5"
    assert argv[argv.index("--brake-entry-speed") + 1] == "8.0"
    assert argv[argv.index("--brake-probe-repeats") + 1] == "5"
    assert argv[argv.index("--launch-probe-seconds") + 1] == "2.5"
    assert argv[argv.index("--low-speed-threshold") + 1] == "1.5"
    assert argv[argv.index("--throttle-grid") + 1] == "0.25,0.5,1.0"
    assert argv[argv.index("--lateral-probe-seconds") + 1] == "5.0"
    assert argv[argv.index("--lateral-settle-seconds") + 1] == "1.25"
    assert argv[argv.index("--lateral-steer-grid") + 1] == "0.2,0.4,0.6"
    assert argv[argv.index("--lateral-throttle-grid") + 1] == "0.35"
    assert argv[argv.index("--lateral-target-speed-grid") + 1] == "2.0,3.0"
    assert argv[argv.index("--lateral-target-speed-warmup-seconds") + 1] == "1.75"
    assert argv[argv.index("--lateral-target-speed-kp") + 1] == "0.55"
    assert argv[argv.index("--lateral-max-throttle") + 1] == "0.65"
    assert argv[argv.index("--lateral-max-brake") + 1] == "0.45"
    assert argv[argv.index("--lateral-low-speed-cap") + 1] == "2.5"
    assert argv[argv.index("--operating-speed-cap") + 1] == "9.0"
    assert "--auto-select-spawn-index" in argv
    assert "--no-rendering" in argv
    vehicle_type_values = [argv[index + 1] for index, value in enumerate(argv[:-1]) if value == "--vehicle-type"]
    assert vehicle_type_values == ["tesla", "carlacola"]


def test_calibrate_vehicle_dynamics_cli_defaults_spawn_settle(monkeypatch):
    calibrate_cli = importlib.import_module("cleanrl_mappo.cli.calibrate_vehicle_dynamics")
    monkeypatch.setattr(
        sys,
        "argv",
        ["calibrate_vehicle_dynamics.py", "--output-dir", "tmp/calib"],
    )

    args = calibrate_cli.parse_args()

    assert args.spawn_settle_seconds == pytest.approx(1.0)
    assert args.brake_probe_repeats == 3


def test_calibrate_vehicle_dynamics_wrapper_keeps_explicit_cli_args_unchanged():
    calibrate_wrapper = importlib.import_module("scripts.calibrate_vehicle_dynamics")
    argv = ["calibrate_vehicle_dynamics.py", "--output-dir", "tmp/calib", "--map-name", "Town07"]
    assert calibrate_wrapper.build_script_argv(argv) == argv


def test_evaluate_wrapper_keeps_explicit_cli_args_unchanged():
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo")
    argv = ["evaluate.py", "checkpoint.pt", "--episodes", "3"]
    assert evaluate_wrapper.build_script_argv(argv) == argv


def test_evaluate_wrapper_resolves_latest_scene_checkpoint_from_logs(tmp_path, monkeypatch):
    evaluate_wrapper = importlib.import_module("scripts.evaluate_mappo")
    direct_run = tmp_path / "tjunction2npc_demo" / "checkpoints"
    direct_run.mkdir(parents=True)
    direct_checkpoint = direct_run / "latest.pt"
    direct_checkpoint.write_bytes(b"pt")
    (direct_run.parent / "config.json").write_text(
        json.dumps({"env_id": "Town03I3C2_measure_continuous-v0"}),
        encoding="utf-8",
    )

    other_run = tmp_path / "something_else" / "checkpoints"
    other_run.mkdir(parents=True)
    other_checkpoint = other_run / "latest.pt"
    other_checkpoint.write_bytes(b"pt")
    (other_run.parent / "config.json").write_text(
        json.dumps({"env_id": "Town03I4C2_measure_continuous-v0"}),
        encoding="utf-8",
    )

    monkeypatch.setattr(evaluate_wrapper, "LOGS_ROOT", tmp_path)
    scene = evaluate_wrapper.resolve_script_scene("tjunction2npc")
    resolved = evaluate_wrapper.resolve_latest_scene_checkpoint(scene)
    assert resolved == direct_checkpoint


def test_root_scene_sweep_wrapper_runs_dry_run_with_roundabout(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "run_scene_sweep.py"),
            "--dry-run",
            "--scenes",
            "roundabout2npc",
            "--seeds",
            "1",
            "--output-root",
            str(tmp_path),
            "--sweep-name",
            "smoke",
        ],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    manifest_path = tmp_path / "smoke" / "sweep_manifest.json"
    assert manifest_path.exists()
    assert "Town03Roundabout2NPC_measure_continuous-v0" in result.stdout


def test_export_paper_tables_script_exports_csvs(tmp_path):
    sweep_root = tmp_path / "scene_sweep"
    for scene_key, env_id, reward_offset in [
        ("tjunction2npc", "Town03I3C2_measure_continuous-v0", 0.0),
        ("roundabout2npc", "Town03Roundabout2NPC_measure_continuous-v0", 2.0),
    ]:
        for seed in [1, 2]:
            run_dir = sweep_root / scene_key / "seed_{0}".format(seed)
            run_dir.mkdir(parents=True)
            with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "global_step",
                        "mean_raw_env_reward",
                        "mean_shaped_reward",
                        "mean_selected_route_score",
                        "mean_safe_candidate_count",
                        "all_blocked_rate",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "global_step": 20,
                        "mean_raw_env_reward": 1.0 + reward_offset + seed,
                        "mean_shaped_reward": 0.5 + reward_offset + seed,
                        "mean_selected_route_score": -70.0 + seed,
                        "mean_safe_candidate_count": 4.0 - 0.25 * seed,
                        "all_blocked_rate": 0.05 * reward_offset,
                    }
                )
            (run_dir / "config.json").write_text(
                json.dumps({"env_id": env_id, "tau_block": -120.0}),
                encoding="utf-8",
            )

    result = subprocess.run(
        [sys.executable, str(ROOT / "export_paper_tables.py"), str(sweep_root)],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    numeric_path = sweep_root / "paper_table_numeric.csv"
    formatted_path = sweep_root / "paper_table_formatted.csv"
    main_numeric_path = sweep_root / "paper_table_main_numeric.csv"
    main_formatted_path = sweep_root / "paper_table_main_formatted.csv"
    routing_numeric_path = sweep_root / "paper_table_routing_numeric.csv"
    routing_formatted_path = sweep_root / "paper_table_routing_formatted.csv"
    assert numeric_path.exists()
    assert formatted_path.exists()
    assert main_numeric_path.exists()
    assert main_formatted_path.exists()
    assert routing_numeric_path.exists()
    assert routing_formatted_path.exists()
    assert "Exported numeric table" in result.stdout

    with formatted_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert "±" in rows[0]["T-junction 2NPC"]

    with main_formatted_path.open("r", newline="", encoding="utf-8") as handle:
        main_rows = list(csv.DictReader(handle))
    assert {row["metric"] for row in main_rows} == {
        "Mean Raw Env Reward",
        "Mean Shaped Reward",
    }

    with routing_formatted_path.open("r", newline="", encoding="utf-8") as handle:
        routing_rows = list(csv.DictReader(handle))
    assert {row["metric"] for row in routing_rows} == {
        "Mean Selected Route Score",
        "Mean Safe Candidate Count",
        "All Blocked Rate",
    }


def test_importing_cleanrl_package_does_not_import_runtime():
    for module_name in list(sys.modules):
        if module_name == 'cleanrl_mappo.runtime' or module_name.startswith('cleanrl_mappo.runtime.'):
            sys.modules.pop(module_name, None)
    for module_name in [
        'cleanrl_mappo',
        'cleanrl_mappo.integrations',
        'cleanrl_mappo.integrations.protocol',
        'cleanrl_mappo.integrations.registry',
        'cleanrl_mappo.integrations.macad',
        'cleanrl_mappo.integrations.macad.adapter',
        'cleanrl_mappo.integrations.macad.backend',
        'cleanrl_mappo.integrations.macad.factory',
        'cleanrl_mappo.core.networks',
    ]:
        sys.modules.pop(module_name, None)
    importlib.invalidate_caches()
    importlib.import_module('cleanrl_mappo')
    assert 'cleanrl_mappo.runtime' not in sys.modules
    importlib.import_module('cleanrl_mappo.core.networks')
    assert 'cleanrl_mappo.runtime' not in sys.modules


def test_default_adapter_factory_delegates_to_macad_factory(monkeypatch):
    backend_module = importlib.import_module('cleanrl_mappo.integrations.macad.backend')
    called = []

    def fake_make_env(env_id: str):
        called.append(env_id)
        return _FakeEnv('truncated')

    monkeypatch.setattr(backend_module, 'make_env', fake_make_env)
    adapter_module = importlib.import_module('cleanrl_mappo.integrations.macad.adapter')
    adapter = adapter_module.TJunctionAdapter(MAPPOConfig())
    assert called == ['Town03I3C2_measure_continuous-v0']
    adapter.close()


def test_registered_backend_factory_overrides_legacy_fallback(monkeypatch):
    registry_module = importlib.import_module('cleanrl_mappo.integrations.registry')
    env_id = 'registered-backend-env-v0'

    def fail_if_called(config):
        raise AssertionError('legacy fallback should not be used for explicitly registered backends')

    monkeypatch.setattr(registry_module, '_legacy_macad_backend_factory', fail_if_called)
    register_env_backend(env_id, _make_registered_legacy_backend(lambda: _FakeEnv('terminated')))
    try:
        config = MAPPOConfig(env_id=env_id)
        adapter = TJunctionAdapter(config)
        obs_dict, meta = adapter.reset()
        assert set(obs_dict) == {'car2', 'car3'}
        assert set(meta['critic_obs']) == {'car2', 'car3'}
        adapter.close()
    finally:
        unregister_env_backend(env_id)


def test_adapter_syncs_scene_metadata_from_env_configs():
    config = MAPPOConfig()
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeSceneConfiguredEnv())
    assert config.ego_agent_id == "ego"
    assert config.controlled_agents == ["car1", "car2"]
    assert [spec.agent_id for spec in config.agent_specs()] == ["car1", "car2"]
    assert config.agent_specs()[0].vehicle_type == "tesla"
    assert config.fixed_delta_seconds == pytest.approx(0.05)
    assert config.max_episode_steps == 200
    adapter.reset()
    adapter.step(
        {
            "car1": np.asarray([0.1, 0.2], dtype=np.float32),
            "car2": np.asarray([0.3, 0.4], dtype=np.float32),
        }
    )
    assert adapter.env.last_action_dict["ego"].tolist() == [0.0, 0.0]
    assert adapter.env.last_action_dict["car3"].tolist() == [0.0, 0.0]
    adapter.close()


def test_adapter_applies_frame_stack_override_and_syncs_metadata():
    config = MAPPOConfig(frame_stack_override=3)
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeSceneConfiguredEnv())
    assert adapter.env.configs["env"]["framestack"] == 3
    assert config.frame_stack == 3
    adapter.close()


def test_adapter_reset_and_step_expose_planner_ref_metadata():
    config = MAPPOConfig(planner_lookahead_steps=8)
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeSceneConfiguredEnv())
    _, meta = adapter.reset()

    assert "planner_ref_dict" in meta
    assert meta["planner_ref_dict"]["car1"]["queue_len"] == 6
    assert meta["planner_ref_dict"]["car1"]["lookahead_x"] == pytest.approx(1.0)
    assert meta["planner_ref_dict"]["car2"]["road_option_id"] == 1

    _, _, _, _, _, extras = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )

    assert extras.planner_ref_dict["car1"]["queue_len"] == 6
    assert extras.planner_ref_dict["car2"]["lookahead_y"] == pytest.approx(1.0)
    adapter.close()


def test_adapter_appends_route_actor_obs_features_and_critic_inherits_them():
    enabled_config = MAPPOConfig(
        planner_lookahead_steps=8,
        route_actor_obs_enabled=True,
        signal_observation_enabled=False,
    )
    enabled_adapter = TJunctionAdapter(enabled_config, env_factory=lambda: _FakeSceneConfiguredEnv())
    enabled_obs, enabled_meta = enabled_adapter.reset()

    disabled_config = MAPPOConfig(
        planner_lookahead_steps=8,
        route_actor_obs_enabled=False,
        signal_observation_enabled=False,
    )
    disabled_adapter = TJunctionAdapter(disabled_config, env_factory=lambda: _FakeSceneConfiguredEnv())
    disabled_obs, _ = disabled_adapter.reset()

    assert enabled_obs["car2"].shape[0] == disabled_obs["car2"].shape[0] + 8
    route_features = enabled_obs["car2"][-9:-1]
    expected = np.asarray(
        [
            2.0 / 50.0,
            1.0 / 50.0,
            1.0 / 50.0,
            0.0,
            math.sin(0.2),
            math.cos(0.2),
            1.0,
            2.5 / 10.0,
        ],
        dtype=np.float32,
    )
    assert np.allclose(route_features, expected, atol=1e-6)
    assert enabled_obs["car2"][-1] == pytest.approx(1.0)
    assert np.allclose(
        enabled_meta["critic_obs"]["car2"][: enabled_obs["car2"].shape[0]],
        enabled_obs["car2"],
    )
    assert enabled_meta["critic_obs"]["car2"].shape[0] == enabled_obs["car2"].shape[0] + 5

    enabled_adapter.close()
    disabled_adapter.close()


def test_adapter_zeroes_route_actor_obs_when_ref_invalid_or_agent_dead():
    env = _FakeSceneConfiguredEnv()
    env._planner_ref_dict["car1"]["queue_len"] = 0
    config = MAPPOConfig(
        planner_lookahead_steps=8,
        route_actor_obs_enabled=True,
        signal_observation_enabled=False,
    )
    adapter = TJunctionAdapter(config, env_factory=lambda: env)
    obs, _ = adapter.reset()

    assert np.allclose(obs["car1"][-9:-1], np.zeros(8, dtype=np.float32))
    dead_vector, _ = adapter._encode_single_obs(
        "car2",
        None,
        0.0,
        measurement={"x": 1.0, "y": 0.0, "yaw": 0.0, "forward_speed": 1.0},
        planner_ref={
            "target_x": 2.0,
            "target_y": 0.0,
            "lookahead_x": 3.0,
            "lookahead_y": 1.0,
            "lookahead_yaw": 0.2,
            "queue_len": 8,
        },
    )
    assert np.allclose(dead_vector[-9:-1], np.zeros(8, dtype=np.float32))
    assert dead_vector[-1] == pytest.approx(0.0)
    adapter.close()


def test_intersection2npc_continuous_uses_smaller_render_window(monkeypatch):
    env_module = importlib.import_module(
        "cleanrl_mappo.runtime.envs.intersection.fourway_intersection.Intersection_2NPC_continuous"
    )
    monkeypatch.setattr(env_module.MultiCarlaEnv, "__init__", lambda self, configs: None)

    env = env_module.Intersection2NPCContinuous()

    assert env.configs["env"]["render_x_res"] == 640
    assert env.configs["env"]["render_y_res"] == 360
    assert env.configs["env"]["x_res"] == 300
    assert env.configs["env"]["y_res"] == 120
    for actor_id in ("ego", "car2", "car3"):
        assert env.configs["actors"][actor_id]["x_res"] == 300
        assert env.configs["actors"][actor_id]["y_res"] == 120


def test_legacy_backend_apply_frame_stack_updates_scene_metadata():
    raw_env = _FakeSceneConfiguredEnv()
    backend = LegacyMACADBackend(config=MAPPOConfig(), raw_env=raw_env)
    backend.apply_frame_stack(4)
    metadata = backend.scene_metadata()
    assert raw_env.configs["env"]["framestack"] == 4
    assert metadata.frame_stack == 4


def test_multi_carla_env_frame_stack_fifo_supports_three_frames(monkeypatch):
    pytest.importorskip("carla")
    gym_registration = importlib.import_module("gym.envs.registration")
    monkeypatch.setattr(gym_registration, "register", lambda *args, **kwargs: None)
    for module_name in list(sys.modules):
        if module_name == "cleanrl_mappo.runtime" or module_name.startswith("cleanrl_mappo.runtime."):
            sys.modules.pop(module_name, None)

    MultiCarlaEnv = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env").MultiCarlaEnv

    env = MultiCarlaEnv.__new__(MultiCarlaEnv)
    env._framestack = 3
    env._prev_image = {}
    env._use_depth_camera = False
    env._actor_configs = {"car1": {"use_depth_camera": False}}

    frame0 = np.full((2, 2, 3), 1.0, dtype=np.float32)
    frame1 = np.full((2, 2, 3), 2.0, dtype=np.float32)
    frame2 = np.full((2, 2, 3), 3.0, dtype=np.float32)
    frame3 = np.full((2, 2, 3), 4.0, dtype=np.float32)

    stacked0 = env._stack_processed_image("car1", frame0)
    assert stacked0.shape == (2, 2, 9)
    assert np.allclose(stacked0[:, :, 0:3], frame0)
    assert np.allclose(stacked0[:, :, 3:6], frame0)
    assert np.allclose(stacked0[:, :, 6:9], frame0)

    stacked1 = env._stack_processed_image("car1", frame1)
    assert np.allclose(stacked1[:, :, 0:3], frame0)
    assert np.allclose(stacked1[:, :, 3:6], frame0)
    assert np.allclose(stacked1[:, :, 6:9], frame1)

    stacked2 = env._stack_processed_image("car1", frame2)
    assert np.allclose(stacked2[:, :, 0:3], frame0)
    assert np.allclose(stacked2[:, :, 3:6], frame1)
    assert np.allclose(stacked2[:, :, 6:9], frame2)

    stacked3 = env._stack_processed_image("car1", frame3)
    assert np.allclose(stacked3[:, :, 0:3], frame1)
    assert np.allclose(stacked3[:, :, 3:6], frame2)
    assert np.allclose(stacked3[:, :, 6:9], frame3)


# def test_multi_carla_env_launches_server_with_low_quality_offscreen_flags(monkeypatch, tmp_path):
#     pytest.importorskip("carla")
#     gym_registration = importlib.import_module("gym.envs.registration")
#     monkeypatch.setattr(gym_registration, "register", lambda *args, **kwargs: None)
#     for module_name in list(sys.modules):
#         if module_name == "cleanrl_mappo.runtime" or module_name.startswith("cleanrl_mappo.runtime."):
#             sys.modules.pop(module_name, None)

#     multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
#     MultiCarlaEnv = multi_env_module.MultiCarlaEnv

#     launched: dict[str, object] = {}

#     class _FakeProcess:
#         pid = 43210

#     class _FakeWorldSettings:
#         def __init__(self):
#             self.synchronous_mode = False
#             self.fixed_delta_seconds = None

#     class _FakeWorld:
#         def __init__(self):
#             self._settings = _FakeWorldSettings()

#         def get_settings(self):
#             return self._settings

#         def apply_settings(self, settings):
#             launched["world_settings"] = settings

#     class _FakeTrafficManager:
#         def set_global_distance_to_leading_vehicle(self, value):
#             launched["tm_distance"] = value

#         def set_respawn_dormant_vehicles(self, value):
#             launched["tm_respawn"] = value

#         def set_synchronous_mode(self, value):
#             launched["tm_sync"] = value

#     class _FakeClient:
#         def __init__(self, host, port):
#             launched["client_host"] = host
#             launched["client_port"] = port

#         def set_timeout(self, timeout):
#             launched["timeout"] = timeout

#         def get_server_version(self):
#             return "0.9.13"

#         def load_world(self, server_map):
#             launched["server_map"] = server_map

#         def get_world(self):
#             return _FakeWorld()

#         def get_trafficmanager(self, port):
#             launched["tm_port"] = port
#             return _FakeTrafficManager()

#     def _fake_popen(args, **kwargs):
#         launched["args"] = list(args)
#         return _FakeProcess()

#     monkeypatch.setattr(multi_env_module, "SERVER_BINARY", "/tmp/CarlaUE4.sh")
#     monkeypatch.setattr(multi_env_module, "LOG_DIR", str(tmp_path))
#     monkeypatch.setattr(multi_env_module.GPUtil, "getGPUs", lambda: [])
#     monkeypatch.setattr(multi_env_module.subprocess, "Popen", _fake_popen)
#     monkeypatch.setattr(multi_env_module.carla, "Client", _FakeClient)
#     monkeypatch.setattr(multi_env_module.time, "sleep", lambda *_args, **_kwargs: None)
#     monkeypatch.setattr(multi_env_module.os, "getpgid", lambda pid: pid)
#     monkeypatch.setattr(multi_env_module.os, "killpg", lambda *_args, **_kwargs: None)
#     multi_env_module.live_carla_processes.clear()

#     env = MultiCarlaEnv.__new__(MultiCarlaEnv)
#     env._get_tcp_port = lambda: 34567
#     env._server_map = "/Game/Carla/Maps/Town03"
#     env._env_config = {"render_x_res": 800, "render_y_res": 600}
#     env._server_process = None
#     env._sync_server = True
#     env._fixed_delta_seconds = 0.05
#     env._render = False

#     env._init_server()

#     assert "-quality-level=Low" in launched["args"]
#     assert "-RenderOffScreen" in launched["args"]
#     assert launched["client_host"] == "localhost"
#     assert launched["client_port"] == 34567
#     multi_env_module.live_carla_processes.clear()


def _patch_fake_resnet18_backbone(monkeypatch):
    pretrained_module = importlib.import_module("cleanrl_mappo.core.pretrained_feature_extractor")

    class _FakeBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 512, kernel_size=1)
            self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))

        def forward(self, x):
            return self.pool(self.conv(x))

    monkeypatch.setattr(pretrained_module, "_load_resnet18_backbone", lambda: _FakeBackbone())
    return pretrained_module


def test_pretrained_image_feature_extractor_outputs_projected_features(monkeypatch):
    pretrained_module = _patch_fake_resnet18_backbone(monkeypatch)
    extractor = pretrained_module.PretrainedImageFeatureExtractor(
        input_channels=3,
        output_dim=256,
        freeze_backbone=True,
    )
    images = torch.rand(2, 3, 120, 300, dtype=torch.float32)
    features = extractor(images)
    assert features.shape == (2, 256)
    assert torch.isfinite(features).all()


def test_pretrained_image_feature_extractor_supports_frame_stack_three(monkeypatch):
    pretrained_module = _patch_fake_resnet18_backbone(monkeypatch)
    extractor = pretrained_module.PretrainedImageFeatureExtractor(
        input_channels=9,
        output_dim=256,
        freeze_backbone=True,
    )
    assert extractor.frame_stack == 3
    images = torch.rand(2, 9, 120, 300, dtype=torch.float32)
    features = extractor(images)
    assert features.shape == (2, 256)
    assert torch.isfinite(features).all()


def test_pretrained_image_feature_extractor_freezes_backbone_but_not_projection(monkeypatch):
    pretrained_module = _patch_fake_resnet18_backbone(monkeypatch)
    extractor = pretrained_module.PretrainedImageFeatureExtractor(
        input_channels=3,
        output_dim=256,
        freeze_backbone=True,
    )
    assert all(not param.requires_grad for param in extractor.backbone.parameters())
    assert any(param.requires_grad for param in extractor.proj.parameters())
    extractor.train()
    assert extractor.backbone.training is False


def test_pretrained_image_feature_extractor_rejects_non_multiple_of_three_channels(monkeypatch):
    pretrained_module = _patch_fake_resnet18_backbone(monkeypatch)
    with pytest.raises(ValueError, match="multiple of 3"):
        pretrained_module.PretrainedImageFeatureExtractor(
            input_channels=5,
            output_dim=256,
            freeze_backbone=True,
        )


def test_pretrained_agent_feature_extractor_fuses_vector_and_image_features(monkeypatch):
    pretrained_module = _patch_fake_resnet18_backbone(monkeypatch)
    encoder = pretrained_module.PretrainedAgentFeatureExtractor(
        vector_input_dim=11,
        output_dim=128,
        image_channels=3,
        pretrained_image_feature_dim=256,
        freeze_backbone=True,
    )
    vector_obs = torch.rand(4, 11, dtype=torch.float32)
    image_obs = torch.rand(4, 3, 120, 300, dtype=torch.float32)
    features = encoder(vector_obs, image_obs)
    assert features.shape == (4, 128)


def test_mappo_network_supports_pretrained_image_encoder_variant(monkeypatch):
    _patch_fake_resnet18_backbone(monkeypatch)
    model = MAPPOPolicyValueNet(
        actor_obs_dim=11,
        critic_obs_dim=21,
        num_agents=2,
        action_dim=2,
        agent_feature_dim=64,
        actor_hidden_dim=128,
        critic_hidden_dim=128,
        image_channels=9,
        image_height=120,
        image_width=300,
        image_encoder_variant="resnet18_frozen",
        pretrained_image_feature_dim=256,
        freeze_image_backbone=True,
    )
    actor_obs = torch.rand(1, 2, 11, dtype=torch.float32)
    critic_obs = torch.rand(1, 2, 21, dtype=torch.float32)
    image_obs = torch.rand(1, 2, 9, 120, 300, dtype=torch.float32)
    action, logprob, entropy, value, mean, log_std = model.get_action_and_value(
        actor_obs,
        critic_obs,
        actor_image_obs=image_obs,
        critic_image_obs=image_obs,
    )
    assert action.shape == (1, 2, 2)
    assert logprob.shape == (1, 2)
    assert entropy.shape == (1, 2)
    assert value.shape == (1, 2)
    assert mean.shape == (1, 2, 2)
    assert log_std.shape == (1, 2, 2)


def _shared_frozen_resnet_model(monkeypatch):
    _patch_fake_resnet18_backbone(monkeypatch)
    return MAPPOPolicyValueNet(
        actor_obs_dim=11,
        critic_obs_dim=21,
        num_agents=2,
        action_dim=2,
        agent_feature_dim=64,
        actor_hidden_dim=128,
        critic_hidden_dim=128,
        image_channels=9,
        image_height=120,
        image_width=300,
        image_encoder_variant="resnet18_frozen",
        pretrained_image_feature_dim=256,
        freeze_image_backbone=True,
        share_frozen_resnet_backbone=True,
    )


def test_shared_frozen_resnet_keeps_actor_and_critic_projections_independent(monkeypatch):
    model = _shared_frozen_resnet_model(monkeypatch)
    assert model.shared_image_backbone is not None
    assert model.actor_encoder.visual_projection is not model.critic_encoder.visual_projection
    assert all(not param.requires_grad for param in model.shared_image_backbone.parameters())

    actor_obs = torch.rand(1, 2, 11)
    critic_obs = torch.rand(1, 2, 21)
    images = torch.rand(1, 2, 9, 24, 40)
    features = model.encode_visual_features(images)

    actor_mean, _ = model.actor_params(actor_obs, visual_features=features)
    actor_mean.sum().backward()
    assert model.actor_encoder.visual_projection.weight.grad is not None
    assert model.critic_encoder.visual_projection.weight.grad is None
    assert all(param.grad is None for param in model.shared_image_backbone.parameters())

    model.zero_grad(set_to_none=True)
    model.critic_values(critic_obs, visual_features=features).sum().backward()
    assert model.actor_encoder.visual_projection.weight.grad is None
    assert model.critic_encoder.visual_projection.weight.grad is not None
    assert all(param.grad is None for param in model.shared_image_backbone.parameters())


def test_shared_frozen_resnet_matches_legacy_two_backbone_outputs(monkeypatch):
    _patch_fake_resnet18_backbone(monkeypatch)
    torch.manual_seed(7)
    legacy = MAPPOPolicyValueNet(
        actor_obs_dim=11,
        critic_obs_dim=21,
        num_agents=2,
        action_dim=2,
        agent_feature_dim=64,
        actor_hidden_dim=128,
        critic_hidden_dim=128,
        image_channels=9,
        image_encoder_variant="resnet18_frozen",
        pretrained_image_feature_dim=256,
        freeze_image_backbone=True,
    )
    legacy.critic_encoder.image_encoder.backbone.load_state_dict(
        legacy.actor_encoder.image_encoder.backbone.state_dict()
    )
    shared = _shared_frozen_resnet_model(monkeypatch)
    shared.load_state_dict_compat(legacy.state_dict())

    actor_obs = torch.rand(2, 2, 11)
    critic_obs = torch.rand(2, 2, 21)
    images = torch.rand(2, 2, 9, 24, 40)
    visual_features = shared.encode_visual_features(images)

    legacy_mean, legacy_logstd = legacy.actor_params(actor_obs, images)
    shared_mean, shared_logstd = shared.actor_params(
        actor_obs,
        visual_features=visual_features,
    )
    legacy_values = legacy.critic_values(critic_obs, images)
    shared_values = shared.critic_values(
        critic_obs,
        visual_features=visual_features,
    )
    assert torch.allclose(legacy_mean, shared_mean, atol=1e-5)
    assert torch.allclose(legacy_logstd, shared_logstd, atol=1e-5)
    assert torch.allclose(legacy_values, shared_values, atol=1e-5)


def test_frozen_visual_feature_cache_preserves_three_frame_order_and_resets(monkeypatch):
    model = _shared_frozen_resnet_model(monkeypatch)
    cache = FrozenVisualFeatureCache(model)
    encoded_batch_sizes = []
    hook = model.shared_image_backbone.backbone.register_forward_pre_hook(
        lambda _module, args: encoded_batch_sizes.append(int(args[0].shape[0]))
    )
    frame0 = torch.rand(2, 2, 3, 24, 40)
    frame1 = torch.rand(2, 2, 3, 24, 40)
    initial_images = torch.cat([frame0, frame0, frame0], dim=2)
    next_images = torch.cat([frame0, frame0, frame1], dim=2)

    initial_features = cache.initialize(initial_images).clone()
    advanced_features = cache.advance(next_images).clone()
    expected_advanced = model.encode_visual_features(next_images)
    assert torch.allclose(advanced_features, expected_advanced, atol=1e-5)
    assert torch.allclose(advanced_features[:, :, 0], initial_features[:, :, 1], atol=1e-5)
    assert torch.allclose(advanced_features[:, :, 1], initial_features[:, :, 2], atol=1e-5)
    assert encoded_batch_sizes[:2] == [12, 4]

    actor_obs = torch.rand(2, 2, 11)
    critic_obs = torch.rand(2, 2, 21)
    model.get_action_and_value(
        actor_obs,
        critic_obs,
        visual_features=advanced_features,
    )
    assert encoded_batch_sizes[:2] == [12, 4]

    reset_frame = torch.rand(2, 2, 3, 24, 40)
    reset_images = torch.cat([reset_frame, reset_frame, reset_frame], dim=2)
    before_env0 = cache.features[0].clone()
    cache.reset_envs(reset_images, [1])
    assert torch.allclose(cache.features[0], before_env0, atol=1e-5)
    assert torch.allclose(
        cache.features[1],
        model.encode_visual_features(reset_images[1:2])[0],
        atol=1e-5,
    )
    hook.remove()


def test_rollout_buffer_stores_cached_visual_features_without_raw_images():
    buffer = MAPPOBuffer(
        rollout_length=1,
        num_envs=1,
        num_agents=2,
        action_dim=2,
        actor_obs_dim=4,
        critic_obs_dim=4,
        device=torch.device("cpu"),
        visual_feature_shape=(3, 512),
    )
    features = torch.rand(1, 2, 3, 512)
    buffer.add(
        actor_obs=torch.zeros(1, 2, 4),
        critic_obs=torch.zeros(1, 2, 4),
        actor_images=None,
        critic_images=None,
        visual_features=features,
        actions=torch.zeros(1, 2, 2),
        logprobs=torch.zeros(1, 2),
        rewards=torch.zeros(1, 2),
        values=torch.zeros(1, 2),
        next_values=torch.zeros(1, 2),
        terminated=torch.zeros(1, 2),
        truncated=torch.zeros(1, 2),
        alive_mask=torch.ones(1, 2),
        next_alive_mask=torch.ones(1, 2),
        selected_route_score=torch.zeros(1, 2),
        all_blocked=torch.zeros(1, 2),
        safe_candidate_count=torch.ones(1, 2),
    )
    batch = buffer.get_training_batch()
    assert batch.actor_images is None
    assert batch.critic_images is None
    assert torch.equal(batch.visual_features[0], features)


def test_frozen_resnet_feature_cache_configuration_requires_frozen_shared_backbone():
    valid = MAPPOConfig(
        image_encoder_variant="resnet18_frozen",
        resnet_online_mode="frozen",
        share_frozen_resnet_backbone=True,
        frozen_resnet_feature_cache=True,
    )
    assert valid.visual_architecture_version == "shared_frozen_resnet_v1"

    with pytest.raises(ValueError, match="requires resnet_online_mode='frozen'"):
        MAPPOConfig(
            image_encoder_variant="resnet18_frozen",
            resnet_online_mode="actor_layer4",
            share_frozen_resnet_backbone=True,
            frozen_resnet_feature_cache=True,
        )


def test_adapter_overrides_controlled_npc_reward_function_from_config():
    config = MAPPOConfig(npc_reward_version="advrs_hybrid")
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeSceneConfiguredEnv())
    assert adapter._actor_configs["car1"]["reward_function"] == "advrs_hybrid"
    assert adapter._actor_configs["car2"]["reward_function"] == "advrs_hybrid"
    assert adapter.env.configs["actors"]["car2"]["reward_function"] == "advrs_hybrid"
    assert adapter._actor_configs["ego"]["reward_function"] == "custom"
    adapter.close()


def test_adapter_route_control_override_marks_controlled_npcs_as_behavior_follower():
    config = MAPPOConfig(
        route_control_mode="speed_steer_residual",
        rl_steer_residual_span=0.1,
        rl_speed_residual_span=0.15,
        route_follower_execution_mode="route_only",
        behavior_agent_behavior="normal",
        route_follower_brake_guard_enabled=False,
    )
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeSceneConfiguredEnv())

    assert "route_follower_control" not in adapter._actor_configs["car1"]

    adapter.apply_route_control_mode_override()

    for actor_id in ("car1", "car2"):
        actor_cfg = adapter._actor_configs[actor_id]
        assert actor_cfg["route_follower_control"] is True
        assert actor_cfg["route_follower_steer_residual_span"] == pytest.approx(0.1)
        assert actor_cfg["route_follower_forward_residual_span"] == pytest.approx(0.0)
        assert actor_cfg["route_follower_use_forward_residual"] is False
        assert actor_cfg["route_follower_target_speed_residual_span_mps"] == pytest.approx(0.15)
        assert actor_cfg["route_follower_brake_guard_enabled"] is False
        assert actor_cfg["route_follower_brake_guard_threshold"] == pytest.approx(0.2)
        assert actor_cfg["route_follower_execution_mode"] == "route_only"
        assert actor_cfg["behavior_agent_behavior"] == "normal"
        assert actor_cfg["route_follower_target_speed_mps"] == pytest.approx(
            {"car1": 3.0, "car2": 2.5}[actor_id]
        )
        assert adapter.env.configs["actors"][actor_id]["route_follower_control"] is True
    assert "route_follower_control" not in adapter._actor_configs["ego"]
    assert "route_follower_execution_mode" not in adapter._actor_configs["ego"]
    assert "behavior_agent_behavior" not in adapter._actor_configs["ego"]
    assert "route_follower_control" not in adapter._actor_configs["car3"]
    adapter.close()


def test_adapter_policy_direct_route_enables_route_only_provider_without_forward_residual():
    config = MAPPOConfig(
        route_control_mode="policy_direct_route",
        route_follower_execution_mode="route_only",
        rl_steer_residual_span=0.1,
        route_follower_brake_guard_enabled=False,
    )
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeSceneConfiguredEnv())

    adapter.apply_route_control_mode_override()

    for actor_id in ("car1", "car2"):
        actor_cfg = adapter._actor_configs[actor_id]
        assert actor_cfg["route_follower_control"] is True
        assert actor_cfg["route_follower_steer_residual_span"] == pytest.approx(0.1)
        assert actor_cfg["route_follower_forward_residual_span"] == pytest.approx(0.0)
        assert actor_cfg["route_follower_use_forward_residual"] is False
        assert actor_cfg["route_follower_execution_mode"] == "route_only"
    adapter.close()


def test_adapter_target_speed_route_uses_route_only_without_forward_residual():
    config = MAPPOConfig(
        route_control_mode="target_speed_route",
        route_follower_execution_mode="route_only",
        rl_steer_residual_span=0.1,
        route_follower_brake_guard_enabled=False,
    )
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeSceneConfiguredEnv())

    adapter.apply_route_control_mode_override()

    for actor_id in ("car1", "car2"):
        actor_cfg = adapter._actor_configs[actor_id]
        assert actor_cfg["route_follower_control"] is True
        assert actor_cfg["route_follower_steer_residual_span"] == pytest.approx(0.1)
        assert actor_cfg["route_follower_forward_residual_span"] == pytest.approx(0.0)
        assert actor_cfg["route_follower_use_forward_residual"] is False
        assert actor_cfg["route_follower_target_speed_residual_span_mps"] == pytest.approx(0.0)
        assert actor_cfg["route_follower_execution_mode"] == "route_only"
    adapter.close()


def test_route_only_control_ignores_behavior_agent_brake_guard():
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    applied, ba_control, residual, applied_minus_ba, residual_norm = (
        multi_env_module.MultiCarlaEnv._compose_route_only_control(
            np.asarray([0.4, -0.2], dtype=np.float32),
            ba_control={"throttle": 0.0, "brake": 1.0, "steer": 0.5, "forward": -1.0},
        )
    )

    assert applied["forward"] == pytest.approx(0.4)
    assert applied["throttle"] == pytest.approx(0.4)
    assert applied["brake"] == pytest.approx(0.0)
    assert applied["steer"] == pytest.approx(-0.2)
    assert ba_control == {"steer": 0.0, "throttle": 0.0, "brake": 0.0, "forward": 0.0}
    assert residual["brake_guard_triggered"] == pytest.approx(0.0)
    assert residual["forward"] == pytest.approx(0.4)
    assert applied_minus_ba["forward"] == pytest.approx(0.4)
    assert residual_norm > 0.0


def test_route_only_goal_stop_control_overrides_policy_action_with_full_brake():
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    applied, ba_control, residual, applied_minus_ba, residual_norm = (
        multi_env_module.MultiCarlaEnv._compose_route_only_goal_stop_control(
            np.asarray([0.9, -0.8], dtype=np.float32)
        )
    )

    expected_stop = {"steer": 0.0, "throttle": 0.0, "brake": 1.0, "forward": -1.0}
    assert applied == expected_stop
    assert ba_control == expected_stop
    assert residual["forward"] == pytest.approx(0.0)
    assert residual["steer"] == pytest.approx(0.0)
    assert residual["raw_forward"] == pytest.approx(0.9)
    assert residual["raw_steer"] == pytest.approx(-0.8)
    assert applied_minus_ba == {
        "forward": 0.0,
        "steer": 0.0,
        "throttle": 0.0,
        "brake": 0.0,
    }
    assert residual_norm == pytest.approx(0.0)


def test_tjunction_controlled_npc_destinations_extend_beyond_turn_exit():
    scenario = Scenarios.SSUI3C_TOWN3
    car2 = scenario["actors"]["car2"]
    car3 = scenario["actors"]["car3"]

    assert car2["end"] == pytest.approx([163.4, 115.8, 0.13])
    assert car3["end"] == pytest.approx([167.2, 110.4, 0.0])
    assert car2["end"][1] - car2["start"][1] > 50.0
    assert car3["end"][1] - car3["start"][1] > 45.0


def test_multi_env_avut_collision_termination_helper_handles_npc_and_ego_collisions():
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    env = multi_env_module.MultiCarlaEnv.__new__(multi_env_module.MultiCarlaEnv)
    env._env_config = {"terminate_on_collision_to_ego": True}
    env._actors = {}
    env._collisions = {}

    assert env._should_terminate_on_avut_collision({"car1": {"collision_to_ego": 1.0}}) is True
    assert env._should_terminate_on_avut_collision({"car1": {"collision_to_ego": 0.0}}) is False

    env._actors = {"ego": object()}
    env._collisions = {"ego": object()}
    env._read_observation = lambda actor_id: {
        "collision_vehicles": 1.0,
        "collision_pedestrians": 0.0,
        "collision_other": 0.0,
        "collision_to_ego": 0.0,
    }
    assert env._should_terminate_on_avut_collision({"car1": {"collision_to_ego": 0.0}}) is True

    env._env_config = {"terminate_on_collision_to_ego": False}
    assert env._should_terminate_on_avut_collision({"car1": {"collision_to_ego": 1.0}}) is False


def test_multi_env_terminal_collision_fill_refreshes_infos_without_dropping_existing_fields():
    multi_env_module = importlib.import_module("cleanrl_mappo.runtime.carla.multi_env")
    env = multi_env_module.MultiCarlaEnv.__new__(multi_env_module.MultiCarlaEnv)
    env._actors = {"ego": object(), "car1": object(), "car2": object()}
    read_calls = []

    def read_observation(actor_id):
        read_calls.append(actor_id)
        return {
            "actor_id": actor_id,
            "collision_to_ego": 2.0 if actor_id == "car1" else 0.0,
            "collision_to_controlled_npc": 1.0 if actor_id == "ego" else 0.0,
            "collision_vehicles": 1.0 if actor_id == "ego" else 0.0,
        }

    env._read_observation = read_observation
    existing_info = {"actor_id": "car1", "collision_to_ego": 0.0, "action": [0.25, 0.0]}
    info_dict = {"car1": existing_info}

    env._fill_terminal_collision_infos(info_dict)

    assert info_dict["car1"]["action"] == [0.25, 0.0]
    assert info_dict["car1"]["collision_to_ego"] == pytest.approx(2.0)
    assert info_dict["ego"]["collision_to_controlled_npc"] == pytest.approx(1.0)
    assert info_dict["car2"]["actor_id"] == "car2"
    assert read_calls == ["ego", "car1", "car2"]


def test_adapter_step_exposes_ego_measurements():
    config = MAPPOConfig()
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeSceneConfiguredEnv())
    adapter.reset()
    _, rewards, terminated, truncated, infos, _ = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )
    assert "ego" in rewards
    assert "ego" in terminated
    assert "ego" in truncated
    assert "ego" in infos
    assert rewards["ego"] == pytest.approx(0.0)
    assert not terminated["ego"]
    assert not truncated["ego"]
    adapter.close()


def test_adapter_reset_forces_full_underlying_env_reset():
    config = MAPPOConfig()
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakePartialDoneResetEnv())
    adapter.reset()
    assert adapter.env.reset_seen_done_dict is not None
    assert adapter.env.reset_seen_done_dict["ego"] is True
    assert adapter.env.reset_seen_done_dict["car1"] is True
    assert adapter.env.reset_seen_done_dict["car2"] is True
    assert adapter.env.reset_seen_done_dict["car3"] is True
    assert adapter.env.reset_seen_done_dict["__all__"] is True
    adapter.close()


def test_config_training_schedules_hold_then_cosine():
    config = MAPPOConfig(
        total_timesteps=100,
        learning_rate=1e-4,
        final_learning_rate=2e-5,
        lr_schedule="hold_then_cosine",
        lr_hold_ratio=0.3,
        ent_coef=0.01,
        final_ent_coef=0.005,
        ent_schedule="hold_then_cosine",
        ent_hold_ratio=0.3,
    )
    assert config.learning_rate_at(0) == pytest.approx(1e-4)
    assert config.learning_rate_at(30) == pytest.approx(1e-4)
    assert config.learning_rate_at(100) == pytest.approx(2e-5)
    assert 2e-5 < config.learning_rate_at(65) < 1e-4
    assert config.entropy_coef_at(0) == pytest.approx(0.01)
    assert config.entropy_coef_at(30) == pytest.approx(0.01)
    assert config.entropy_coef_at(100) == pytest.approx(0.005)
    assert 0.005 < config.entropy_coef_at(65) < 0.01


def test_reward_versions_support_alias_and_credit_variants(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()
    prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 3.0,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    curr = {
        "x": 1.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 3.0,
        "collision_to_ego": 1.0,
        "collision_other": 1.0,
        "collision_vehicles": 1.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_curr = {
        "x": 0.5,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 1.0,
        "intersection_otherlane": 1.0,
    }

    alias_value = reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs")
    local_value = reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_local")
    hybrid_value = reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_hybrid")
    shared_value = reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_shared")

    assert alias_value == pytest.approx(local_value)
    assert local_value > shared_value
    assert local_value > hybrid_value
    assert hybrid_value > shared_value
    assert reward.last_components["team_event_collision_to_ego"] == pytest.approx(1.0)
    assert reward.last_components["team_event_ego_offroad"] == pytest.approx(1.0)
    assert reward.last_components["team_event_ego_otherlane"] == pytest.approx(1.0)


def test_reward_versions_keep_local_and_shared_penalties_but_strengthen_hybrid(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module_penalties",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()

    prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 3.0,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    curr = {
        "x": 1.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 3.0,
        "collision_to_ego": 0.0,
        "collision_other": 1.0,
        "collision_vehicles": 1.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_curr = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }

    reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_local")
    assert reward.last_components["npc_collision_other"] == pytest.approx(-40.0)
    assert reward.last_components["npc_collision_vehicles"] == pytest.approx(-20.0)

    reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_hybrid")
    assert reward.last_components["npc_collision_other"] == pytest.approx(-20.0)
    assert reward.last_components["npc_collision_vehicles"] == pytest.approx(-20.0)

    reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_shared")
    assert reward.last_components["npc_collision_other"] == pytest.approx(-40.0)
    assert reward.last_components["npc_collision_vehicles"] == pytest.approx(-20.0)


def test_normalize_npc_reward_version_supports_local_friendly_fire_variant():
    assert normalize_npc_reward_version("advrs_hybrid_localff") == "advrs_hybrid_localff"


def test_normalize_npc_reward_version_supports_speedgoal_variant():
    assert normalize_npc_reward_version("advrs_hybrid_localff_speedgoal") == "advrs_hybrid_localff_speedgoal"


def test_normalize_npc_reward_version_supports_residual_collision_variant():
    assert normalize_npc_reward_version("advrs_residual_collision") == "advrs_residual_collision"
    assert MAPPOConfig(npc_reward_version="advrs_residual_collision").npc_reward_version == "advrs_residual_collision"


def test_normalize_npc_reward_version_supports_coop_normal():
    assert normalize_npc_reward_version("coop_normal") == "coop_normal"
    assert MAPPOConfig(npc_reward_version="coop_normal").npc_reward_version == "coop_normal"


def test_reward_coop_normal_dispatches_non_adversarial_components(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module_coop_normal",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()

    prev = {
        "distance_to_goal": 10.0,
        "forward_speed": 2.0,
        "collision_vehicles": 0.0,
        "collision_other": 0.0,
        "collision_pedestrians": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
        "next_command": "LANE_FOLLOW",
    }
    curr = {
        "distance_to_goal": 8.0,
        "forward_speed": 6.0,
        "collision_vehicles": 0.0,
        "collision_other": 0.0,
        "collision_pedestrians": 0.0,
        "intersection_offroad": 1.0,
        "intersection_otherlane": 2.0,
        "next_command": "LANE_FOLLOW",
    }
    ego_prev = dict(prev)
    ego_curr = dict(curr)

    value = reward.compute_reward(prev, curr, ego_prev, ego_curr, "coop_normal")

    assert reward.last_components["goal_progress"] == pytest.approx(2.0)
    assert reward.last_components["speed"] == pytest.approx(0.6)
    assert reward.last_components["offroad"] == pytest.approx(-0.5)
    assert reward.last_components["otherlane"] == pytest.approx(-1.0)
    assert reward.last_components["lane_follow"] == pytest.approx(0.5)
    assert "collision_to_ego" not in reward.last_components
    assert value == pytest.approx(1.6)


def test_reward_coop_normal_uses_one_to_ten_mps_speed_band(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module_coop_normal_speed",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()

    base = {
        "distance_to_goal": 10.0,
        "forward_speed": 2.0,
        "collision_vehicles": 0.0,
        "collision_other": 0.0,
        "collision_pedestrians": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
        "next_command": "LANE_FOLLOW",
    }
    slow = dict(base, forward_speed=0.5)
    fast = dict(base, forward_speed=12.0)

    reward.compute_reward(base, slow, base, slow, "coop_normal")
    assert reward.last_components["speed"] == pytest.approx(0.1)
    assert reward.last_components["low_speed"] == pytest.approx(-0.5)
    assert "overspeed" not in reward.last_components

    reward.compute_reward(base, fast, base, fast, "coop_normal")
    assert reward.last_components["speed"] == pytest.approx(1.0)
    assert reward.last_components["low_speed"] == pytest.approx(0.0)
    assert "overspeed" not in reward.last_components


def test_reward_localff_splits_external_and_controlled_vehicle_penalties(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module_localff",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()

    prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 3.0,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 0.0,
        "collision_to_controlled_npc": 0.0,
        "collision_to_external_vehicle": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    curr = {
        "x": 0.5,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 3.0,
        "collision_to_ego": 1.0,
        "collision_other": 0.0,
        "collision_vehicles": 2.0,
        "collision_to_controlled_npc": 1.0,
        "collision_to_external_vehicle": 1.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_curr = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }

    reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_hybrid_localff")
    assert reward.last_components["collision_to_ego"] == pytest.approx(60.0)
    assert reward.last_components["npc_collision_vehicles"] == pytest.approx(0.0)
    assert reward.last_components["npc_collision_external_vehicle"] == pytest.approx(-20.0)
    assert reward.last_components["npc_collision_controlled_active"] == pytest.approx(-40.0)


def test_reward_localff_skips_controlled_collision_penalty_for_near_stationary_agent(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module_localff_low_speed",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()

    prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 0.2,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 0.0,
        "collision_to_controlled_npc": 0.0,
        "collision_to_external_vehicle": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    curr = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 0.2,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 1.0,
        "collision_to_controlled_npc": 1.0,
        "collision_to_external_vehicle": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_curr = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }

    reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_hybrid_localff")
    assert reward.last_components["npc_collision_controlled_active"] == pytest.approx(0.0)


def test_reward_speedgoal_uses_destination_velocity_range_and_weak_proximity(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module_speedgoal",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()

    prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 6.0,
        "distance_to_goal": 20.0,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 0.0,
        "collision_to_controlled_npc": 0.0,
        "collision_to_external_vehicle": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    curr = {
        "x": 6.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 10.0,
        "distance_to_goal": 18.8,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 0.0,
        "collision_to_controlled_npc": 0.0,
        "collision_to_external_vehicle": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_curr = {
        "x": 10.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }

    reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_hybrid_localff_speedgoal")
    assert reward.last_components["distance"] == pytest.approx(0.0)
    assert reward.last_components["speed"] == pytest.approx(0.0)
    assert reward.last_components["destination_reward"] == pytest.approx(1.0)
    assert reward.last_components["velocity_range_reward"] == pytest.approx(1.0)
    assert reward.last_components["ego_proximity"] == pytest.approx((0.1 * (16.0 / 20.0)))


def test_reward_speedgoal_penalizes_low_and_high_speeds(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module_speedgoal_limits",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()

    base_prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 0.0,
        "distance_to_goal": 5.0,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 0.0,
        "collision_to_controlled_npc": 0.0,
        "collision_to_external_vehicle": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_prev = {
        "x": 20.0,
        "y": 0.0,
        "z": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego_curr = dict(ego_prev)

    low_curr = dict(base_prev)
    low_curr["forward_speed"] = 0.0
    reward.compute_reward(base_prev, low_curr, ego_prev, ego_curr, "advrs_hybrid_localff_speedgoal")
    assert reward.last_components["velocity_range_reward"] < 0.0

    low_edge_curr = dict(base_prev)
    low_edge_curr["forward_speed"] = 1.0
    reward.compute_reward(base_prev, low_edge_curr, ego_prev, ego_curr, "advrs_hybrid_localff_speedgoal")
    assert reward.last_components["velocity_range_reward"] == pytest.approx(0.0)

    high_curr = dict(base_prev)
    high_curr["forward_speed"] = 12.0
    reward.compute_reward(base_prev, high_curr, ego_prev, ego_curr, "advrs_hybrid_localff_speedgoal")
    assert reward.last_components["velocity_range_reward"] == pytest.approx((10.0 - 12.0) / 9.0)


def test_reward_residual_collision_prioritizes_ego_collision_with_realism_guards(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module_residual_collision",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()

    prev = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 3.0,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 0.0,
        "collision_to_controlled_npc": 0.0,
        "collision_to_external_vehicle": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
        "distance_to_ego": 10.0,
        "residual_action": {"forward": 0.0, "steer": 0.0},
        "residual_norm": 0.0,
    }
    curr = {
        "x": 1.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 3.0,
        "collision_to_ego": 1.0,
        "collision_other": 1.0,
        "collision_vehicles": 3.0,
        "collision_to_controlled_npc": 1.0,
        "collision_to_external_vehicle": 1.0,
        "intersection_offroad": 1.0,
        "intersection_otherlane": 2.0,
        "distance_to_ego": 6.0,
        "residual_action": {"forward": 0.0, "steer": 0.05},
        "residual_norm": 0.05,
    }
    ego_prev = {"x": 0.0, "y": 0.0, "z": 0.0, "intersection_offroad": 0.0, "intersection_otherlane": 0.0}
    ego_curr = {"x": 0.0, "y": 0.0, "z": 0.0, "intersection_offroad": 1.0, "intersection_otherlane": 1.0}

    value = reward.compute_reward(prev, curr, ego_prev, ego_curr, "advrs_residual_collision")

    assert reward.last_components["collision_to_ego"] == pytest.approx(100.0)
    assert reward.last_components["ego_proximity"] == pytest.approx(0.7)
    assert reward.last_components["ttc_risk"] == pytest.approx(0.0)
    assert reward.last_components["ego_offroad"] == pytest.approx(0.2)
    assert reward.last_components["ego_otherlane"] == pytest.approx(0.2)
    assert reward.last_components["npc_collision_other"] == pytest.approx(-20.0)
    assert reward.last_components["npc_collision_external_vehicle"] == pytest.approx(-20.0)
    assert reward.last_components["npc_collision_controlled_active"] == pytest.approx(-20.0)
    assert reward.last_components["npc_offroad_penalty"] == pytest.approx(0.0)
    assert reward.last_components["npc_otherlane_penalty"] == pytest.approx(0.0)
    assert reward.last_components["residual_norm_penalty"] == pytest.approx(0.0)
    assert reward.last_components["residual_smoothness_penalty"] == pytest.approx(0.0)
    assert reward.last_components["residual_norm_value"] == pytest.approx(0.05)
    assert reward.last_components["residual_smoothness"] == pytest.approx(0.05)
    assert reward.last_components["npc_lane_violation"] == pytest.approx(3.0)
    assert value == pytest.approx(41.1)


def test_reward_residual_collision_handles_missing_residual_fields_and_bounds_proximity(monkeypatch):
    utils_module = ModuleType("cleanrl_mappo.runtime.carla.Utils")
    utils_module.calculate_distance = lambda x, y, z, ego_x, ego_y, ego_z: math.sqrt(
        (x - ego_x) ** 2 + (y - ego_y) ** 2 + (z - ego_z) ** 2
    )
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime", ModuleType("cleanrl_mappo.runtime"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla", ModuleType("cleanrl_mappo.runtime.carla"))
    monkeypatch.setitem(sys.modules, "cleanrl_mappo.runtime.carla.Utils", utils_module)
    reward_spec = importlib.util.spec_from_file_location(
        "_test_reward_module_residual_collision_defaults",
        SRC / "cleanrl_mappo" / "runtime" / "carla" / "reward.py",
    )
    assert reward_spec is not None and reward_spec.loader is not None
    reward_module = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward_module)
    reward = reward_module.Reward()

    base = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "forward_speed": 3.0,
        "collision_to_ego": 0.0,
        "collision_other": 0.0,
        "collision_vehicles": 0.0,
        "collision_to_controlled_npc": 0.0,
        "collision_to_external_vehicle": 0.0,
        "intersection_offroad": 0.0,
        "intersection_otherlane": 0.0,
    }
    ego = {"x": 0.0, "y": 0.0, "z": 0.0}
    far_curr = dict(base, distance_to_ego=20.0)
    near_curr = dict(base, distance_to_ego=3.0)

    reward.compute_reward(base, far_curr, ego, ego, "advrs_residual_collision")
    far_value = reward.last_components["ego_proximity"]
    assert far_value == pytest.approx(0.0)
    assert reward.last_components["residual_norm_penalty"] == pytest.approx(0.0)
    assert reward.last_components["residual_smoothness_penalty"] == pytest.approx(0.0)

    reward.compute_reward(base, near_curr, ego, ego, "advrs_residual_collision")
    assert reward.last_components["ego_proximity"] > far_value
    assert reward.last_components["ego_proximity"] == pytest.approx(0.85)


def test_adapter_team_reward_mixer_defaults_to_no_shared_bonus():
    config = MAPPOConfig()
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeTeamRewardEnv("team_collision"))
    adapter.reset()
    _, rewards, _, _, infos, _ = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )
    assert rewards["car1"] == pytest.approx(1.0)
    assert rewards["car2"] == pytest.approx(2.0)
    assert infos["car1"]["reward_component_team_collision_to_ego"] == pytest.approx(0.0)
    assert infos["car2"]["reward_component_team_collision_to_ego"] == pytest.approx(0.0)
    adapter.close()


def test_adapter_team_reward_mixer_hybrid_shares_small_bonus():
    config = MAPPOConfig(npc_reward_version="advrs_hybrid")
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeTeamRewardEnv("team_collision"))
    adapter.reset()
    _, rewards, _, _, infos, _ = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )
    assert rewards["car1"] == pytest.approx(21.0)
    assert rewards["car2"] == pytest.approx(22.0)
    assert infos["car1"]["reward_component_team_collision_to_ego"] == pytest.approx(20.0)
    assert infos["car2"]["reward_component_team_collision_to_ego"] == pytest.approx(20.0)
    adapter.close()


def test_adapter_team_reward_mixer_localff_shares_reduced_bonus():
    config = MAPPOConfig(npc_reward_version="advrs_hybrid_localff")
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeTeamRewardEnv("team_collision"))
    adapter.reset()
    _, rewards, _, _, infos, _ = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )
    assert rewards["car1"] == pytest.approx(11.0)
    assert rewards["car2"] == pytest.approx(12.0)
    assert infos["car1"]["reward_component_team_collision_to_ego"] == pytest.approx(10.0)
    assert infos["car2"]["reward_component_team_collision_to_ego"] == pytest.approx(10.0)
    adapter.close()


def test_adapter_team_reward_mixer_speedgoal_shares_reduced_bonus():
    config = MAPPOConfig(npc_reward_version="advrs_hybrid_localff_speedgoal")
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeTeamRewardEnv("team_collision"))
    adapter.reset()
    _, rewards, _, _, infos, _ = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )
    assert rewards["car1"] == pytest.approx(11.0)
    assert rewards["car2"] == pytest.approx(12.0)
    assert infos["car1"]["reward_component_team_collision_to_ego"] == pytest.approx(10.0)
    assert infos["car2"]["reward_component_team_collision_to_ego"] == pytest.approx(10.0)
    adapter.close()


def test_adapter_team_reward_mixer_speedgoal_keeps_internal_penalty_disabled():
    config = MAPPOConfig(npc_reward_version="advrs_hybrid_localff_speedgoal")
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeTeamRewardEnv("internal_collision"))
    adapter.reset()
    _, rewards, _, _, infos, _ = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )
    assert rewards["car1"] == pytest.approx(1.0)
    assert rewards["car2"] == pytest.approx(2.0)
    assert infos["car1"]["reward_component_team_internal_collision"] == pytest.approx(0.0)
    assert infos["car2"]["reward_component_team_internal_collision"] == pytest.approx(0.0)
    adapter.close()


def test_adapter_team_reward_mixer_shared_shares_large_bonus():
    config = MAPPOConfig(npc_reward_version="advrs_shared")
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeTeamRewardEnv("team_collision"))
    adapter.reset()
    _, rewards, _, _, infos, _ = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )
    assert rewards["car1"] == pytest.approx(81.0)
    assert rewards["car2"] == pytest.approx(82.0)
    assert infos["car1"]["reward_component_team_collision_to_ego"] == pytest.approx(80.0)
    assert infos["car2"]["reward_component_team_collision_to_ego"] == pytest.approx(80.0)
    adapter.close()


def test_adapter_team_reward_mixer_defaults_to_no_internal_penalty():
    config = MAPPOConfig()
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeTeamRewardEnv("internal_collision"))
    adapter.reset()
    _, rewards, _, _, infos, _ = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )
    assert rewards["car1"] == pytest.approx(1.0)
    assert rewards["car2"] == pytest.approx(2.0)
    assert infos["car1"]["reward_component_team_internal_collision"] == pytest.approx(0.0)
    assert infos["car2"]["reward_component_team_internal_collision"] == pytest.approx(0.0)
    adapter.close()


def test_adapter_team_reward_mixer_localff_keeps_internal_penalty_disabled():
    config = MAPPOConfig(npc_reward_version="advrs_hybrid_localff")
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeTeamRewardEnv("internal_collision"))
    adapter.reset()
    _, rewards, _, _, infos, _ = adapter.step(
        {
            "car1": np.asarray([0.0, 0.0], dtype=np.float32),
            "car2": np.asarray([0.0, 0.0], dtype=np.float32),
        }
    )
    assert rewards["car1"] == pytest.approx(1.0)
    assert rewards["car2"] == pytest.approx(2.0)
    assert infos["car1"]["reward_component_team_internal_collision"] == pytest.approx(0.0)
    assert infos["car2"]["reward_component_team_internal_collision"] == pytest.approx(0.0)
    adapter.close()


def test_tjunction2npc_carlacola_spawn_is_moved_forward():
    assert Scenarios.SSUI3C_TOWN3["actors"]["car2"]["start"] == [183, 59, 0.4]
    assert Scenarios.SSUI3C_TOWN3["actors"]["car2"]["end"] == [163.4, 90.8, 0.13]
    assert Scenarios.SSUI3C_TOWN3["actors"]["ego"]["start"] == [170.5, 78, 0.4]
    assert Scenarios.SSUI3C_TOWN3["actors"]["car3"]["start"] == [147.6, 62.6, 0.4]


def test_tjunction2npc_car2assist_scene_rebalances_spawn_geometry():
    scenario = Scenarios.SSUI3C_TOWN3_CAR2_ASSIST
    assert scenario["actors"]["ego"]["start"] == [170.5, 78, 0.4]
    assert scenario["actors"]["car2"]["start"] == [180.4, 63.3, 0.4]
    assert scenario["actors"]["car3"]["start"] == [145.6, 60.3, 0.4]
    ego_start = np.asarray(scenario["actors"]["ego"]["start"][:2], dtype=np.float32)
    car2_start = np.asarray(scenario["actors"]["car2"]["start"][:2], dtype=np.float32)
    car3_start = np.asarray(scenario["actors"]["car3"]["start"][:2], dtype=np.float32)
    assert np.linalg.norm(ego_start - car2_start) == pytest.approx(17.75, abs=0.05)
    assert np.linalg.norm(ego_start - car3_start) == pytest.approx(30.50, abs=0.05)


def test_tjunction2npc_swapsym_scene_swaps_npc_lane_geometry():
    scenario = Scenarios.SSUI3C_TOWN3_SWAP_SYMMETRIC_START
    assert scenario["actors"]["ego"]["start"] == [170.5, 78, 0.4]
    assert scenario["actors"]["ego"]["end"] == [131.2, 56, 0]
    assert scenario["actors"]["car1"]["start"] == [170.5, 78, 0.4]
    assert scenario["actors"]["car1"]["end"] == [215.4, 62.6, 0]
    assert scenario["actors"]["car2"]["start"] == [147.6, 62.6, 0.4]
    assert scenario["actors"]["car2"]["end"] == [167.2, 110.4, 0]
    assert scenario["actors"]["car3"]["start"] == [183, 59, 0.4]
    assert scenario["actors"]["car3"]["end"] == [163.4, 115.8, 0.13]


def test_tjunction2npc_car2assist_env_id_is_registered_and_exported():
    runtime_pkg = importlib.import_module("cleanrl_mappo.runtime")
    import gym

    assert "Town03I3C2_car2assist_measure_continuous-v0" in runtime_pkg._AVAILABLE_ENVS
    spec = gym.spec("Town03I3C2_car2assist_measure_continuous-v0")
    assert spec.entry_point == "cleanrl_mappo.runtime.envs:Town03I3C2_car2assist_measure_continuous"
    env_exports = (SRC / "cleanrl_mappo" / "runtime" / "envs" / "__init__.py").read_text(encoding="utf-8")
    assert "Town03I3C2_car2assist_measure_continuous" in env_exports


def test_tjunction2npc_swapsym_env_id_is_registered_and_exported():
    runtime_pkg = importlib.import_module("cleanrl_mappo.runtime")
    import gym

    assert "Town03I3C2_swapsym_measure_continuous-v0" in runtime_pkg._AVAILABLE_ENVS
    spec = gym.spec("Town03I3C2_swapsym_measure_continuous-v0")
    assert spec.entry_point == "cleanrl_mappo.runtime.envs:Town03I3C2_swapsym_measure_continuous"
    env_exports = (SRC / "cleanrl_mappo" / "runtime" / "envs" / "__init__.py").read_text(encoding="utf-8")
    assert "Town03I3C2_swapsym_measure_continuous" in env_exports


def test_scene_sweep_resolves_car2assist_scene_key():
    scene_sweep_cli = importlib.import_module("cleanrl_mappo.cli.scene_sweep")
    scene = scene_sweep_cli.resolve_scene_specs(["tjunction2npc_car2assist"])[0]
    assert scene.key == "tjunction2npc_car2assist"
    assert scene.label == "T-junction 2NPC (car2 assist geometry)"
    assert scene.env_id == "Town03I3C2_car2assist_measure_continuous-v0"
    assert "tjunction2npc_car2assist" not in scene_sweep_cli.DEFAULT_SCENE_KEYS


def test_scene_sweep_resolves_swapsym_scene_key():
    scene_sweep_cli = importlib.import_module("cleanrl_mappo.cli.scene_sweep")
    scene = scene_sweep_cli.resolve_scene_specs(["tjunction2npc_swapsym"])[0]
    assert scene.key == "tjunction2npc_swapsym"
    assert scene.label == "T-junction 2NPC (swapped NPC lane geometry)"
    assert scene.env_id == "Town03I3C2_swapsym_measure_continuous-v0"
    assert "tjunction2npc_swapsym" not in scene_sweep_cli.DEFAULT_SCENE_KEYS


def test_adapter_preserves_explicit_stricter_episode_cap_when_syncing_scene_limit():
    config = MAPPOConfig(max_episode_steps=64)
    adapter = TJunctionAdapter(config, env_factory=lambda: _FakeSceneConfiguredEnv(max_steps=200))
    assert config.fixed_delta_seconds == pytest.approx(0.05)
    assert config.max_episode_steps == 64
    adapter.close()


def test_adapter_rejects_discrete_action_scenes():
    with pytest.raises(ValueError, match="discrete_actions=True"):
        TJunctionAdapter(MAPPOConfig(env_id="Town03_roundabout-v0"), env_factory=lambda: _FakeSceneConfiguredEnv(discrete_actions=True))


def test_module_entrypoints_expose_help():
    env = os.environ.copy()
    env['PYTHONPATH'] = str(SRC)
    train_result = subprocess.run(
        [sys.executable, '-m', 'cleanrl_mappo.cli.train', '--help'],
        cwd=str(ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert train_result.returncode == 0, train_result.stderr
    assert '--rollout-length' in train_result.stdout

    eval_result = subprocess.run(
        [sys.executable, '-m', 'cleanrl_mappo.cli.evaluate', '--help'],
        cwd=str(ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert eval_result.returncode == 0, eval_result.stderr
    assert '--episodes' in eval_result.stdout

    dt_alignment_result = subprocess.run(
        [sys.executable, '-m', 'cleanrl_mappo.cli.dt_alignment', '--help'],
        cwd=str(ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert dt_alignment_result.returncode == 0, dt_alignment_result.stderr
    assert '--reference-dt' in dt_alignment_result.stdout

    scene_sweep_result = subprocess.run(
        [sys.executable, '-m', 'cleanrl_mappo.cli.scene_sweep', '--help'],
        cwd=str(ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert scene_sweep_result.returncode == 0, scene_sweep_result.stderr
    assert '--scenes' in scene_sweep_result.stdout

    export_result = subprocess.run(
        [sys.executable, '-m', 'cleanrl_mappo.cli.export_paper_tables', '--help'],
        cwd=str(ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert export_result.returncode == 0, export_result.stderr
    assert 'scene_sweeps' in export_result.stdout

    check_3090_result = subprocess.run(
        [sys.executable, '-m', 'cleanrl_mappo.cli.check_3090_env', '--help'],
        cwd=str(ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert check_3090_result.returncode == 0, check_3090_result.stderr
    assert '--expected-arch' in check_3090_result.stdout


def test_direct_script_entrypoints_expose_help():
    train_result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'train_mappo.py'), '--help'],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert train_result.returncode == 0, train_result.stderr
    assert '--rollout-length' in train_result.stdout

    eval_wrapper_result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'evaluate_mappo.py'), '--help'],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert eval_wrapper_result.returncode == 0, eval_wrapper_result.stderr
    assert '--episodes' in eval_wrapper_result.stdout

    cli_train_result = subprocess.run(
        [sys.executable, str(SRC / 'cleanrl_mappo' / 'cli' / 'train.py'), '--help'],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert cli_train_result.returncode == 0, cli_train_result.stderr
    assert '--rollout-length' in cli_train_result.stdout

    dt_alignment_result = subprocess.run(
        [sys.executable, str(SRC / 'cleanrl_mappo' / 'cli' / 'dt_alignment.py'), '--help'],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert dt_alignment_result.returncode == 0, dt_alignment_result.stderr
    assert '--reference-dt' in dt_alignment_result.stdout

    scene_sweep_result = subprocess.run(
        [sys.executable, str(SRC / 'cleanrl_mappo' / 'cli' / 'scene_sweep.py'), '--help'],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert scene_sweep_result.returncode == 0, scene_sweep_result.stderr
    assert '--scenes' in scene_sweep_result.stdout

    export_result = subprocess.run(
        [sys.executable, str(SRC / 'cleanrl_mappo' / 'cli' / 'export_paper_tables.py'), '--help'],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert export_result.returncode == 0, export_result.stderr
    assert 'scene_sweeps' in export_result.stdout

    check_3090_result = subprocess.run(
        [sys.executable, str(SRC / 'cleanrl_mappo' / 'cli' / 'check_3090_env.py'), '--help'],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert check_3090_result.returncode == 0, check_3090_result.stderr
    assert '--expected-arch' in check_3090_result.stdout
