from __future__ import annotations

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cleanrl_mappo.core.config import MAPPOConfig
from cleanrl_mappo.core.dynamics_router_routeaware import RouteAwareDynamicsRouter
from cleanrl_mappo.core.shared_waypoint_ppo import (
    CANDIDATE_SAMPLE_INDICES,
    DYNAMICS_ORDER,
    INPUT_DIM,
    STATE_ORDER,
    TRAJECTORY_POINT_ORDER,
    ExportedSharedWaypointValue,
    SharedWaypointPPO,
    build_shared_ppo_candidate_features,
    build_shared_ppo_features,
    candidate_speed_profiles_from_states,
)
from cleanrl_mappo.integrations.macad.adapter import MACADAdapter
from research.offline_critic_pretrain.shared_waypoint_carla_env import (
    SharedWaypointCarlaEnv,
    classify_training_step,
    curriculum_cumulative_difficulty_steps,
    curriculum_difficulty_weights,
    curriculum_stage,
)


def test_three_stage_curriculum_is_smooth_and_retains_earlier_tasks():
    assert curriculum_stage(0) == "L0"
    assert curriculum_stage(400_000) == "L0"
    assert curriculum_stage(400_001) == "L1"
    assert curriculum_stage(1_200_001) == "L2"
    assert curriculum_difficulty_weights(0) == {
        "nominal": 1.0,
        "challenging": 0.0,
        "boundary": 0.0,
    }
    middle = curriculum_difficulty_weights(800_000)
    assert middle == pytest.approx(
        {"nominal": 0.65, "challenging": 0.25, "boundary": 0.10}
    )
    assert curriculum_difficulty_weights(1_200_000) == pytest.approx(
        {"nominal": 0.30, "challenging": 0.50, "boundary": 0.20}
    )
    assert curriculum_difficulty_weights(2_000_000) == pytest.approx(
        {"nominal": 0.20, "challenging": 0.40, "boundary": 0.40}
    )


def test_cumulative_curriculum_targets_count_decision_steps_not_episodes():
    assert curriculum_cumulative_difficulty_steps(400_000) == pytest.approx(
        {"nominal": 400_000.0, "challenging": 0.0, "boundary": 0.0}
    )
    assert curriculum_cumulative_difficulty_steps(1_200_000) == pytest.approx(
        {"nominal": 920_000.0, "challenging": 200_000.0, "boundary": 80_000.0}
    )
    assert curriculum_cumulative_difficulty_steps(2_000_000) == pytest.approx(
        {"nominal": 1_120_000.0, "challenging": 560_000.0, "boundary": 320_000.0}
    )


def test_tracking_failure_is_penalized_and_cannot_count_as_route_complete():
    failed = classify_training_step(
        distance_m=1.51,
        collision=False,
        rollover=False,
        stuck=False,
        reference_finished=True,
        truncated=False,
    )
    assert failed["reward"] == -1.5
    assert failed["done"]
    assert not failed["route_complete"]
    assert failed["termination_reason"] == "tracking_error"
    completed = classify_training_step(
        distance_m=0.2,
        collision=False,
        rollover=False,
        stuck=False,
        reference_finished=True,
        truncated=False,
    )
    assert completed["route_complete"]
    assert completed["termination_reason"] == "route_complete"


def test_vehicle_sampler_prioritizes_fewest_accumulated_decision_steps():
    env = SharedWaypointCarlaEnv.__new__(SharedWaypointCarlaEnv)
    env.active_split = "train"
    env.blueprints = ["vehicle.a", "vehicle.b", "vehicle.c"]
    env.vehicle_decision_steps = {"vehicle.a": 100, "vehicle.b": 40, "vehicle.c": 70}
    env.rng = random.Random(1)
    assert env._choose_blueprint() == "vehicle.b"


def test_scenario_sampler_repays_boundary_transition_deficit():
    env = SharedWaypointCarlaEnv.__new__(SharedWaypointCarlaEnv)
    env.active_split = "train"
    env.curriculum_global_step = 1_200_000
    env.curriculum_total_steps = 2_000_000
    env.rng = random.Random(1)
    env.difficulty_decision_steps = {
        "nominal": 920_000,
        "challenging": 200_000,
        "boundary": 0,
    }
    env.family_difficulty_decision_steps = {
        (difficulty, family): 0
        for difficulty in ("nominal", "challenging", "boundary")
        for family in ("left_turn", "right_turn")
    }
    env.family_difficulty_decision_steps[("boundary", "left_turn")] = 100
    env.scenarios = [
        SimpleNamespace(difficulty=difficulty, family=family)
        for difficulty in ("nominal", "challenging", "boundary")
        for family in ("left_turn", "right_turn")
    ]
    selected = env._choose_scenario()
    assert selected.difficulty == "boundary"
    assert selected.family == "right_turn"


def _feature_inputs():
    pose = torch.tensor([[[10.0, 20.0, 0.0, 3.0]]])
    motion = torch.tensor([[[3.0, -1.5, 2.0, 0.25]]])
    waypoints = torch.zeros((1, 1, 2, 96, 3))
    waypoints[..., 0] = torch.arange(1, 97, dtype=torch.float32) + 10.0
    waypoints[..., 1] = 20.0
    speeds = torch.tensor([[[6.0, 9.0]]])
    dynamics = torch.tensor([[3.0, 0.6, 1.0, 4.0, 6.0, 15.0]])
    return pose, motion, waypoints, speeds, dynamics


def test_90d_feature_order_and_96_to_20_sampling():
    features = build_shared_ppo_features(*_feature_inputs())
    assert features.shape == (1, 1, 2, INPUT_DIM)
    assert list(CANDIDATE_SAMPLE_INDICES) == list(range(3, 80, 4))
    assert torch.allclose(features[0, 0, 0, :4], torch.tensor([0.1, -0.05, 2.0 / 6.0, 0.25]))
    trajectory = features[0, 0, 0, 4:84].reshape(20, 4)
    assert torch.allclose(trajectory[:, 0], torch.arange(4, 81, 4) / 50.0)
    assert torch.allclose(trajectory[:, 1:3], torch.zeros((20, 2)))
    assert torch.allclose(trajectory[:, 3], torch.full((20,), 6.0 / 30.0))
    assert torch.allclose(features[0, 0, 0, -6:], torch.full((6,), 0.5))


def test_online_candidate_features_use_predicted_speed_sequence_not_scalar_target():
    pose, motion, waypoints, _, dynamics = _feature_inputs()
    candidate_states = torch.zeros((1, 1, 2, 96, 4))
    candidate_states[..., 3] = torch.arange(
        96,
        dtype=torch.float32,
    ).view(1, 1, 1, 96)
    features = build_shared_ppo_candidate_features(
        pose,
        motion,
        candidate_states,
        waypoints,
        dynamics,
    )
    trajectory = features[0, 0, 0, 4:84].reshape(20, 4)
    assert torch.allclose(
        trajectory[:, 3],
        torch.tensor(CANDIDATE_SAMPLE_INDICES, dtype=torch.float32) / 30.0,
    )
    assert torch.equal(
        candidate_speed_profiles_from_states(candidate_states),
        candidate_states[..., 3],
    )


def test_candidate_speed_profiles_reject_invalid_shape_and_negative_speed():
    with pytest.raises(ValueError, match="shape"):
        candidate_speed_profiles_from_states(torch.zeros((1, 1, 96, 4)))
    invalid = torch.zeros((1, 1, 1, 96, 4))
    invalid[..., 10, 3] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        candidate_speed_profiles_from_states(invalid)


def test_branch_shapes_and_actor_critic_parameters_are_independent():
    model = SharedWaypointPPO()
    features = torch.zeros((7, INPUT_DIM))
    state, trajectory, dynamics = model.actor.encoder.encode_branches(features)
    assert (state.shape[-1], trajectory.shape[-1], dynamics.shape[-1]) == (32, 128, 32)
    assert torch.cat([state, trajectory, dynamics], dim=-1).shape[-1] == 192
    actor_parameters = {id(parameter) for parameter in model.actor.encoder.parameters()}
    critic_parameters = {id(parameter) for parameter in model.critic.encoder.parameters()}
    assert actor_parameters.isdisjoint(critic_parameters)


def test_current_steer_measurement_defaults_to_zero_and_uses_applied_control():
    assert np.array_equal(
        MACADAdapter._critic_motion_from_measurement(None), np.zeros(4, dtype=np.float32)
    )
    measured = MACADAdapter._critic_motion_from_measurement(
        {
            "velocity_longitudinal_mps": 4.0,
            "velocity_lateral_mps": -0.5,
            "gear": 1,
            "current_steer": -0.3,
        }
    )
    assert np.allclose(measured, [4.0, -0.5, 1.0, -0.3])


def _write_manifest(tmp_path, *, bias=0.0, value_min=-1e9, calibrated=True):
    model = SharedWaypointPPO()
    with torch.no_grad():
        for parameter in model.critic.parameters():
            parameter.zero_()
        model.critic.value_head.bias.fill_(bias)
    weights = tmp_path / "shared.pt"
    torch.save({"critic_state_dict": model.critic.state_dict()}, weights)
    manifest = tmp_path / "shared.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "input_dim": INPUT_DIM,
                "input_groups": {
                    "state": list(STATE_ORDER),
                    "trajectory_point": list(TRAJECTORY_POINT_ORDER),
                    "dynamics": list(DYNAMICS_ORDER),
                },
                "candidate_sample_indices": list(CANDIDATE_SAMPLE_INDICES),
                "critic_weights": weights.name,
                "calibration": {
                    "calibrated_with_formal_executor": calibrated,
                    "critic_speed_profile_source": "candidate_states[...,3]",
                    "critic_speed_sample_indices": list(
                        CANDIDATE_SAMPLE_INDICES
                    ),
                    "formal_executor_config": {
                        "route_control_mode": "target_speed_route",
                        "route_follower_execution_mode": "route_only",
                        "route_candidate_in_loop": True,
                        "route_follower_speed_kp": 0.35,
                        "route_follower_max_throttle": 0.45,
                        "route_follower_max_brake": 0.35,
                        "route_tracking_min_lookahead_m": 4.0,
                        "route_tracking_speed_lookahead_gain_s": 1.0,
                        "route_tracking_fallback_to_planner": True,
                        "selected_steer_feedforward_weight": 0.5,
                        "candidate_horizon": 96,
                        "fixed_delta_seconds": 0.025,
                    },
                    "behavior_score_config": {
                        "router_goal_progress_weight": 4.0,
                        "router_heading_alignment_weight": 1.0,
                        "route_center_deviation_penalty_weight": 0.5,
                        "router_launch_turn_penalty_weight": 0.0,
                        "router_anchor_deviation_penalty_weight": 0.0,
                    },
                    "value_mean": 0.0,
                    "value_std": 1.0,
                    "T_B": 1.0,
                    "T_V": 1.0,
                    "V_min_normalized": value_min,
                },
            }
        ),
        encoding="utf-8",
    )
    dynamics = tmp_path / "dynamics.json"
    dynamics.write_text(
        json.dumps(
            {
                "vehicles": {
                    blueprint: {
                        "physical": {
                            "wheelbase": 2.8,
                            "delta_max": 0.7,
                            "delta_dot_max": 0.8,
                            "a_max": 3.0,
                            "brake_max": 6.0,
                            "speed_max_operating": 15.0,
                        }
                    }
                    for blueprint in (
                        "vehicle.tesla.model3",
                        "vehicle.carlamotors.carlacola",
                    )
                }
            }
        ),
        encoding="utf-8",
    )
    return model.critic, manifest


def test_exported_critic_roundtrip(tmp_path):
    critic, manifest = _write_manifest(tmp_path, bias=0.75)
    exported = ExportedSharedWaypointValue(str(manifest), torch.device("cpu"))
    features = torch.randn((2, 3, INPUT_DIM))
    with torch.no_grad():
        expected = critic(features)
        actual, normalized = exported.normalized_value(features)
    assert torch.allclose(expected, actual)
    assert torch.allclose(actual, normalized)


def test_router_rejects_uncalibrated_manifest(tmp_path):
    _, manifest = _write_manifest(tmp_path, calibrated=False)
    config = MAPPOConfig(
        offline_critic_mode="shared_ppo",
        shared_ppo_critic_manifest=str(manifest),
        critic_dynamics_manifest=str(tmp_path / "dynamics.json"),
        candidate_horizon=96,
    )
    with pytest.raises(ValueError, match="calibrated"):
        RouteAwareDynamicsRouter(config, torch.device("cpu"))


def test_shared_ppo_vmin_is_ignored_when_gate_is_disabled(tmp_path):
    _, manifest = _write_manifest(tmp_path, value_min=1.0)
    config = MAPPOConfig(
        offline_critic_mode="shared_ppo",
        shared_ppo_critic_manifest=str(manifest),
        critic_dynamics_manifest=str(tmp_path / "dynamics.json"),
        route_score_gate_enabled=False,
        route_invalid_ref_center_fallback=False,
        route_control_mode="target_speed_route",
        route_follower_execution_mode="route_only",
        route_candidate_in_loop=True,
        selected_steer_feedforward_weight=0.5,
        route_tracking_min_lookahead=4.0,
        route_tracking_speed_lookahead_gain=1.0,
        route_tracking_fallback_to_planner=True,
        num_candidates=3,
        candidate_horizon=96,
        fixed_delta_seconds=0.025,
    )
    router = RouteAwareDynamicsRouter(config, torch.device("cpu"))
    result = router.evaluate(
        torch.zeros((1, 2, 3, 96, 4)),
        torch.ones((1, 2, 3, 96), dtype=torch.bool),
        sample=False,
        current_states=torch.zeros((1, 2, 4)),
        current_motion=torch.zeros((1, 2, 4)),
        candidate_states=torch.zeros((1, 2, 3, 96, 4)),
        candidate_waypoints=torch.zeros((1, 2, 3, 96, 3)),
        candidate_target_speeds=torch.zeros((1, 2, 3)),
    )
    assert not result.all_blocked.any()
    assert not result.center_fallback.any()
    assert result.safe_candidate_count.tolist() == [[3, 3]]
    assert result.route_feasible_mask.all()


def test_explicit_low_value_gate_uses_legacy_all_rejected_fallback(tmp_path):
    _, manifest = _write_manifest(tmp_path, value_min=1.0)
    config = MAPPOConfig(
        offline_critic_mode="shared_ppo",
        shared_ppo_critic_manifest=str(manifest),
        critic_dynamics_manifest=str(tmp_path / "dynamics.json"),
        route_score_gate_enabled=True,
        route_invalid_ref_center_fallback=False,
        route_control_mode="target_speed_route",
        route_follower_execution_mode="route_only",
        route_candidate_in_loop=True,
        selected_steer_feedforward_weight=0.5,
        route_tracking_min_lookahead=4.0,
        route_tracking_speed_lookahead_gain=1.0,
        route_tracking_fallback_to_planner=True,
        num_candidates=3,
        candidate_horizon=96,
        fixed_delta_seconds=0.025,
    )
    router = RouteAwareDynamicsRouter(config, torch.device("cpu"))
    result = router.evaluate(
        torch.zeros((1, 2, 3, 96, 4)),
        torch.ones((1, 2, 3, 96), dtype=torch.bool),
        sample=False,
        current_states=torch.zeros((1, 2, 4)),
        current_motion=torch.zeros((1, 2, 4)),
        candidate_states=torch.zeros((1, 2, 3, 96, 4)),
        candidate_waypoints=torch.zeros((1, 2, 3, 96, 3)),
        candidate_target_speeds=torch.zeros((1, 2, 3)),
    )
    assert result.all_blocked.all()
    # Legacy Router selection falls back when all candidates are blocked, but
    # keeps center_fallback reserved for invalid-reference fallback.
    assert not result.center_fallback.any()
    assert result.selected_candidate_idx.tolist() == [[1, 1]]
    assert torch.equal(result.feasibility_probability, torch.zeros_like(result.feasibility_probability))
