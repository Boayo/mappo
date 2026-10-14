"""Guard the server right-click checkpoint and its uncapped evaluation chain."""

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "uncapped_eval_entry", ROOT / "scripts" / "evaluate_intersection2npc_mappo_critic_only.py"
)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def training_config():
    return {
        "env_id": "Town03I4C2_measure_continuous-v0",
        "offline_critic_mode": "shared_ppo",
        "use_lstm": True,
        "lstm_cell_size": 64,
        "recurrent_sequence_length": 32,
        "route_candidate_in_loop": True,
        "router_resample": True,
        "router_selection_mode": "sample_train_argmax_eval",
        "route_score_gate_enabled": False,
        "route_feasibility_filter_enabled": False,
        "target_speed_max_accel_mps2": None,
        "npc_reward_version": "advrs_residual_collision",
        "image_encoder_variant": "resnet18_frozen",
        "frame_stack_override": 3,
        "resnet_online_mode": "frozen",
        "share_frozen_resnet_backbone": True,
        "frozen_resnet_feature_cache": True,
        "route_control_mode": "target_speed_route",
        "route_follower_execution_mode": "route_only",
        "route_follower_brake_guard_enabled": False,
        "route_actor_obs_enabled": True,
        "num_candidates": 5,
        "candidate_horizon": 96,
        "router_selection_temperature": 0.5,
        "tesla_target_speed_max_mps": 6.0,
        "carlacola_target_speed_max_mps": 5.0,
        "shared_ppo_critic_manifest": "shared.json",
        "vehicle_dynamics_manifest": "vehicles.json",
        "critic_dynamics_manifest": "critic_dynamics.json",
        **dict.fromkeys(entry.SCORE_WEIGHT_KEYS, 0.0),
    }


def test_right_click_selects_requested_run_without_model_overrides(tmp_path):
    args = entry.parse_args([])
    assert args.checkpoint == (
        "/home/simplexity/zxr/mappo/mappo/logs/cleanrl_mappo/"
        "intersection2npc_sharedcritic_uncapped_accel_20261005_181527_624562/"
        "checkpoints/latest.pt"
    )
    assert args.episodes == 500
    assert not args.dry_run
    command = entry.build_command(args, tmp_path)
    assert command[2] == args.checkpoint
    assert command[3:] == [
        "--evaluation-policy", "mappo", "--episodes", "500",
        "--device", "cuda", "--stochastic",
        "--evaluation-max-episode-steps", "100",
        "--terminate-on-collision-to-ego", "--eval-start-jitter-enabled",
        "--eval-start-jitter-longitudinal-m", "5.0",
        "--eval-start-jitter-lateral-m", "0.4",
        "--eval-start-jitter-yaw-deg", "5.0",
        "--eval-start-jitter-seed", "1", "--output-dir", str(tmp_path),
    ]
    entry.validate_checkpoint_config(training_config())


@pytest.mark.parametrize("cap", [2.5, 0.0, "None"])
def test_rejects_checkpoint_with_acceleration_cap(cap):
    saved = training_config()
    saved["target_speed_max_accel_mps2"] = cap
    with pytest.raises(ValueError, match="target_speed_max_accel_mps2"):
        entry.validate_checkpoint_config(saved)


def test_missing_cap_cannot_silently_restore_default():
    saved = training_config()
    del saved["target_speed_max_accel_mps2"]
    with pytest.raises(ValueError, match="target_speed_max_accel_mps2"):
        entry.validate_checkpoint_config(saved)


def test_evaluator_checkpoint_loader_preserves_uncapped_control():
    pytest.importorskip("torch")
    from cleanrl_mappo.cli.evaluate_routeaware import _load_config_from_checkpoint

    saved = training_config()
    config = _load_config_from_checkpoint({"config": saved})
    assert config.target_speed_max_accel_mps2 is None
    assert config.use_lstm
    assert config.frame_stack_override == 3
    assert config.route_follower_execution_mode == "route_only"
    assert config.candidate_horizon == 96


@pytest.mark.parametrize("key,value", [
    ("use_lstm", False),
    ("candidate_horizon", 24),
    ("resnet_online_mode", "actor_layer4"),
    ("router_goal_progress_weight", 4.0),
    ("vehicle_dynamics_manifest", ""),
])
def test_rejects_incompatible_training_chain(key, value):
    saved = training_config()
    saved[key] = value
    with pytest.raises(ValueError, match=key):
        entry.validate_checkpoint_config(saved)
