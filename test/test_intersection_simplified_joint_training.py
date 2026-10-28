"""The new scene must preserve the full T-junction training configuration."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_intersection2npc_mappo_simplified_joint as launcher
import train_intersection2npc_mappo_offline_resnet as helpers
from cleanrl_mappo.cli import train_routeaware


def test_only_scene_and_run_name_change(monkeypatch, tmp_path):
    args = launcher.parse_args(["--dry-run", "--total-timesteps", "600000"])
    for name in ("pretrained_checkpoint", "shared_ppo_critic_manifest", "critic_dynamics_manifest"):
        asset = tmp_path / name
        asset.write_text("{}", encoding="utf-8")
        setattr(args, name, str(asset))
    reference = launcher.reference_training.build_command(args)
    command = launcher.build_command(args)
    assert helpers._option_value(reference, "--env-id") == "Town03I3C2_swaproutes_measure_continuous-v0"
    assert helpers._option_value(command, "--env-id") == "Town03I4C2_measure_continuous-v0"
    assert helpers._option_value(command, "--run-name").startswith("intersection2npc_simplified_joint_")
    # Canonicalize just the two permitted differences, preserving all other flags.
    for flag in ("--env-id", "--run-name"):
        helpers._set_option(reference, flag, helpers._option_value(command, flag))
    assert reference == command
    assert "--resume" not in command
    monkeypatch.setattr(sys, "argv", [command[0]] + command[3:])
    config = train_routeaware.parse_args()
    assert config.total_timesteps == 600000
    assert config.max_episode_steps == 200
    assert config.target_speed_max_accel_mps2 is None
    assert config.target_speed_max_overrides() == {"tesla": 10.0, "carlacola": 10.0}
    assert config.use_lstm and config.lstm_cell_size == 64
    assert config.recurrent_sequence_length == 32
    assert config.resnet_online_mode == "frozen"
    assert config.router_selection_temperature == 0.5
    assert config.lambda_router_follow == 0.05
    assert config.router_goal_progress_weight == 4.0
    assert config.router_heading_alignment_weight == 1.0
    assert config.router_launch_turn_penalty_weight == 0.0
    assert config.router_anchor_deviation_penalty_weight == 0.0
    assert config.route_center_deviation_penalty_weight == 0.0


def test_dry_run_never_launches_carla_or_training(monkeypatch, capsys):
    args = launcher.parse_args(["--dry-run"])
    assert args.total_timesteps == 800000
    assert args.max_auto_restarts == 5
    monkeypatch.setattr(launcher, "parse_args", lambda: args)
    monkeypatch.setattr(launcher, "build_command", lambda args: [
        sys.executable, "--run-name", "intersection_dry_run",
    ])
    def forbidden(*args, **kwargs):
        pytest.fail("Dry run started CARLA or training")
    monkeypatch.setattr(launcher.reference_training.reference_training, "configure_carla_server", forbidden)
    monkeypatch.setattr(helpers, "_run_supervised", forbidden)
    launcher.main()
    assert "intersection_dry_run" in capsys.readouterr().out
