"""Check the resolved experiment against its actual swapped-route source."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_tjunction2npc_mappo_simplified_joint as launcher
import train_intersection2npc_mappo_offline_resnet as helpers
import train_mappo_routeaware as routeaware


def test_new_server_defaults_are_project_relative():
    args = launcher.parse_args([])
    assert args.shared_ppo_critic_manifest == str(
        ROOT / "artifacts/shared_ppo_v1/calibration/shared_ppo_no_dynamics_manifest_formal_executor_v8_calibrated.json"
    )
    # An explicit shell override is intentionally allowed, including on the old host.
    import os
    assert args.carla_server == os.environ.get(
        "CARLA_SERVER", str(ROOT / "tools/carla_headless_tjunction.sh")
    )


@pytest.mark.parametrize("scene", ["intersection2npc", "tjunction2npc_swapsym"])
def test_resolved_config_preserves_source_except_scores_and_name(monkeypatch, tmp_path, scene):
    args = launcher.parse_args(["--dry-run"])
    assert args.total_timesteps == 800_000
    for name in ("pretrained_checkpoint", "shared_ppo_critic_manifest", "critic_dynamics_manifest"):
        asset = tmp_path / name
        asset.write_text("{}", encoding="utf-8")
        setattr(args, name, str(asset))
    monkeypatch.setattr(routeaware, "SCRIPT_SCENE_KEY", scene)
    reference = launcher.reference_training.build_command(args)
    command = launcher.build_command(args)
    for key, value in launcher.SIMPLIFIED_SCORE_WEIGHTS.items():
        helpers._set_option(reference, "--" + key.replace("_", "-"), str(value))
    helpers._set_option(reference, "--run-name", helpers._option_value(command, "--run-name"))
    assert sorted(reference) == sorted(command)
    assert routeaware.SCRIPT_SCENE_KEY == scene
    assert command.count("--target-speed-uncapped-accel") == 1
    assert "--target-speed-max-accel-mps2" not in command
    assert "--resume" not in command
    assert helpers._option_value(command, "--run-name").startswith("tjunction2npc_swaproutes_simplified_joint_")

    from cleanrl_mappo.cli import train_routeaware
    monkeypatch.setattr(sys, "argv", [command[0]] + command[3:])
    config = train_routeaware.parse_args()
    assert config.env_id == "Town03I3C2_swaproutes_measure_continuous-v0"
    assert config.target_speed_max_accel_mps2 is None
    assert config.target_speed_min_mps == 0.0
    assert config.target_speed_max_overrides() == {"tesla": 10.0, "carlacola": 10.0}
    assert config.max_episode_steps == 200
    assert config.offline_critic_mode == "shared_ppo"
    assert config.router_goal_progress_weight == 4.0
    assert config.router_heading_alignment_weight == 1.0
    assert config.router_launch_turn_penalty_weight == 0.0
    assert config.router_anchor_deviation_penalty_weight == 0.0
    assert config.route_center_deviation_penalty_weight == 0.0
    assert config.lambda_router_follow == 0.05
    assert config.router_selection_mode == "sample_train_argmax_eval"
    assert not config.route_score_gate_enabled
    assert not config.route_feasibility_filter_enabled
    assert config.resnet_online_mode == "frozen"
    assert config.use_lstm


def test_dry_run_does_not_configure_carla_or_start_training(monkeypatch, capsys):
    args = launcher.parse_args(["--dry-run"])
    monkeypatch.setattr(launcher, "parse_args", lambda: args)
    monkeypatch.setattr(launcher, "build_command", lambda args: [
        sys.executable, "--run-name", "simplified_joint_dry_run",
    ])
    def forbidden(*args, **kwargs):
        pytest.fail("Dry run must not start/configure CARLA or training")
    monkeypatch.setattr(launcher.reference_training, "configure_carla_server", forbidden)
    monkeypatch.setattr(helpers, "_run_supervised", forbidden)
    launcher.main()
    assert "simplified_joint_dry_run" in capsys.readouterr().out
