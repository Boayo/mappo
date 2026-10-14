"""Ensure the T-junction run retains the capped Critic-only experiment."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_tjunction2npc_mappo_critic_only as launcher
import train_intersection2npc_mappo_offline_resnet as helpers
import train_mappo_routeaware as routeaware


def test_right_click_defaults():
    args = launcher.parse_args([])
    assert args.total_timesteps == 800_000
    assert not args.dry_run
    assert launcher.established.RIGHT_CLICK_USE_LSTM
    assert "intersection2npc_resnet18_photoaug" in args.pretrained_checkpoint


@pytest.mark.parametrize("source_scene", ["intersection2npc", "tjunction2npc_swapsym"])
def test_only_scene_cap_and_run_name_change(monkeypatch, tmp_path, source_scene):
    args = launcher.parse_args(["--dry-run"])
    for name in ("pretrained_checkpoint", "shared_ppo_critic_manifest", "critic_dynamics_manifest"):
        path = tmp_path / name
        path.write_text("{}", encoding="utf-8")
        setattr(args, name, str(path))
    monkeypatch.setattr(routeaware, "SCRIPT_SCENE_KEY", source_scene)
    reference = launcher.established.build_command(args)
    command = launcher.build_command(args)
    assert helpers._option_value(command, "--env-id") == "Town03I3C2_measure_continuous-v0"
    assert helpers._option_value(command, "--run-name").startswith("tjunction2npc_critic_only_lstm_capped_accel_")
    assert helpers._option_value(command, "--target-speed-max-accel-mps2") == "2.5"
    assert "--target-speed-uncapped-accel" not in command
    assert "--resume" not in command
    assert "--use-lstm" in command
    assert helpers._option_value(command, "--lstm-cell-size") == "64"
    assert helpers._option_value(command, "--recurrent-sequence-length") == "32"
    assert helpers._option_value(command, "--resnet-online-mode") == "frozen"
    assert helpers._option_value(command, "--offline-critic-mode") == "shared_ppo"
    assert helpers._option_value(command, "--lambda-router-follow") == "0.05"
    for key in launcher.established.CRITIC_ONLY_SCORE_WEIGHTS:
        assert helpers._option_value(command, "--" + key.replace("_", "-")) == "0.0"
    for flag in ("--no-route-score-gate-enabled", "--no-route-feasibility-filter-enabled"):
        assert flag in command
    assert routeaware.SCRIPT_SCENE_KEY == source_scene
    helpers._set_option(reference, "--env-id", helpers._option_value(command, "--env-id"))
    helpers._set_option(reference, "--target-speed-max-accel-mps2", "2.5")
    helpers._set_option(reference, "--run-name", helpers._option_value(command, "--run-name"))
    # Compare all inherited options regardless of ordering after replacement.
    assert sorted(reference) == sorted(command)
