"""Regression tests for the opt-in uncapped Intersection training launcher."""

import dataclasses
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_intersection2npc_mappo_uncapped_accel as launcher
from cleanrl_mappo.cli import train_routeaware
from cleanrl_mappo.core.candidate_generator_routeaware import RouteAwareCandidateGenerator
from cleanrl_mappo.core.config import MAPPOConfig
from cleanrl_mappo.core.route_control import target_speed_control_diagnostics


@pytest.mark.parametrize("flags,expected", [
    ([], 2.5),
    (["--target-speed-uncapped-accel"], None),
    (["--target-speed-max-accel-mps2", "1.5"], 1.5),
])
def test_training_acceleration_cli(monkeypatch, flags, expected):
    monkeypatch.setattr(sys, "argv", ["train"] + flags)
    config = train_routeaware.parse_args()
    assert config.target_speed_max_accel_mps2 == expected
    assert dataclasses.asdict(config)["target_speed_max_accel_mps2"] == expected


def test_training_acceleration_cli_rejects_conflict(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--target-speed-uncapped-accel",
                                      "--target-speed-max-accel-mps2", "2.5"])
    with pytest.raises(SystemExit):
        train_routeaware.parse_args()


@pytest.mark.parametrize("cap", ["0", "-1", "nan", "inf"])
def test_training_acceleration_cli_rejects_invalid_cap(monkeypatch, cap):
    monkeypatch.setattr(sys, "argv", ["train", "--target-speed-max-accel-mps2", cap])
    with pytest.raises(ValueError):
        train_routeaware.parse_args()


def _launcher_args(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["launcher", "--dry-run"])
    args = launcher.parse_args()
    # Command-building validates existence only; these are not loaded as models.
    for name in ("pretrained_checkpoint", "shared_ppo_critic_manifest", "critic_dynamics_manifest"):
        path = tmp_path / name
        path.write_text("{}", encoding="utf-8")
        setattr(args, name, str(path))
    return args


def test_direct_launcher_forces_800k_without_an_explicit_cli_override(monkeypatch):
    monkeypatch.setattr(launcher.established, "RIGHT_CLICK_TOTAL_TIMESTEPS", 2_000)
    monkeypatch.setattr(sys, "argv", ["launcher", "--dry-run"])
    assert launcher.parse_args().total_timesteps == 800_000

    monkeypatch.setattr(sys, "argv", ["launcher", "--total-timesteps", "123456", "--dry-run"])
    assert launcher.parse_args().total_timesteps == 123456


def _without_run_name(command):
    command = list(command)
    index = command.index("--run-name")
    del command[index:index + 2]
    return command


def test_uncapped_launcher_only_changes_scoring_cap_and_run_name(monkeypatch, tmp_path):
    args = _launcher_args(monkeypatch, tmp_path)
    assert args.resume == ""
    assert args.total_timesteps == 800_000
    monkeypatch.setattr(launcher.routeaware_launcher, "SCRIPT_SCENE_KEY", "intersection2npc")
    reference = launcher.established.build_command(args)
    command = launcher.build_command(args)
    assert "--resume" not in command
    assert launcher.established._option_value(command, "--run-name").startswith(
        "intersection2npc_sharedcritic_uncapped_accel_")
    for flag in (
        "--router-goal-progress-weight", "--router-heading-alignment-weight",
        "--router-launch-turn-penalty-weight", "--router-anchor-deviation-penalty-weight",
        "--route-center-deviation-penalty-weight",
    ):
        assert float(launcher.established._option_value(command, flag)) == 0.0
        launcher.established._set_option(reference, flag, "0.0")
    launcher.established._enable_flag(
        reference, "--no-route-score-gate-enabled", "--route-score-gate-enabled")
    launcher.established._set_option(reference, "--total-timesteps", str(args.total_timesteps))
    assert _without_run_name(command) == _without_run_name(reference) + ["--target-speed-uncapped-accel"]
    assert "--use-lstm" in command
    assert "--no-use-lstm" not in command
    assert launcher.established._option_value(command, "--lstm-cell-size") == "64"
    assert launcher.established._option_value(command, "--recurrent-sequence-length") == "32"
    assert launcher.established._option_value(command, "--resnet-pretrained-checkpoint") == args.pretrained_checkpoint
    assert launcher.established._option_value(command, "--resnet-online-mode") == "frozen"
    assert launcher.established._option_value(command, "--offline-critic-mode") == "shared_ppo"
    for flag in ("--share-frozen-resnet-backbone", "--frozen-resnet-feature-cache",
                 "--no-route-feasibility-filter-enabled", "--no-route-score-gate-enabled"):
        assert flag in command
    monkeypatch.setattr(launcher.routeaware_launcher, "SCRIPT_SCENE_KEY", "tjunction2npc")
    pinned = launcher.build_command(args)
    assert _without_run_name(pinned) == _without_run_name(command)
    assert launcher.routeaware_launcher.SCRIPT_SCENE_KEY == "tjunction2npc"


def test_uncapped_launcher_preserves_explicit_resume_directory(monkeypatch, tmp_path):
    args = _launcher_args(monkeypatch, tmp_path)
    args.resume = str(tmp_path / "existing_uncapped_run" / "checkpoints" / "latest.pt")
    command = launcher.build_command(args)
    assert launcher.established._option_value(command, "--resume") == args.resume
    assert launcher.established._run_dir_from_command(command) == tmp_path / "existing_uncapped_run"
    assert command.count("--target-speed-uncapped-accel") == 1


@pytest.mark.parametrize("cap", [2.5, None])
def test_candidate_and_execution_acceleration_agree(cap):
    config = MAPPOConfig(
        route_control_mode="target_speed_route", route_candidate_in_loop=True,
        route_follower_execution_mode="route_only",
        target_speed_max_accel_mps2=cap,
    )
    generator = RouteAwareCandidateGenerator(
        agent_specs=config.agent_specs(), num_candidates=1, horizon=2,
        dt=config.fixed_delta_seconds, device=torch.device("cpu"),
        target_speed_max_accel_mps2=config.target_speed_max_accel_mps2,
        target_speed_max_overrides=config.target_speed_max_overrides(),
        **{name: getattr(config, name) for name in (
            "steer_offset_span", "speed_offset_span", "base_target_speed",
            "low_speed_threshold", "min_lookahead_distance", "max_lookahead_distance",
            "mix_speed_start", "mix_speed_full", "mix_dist_start", "mix_dist_full",
            "los_guard_max", "planner_anchor_mix", "route_candidate_in_loop", "route_control_mode",
        )},
    )
    states = torch.zeros((1, 2, 4))
    actions = torch.zeros((1, 2, 2))
    actions[..., 0] = 1.0
    batch = generator.generate(states, actions, backend_actions=actions)
    targets = batch.candidate_target_speeds[..., 0]
    diagnostics = target_speed_control_diagnostics(config, states[..., 3], targets)
    candidate_accel = batch.candidate_states[..., 0, 0, 3] / config.fixed_delta_seconds
    assert torch.allclose(candidate_accel, diagnostics["acceleration_command_mps2"], atol=1e-5)
    expected = torch.tensor([[min(spec.a_max, cap) if cap is not None else spec.a_max
                              for spec in config.agent_specs()]])
    assert torch.allclose(diagnostics["effective_positive_accel_limit_mps2"], expected)
    if cap is None:
        assert torch.allclose(candidate_accel, expected, atol=1e-5)
        assert bool((candidate_accel > 2.5).any())
