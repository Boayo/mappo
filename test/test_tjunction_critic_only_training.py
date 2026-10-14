"""Guard swapped-route Critic-only training with 0-10 m/s uncapped targets."""

import sys
import os
import ast
import runpy
from types import SimpleNamespace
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
def test_only_scene_speed_acceleration_horizon_and_run_name_change(monkeypatch, tmp_path, source_scene):
    args = launcher.parse_args(["--dry-run"])
    for name in ("pretrained_checkpoint", "shared_ppo_critic_manifest", "critic_dynamics_manifest"):
        path = tmp_path / name
        path.write_text("{}", encoding="utf-8")
        setattr(args, name, str(path))
    monkeypatch.setattr(routeaware, "SCRIPT_SCENE_KEY", source_scene)
    reference = launcher.established.build_command(args)
    command = launcher.build_command(args)
    assert helpers._option_value(command, "--env-id") == "Town03I3C2_swaproutes_measure_continuous-v0"
    assert helpers._option_value(command, "--run-name").startswith("tjunction2npc_swaproutes_critic_only_lstm_speed10_uncapped_accel_")
    assert helpers._option_value(command, "--max-episode-steps") == "200"
    assert "--target-speed-max-accel-mps2" not in command
    assert command.count("--target-speed-uncapped-accel") == 1
    assert "--resume" not in command
    assert "--use-lstm" in command
    assert helpers._option_value(command, "--lstm-cell-size") == "64"
    assert helpers._option_value(command, "--recurrent-sequence-length") == "32"
    assert helpers._option_value(command, "--resnet-online-mode") == "frozen"
    assert helpers._option_value(command, "--offline-critic-mode") == "shared_ppo"
    assert helpers._option_value(command, "--lambda-router-follow") == "0.05"
    assert helpers._option_value(command, "--target-speed-min-mps") == "0.0"
    assert helpers._option_value(command, "--tesla-target-speed-max-mps") == "10.0"
    assert helpers._option_value(command, "--carlacola-target-speed-max-mps") == "10.0"
    for key in launcher.established.CRITIC_ONLY_SCORE_WEIGHTS:
        assert helpers._option_value(command, "--" + key.replace("_", "-")) == "0.0"
    for flag in ("--no-route-score-gate-enabled", "--no-route-feasibility-filter-enabled"):
        assert flag in command
    assert routeaware.SCRIPT_SCENE_KEY == source_scene
    helpers._set_option(reference, "--env-id", helpers._option_value(command, "--env-id"))
    helpers._set_option(reference, "--max-episode-steps", "200")
    helpers._set_option(reference, "--target-speed-min-mps", "0.0")
    helpers._set_option(reference, "--tesla-target-speed-max-mps", "10.0")
    helpers._set_option(reference, "--carlacola-target-speed-max-mps", "10.0")
    reference.append("--target-speed-uncapped-accel")
    helpers._set_option(reference, "--run-name", helpers._option_value(command, "--run-name"))
    # Compare all inherited options regardless of ordering after replacement.
    assert sorted(reference) == sorted(command)
    from cleanrl_mappo.cli import train_routeaware
    monkeypatch.setattr(sys, "argv", [command[0]] + command[3:])
    config = train_routeaware.parse_args()
    assert config.target_speed_max_accel_mps2 is None
    assert config.target_speed_min_mps == 0.0
    assert config.target_speed_max_overrides() == {"tesla": 10.0, "carlacola": 10.0}


def test_inherited_acceleration_cap_is_removed(monkeypatch):
    monkeypatch.setattr(launcher.established, "build_command", lambda args: [
        sys.executable, "-m", "cleanrl_mappo.cli.train_routeaware",
        "--target-speed-max-accel-mps2", "2.5",
        "--target-speed-uncapped-accel", "--target-speed-uncapped-accel",
    ])
    command = launcher.build_command(launcher.parse_args(["--dry-run"]))
    assert "--target-speed-max-accel-mps2" not in command
    assert command.count("--target-speed-uncapped-accel") == 1


def test_carla_server_configured_for_training_children(monkeypatch, tmp_path):
    monkeypatch.setenv("CARLA_SERVER", "stale-startup-path")
    server = tmp_path / "CarlaUE4.sh"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    assert launcher.configure_carla_server(server) == str(server.resolve())
    assert os.environ["CARLA_SERVER"] == str(server.resolve())


def test_missing_carla_script_fails_before_training(monkeypatch, tmp_path):
    monkeypatch.delenv("CARLA_SERVER", raising=False)
    with pytest.raises(FileNotFoundError, match="RIGHT_CLICK_CARLA_SERVER"):
        launcher.configure_carla_server(tmp_path / "missing.sh")
    assert "CARLA_SERVER" not in os.environ


def test_main_sets_carla_environment_before_command_and_supervisor(monkeypatch, tmp_path):
    server = tmp_path / "CarlaUE4.sh"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.delenv("CARLA_SERVER", raising=False)
    monkeypatch.setattr(launcher, "RIGHT_CLICK_CARLA_SERVER", str(server))
    args = launcher.parse_args([])
    monkeypatch.setattr(launcher, "parse_args", lambda: args)
    events = []
    def build(args):
        assert os.environ["CARLA_SERVER"] == str(server.resolve())
        events.append("build")
        return [sys.executable, "--run-name", "test", "--log-dir", str(tmp_path)]
    def supervise(command, restarts):
        assert os.environ["CARLA_SERVER"] == str(server.resolve())
        assert restarts == 5
        events.append("supervise")
    monkeypatch.setattr(launcher, "build_command", build)
    monkeypatch.setattr(helpers, "_run_supervised", supervise)
    launcher.main()
    assert events == ["build", "supervise"]


def test_swapped_routes_preserve_ego_and_vehicle_configs(monkeypatch):
    from copy import deepcopy

    # Execute the real pure configuration builders without importing CARLA,
    # Gym or pygame; the local test host does not run a simulator.
    Scenarios = runpy.run_path(str(ROOT / "src/cleanrl_mappo/runtime/carla/scenarios.py"))["Scenarios"]
    scene_path = ROOT / "src/cleanrl_mappo/runtime/envs/intersection/threeway_intersection/Tjunction2NPC.py"
    tree = ast.parse(scene_path.read_text(encoding="utf-8"))
    names = {"build_tjunction2npc_configs", "build_tjunction2npc_swapped_route_configs", "TJunction2NPCSwappedRoutes"}
    definitions = ast.Module(body=[node for node in tree.body if getattr(node, "name", "") in names], type_ignores=[])
    class FakeEnv:
        def __init__(self, configs):
            self.configs = configs
    namespace = {"deepcopy": deepcopy, "Scenarios": Scenarios, "MultiCarlaEnv": FakeEnv}
    exec(compile(definitions, str(scene_path), "exec"), namespace)
    scene_module = SimpleNamespace(**namespace)

    original = deepcopy(Scenarios.SSUI3C_TOWN3)
    base_configs = scene_module.build_tjunction2npc_configs()
    configs = scene_module.build_tjunction2npc_swapped_route_configs()
    scenario = configs["scenarios"]
    expected = deepcopy(original)
    for field in ("start", "end"):
        expected["actors"]["car2"][field], expected["actors"]["car3"][field] = (
            expected["actors"]["car3"][field], expected["actors"]["car2"][field]
        )
    expected["max_steps"] = 200
    assert scenario == expected
    assert Scenarios.SSUI3C_TOWN3 == original
    assert configs["actors"] == base_configs["actors"]
    assert configs["env"] == base_configs["env"]
    assert configs["actors"]["car2"]["vehicle_blueprint"] == "vehicle.carlamotors.carlacola"
    assert configs["actors"]["car3"]["vehicle_blueprint"] == "vehicle.tesla.model3"
    # Each invocation owns independent geometry; modifying a variant cannot
    # change the standard scene or the next environment instance.
    scenario["actors"]["ego"]["start"][0] = -999
    assert scene_module.build_tjunction2npc_swapped_route_configs()["scenarios"] == expected
    assert scene_module.TJunction2NPCSwappedRoutes().configs["scenarios"] == expected


def test_swapped_routes_scene_registered():
    from cleanrl_mappo.scene_presets import resolve_scene_preset
    from cleanrl_mappo.integrations.registry import list_registered_env_backends

    runtime_tree = ast.parse((ROOT / "src/cleanrl_mappo/runtime/__init__.py").read_text(encoding="utf-8"))
    available = next(ast.literal_eval(node.value) for node in runtime_tree.body
                     if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_AVAILABLE_ENVS" for t in node.targets))
    exports_tree = ast.parse((ROOT / "src/cleanrl_mappo/runtime/envs/__init__.py").read_text(encoding="utf-8"))

    env_id = "Town03I3C2_swaproutes_measure_continuous-v0"
    assert resolve_scene_preset(launcher.RIGHT_CLICK_SCENE_KEY).env_id == env_id
    assert env_id in list_registered_env_backends()
    assert available[env_id]["entry_point"] == "cleanrl_mappo.runtime.envs:Town03I3C2_swaproutes_measure_continuous"
    assert any(isinstance(node, ast.ImportFrom) and
               node.module == "cleanrl_mappo.runtime.envs.intersection.threeway_intersection.Tjunction2NPC" and
               any(alias.name == "TJunction2NPCSwappedRoutes" and alias.asname == "Town03I3C2_swaproutes_measure_continuous" for alias in node.names)
               for node in exports_tree.body)
