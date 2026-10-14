"""Geometry, yielding, physical-time logging and evaluator integration checks."""

import json
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cleanrl_mappo.core.conservative_os import (
    Settings, Motion, future_position, predict_conflict, YieldState, ConservativeOS, _motion,
)
import evaluate_conservative_os as launcher


def body(position, speed, route, ceiling=5.0):
    return Motion(position, speed, 1.0, tuple(route), ceiling)


def test_crossing_detected_before_same_lane():
    npc = body((-10, 0), 5, [(10, 0)])
    ego = body((0, -10), 5, [(0, 10)])
    conflict = predict_conflict(npc, ego, Settings())
    assert conflict is not None
    assert conflict["time_s"] < 2
    assert conflict["distance_m"] > 0


def test_parallel_separated_routes_continue():
    npc = body((0, 0), 3, [(30, 0)])
    ego = body((0, 10), 3, [(30, 10)])
    assert predict_conflict(npc, ego, Settings()) is None
    decision = YieldState(Settings()).decide(0, 3, 5, None, False)
    assert decision["state"] == "CRUISE"
    assert decision["target_speed_mps"] == 5


def test_stationary_ego_is_not_assumed_to_leave():
    npc = body((-10, 0), 0, [(20, 0)])
    ego = body((0, 0), 0, [(0, 20)])
    assert predict_conflict(npc, ego, Settings()) is not None


def test_goal_end_not_extrapolated():
    motion = body((0, 0), 5, [(2, 0), (2, 2)])
    assert future_position(motion, 4, 2.5) == (2, 2)


def test_yielding_crossing_rollout_resumes_and_reaches_goal():
    # Independent kinematic check: low CR must not come from staying parked
    # forever. Ego traverses the crossing; NPC yields then finishes its route.
    settings = Settings()
    state = YieldState(settings)
    x, speed, waiting_steps = -10.0, 0.0, 0
    for i in range(400):
        now = i * 0.075
        ego_y = min(20.0, -8.0 + 3.0 * now)
        npc = body((x, 0), speed, [(20, 0)])
        ego = body((0, ego_y), 3.0 if ego_y < 20 else 0.0, [(0, 20)], ceiling=3.0)
        conflict = predict_conflict(npc, ego, settings)
        decision = state.decide(now, speed, 5, conflict, abs(x) < 2)
        if decision["brake_override"]:
            speed = max(0.0, speed - 3.0 * 0.075)
            waiting_steps += 1
        else:
            target = decision["target_speed_mps"]
            speed = max(0.0, min(target, speed + 2.5 * 0.075))
        x = min(20.0, x + speed * 0.075)
        assert (x * x + ego_y * ego_y) ** 0.5 >= 2
        if x >= 20:
            break
    assert waiting_steps > 0
    assert x == 20


def test_brake_before_collision_and_hold_then_resume():
    state = YieldState(Settings())
    conflict = {"time_s": 0.5, "distance_m": 1, "reason": "route_occupancy_conflict"}
    assert state.decide(10, 4, 5, conflict, False)["brake_override"] == 1
    assert state.decide(10.9, 0, 5, None, False)["state"] == "WAIT"
    assert state.decide(11, 0, 5, None, False)["state"] == "CRUISE"


def test_inside_junction_clears_unless_emergency():
    state = YieldState(Settings())
    distant = {"time_s": 4, "distance_m": 20, "reason": "route_occupancy_conflict"}
    assert state.decide(0, 1, 5, distant, True)["state"] == "CLEAR"
    distant.update(time_s=0.1, distance_m=0.2)
    assert state.decide(0.075, 1, 5, distant, True)["state"] == "EMERGENCY"


def test_missing_route_fails_closed():
    conflict = predict_conflict(body((0, 0), 1, []), body((10, 0), 1, [(20, 0)]), Settings())
    assert YieldState(Settings()).decide(0, 1, 5, conflict, False)["state"] == "WAIT"


class FakeAgent:
    def __init__(self, points, inside=False):
        pid = lambda: NS(change_parameters=lambda **kwargs: self.pid_updates.append(kwargs))
        self.pid_updates = []
        self._behavior = NS(max_speed=15)
        self.plan = [(NS(transform=NS(location=NS(x=x, y=y)), is_junction=inside), None) for x, y in points]
        self.planner = NS(get_plan=lambda: self.plan,
                          _args_longitudinal_dict={"K_P": 1, "K_I": 0.05, "K_D": 0},
                          _args_lateral_dict={"K_P": 1.95, "K_I": 0.05, "K_D": 0.2},
                          _vehicle_controller=NS(_lon_controller=pid(), _lat_controller=pid()))

    def get_local_planner(self):
        return self.planner

    def set_target_speed(self, value):
        self.target = value

    def run_step(self):
        return NS(throttle=0.75, brake=0.0, steer=0.1)


def fake_actor(position, world):
    return NS(get_location=lambda: NS(x=position[0], y=position[1]),
              get_velocity=lambda: NS(x=0, y=0, z=3),  # Falling must not be treated as forward driving.
              get_world=lambda: world, bounding_box=NS(extent=NS(x=1, y=1)),
              get_control=lambda: NS(throttle=0, brake=1, steer=0.1))


def test_control_override_physical_clock_and_interrupted_episode_trace(tmp_path):
    clock = NS(time=50.0, frame=100)
    world = NS(get_snapshot=lambda: NS(timestamp=NS(elapsed_seconds=clock.time), frame=clock.frame),
               get_map=lambda: NS(get_waypoint=lambda loc: NS(is_junction=False)))
    agent = FakeAgent([(-1, 0), (20, 0)])
    ego_agent = FakeAgent([(0, 0), (0, 20)])
    raw = NS(world=world, _fixed_delta_seconds=0.025,
             _actors={"ego": fake_actor((0, 0), world), "car2": fake_actor((-1, 0), world),
                      "car3": fake_actor((20, 10), world)}, _behavior_agents={"ego": ego_agent})
    controller = ConservativeOS(raw, {"car2": agent}, {"car2": 18}, tmp_path, 0)
    assert _motion(raw._actors["car2"], agent, 5).speed == 0
    controls = controller.controls("ego")
    assert controls["car2"].throttle == 0
    assert controls["car2"].brake == 1
    assert all(p["dt"] == pytest.approx(0.075) for p in agent.pid_updates)
    clock.time += 0.05  # Collision may interrupt after two ticks.
    clock.frame += 2
    controller.record_step(1)
    row = json.loads(controller.trace.read_text())
    assert row["actual_joint_step_s"] == pytest.approx(0.05)
    assert row["elapsed_after_s"] == pytest.approx(0.05)
    assert row["applied_brake"] == 1
    assert controller.episode_metrics()["car2_conservative_wait_s"] == pytest.approx(0.05)
    ConservativeOS(raw, {"car2": agent}, {"car2": 18}, tmp_path, 0)
    assert controller.trace.read_text() == ""


def test_launcher_direct_protocol_has_no_model_control_overrides(tmp_path):
    args = launcher.parse_args([])
    assert args.episodes == 500
    assert args.max_auto_restarts == 5
    assert not args.dry_run
    command = launcher.build_command(args, tmp_path)
    assert command[command.index("--evaluation-policy") + 1] == "conservative_os"
    assert "--target-speed-max-accel-mps2" not in command
    assert command[command.index("--evaluation-max-episode-steps") + 1] == "100"
    assert "--terminate-on-collision-to-ego" in command


def test_evaluator_registers_separate_policy_and_audit(tmp_path):
    pytest.importorskip("torch")
    from cleanrl_mappo.cli import evaluate_routeaware as cli
    assert cli.normalize_evaluation_policy("conservative_os") == "conservative_os"
    assert cli._default_output_dir(str(tmp_path / "run/checkpoints/latest.pt"), evaluation_policy="conservative_os").name != cli.OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION
    path = tmp_path / "audit.json"
    cli._write_eval_run_config(path, {"evaluation_policy": "conservative_os"})
    audit = json.loads(path.read_text())
    assert audit["conservative_os_settings"]["release_gap_s"] == 1
    assert "no MAPPO acceleration cap" in audit["target_speed_executor"]["mode"]


def test_backend_does_not_overwrite_external_yield_control():
    pytest.importorskip("torch")
    from cleanrl_mappo.integrations.macad.backend import LegacyMACADBackend
    backend = object.__new__(LegacyMACADBackend)
    configs = {key: {"auto_control": True, "route_follower_control": True, "frame_skip": True}
               for key in ("ego", "car2", "car3")}
    backend._actor_configs = configs
    backend.raw_env = NS(_actor_configs=configs, configs={"actors": configs}, _interceptor_enabled=True)
    backend._extract_actor_configs = lambda: configs
    backend.configure_evaluation_policy("conservative_os", ego_agent_id="ego", controlled_agents=["car2", "car3"])
    assert configs["ego"]["auto_control"]
    for key in ("car2", "car3"):
        assert not configs[key]["auto_control"]
        assert not configs[key]["route_follower_control"]
        assert not configs[key]["frame_skip"]
    assert not backend.raw_env._interceptor_enabled
