from __future__ import annotations

import argparse
from copy import deepcopy
import math
import sys
import time
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import carla

from cleanrl_mappo.runtime.carla.scenarios import Scenarios
from cleanrl_mappo.runtime.envs.roundabout.Roundabout_2NPC_continuous import (
    Roundabout2NPCContinuous,
)

SCRIPT_ACTORS = ("ego", "car1", "car2")
SCRIPT_ROUTE_WAYPOINTS = 30
SCRIPT_TAIL_WAYPOINTS = 20
SCRIPT_DRAW_SECONDS = 60.0
SCRIPT_DRIVE_STEPS = 240
SCRIPT_DIAGNOSTIC_MAX_STEPS = 2000
SCRIPT_LOG_EVERY_STEPS = 40
SCRIPT_HOLD_SECONDS = 60.0
SCRIPT_CENTER_X = 0.0
SCRIPT_CENTER_Y = 0.0
SCRIPT_CENTER_RADIUS = 10.0

_COLORS = {
    "ego": (0, 220, 255),
    "car1": (255, 120, 0),
    "car2": (80, 255, 80),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose Town03 roundabout spawn/end waypoint projection and local-planner routes."
    )
    parser.add_argument("--actors", default=",".join(SCRIPT_ACTORS))
    parser.add_argument("--route-waypoints", type=int, default=SCRIPT_ROUTE_WAYPOINTS)
    parser.add_argument("--tail-waypoints", type=int, default=SCRIPT_TAIL_WAYPOINTS)
    parser.add_argument("--draw-seconds", type=float, default=SCRIPT_DRAW_SECONDS)
    parser.add_argument("--drive-steps", type=int, default=SCRIPT_DRIVE_STEPS)
    parser.add_argument("--drive-until-done", action="store_true")
    parser.add_argument("--diagnostic-max-steps", type=int, default=SCRIPT_DIAGNOSTIC_MAX_STEPS)
    parser.add_argument("--log-every-steps", type=int, default=SCRIPT_LOG_EVERY_STEPS)
    parser.add_argument("--hold-seconds", type=float, default=SCRIPT_HOLD_SECONDS)
    parser.add_argument("--center-x", type=float, default=SCRIPT_CENTER_X)
    parser.add_argument("--center-y", type=float, default=SCRIPT_CENTER_Y)
    parser.add_argument("--center-radius", type=float, default=SCRIPT_CENTER_RADIUS)
    return parser.parse_args()


def _location_from_xyz(values) -> carla.Location:
    return carla.Location(x=float(values[0]), y=float(values[1]), z=float(values[2]))


def _fmt_location(location) -> str:
    return "x={0:.3f} y={1:.3f} z={2:.3f}".format(
        float(location.x),
        float(location.y),
        float(location.z),
    )


def _fmt_rotation(rotation) -> str:
    return "yaw={0:.2f} pitch={1:.2f} roll={2:.2f}".format(
        float(rotation.yaw),
        float(rotation.pitch),
        float(rotation.roll),
    )


def _road_option_name(option) -> str:
    if option is None:
        return "None"
    return "{0}({1})".format(getattr(option, "name", str(option)), getattr(option, "value", "?"))


def _waypoint_summary(waypoint) -> str:
    if waypoint is None:
        return "None"
    transform = waypoint.transform
    return (
        "{loc} {rot} road={road} section={section} lane={lane} junction={junction}"
    ).format(
        loc=_fmt_location(transform.location),
        rot=_fmt_rotation(transform.rotation),
        road=getattr(waypoint, "road_id", "?"),
        section=getattr(waypoint, "section_id", "?"),
        lane=getattr(waypoint, "lane_id", "?"),
        junction=getattr(waypoint, "is_junction", "?"),
    )


def _waypoint_topology_key(waypoint) -> tuple:
    return (
        getattr(waypoint, "road_id", "?"),
        getattr(waypoint, "section_id", "?"),
        getattr(waypoint, "lane_id", "?"),
        bool(getattr(waypoint, "is_junction", False)),
    )


def _fmt_topology_key(key: tuple) -> str:
    road, section, lane, junction = key
    return "road={0} section={1} lane={2} junction={3}".format(
        road,
        section,
        lane,
        junction,
    )


def _route_topology_segments(route) -> list[tuple[int, int, tuple, object, object]]:
    if not route:
        return []

    segments = []
    start_index = 0
    start_waypoint, start_option = route[0]
    previous_key = _waypoint_topology_key(start_waypoint)
    previous_option = start_option

    for index, (waypoint, road_option) in enumerate(route[1:], start=1):
        key = _waypoint_topology_key(waypoint)
        if key != previous_key:
            segments.append((start_index, index - 1, previous_key, start_option, previous_option))
            start_index = index
            start_option = road_option
            previous_key = key
        previous_option = road_option

    segments.append((start_index, len(route) - 1, previous_key, start_option, previous_option))
    return segments


def _draw_route(world, actor_id: str, route, lifetime: float) -> None:
    color_values = _COLORS.get(actor_id, (255, 255, 255))
    color = carla.Color(*color_values)
    debug = world.debug
    for index, (waypoint, _road_option) in enumerate(route):
        transform = waypoint.transform
        begin = transform.location + carla.Location(z=1.0)
        yaw = math.radians(float(transform.rotation.yaw))
        end = begin + carla.Location(x=math.cos(yaw), y=math.sin(yaw), z=0.0)
        debug.draw_arrow(
            begin,
            end,
            thickness=0.08,
            arrow_size=0.25,
            color=color,
            life_time=lifetime,
        )
        if index == 0:
            debug.draw_string(
                begin + carla.Location(z=0.8),
                actor_id,
                draw_shadow=True,
                color=color,
                life_time=lifetime,
            )


def _center_crossing_report(route, center_x: float, center_y: float, radius: float) -> tuple[bool, float]:
    min_distance = float("inf")
    for waypoint, _road_option in route:
        location = waypoint.transform.location
        distance = math.hypot(float(location.x) - center_x, float(location.y) - center_y)
        min_distance = min(min_distance, distance)
    return min_distance < radius, min_distance


def _set_actor_autocontrol(env, actor_id: str, enabled: bool) -> None:
    actor_cfg = getattr(env, "_actor_configs", {}).get(actor_id)
    if isinstance(actor_cfg, dict):
        actor_cfg["auto_control"] = bool(enabled)
    config_actor_cfg = getattr(env, "configs", {}).get("actors", {}).get(actor_id)
    if isinstance(config_actor_cfg, dict):
        config_actor_cfg["auto_control"] = bool(enabled)


def _hold_finished_behavior_route(env, actor_id: str) -> None:
    for actor_cfg in (
        getattr(env, "_actor_configs", {}).get(actor_id),
        getattr(env, "configs", {}).get("actors", {}).get(actor_id),
    ):
        if not isinstance(actor_cfg, dict):
            continue
        actor_cfg["auto_control"] = False
        actor_cfg["route_follower_control"] = True
        actor_cfg["route_follower_execution_mode"] = "route_only"
    actor = getattr(env, "_actors", {}).get(actor_id)
    if actor is None:
        return

    transform = actor.get_transform()
    actor.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    actor.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    actor.set_simulate_physics(False)
    actor.set_transform(
        carla.Transform(
            transform.location + carla.Location(z=50.0),
            transform.rotation,
        )
    )


def _behavior_route_done(env, actor_id: str) -> bool:
    behavior_agent = getattr(env, "_behavior_agents", {}).get(actor_id)
    return bool(behavior_agent is not None and behavior_agent.done())


def _report_finished_behavior_route(env, actor_id: str, step_index: int) -> None:
    actor = getattr(env, "_actors", {}).get(actor_id)
    if actor is None:
        print("[route_done] {0} initial BehaviorAgent route finished at step {1}".format(actor_id, step_index))
        return
    transform = actor.get_transform()
    print(
        "[route_done] {0} initial BehaviorAgent route finished at step {1} "
        "pos=({2:.3f}, {3:.3f}) yaw={4:.2f}".format(
            actor_id,
            step_index,
            float(transform.location.x),
            float(transform.location.y),
            float(transform.rotation.yaw),
        )
    )


def _drive_actor_ids(env, actor_ids) -> list[str]:
    drive_ids = []
    for actor_id in actor_ids:
        if actor_id in getattr(env, "_actors", {}):
            drive_ids.append(actor_id)
    return drive_ids


def _build_diagnostic_scenario(
    base_scenario: dict,
    drive_until_done: bool,
    diagnostic_max_steps: int,
) -> dict:
    scenario = deepcopy(base_scenario)
    if drive_until_done:
        scenario["max_steps"] = max(int(diagnostic_max_steps), 1)
    return scenario


def _run_planner_visual_drive(
    env,
    actor_ids,
    drive_steps: int,
    log_every_steps: int,
    drive_until_done: bool = False,
    effective_max_steps: int | None = None,
) -> None:
    drive_ids = _drive_actor_ids(env, actor_ids)
    if not drive_ids:
        return

    drive_steps = max(int(drive_steps), 0)
    if not drive_until_done and drive_steps <= 0:
        return

    restore_autocontrol = {}
    for actor_id in drive_ids:
        actor_cfg = getattr(env, "_actor_configs", {}).get(actor_id, {})
        restore_autocontrol[actor_id] = bool(actor_cfg.get("auto_control", False))
        _set_actor_autocontrol(env, actor_id, True)

    if drive_until_done:
        step_budget = max(int(effective_max_steps or 0), 1)
        drive_mode = "until_done"
        drive_description = (
            "driving with planner control until all initial BehaviorAgent routes finish "
            "or {0} env steps are reached...".format(
                step_budget
            )
        )
    else:
        step_budget = drive_steps
        drive_mode = "fixed_steps"
        drive_description = (
            "driving {0} env steps with planner control so vehicles visibly move in the CARLA window...".format(
                step_budget
            )
        )

    print("")
    print(drive_description)
    print("drive_mode={0} effective_max_steps={1}".format(drive_mode, step_budget))
    print(
        "note: this visual pass validates spawn/route geometry only; it does not exercise the RL policy."
    )

    try:
        log_every_steps = max(int(log_every_steps), 1)
        finished_route_ids = set()
        for step_index in range(step_budget):
            if drive_until_done:
                for actor_id in drive_ids:
                    if actor_id in finished_route_ids or not _behavior_route_done(env, actor_id):
                        continue
                    finished_route_ids.add(actor_id)
                    _report_finished_behavior_route(env, actor_id, step_index)
                    _hold_finished_behavior_route(env, actor_id)
                if len(finished_route_ids) == len(drive_ids):
                    print("")
                    print(
                        "all initial BehaviorAgent routes finished before env step {0}".format(
                            step_index + 1
                        )
                    )
                    break

            action_dict = {actor_id: [0.0, 0.0] for actor_id in drive_ids}
            _obs, _rewards, dones, infos = env.step(action_dict)
            if drive_until_done:
                for actor_id in drive_ids:
                    if actor_id in finished_route_ids or not _behavior_route_done(env, actor_id):
                        continue
                    finished_route_ids.add(actor_id)
                    _report_finished_behavior_route(env, actor_id, step_index + 1)
                    _hold_finished_behavior_route(env, actor_id)
            should_log = (
                step_index == 0
                or (step_index + 1) % log_every_steps == 0
                or (drive_until_done and len(finished_route_ids) == len(drive_ids))
                or bool(dones.get("__all__", False))
            )
            if should_log:
                print("")
                print("[drive_step {0}]".format(step_index + 1))
                for actor_id in drive_ids:
                    actor = env._actors.get(actor_id)
                    if actor is None:
                        continue
                    transform = actor.get_transform()
                    info = dict(infos.get(actor_id, {}) or {})
                    print(
                        "{0} pos=({1:.3f}, {2:.3f}) yaw={3:.2f} speed={4:.3f}".format(
                            actor_id,
                            float(transform.location.x),
                            float(transform.location.y),
                            float(transform.rotation.yaw),
                            float(info.get("forward_speed", 0.0) or 0.0),
                        )
                    )
            if drive_until_done and len(finished_route_ids) == len(drive_ids):
                print("")
                print(
                    "all initial BehaviorAgent routes finished during planner visual drive "
                    "at step {0}".format(step_index + 1)
                )
                break
            if bool(dones.get("__all__", False)):
                print("")
                print("episode finished during planner visual drive at step {0}".format(step_index + 1))
                break
        else:
            if drive_until_done:
                print("")
                print(
                    "planner visual drive reached safety step limit at step {0} before episode completion".format(
                        step_budget
                    )
                )
    finally:
        for actor_id, enabled in restore_autocontrol.items():
            _set_actor_autocontrol(env, actor_id, enabled)


def diagnose(args: argparse.Namespace) -> None:
    actor_ids = [actor_id.strip() for actor_id in str(args.actors).split(",") if actor_id.strip()]
    route_len = max(1, int(args.route_waypoints))
    tail_len = max(0, int(args.tail_waypoints))
    drive_until_done = bool(args.drive_until_done)
    diagnostic_max_steps = max(int(args.diagnostic_max_steps), 1)
    scenario = _build_diagnostic_scenario(
        Scenarios.ROUND_TOWN3,
        drive_until_done=drive_until_done,
        diagnostic_max_steps=diagnostic_max_steps,
    )
    env = Roundabout2NPCContinuous()
    env.configs["scenarios"] = scenario
    env._scenario_config = scenario
    try:
        env.reset()
        world_map = env.world.get_map()
        print("scenario=ROUND_TOWN3 map={0}".format(scenario["map"]))
        print(
            "drive_mode={0} effective_max_steps={1}".format(
                "until_done" if drive_until_done else "fixed_steps",
                int(scenario["max_steps"]),
            )
        )
        print(
            "center_probe=({0:.2f}, {1:.2f}) radius={2:.2f}".format(
                float(args.center_x),
                float(args.center_y),
                float(args.center_radius),
            )
        )
        for actor_id in actor_ids:
            actor_spec = scenario["actors"][actor_id]
            raw_start = actor_spec["start"]
            raw_end = actor_spec["end"]
            start_wp = world_map.get_waypoint(_location_from_xyz(raw_start), project_to_road=True)
            end_wp = world_map.get_waypoint(_location_from_xyz(raw_end), project_to_road=True)
            actor = env._actors.get(actor_id)
            behavior_agent = env._behavior_agents.get(actor_id)
            local_planner = getattr(behavior_agent, "_local_planner", None)
            waypoint_queue = list(getattr(local_planner, "_waypoints_queue", []) or [])
            route = waypoint_queue[:route_len]
            crosses_center, min_center_distance = _center_crossing_report(
                route,
                float(args.center_x),
                float(args.center_y),
                float(args.center_radius),
            )

            print("")
            print("[{0}]".format(actor_id))
            print("raw_start={0}".format(raw_start))
            print("raw_end={0}".format(raw_end))
            print("projected_start={0}".format(_waypoint_summary(start_wp)))
            print("projected_end={0}".format(_waypoint_summary(end_wp)))
            if actor is not None:
                transform = actor.get_transform()
                print(
                    "spawn_transform={0} {1}".format(
                        _fmt_location(transform.location),
                        _fmt_rotation(transform.rotation),
                    )
                )
            print("queue_len={0}".format(len(waypoint_queue)))
            print(
                "center_crossing_probe={0} min_center_distance={1:.3f}".format(
                    bool(crosses_center),
                    float(min_center_distance),
                )
            )
            print("first_{0}_waypoints:".format(route_len))
            for index, (waypoint, road_option) in enumerate(route):
                print(
                    "  {0:02d} {1} option={2}".format(
                        index,
                        _waypoint_summary(waypoint),
                        _road_option_name(road_option),
                    )
                )
            full_route = waypoint_queue
            print("route_road_lane_segments:")
            for start_index, end_index, key, start_option, end_option in _route_topology_segments(full_route):
                print(
                    "  {start:03d}-{end:03d} {key} option={start_option}->{end_option}".format(
                        start=start_index,
                        end=end_index,
                        key=_fmt_topology_key(key),
                        start_option=_road_option_name(start_option),
                        end_option=_road_option_name(end_option),
                    )
                )
            if tail_len > 0:
                tail_start = max(len(full_route) - tail_len, 0)
                print("last_{0}_waypoints:".format(min(tail_len, len(full_route))))
                for index, (waypoint, road_option) in enumerate(full_route[tail_start:], start=tail_start):
                    print(
                        "  {0:03d} {1} option={2}".format(
                            index,
                            _waypoint_summary(waypoint),
                            _road_option_name(road_option),
                        )
                    )
            _draw_route(env.world, actor_id, route, float(args.draw_seconds))
        _run_planner_visual_drive(
            env,
            actor_ids,
            drive_steps=int(args.drive_steps),
            log_every_steps=int(args.log_every_steps),
            drive_until_done=drive_until_done,
            effective_max_steps=int(scenario["max_steps"]),
        )
        hold_seconds = max(0.0, float(args.hold_seconds))
        if hold_seconds > 0.0:
            print("")
            print("holding CARLA world for {0:.1f}s so debug arrows remain visible...".format(hold_seconds))
            time.sleep(hold_seconds)
    finally:
        env.close()


def main() -> None:
    diagnose(parse_args())


if __name__ == "__main__":
    main()
