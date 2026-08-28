from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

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

DEFAULT_ACTORS = ("ego", "car1", "car2")
DEFAULT_HOLD_SECONDS = 60.0
DEFAULT_DRAW_LIFETIME = 60.0
DEFAULT_ROUTE_WAYPOINTS = 40
DEFAULT_DRIVE_STEPS = 240
DEFAULT_LOG_EVERY_STEPS = 40
DEFAULT_PROBE_X_MIN = -60.0
DEFAULT_PROBE_X_MAX = 60.0
DEFAULT_PROBE_Y_MIN = -60.0
DEFAULT_PROBE_Y_MAX = 60.0
DEFAULT_PROBE_STEP = 10.0
DEFAULT_SPECTATOR_X = 0.0
DEFAULT_SPECTATOR_Y = 0.0
DEFAULT_SPECTATOR_Z = 85.0
DEFAULT_RENDER_X_RES = 1280
DEFAULT_RENDER_Y_RES = 960

VEHICLE_TYPE_COLORS: Dict[str, tuple[int, int, int]] = {
    "tesla": (0, 180, 255),
    "carlacola": (255, 140, 0),
    "pedestrian": (80, 255, 80),
    "unknown": (255, 255, 255),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw ROUND_TOWN3 actor start/end points and ideal straight-line intents inside the CARLA render window."
    )
    parser.add_argument(
        "--actors",
        default=",".join(DEFAULT_ACTORS),
        help="Comma-separated actor ids to draw. Default: ego,car1,car2",
    )
    parser.add_argument(
        "--draw-lifetime",
        type=float,
        default=DEFAULT_DRAW_LIFETIME,
        help="Seconds that CARLA debug drawings should remain visible.",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=DEFAULT_HOLD_SECONDS,
        help="How long to keep the world alive after drawing.",
    )
    parser.add_argument(
        "--z-offset",
        type=float,
        default=0.8,
        help="Vertical offset for debug points/lines above the road.",
    )
    parser.add_argument(
        "--route-waypoints",
        type=int,
        default=DEFAULT_ROUTE_WAYPOINTS,
        help="How many planner waypoints to draw per actor.",
    )
    parser.add_argument(
        "--drive-steps",
        type=int,
        default=DEFAULT_DRIVE_STEPS,
        help="How many env steps to advance so vehicles move in the CARLA window.",
    )
    parser.add_argument(
        "--log-every-steps",
        type=int,
        default=DEFAULT_LOG_EVERY_STEPS,
        help="How often to print actor positions during the visual drive.",
    )
    parser.add_argument(
        "--probe-grid",
        action="store_true",
        help="Draw a labeled grid of raw points snapped to CARLA road centers; use it to pick new start/end coordinates.",
    )
    parser.add_argument(
        "--probe-label-detail",
        action="store_true",
        help="Show road/lane/junction/yaw metadata in the CARLA probe labels.",
    )
    parser.add_argument(
        "--probe-filter",
        choices=("all", "stable", "junction", "road1608"),
        default="all",
        help="Limit which snapped probe points are drawn. stable means junction=False.",
    )
    parser.add_argument(
        "--probe-hide-raw",
        action="store_true",
        help="Hide raw sample points and raw-to-snapped guide lines to reduce visual clutter.",
    )
    parser.add_argument(
        "--probe-label-every",
        type=int,
        default=1,
        help="Draw text for every Nth visible probe point; points are still drawn.",
    )
    parser.add_argument(
        "--probe-road-id",
        type=int,
        default=None,
        help="Only draw snapped probe points on this CARLA road id.",
    )
    parser.add_argument(
        "--probe-lane-id",
        type=int,
        default=None,
        help="Only draw snapped probe points on this CARLA lane id.",
    )
    parser.add_argument("--probe-x-min", type=float, default=DEFAULT_PROBE_X_MIN)
    parser.add_argument("--probe-x-max", type=float, default=DEFAULT_PROBE_X_MAX)
    parser.add_argument("--probe-y-min", type=float, default=DEFAULT_PROBE_Y_MIN)
    parser.add_argument("--probe-y-max", type=float, default=DEFAULT_PROBE_Y_MAX)
    parser.add_argument("--probe-step", type=float, default=DEFAULT_PROBE_STEP)
    parser.add_argument(
        "--no-topdown-spectator",
        action="store_true",
        help="Do not move the CARLA spectator camera to a top-down roundabout view.",
    )
    parser.add_argument("--spectator-x", type=float, default=DEFAULT_SPECTATOR_X)
    parser.add_argument("--spectator-y", type=float, default=DEFAULT_SPECTATOR_Y)
    parser.add_argument("--spectator-z", type=float, default=DEFAULT_SPECTATOR_Z)
    parser.add_argument("--render-x-res", type=int, default=DEFAULT_RENDER_X_RES)
    parser.add_argument("--render-y-res", type=int, default=DEFAULT_RENDER_Y_RES)
    return parser.parse_args()


def _parse_actor_ids(raw: str) -> List[str]:
    return [actor_id.strip() for actor_id in str(raw).split(",") if actor_id.strip()]


def _actor_vehicle_types(env: Roundabout2NPCContinuous) -> Dict[str, str]:
    actor_cfgs = env.configs.get("actors", {})
    vehicle_types: Dict[str, str] = {}
    for actor_id, actor_cfg in actor_cfgs.items():
        actor_type = str(actor_cfg.get("type", ""))
        if actor_type.startswith("vehicle"):
            vehicle_types[actor_id] = str(actor_cfg.get("interceptor_vehicle_type", "unknown"))
        elif actor_type == "pedestrian":
            vehicle_types[actor_id] = "pedestrian"
        else:
            vehicle_types[actor_id] = "unknown"
    return vehicle_types


def _debug_color(vehicle_type: str) -> carla.Color:
    r, g, b = VEHICLE_TYPE_COLORS.get(vehicle_type, VEHICLE_TYPE_COLORS["unknown"])
    return carla.Color(r=r, g=g, b=b)


def _set_topdown_spectator(world, *, x: float, y: float, z: float) -> None:
    spectator = world.get_spectator()
    spectator.set_transform(
        carla.Transform(
            carla.Location(x=float(x), y=float(y), z=float(z)),
            carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0),
        )
    )


def _refresh_debug_drawings(world, ticks: int = 3) -> None:
    for _ in range(max(int(ticks), 0)):
        try:
            world.tick()
        except RuntimeError:
            world.wait_for_tick()


def _location(values: List[float], z_offset: float) -> carla.Location:
    return carla.Location(
        x=float(values[0]),
        y=float(values[1]),
        z=float(values[2]) + float(z_offset),
    )


def _draw_cross(
    debug_helper,
    center: carla.Location,
    *,
    color: carla.Color,
    life_time: float,
    size: float = 1.2,
    thickness: float = 0.12,
) -> None:
    debug_helper.draw_line(
        center + carla.Location(x=-size, y=-size, z=0.0),
        center + carla.Location(x=size, y=size, z=0.0),
        thickness=thickness,
        color=color,
        life_time=life_time,
    )
    debug_helper.draw_line(
        center + carla.Location(x=-size, y=size, z=0.0),
        center + carla.Location(x=size, y=-size, z=0.0),
        thickness=thickness,
        color=color,
        life_time=life_time,
    )


def _draw_route(world, actor_id: str, route, *, color: carla.Color, life_time: float) -> None:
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
            arrow_size=0.22,
            color=color,
            life_time=life_time,
        )
        if index == 0:
            debug.draw_string(
                begin + carla.Location(z=0.6),
                f"{actor_id} route",
                draw_shadow=True,
                color=color,
                life_time=life_time,
            )


def _float_range(start: float, stop: float, step: float) -> List[float]:
    if step <= 0.0:
        raise ValueError(f"probe step must be positive, got {step}")
    values: List[float] = []
    current = float(start)
    stop = float(stop)
    eps = abs(float(step)) * 1e-6
    while current <= stop + eps:
        values.append(current)
        current += float(step)
    return values


def _probe_color(waypoint) -> carla.Color:
    road_id = getattr(waypoint, "road_id", None)
    is_junction = bool(getattr(waypoint, "is_junction", False))
    if is_junction and road_id == 1608:
        return carla.Color(255, 40, 40)
    if is_junction:
        return carla.Color(255, 150, 0)
    return carla.Color(70, 255, 110)


def _probe_should_draw(
    waypoint,
    probe_filter: str,
    *,
    road_id_filter: int | None,
    lane_id_filter: int | None,
) -> bool:
    road_id = getattr(waypoint, "road_id", None)
    lane_id = getattr(waypoint, "lane_id", None)
    is_junction = bool(getattr(waypoint, "is_junction", False))
    if road_id_filter is not None and road_id != road_id_filter:
        return False
    if lane_id_filter is not None and lane_id != lane_id_filter:
        return False
    if probe_filter == "stable":
        return not is_junction
    if probe_filter == "junction":
        return is_junction
    if probe_filter == "road1608":
        return road_id == 1608
    return True


def _probe_label(label: str, waypoint, yaw_deg: float, *, detail: bool) -> str:
    if not detail:
        return label
    road_id = getattr(waypoint, "road_id", "?")
    lane_id = getattr(waypoint, "lane_id", "?")
    junction_tag = "J" if bool(getattr(waypoint, "is_junction", False)) else "NJ"
    return "{label} r{road} l{lane} {junction} y{yaw:.0f}".format(
        label=label,
        road=road_id,
        lane=lane_id,
        junction=junction_tag,
        yaw=float(yaw_deg),
    )


def _draw_probe_grid(
    world,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    step: float,
    z_offset: float,
    life_time: float,
    label_detail: bool,
    probe_filter: str,
    hide_raw: bool,
    label_every: int,
    road_id_filter: int | None,
    lane_id_filter: int | None,
) -> None:
    world_map = world.get_map()
    debug = world.debug
    raw_color = carla.Color(120, 120, 120)
    print("")
    print(
        "probe_grid raw bounds: x=[{0:.1f},{1:.1f}] y=[{2:.1f},{3:.1f}] step={4:.1f}".format(
            float(x_min),
            float(x_max),
            float(y_min),
            float(y_max),
            float(step),
        )
    )
    print("Pick the label that sits on the desired road center, then use its snapped=(x,y,z) as scenario end.")
    print("probe colors: red=road1608 junction, orange=other junction, green=stable junction=False")
    if probe_filter != "all":
        print("probe_filter={0}".format(probe_filter))
    if road_id_filter is not None:
        print("probe_road_id={0}".format(road_id_filter))
    if lane_id_filter is not None:
        print("probe_lane_id={0}".format(lane_id_filter))
    probe_id = 1
    visible_probe_id = 0
    for x in _float_range(float(x_min), float(x_max), float(step)):
        for y in _float_range(float(y_min), float(y_max), float(step)):
            raw_loc = carla.Location(x=float(x), y=float(y), z=0.4)
            waypoint = world_map.get_waypoint(raw_loc, project_to_road=True)
            if waypoint is None:
                continue
            if not _probe_should_draw(
                waypoint,
                str(probe_filter),
                road_id_filter=road_id_filter,
                lane_id_filter=lane_id_filter,
            ):
                probe_id += 1
                continue
            transform = waypoint.transform
            snapped = transform.location
            label = f"P{probe_id:02d}"
            yaw_deg = float(transform.rotation.yaw)
            snapped_color = _probe_color(waypoint)
            draw_label = _probe_label(label, waypoint, yaw_deg, detail=bool(label_detail))
            raw_draw_loc = raw_loc + carla.Location(z=z_offset)
            snapped_draw_loc = snapped + carla.Location(z=z_offset)
            if not bool(hide_raw):
                debug.draw_point(
                    raw_draw_loc,
                    size=0.08,
                    color=raw_color,
                    life_time=life_time,
                    persistent_lines=False,
                )
            debug.draw_point(
                snapped_draw_loc,
                size=0.45,
                color=snapped_color,
                life_time=life_time,
                persistent_lines=False,
            )
            debug.draw_line(
                snapped_draw_loc,
                snapped_draw_loc + carla.Location(z=7.0),
                thickness=0.12,
                color=snapped_color,
                life_time=life_time,
            )
            if not bool(hide_raw):
                debug.draw_line(
                    raw_draw_loc,
                    snapped_draw_loc,
                    thickness=0.03,
                    color=raw_color,
                    life_time=life_time,
                )
            yaw = math.radians(float(transform.rotation.yaw))
            debug.draw_arrow(
                snapped_draw_loc,
                snapped_draw_loc + carla.Location(x=math.cos(yaw), y=math.sin(yaw), z=0.0),
                thickness=0.06,
                arrow_size=0.20,
                color=snapped_color,
                life_time=life_time,
            )
            label_every = max(int(label_every), 1)
            visible_probe_id += 1
            if (visible_probe_id - 1) % label_every == 0:
                debug.draw_string(
                    snapped_draw_loc + carla.Location(z=7.4),
                    draw_label,
                    draw_shadow=True,
                    color=snapped_color,
                    life_time=life_time,
                )
            print(
                "{label} raw=({rx:.2f}, {ry:.2f}) snapped=({sx:.2f}, {sy:.2f}, {sz:.2f}) "
                "yaw={yaw:.1f} road={road} lane={lane} junction={junction}".format(
                    label=label,
                    rx=float(x),
                    ry=float(y),
                    sx=float(snapped.x),
                    sy=float(snapped.y),
                    sz=float(snapped.z),
                    yaw=float(transform.rotation.yaw),
                    road=getattr(waypoint, "road_id", "?"),
                    lane=getattr(waypoint, "lane_id", "?"),
                    junction=getattr(waypoint, "is_junction", "?"),
                )
            )
            probe_id += 1


def _set_actor_autocontrol(env: Roundabout2NPCContinuous, actor_id: str, enabled: bool) -> None:
    actor_cfg = getattr(env, "_actor_configs", {}).get(actor_id)
    if isinstance(actor_cfg, dict):
        actor_cfg["auto_control"] = bool(enabled)
    config_actor_cfg = getattr(env, "configs", {}).get("actors", {}).get(actor_id)
    if isinstance(config_actor_cfg, dict):
        config_actor_cfg["auto_control"] = bool(enabled)


def _drive_actor_ids(env: Roundabout2NPCContinuous, actor_ids: List[str]) -> List[str]:
    return [actor_id for actor_id in actor_ids if actor_id in getattr(env, "_actors", {})]


def _run_visual_drive(
    env: Roundabout2NPCContinuous,
    actor_ids: List[str],
    *,
    drive_steps: int,
    log_every_steps: int,
) -> None:
    drive_ids = _drive_actor_ids(env, actor_ids)
    if drive_steps <= 0 or not drive_ids:
        return

    restore_autocontrol: Dict[str, bool] = {}
    for actor_id in drive_ids:
        actor_cfg = getattr(env, "_actor_configs", {}).get(actor_id, {})
        restore_autocontrol[actor_id] = bool(actor_cfg.get("auto_control", False))
        _set_actor_autocontrol(env, actor_id, True)

    print("driving {0} env steps so vehicles visibly follow their planner routes...".format(drive_steps))
    try:
        log_every_steps = max(int(log_every_steps), 1)
        for step_index in range(drive_steps):
            action_dict = {actor_id: [0.0, 0.0] for actor_id in drive_ids}
            _obs, _rewards, dones, infos = env.step(action_dict)
            should_log = (
                step_index == 0
                or (step_index + 1) % log_every_steps == 0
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
            if bool(dones.get("__all__", False)):
                print("episode finished during visual drive at step {0}".format(step_index + 1))
                break
    finally:
        for actor_id, enabled in restore_autocontrol.items():
            _set_actor_autocontrol(env, actor_id, enabled)


def draw_roundabout_points(args: argparse.Namespace) -> None:
    actor_ids = _parse_actor_ids(args.actors)
    env = Roundabout2NPCContinuous()
    render_x_res = max(int(args.render_x_res), 320)
    render_y_res = max(int(args.render_y_res), 240)
    env.configs["env"]["render_x_res"] = render_x_res
    env.configs["env"]["render_y_res"] = render_y_res
    env.configs["env"]["x_res"] = render_x_res
    env.configs["env"]["y_res"] = render_y_res
    for actor_cfg in env.configs.get("actors", {}).values():
        if isinstance(actor_cfg, dict):
            actor_cfg["x_res"] = render_x_res
            actor_cfg["y_res"] = render_y_res
    scenario = Scenarios.ROUND_TOWN3
    try:
        env.reset()
        if not bool(args.no_topdown_spectator):
            _set_topdown_spectator(
                env.world,
                x=float(args.spectator_x),
                y=float(args.spectator_y),
                z=float(args.spectator_z),
            )
        debug = env.world.debug
        vehicle_types = _actor_vehicle_types(env)
        life_time = max(float(args.draw_lifetime), 0.1)
        z_offset = float(args.z_offset)

        print("drawing ROUND_TOWN3 markers in CARLA for:", ", ".join(actor_ids))
        for actor_id in actor_ids:
            actor_spec = scenario["actors"].get(actor_id)
            if actor_spec is None:
                print(f"skip unknown actor_id={actor_id}")
                continue

            vehicle_type = vehicle_types.get(actor_id, "unknown")
            color = _debug_color(vehicle_type)
            start_loc = _location(list(actor_spec["start"]), z_offset)
            end_loc = _location(list(actor_spec["end"]), z_offset)
            behavior_agent = getattr(env, "_behavior_agents", {}).get(actor_id)
            local_planner = getattr(behavior_agent, "_local_planner", None) if behavior_agent is not None else None
            waypoint_queue = list(getattr(local_planner, "_waypoints_queue", []) or [])
            route = waypoint_queue[: max(int(args.route_waypoints), 1)]
            planner_end = route[-1][0].transform.location if route else None

            debug.draw_point(
                start_loc,
                size=0.18,
                color=color,
                life_time=life_time,
                persistent_lines=False,
            )
            _draw_cross(debug, end_loc, color=color, life_time=life_time)
            debug.draw_arrow(
                start_loc,
                end_loc,
                thickness=0.08,
                arrow_size=0.28,
                color=color,
                life_time=life_time,
            )
            debug.draw_string(
                start_loc + carla.Location(z=0.6),
                f"{actor_id} S [{vehicle_type}]",
                draw_shadow=True,
                color=color,
                life_time=life_time,
            )
            debug.draw_string(
                end_loc + carla.Location(z=0.6),
                f"{actor_id} G",
                draw_shadow=True,
                color=color,
                life_time=life_time,
            )
            if planner_end is not None:
                planner_end_loc = planner_end + carla.Location(z=z_offset)
                debug.draw_point(
                    planner_end_loc,
                    size=0.16,
                    color=color,
                    life_time=life_time,
                    persistent_lines=False,
                )
                debug.draw_string(
                    planner_end_loc + carla.Location(z=0.6),
                    f"{actor_id} route_tail",
                    draw_shadow=True,
                    color=color,
                    life_time=life_time,
                )
            if route:
                _draw_route(env.world, actor_id, route, color=color, life_time=life_time)

            print(
                "{0}: vehicle_type={1} start=({2:.2f}, {3:.2f}) raw_end=({4:.2f}, {5:.2f})".format(
                    actor_id,
                    vehicle_type,
                    float(actor_spec["start"][0]),
                    float(actor_spec["start"][1]),
                    float(actor_spec["end"][0]),
                    float(actor_spec["end"][1]),
                )
            )
            if planner_end is not None:
                print(
                    "  planner_route_tail=({0:.2f}, {1:.2f}) queue_len={2}".format(
                        float(planner_end.x),
                        float(planner_end.y),
                        len(waypoint_queue),
                    )
                )

        if bool(args.probe_grid):
            _draw_probe_grid(
                env.world,
                x_min=float(args.probe_x_min),
                x_max=float(args.probe_x_max),
                y_min=float(args.probe_y_min),
                y_max=float(args.probe_y_max),
                step=float(args.probe_step),
                z_offset=z_offset,
                life_time=life_time,
                label_detail=bool(args.probe_label_detail),
                probe_filter=str(args.probe_filter),
                hide_raw=bool(args.probe_hide_raw),
                label_every=max(int(args.probe_label_every), 1),
                road_id_filter=args.probe_road_id,
                lane_id_filter=args.probe_lane_id,
            )

        _refresh_debug_drawings(env.world, ticks=5)

        _run_visual_drive(
            env,
            actor_ids,
            drive_steps=max(int(args.drive_steps), 0),
            log_every_steps=max(int(args.log_every_steps), 1),
        )
        hold_seconds = max(float(args.hold_seconds), 0.0)
        if hold_seconds > 0.0:
            print("holding CARLA world for {0:.1f}s so markers remain visible...".format(hold_seconds))
            time.sleep(hold_seconds)
    finally:
        env.close()


def main() -> None:
    draw_roundabout_points(parse_args())


if __name__ == "__main__":
    main()
