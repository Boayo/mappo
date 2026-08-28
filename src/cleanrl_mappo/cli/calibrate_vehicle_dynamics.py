from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

if __package__ in (None, ''):
    _THIS_FILE = Path(__file__).resolve()
    _SRC_ROOT = _THIS_FILE.parents[2]
    _REPO_ROOT = _THIS_FILE.parents[3]
    for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    from cleanrl_mappo.core.vehicle_dynamics import DEFAULT_BLUEPRINT_BY_VEHICLE_TYPE, resolve_vehicle_dynamics_catalog
    from cleanrl_mappo.utils.vehicle_dynamics_calibration import (
        build_calibrated_vehicle_entry,
        build_comparison_report,
        physics_control_to_snapshot,
        summarize_lateral_probe,
        summarize_lateral_probe_suite,
        summarize_steer_rate_repeats,
        write_json,
    )
else:
    from ..core.vehicle_dynamics import DEFAULT_BLUEPRINT_BY_VEHICLE_TYPE, resolve_vehicle_dynamics_catalog
    from ..utils.vehicle_dynamics_calibration import (
        build_calibrated_vehicle_entry,
        build_comparison_report,
        physics_control_to_snapshot,
        summarize_lateral_probe,
        summarize_lateral_probe_suite,
        summarize_steer_rate_repeats,
        write_json,
    )


def _parse_float_grid(value: str, *, name: str) -> List[float]:
    parts = [item.strip() for item in str(value).split(",") if item.strip()]
    values = [float(item) for item in parts]
    if not values:
        raise argparse.ArgumentTypeError(f"{name} must contain at least one comma-separated float")
    return values


def _parse_throttle_grid(value: str) -> List[float]:
    values = _parse_float_grid(value, name="throttle-grid")
    for item in values:
        if not 0.0 <= item <= 1.0:
            raise argparse.ArgumentTypeError(f"throttle-grid entries must be in [0, 1], got {item}")
    return values


def _parse_steer_grid(value: str) -> List[float]:
    values = _parse_float_grid(value, name="steer-grid")
    for item in values:
        if not -1.0 <= item <= 1.0:
            raise argparse.ArgumentTypeError(f"steer-grid entries must be in [-1, 1], got {item}")
    return values


def _parse_positive_speed_grid(value: str) -> List[float]:
    values = _parse_float_grid(value, name="target-speed-grid")
    for item in values:
        if item <= 0.0:
            raise argparse.ArgumentTypeError(f"target-speed-grid entries must be positive, got {item}")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate simplified vehicle dynamics from CARLA VehiclePhysicsControl")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map-name", type=str, default="Town03")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--vehicle-type", dest="vehicle_types", action="append", default=None)
    parser.add_argument(
        "--vehicle-spec",
        action="append",
        default=None,
        help="Arbitrary vehicle as LABEL,BLUEPRINT,REFERENCE_TYPE (reference supplies control heuristics).",
    )
    parser.add_argument("--skip-lateral-probes", action="store_true")
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument("--auto-select-spawn-index", action="store_true", default=False)
    parser.add_argument("--spawn-settle-seconds", type=float, default=1.0)
    parser.add_argument("--fixed-delta-seconds", type=float, default=0.05)
    parser.add_argument("--probe-seconds", type=float, default=12.0)
    parser.add_argument("--accel-probe-repeats", type=int, default=1)
    parser.add_argument("--brake-entry-speed", type=float, default=10.0)
    parser.add_argument("--brake-probe-repeats", type=int, default=3)
    parser.add_argument("--steer-rate-probe-repeats", type=int, default=3)
    parser.add_argument("--steer-rate-probe-seconds", type=float, default=0.75)
    parser.add_argument("--steer-rate-settle-seconds", type=float, default=0.5)
    parser.add_argument("--steer-rate-target-speed", type=float, default=4.0)
    parser.add_argument("--formal-shared-ppo", action="store_true")
    parser.add_argument("--max-repeat-cv", type=float, default=0.20)
    parser.add_argument("--launch-probe-seconds", type=float, default=1.5)
    parser.add_argument("--low-speed-threshold", type=float, default=2.0)
    parser.add_argument("--throttle-grid", type=_parse_throttle_grid, default=_parse_throttle_grid("0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0"))
    parser.add_argument("--lateral-probe-seconds", type=float, default=8.0)
    parser.add_argument("--lateral-settle-seconds", type=float, default=2.0)
    parser.add_argument("--lateral-steer-grid", type=_parse_steer_grid, default=_parse_steer_grid("0.2,0.4,0.6"))
    parser.add_argument("--lateral-throttle-grid", type=_parse_throttle_grid, default=_parse_throttle_grid("0.3"))
    parser.add_argument("--lateral-target-speed-grid", type=_parse_positive_speed_grid, default=_parse_positive_speed_grid("2.0,4.0"))
    parser.add_argument("--lateral-target-speed-warmup-seconds", type=float, default=3.0)
    parser.add_argument("--lateral-target-speed-kp", type=float, default=0.4)
    parser.add_argument("--lateral-max-throttle", type=float, default=0.7)
    parser.add_argument("--lateral-max-brake", type=float, default=0.5)
    parser.add_argument("--lateral-low-speed-cap", type=float, default=3.0)
    parser.add_argument("--operating-speed-cap", type=float, default=None)
    parser.add_argument("--no-rendering", action="store_true", default=False)
    args = parser.parse_args()
    if args.vehicle_types is None and not args.vehicle_spec:
        args.vehicle_types = ["tesla", "carlacola"]
    if args.vehicle_types is None:
        args.vehicle_types = []
    if int(args.accel_probe_repeats) < 1:
        parser.error("--accel-probe-repeats must be >= 1")
    if int(args.brake_probe_repeats) < 1:
        parser.error("--brake-probe-repeats must be >= 1")
    if int(args.steer_rate_probe_repeats) < 1:
        parser.error("--steer-rate-probe-repeats must be >= 1")
    return args


def _forward_speed(vehicle: Any) -> float:
    velocity = vehicle.get_velocity()
    return float((velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5)


def _location_payload(location: Any) -> Dict[str, float]:
    return {
        "x": float(getattr(location, "x", 0.0)),
        "y": float(getattr(location, "y", 0.0)),
        "z": float(getattr(location, "z", 0.0)),
    }


def _rotation_payload(rotation: Any) -> Dict[str, float]:
    return {
        "pitch": float(getattr(rotation, "pitch", 0.0)),
        "yaw": float(getattr(rotation, "yaw", 0.0)),
        "roll": float(getattr(rotation, "roll", 0.0)),
    }


def _transform_payload(transform: Any) -> Dict[str, Any]:
    return {
        "location": _location_payload(getattr(transform, "location", None)),
        "rotation": _rotation_payload(getattr(transform, "rotation", None)),
    }


def _wrap_angle_degrees(angle_deg: float) -> float:
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def _choose_forward_waypoint(current_waypoint: Any, candidates: Iterable[Any]) -> Any:
    candidate_list = list(candidates)
    if not candidate_list:
        return None
    current_yaw = float(current_waypoint.transform.rotation.yaw)
    return min(
        candidate_list,
        key=lambda waypoint: abs(
            _wrap_angle_degrees(float(waypoint.transform.rotation.yaw) - current_yaw)
        ),
    )


def _score_spawn_point(
    world_map: Any,
    spawn_index: int,
    *,
    sample_distance_m: float = 2.0,
    search_distance_m: float = 120.0,
) -> Dict[str, Any]:
    spawn_points = world_map.get_spawn_points()
    transform = spawn_points[int(spawn_index)]
    waypoint = world_map.get_waypoint(transform.location)
    if waypoint is None:
        return {
            "spawn_index": int(spawn_index),
            "valid": False,
            "reason": "no_waypoint",
            "spawn_transform": _transform_payload(transform),
        }

    traversed_distance = 0.0
    cumulative_turn_deg = 0.0
    max_step_turn_deg = 0.0
    step_count = 0
    current_waypoint = waypoint
    while traversed_distance < float(search_distance_m):
        next_waypoint = _choose_forward_waypoint(
            current_waypoint,
            current_waypoint.next(float(sample_distance_m)),
        )
        if next_waypoint is None:
            break
        if bool(getattr(current_waypoint, "is_junction", False)) or bool(getattr(next_waypoint, "is_junction", False)):
            break
        current_location = current_waypoint.transform.location
        next_location = next_waypoint.transform.location
        segment_distance = float(current_location.distance(next_location))
        if segment_distance <= 1e-3:
            break
        step_turn_deg = abs(
            _wrap_angle_degrees(
                float(next_waypoint.transform.rotation.yaw) - float(current_waypoint.transform.rotation.yaw)
            )
        )
        traversed_distance += segment_distance
        cumulative_turn_deg += step_turn_deg
        max_step_turn_deg = max(max_step_turn_deg, step_turn_deg)
        step_count += 1
        current_waypoint = next_waypoint

    score = float(traversed_distance - 4.0 * cumulative_turn_deg - 2.0 * max_step_turn_deg)
    return {
        "spawn_index": int(spawn_index),
        "valid": traversed_distance > 0.0,
        "score": score,
        "distance_before_junction_m": float(traversed_distance),
        "cumulative_turn_deg": float(cumulative_turn_deg),
        "max_step_turn_deg": float(max_step_turn_deg),
        "step_count": int(step_count),
        "spawn_transform": _transform_payload(transform),
    }


def _resolve_spawn_selection(world: Any, args: argparse.Namespace) -> Dict[str, Any]:
    world_map = world.get_map()
    spawn_points = world_map.get_spawn_points()
    if not spawn_points:
        raise RuntimeError("Current map exposes no spawn points for vehicle calibration")

    requested_index = int(args.spawn_index) % len(spawn_points)
    requested_transform = spawn_points[requested_index]
    if not bool(getattr(args, "auto_select_spawn_index", False)):
        return {
            "mode": "manual",
            "requested_spawn_index": int(args.spawn_index),
            "selected_spawn_index": requested_index,
            "spawn_transform": _transform_payload(requested_transform),
        }

    candidates = [_score_spawn_point(world_map, index) for index in range(len(spawn_points))]
    valid_candidates = [item for item in candidates if item.get("valid")]
    if not valid_candidates:
        return {
            "mode": "auto_fallback_manual",
            "requested_spawn_index": int(args.spawn_index),
            "selected_spawn_index": requested_index,
            "spawn_transform": _transform_payload(requested_transform),
            "reason": "no_valid_spawn_candidates",
        }

    best = max(
        valid_candidates,
        key=lambda item: (
            float(item["score"]),
            float(item["distance_before_junction_m"]),
            -float(item["cumulative_turn_deg"]),
        ),
    )
    return {
        "mode": "auto_selected",
        "requested_spawn_index": int(args.spawn_index),
        "selected_spawn_index": int(best["spawn_index"]),
        "spawn_transform": dict(best["spawn_transform"]),
        "distance_before_junction_m": float(best["distance_before_junction_m"]),
        "cumulative_turn_deg": float(best["cumulative_turn_deg"]),
        "max_step_turn_deg": float(best["max_step_turn_deg"]),
        "candidate_count": int(len(valid_candidates)),
        "score": float(best["score"]),
    }


def _run_trace(
    world: Any,
    vehicle: Any,
    *,
    throttle: float,
    brake: float,
    steer: float,
    steps: int,
) -> List[float]:
    import carla

    control = carla.VehicleControl(
        throttle=float(throttle),
        brake=float(brake),
        steer=float(steer),
        hand_brake=False,
        reverse=False,
    )
    speeds: List[float] = []
    for _ in range(max(int(steps), 1)):
        vehicle.apply_control(control)
        world.tick()
        speeds.append(max(_forward_speed(vehicle), 0.0))
    return speeds


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(float(value), float(lower)), float(upper))


def _driving_waypoint(world_map: Any, location: Any, *, project_to_road: bool) -> Any:
    import carla

    try:
        return world_map.get_waypoint(
            location,
            project_to_road=bool(project_to_road),
            lane_type=carla.LaneType.Driving,
        )
    except TypeError:
        return world_map.get_waypoint(location, project_to_road=bool(project_to_road))


def _waypoint_payload(world_map: Any, location: Any) -> Dict[str, Any]:
    driving_waypoint = _driving_waypoint(world_map, location, project_to_road=False)
    projected_waypoint = _driving_waypoint(world_map, location, project_to_road=True)
    lane_center_offset_m = None
    if projected_waypoint is not None:
        lane_center = projected_waypoint.transform.location
        lane_center_offset_m = float(location.distance(lane_center))
    payload = {
        "on_driving_lane": driving_waypoint is not None,
        "lane_center_offset_m": lane_center_offset_m,
    }
    if projected_waypoint is not None:
        payload.update(
            {
                "road_id": int(getattr(projected_waypoint, "road_id", 0)),
                "lane_id": int(getattr(projected_waypoint, "lane_id", 0)),
                "lane_width_m": float(getattr(projected_waypoint, "lane_width", 0.0)),
                "is_junction": bool(getattr(projected_waypoint, "is_junction", False)),
            }
        )
    return payload


def _lateral_sample(world: Any, vehicle: Any, *, step_index: int, dt: float, throttle: float, brake: float, steer: float) -> Dict[str, Any]:
    transform = vehicle.get_transform()
    location = transform.location
    angular_velocity = vehicle.get_angular_velocity()
    yaw_rate_degps = float(getattr(angular_velocity, "z", 0.0))
    sample = {
        "time_s": float((int(step_index) + 1) * float(dt)),
        "speed_mps": max(_forward_speed(vehicle), 0.0),
        "x_m": float(getattr(location, "x", 0.0)),
        "y_m": float(getattr(location, "y", 0.0)),
        "z_m": float(getattr(location, "z", 0.0)),
        "yaw_deg": float(getattr(transform.rotation, "yaw", 0.0)),
        "yaw_rate_degps": yaw_rate_degps,
        "yaw_rate_radps": float(math.radians(yaw_rate_degps)),
        "applied_throttle": float(throttle),
        "applied_brake": float(brake),
        "applied_steer": float(steer),
    }
    sample.update(_waypoint_payload(world.get_map(), location))
    return sample


def _speed_hold_inputs(
    speed_mps: float,
    target_speed_mps: float,
    *,
    kp: float,
    max_throttle: float,
    max_brake: float,
) -> tuple[float, float]:
    forward = float(kp) * (float(target_speed_mps) - float(speed_mps))
    return _clamp(forward, 0.0, max_throttle), _clamp(-forward, 0.0, max_brake)


def _run_lateral_trace(
    world: Any,
    vehicle: Any,
    *,
    steps: int,
    dt: float,
    steer: float,
    throttle: float | None = None,
    target_speed_mps: float | None = None,
    target_speed_kp: float = 0.4,
    max_throttle: float = 0.7,
    max_brake: float = 0.5,
    collect_samples: bool = True,
) -> List[Dict[str, Any]]:
    import carla

    if (throttle is None) == (target_speed_mps is None):
        raise ValueError("Provide exactly one of throttle or target_speed_mps for a lateral trace")

    samples: List[Dict[str, Any]] = []
    for step_index in range(max(int(steps), 1)):
        if target_speed_mps is None:
            applied_throttle = _clamp(float(throttle), 0.0, 1.0)
            applied_brake = 0.0
        else:
            applied_throttle, applied_brake = _speed_hold_inputs(
                _forward_speed(vehicle),
                float(target_speed_mps),
                kp=float(target_speed_kp),
                max_throttle=float(max_throttle),
                max_brake=float(max_brake),
            )
        vehicle.apply_control(
            carla.VehicleControl(
                throttle=float(applied_throttle),
                brake=float(applied_brake),
                steer=float(steer),
                hand_brake=False,
                reverse=False,
            )
        )
        world.tick()
        if collect_samples:
            samples.append(
                _lateral_sample(
                    world,
                    vehicle,
                    step_index=step_index,
                    dt=float(dt),
                    throttle=applied_throttle,
                    brake=applied_brake,
                    steer=steer,
                )
            )
    return samples


def _spawn_vehicle(world: Any, blueprint_id: str, spawn_index: int) -> Any:
    blueprint_library = world.get_blueprint_library()
    blueprint = blueprint_library.find(str(blueprint_id))
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("Current map exposes no spawn points for vehicle calibration")
    transform = spawn_points[int(spawn_index) % len(spawn_points)]
    vehicle = world.try_spawn_actor(blueprint, transform)
    if vehicle is None:
        raise RuntimeError(f"Failed to spawn blueprint {blueprint_id!r} at spawn index {spawn_index}")
    return vehicle, transform


def _settle_spawned_vehicle(world: Any, vehicle: Any, *, steps: int) -> None:
    if int(steps) <= 0:
        return
    import carla

    control = carla.VehicleControl(
        throttle=0.0,
        brake=1.0,
        steer=0.0,
        hand_brake=False,
        reverse=False,
    )
    for _ in range(int(steps)):
        vehicle.apply_control(control)
        world.tick()


def _spawn_vehicle_for_probe(
    world: Any,
    blueprint_id: str,
    spawn_index: int,
    *,
    settle_steps: int,
) -> Any:
    vehicle, transform = _spawn_vehicle(world, blueprint_id, spawn_index)
    _settle_spawned_vehicle(world, vehicle, steps=int(settle_steps))
    return vehicle, transform


def _destroy_actor(actor: Any) -> None:
    if actor is None:
        return
    try:
        actor.destroy()
    except RuntimeError:
        pass


def _capture_accel_trace(
    world: Any,
    blueprint_id: str,
    spawn_index: int,
    steps: int,
    *,
    settle_steps: int = 0,
    operating_speed_cap: float | None = None,
) -> tuple[Dict[str, Any], List[float]]:
    vehicle = None
    try:
        vehicle, _ = _spawn_vehicle_for_probe(
            world,
            blueprint_id,
            spawn_index,
            settle_steps=int(settle_steps),
        )
        physics_control = vehicle.get_physics_control()
        trace: List[float] = []
        cap_hold = 0
        cap_hold_required = max(int(round(1.0 / max(float(world.get_settings().fixed_delta_seconds or 0.05), 1e-6))), 1)
        for _ in range(max(int(steps), 1)):
            trace.extend(_run_trace(world, vehicle, throttle=1.0, brake=0.0, steer=0.0, steps=1))
            if operating_speed_cap is not None and trace[-1] >= float(operating_speed_cap):
                cap_hold += 1
                if cap_hold >= cap_hold_required:
                    break
            else:
                cap_hold = 0
        return physics_control, trace
    finally:
        _destroy_actor(vehicle)


def _capture_brake_trace(
    world: Any,
    blueprint_id: str,
    spawn_index: int,
    steps: int,
    brake_entry_speed: float,
    *,
    settle_steps: int = 0,
) -> List[float]:
    vehicle = None
    try:
        vehicle, _ = _spawn_vehicle_for_probe(
            world,
            blueprint_id,
            spawn_index,
            settle_steps=int(settle_steps),
        )
        trace: List[float] = []
        current_speed = 0.0
        while len(trace) < steps and current_speed < float(brake_entry_speed):
            trace.extend(_run_trace(world, vehicle, throttle=1.0, brake=0.0, steer=0.0, steps=1))
            current_speed = trace[-1]
        trace = []
        dt = max(float(world.get_settings().fixed_delta_seconds or 0.05), 1e-6)
        stationary_required = max(int(round(1.0 / dt)), 1)
        stationary_ticks = 0
        for _ in range(max(int(steps), 2)):
            trace.extend(
                _run_trace(world, vehicle, throttle=0.0, brake=1.0, steer=0.0, steps=1)
            )
            stationary_ticks = stationary_ticks + 1 if trace[-1] <= 0.05 else 0
            if stationary_ticks >= stationary_required:
                break
        return trace
    finally:
        _destroy_actor(vehicle)


def _front_wheel_angle_rad(vehicle: Any) -> float:
    import carla

    if not hasattr(vehicle, "get_wheel_steer_angle"):
        raise RuntimeError("CARLA build does not expose Vehicle.get_wheel_steer_angle")
    locations = [carla.VehicleWheelLocation.FL_Wheel, carla.VehicleWheelLocation.FR_Wheel]
    return math.radians(
        float(np.mean([float(vehicle.get_wheel_steer_angle(location)) for location in locations]))
    )


def _capture_steer_rate_trace(
    world: Any,
    blueprint_id: str,
    spawn_index: int,
    *,
    dt: float,
    target_speed_mps: float,
    settle_seconds: float,
    probe_seconds: float,
    spawn_settle_steps: int = 0,
) -> List[float]:
    import carla

    vehicle = None
    try:
        vehicle, _ = _spawn_vehicle_for_probe(
            world, blueprint_id, spawn_index, settle_steps=int(spawn_settle_steps)
        )
        warmup_limit = max(int(round(12.0 / float(dt))), 1)
        for _ in range(warmup_limit):
            speed = _forward_speed(vehicle)
            throttle, brake = _speed_hold_inputs(
                speed,
                float(target_speed_mps),
                kp=0.5,
                max_throttle=0.8,
                max_brake=0.5,
            )
            vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=-0.5))
            world.tick()
            if speed >= 0.95 * float(target_speed_mps):
                break
        for _ in range(max(int(round(float(settle_seconds) / float(dt))), 1)):
            vehicle.apply_control(carla.VehicleControl(throttle=0.2, steer=-0.5))
            world.tick()
        trace = [_front_wheel_angle_rad(vehicle)]
        for _ in range(max(int(round(float(probe_seconds) / float(dt))), 2)):
            vehicle.apply_control(carla.VehicleControl(throttle=0.2, steer=0.5))
            world.tick()
            trace.append(_front_wheel_angle_rad(vehicle))
        return trace
    finally:
        _destroy_actor(vehicle)


def _capture_launch_probes(
    world: Any,
    blueprint_id: str,
    spawn_index: int,
    steps: int,
    throttle_grid: Iterable[float],
    *,
    settle_steps: int = 0,
) -> List[Dict[str, Any]]:
    probes: List[Dict[str, Any]] = []
    for throttle in throttle_grid:
        vehicle = None
        try:
            vehicle, _ = _spawn_vehicle_for_probe(
                world,
                blueprint_id,
                spawn_index,
                settle_steps=int(settle_steps),
            )
            speed_trace = _run_trace(world, vehicle, throttle=float(throttle), brake=0.0, steer=0.0, steps=steps)
            probes.append({"throttle": float(throttle), "speed_trace_mps": speed_trace})
        finally:
            _destroy_actor(vehicle)
    return probes


def _lateral_probe_payload(
    *,
    mode: str,
    steer: float,
    samples: List[Dict[str, Any]],
    settle_seconds: float,
    throttle: float | None = None,
    target_speed_mps: float | None = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "mode": str(mode),
        "steer": float(steer),
        "samples": samples,
        "summary": summarize_lateral_probe(samples, settle_seconds=float(settle_seconds)),
    }
    if throttle is not None:
        payload["throttle"] = float(throttle)
    if target_speed_mps is not None:
        payload["target_speed_mps"] = float(target_speed_mps)
    return payload


def _capture_lateral_probes(
    world: Any,
    blueprint_id: str,
    spawn_index: int,
    *,
    probe_steps: int,
    target_speed_warmup_steps: int,
    dt: float,
    settle_seconds: float,
    steer_grid: Iterable[float],
    throttle_grid: Iterable[float],
    target_speed_grid: Iterable[float],
    target_speed_kp: float,
    max_throttle: float,
    max_brake: float,
    spawn_settle_steps: int = 0,
) -> List[Dict[str, Any]]:
    probes: List[Dict[str, Any]] = []
    for throttle in throttle_grid:
        for steer in steer_grid:
            vehicle = None
            try:
                vehicle, _ = _spawn_vehicle_for_probe(
                    world,
                    blueprint_id,
                    spawn_index,
                    settle_steps=int(spawn_settle_steps),
                )
                samples = _run_lateral_trace(
                    world,
                    vehicle,
                    steps=probe_steps,
                    dt=float(dt),
                    steer=float(steer),
                    throttle=float(throttle),
                )
                probes.append(
                    _lateral_probe_payload(
                        mode="fixed_throttle",
                        steer=float(steer),
                        throttle=float(throttle),
                        samples=samples,
                        settle_seconds=float(settle_seconds),
                    )
                )
            finally:
                _destroy_actor(vehicle)

    for target_speed_mps in target_speed_grid:
        for steer in steer_grid:
            vehicle = None
            try:
                vehicle, _ = _spawn_vehicle_for_probe(
                    world,
                    blueprint_id,
                    spawn_index,
                    settle_steps=int(spawn_settle_steps),
                )
                _run_lateral_trace(
                    world,
                    vehicle,
                    steps=target_speed_warmup_steps,
                    dt=float(dt),
                    steer=0.0,
                    target_speed_mps=float(target_speed_mps),
                    target_speed_kp=float(target_speed_kp),
                    max_throttle=float(max_throttle),
                    max_brake=float(max_brake),
                    collect_samples=False,
                )
                samples = _run_lateral_trace(
                    world,
                    vehicle,
                    steps=probe_steps,
                    dt=float(dt),
                    steer=float(steer),
                    target_speed_mps=float(target_speed_mps),
                    target_speed_kp=float(target_speed_kp),
                    max_throttle=float(max_throttle),
                    max_brake=float(max_brake),
                )
                probes.append(
                    _lateral_probe_payload(
                        mode="target_speed",
                        steer=float(steer),
                        target_speed_mps=float(target_speed_mps),
                        samples=samples,
                        settle_seconds=float(settle_seconds),
                    )
                )
            finally:
                _destroy_actor(vehicle)
    return probes


def _lateral_manifest_payload(probes: Iterable[Dict[str, Any]], suite_summary: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "purpose": "lane_followability_diagnostic",
        **dict(suite_summary),
        "probes": [
            {
                key: value
                for key, value in probe.items()
                if key != "samples"
            }
            for probe in probes
        ],
    }


def calibrate_vehicle_dynamics(args: argparse.Namespace) -> Dict[str, Any]:
    import carla

    from research.offline_critic_pretrain.formal_asset_protocol import (
        FORMAL_ASSET_VERSION,
        FORMAL_CARLA_VERSION,
        coefficient_of_variation,
        validate_formal_dynamics_manifest,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    formal_manifest_path = output_dir / "vehicle_dynamics_manifest_v3.json"
    if args.formal_shared_ppo and formal_manifest_path.exists():
        formal_manifest_path.unlink()
    client = carla.Client(args.host, int(args.port))
    client.set_timeout(20.0)
    server_version = str(client.get_server_version())
    if args.formal_shared_ppo and not server_version.startswith(FORMAL_CARLA_VERSION):
        raise RuntimeError(
            f"formal shared-PPO calibration requires CARLA {FORMAL_CARLA_VERSION}, got {server_version}"
        )
    world = client.get_world()
    if world.get_map().name.split("/")[-1] != str(args.map_name):
        world = client.load_world(str(args.map_name))
    spawn_selection = _resolve_spawn_selection(world, args)
    resolved_spawn_index = int(spawn_selection["selected_spawn_index"])
    print(
        "Calibration spawn selection: mode={0} requested={1} selected={2}".format(
            spawn_selection["mode"],
            int(spawn_selection["requested_spawn_index"]),
            resolved_spawn_index,
        )
    )
    if spawn_selection["mode"] == "auto_selected":
        print(
            "Spawn score: straight_distance={0:.1f}m cumulative_turn={1:.1f}deg max_step_turn={2:.1f}deg".format(
                float(spawn_selection["distance_before_junction_m"]),
                float(spawn_selection["cumulative_turn_deg"]),
                float(spawn_selection["max_step_turn_deg"]),
            )
        )

    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = float(args.fixed_delta_seconds)
    settings.no_rendering_mode = bool(args.no_rendering)
    world.apply_settings(settings)
    world.tick()

    try:
        legacy_catalog = resolve_vehicle_dynamics_catalog(source="legacy")
        spawn_settle_steps = max(
            int(round(float(args.spawn_settle_seconds) / float(args.fixed_delta_seconds))),
            0,
        )
        raw_snapshot_payload = {
            "schema_version": 1,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "provenance": {
                "carla_server_version": server_version,
                "carla_client_version": getattr(carla, "__version__", "unknown"),
                "map_name": world.get_map().name,
                "fixed_delta_seconds": float(args.fixed_delta_seconds),
                "spawn_settle_seconds": float(args.spawn_settle_seconds),
                "spawn_settle_steps": int(spawn_settle_steps),
                "brake_probe_repeats": int(args.brake_probe_repeats),
                "accel_probe_repeats": int(args.accel_probe_repeats),
                "steer_rate_probe_repeats": int(args.steer_rate_probe_repeats),
                "sample_time": datetime.utcnow().isoformat() + "Z",
                "requested_spawn_index": int(args.spawn_index),
                "selected_spawn_index": int(resolved_spawn_index),
                "spawn_selection": dict(spawn_selection),
            },
            "vehicles": {},
        }
        calibrated_manifest = {
            "schema_version": 3 if args.formal_shared_ppo else 1,
            "asset_version": FORMAL_ASSET_VERSION if args.formal_shared_ppo else None,
            "carla_version": FORMAL_CARLA_VERSION if args.formal_shared_ppo else None,
            "formal_shared_ppo": bool(args.formal_shared_ppo),
            "created_at": datetime.utcnow().isoformat() + "Z",
            "provenance": dict(raw_snapshot_payload["provenance"]),
            "vehicles": {},
        }
        trace_payload = {
            "schema_version": 1,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "provenance": dict(raw_snapshot_payload["provenance"]),
            "vehicles": {},
        }

        probe_steps = max(int(round(float(args.probe_seconds) / float(args.fixed_delta_seconds))), 2)
        launch_steps = max(int(round(float(args.launch_probe_seconds) / float(args.fixed_delta_seconds))), 2)
        lateral_probe_steps = max(int(round(float(args.lateral_probe_seconds) / float(args.fixed_delta_seconds))), 2)
        lateral_target_warmup_steps = max(
            int(round(float(args.lateral_target_speed_warmup_seconds) / float(args.fixed_delta_seconds))),
            0,
        )

        vehicle_specs = [
            (str(vehicle_type), DEFAULT_BLUEPRINT_BY_VEHICLE_TYPE[str(vehicle_type)], str(vehicle_type))
            for vehicle_type in args.vehicle_types
        ]
        for raw_spec in list(args.vehicle_spec or []):
            parts = [part.strip() for part in str(raw_spec).split(",")]
            if len(parts) != 3 or not all(parts):
                raise ValueError("--vehicle-spec must be LABEL,BLUEPRINT,REFERENCE_TYPE")
            if parts[2] not in DEFAULT_BLUEPRINT_BY_VEHICLE_TYPE:
                raise ValueError(f"unknown reference vehicle type {parts[2]!r}")
            vehicle_specs.append((parts[0], parts[1], parts[2]))

        for vehicle_type, blueprint, reference_type in vehicle_specs:
            blueprint_definition = world.get_blueprint_library().find(blueprint)
            if args.formal_shared_ppo:
                wheels_attribute = blueprint_definition.get_attribute("number_of_wheels")
                wheels = (
                    int(wheels_attribute.as_int())
                    if hasattr(wheels_attribute, "as_int")
                    else int(str(wheels_attribute))
                )
                if wheels != 4:
                    raise ValueError(f"{blueprint}: formal pool requires four wheels, got {wheels}")
            legacy_reference = legacy_catalog.resolve(
                vehicle_type=str(reference_type),
                blueprint=DEFAULT_BLUEPRINT_BY_VEHICLE_TYPE[str(reference_type)],
            )
            accel_captures = [
                _capture_accel_trace(
                    world,
                    blueprint,
                    resolved_spawn_index,
                    probe_steps,
                    settle_steps=spawn_settle_steps,
                    operating_speed_cap=args.operating_speed_cap,
                )
                for _ in range(int(args.accel_probe_repeats))
            ]
            physics_control = accel_captures[0][0]
            accel_traces = [capture[1] for capture in accel_captures]
            accel_trace = accel_traces[0]
            raw_snapshot = physics_control_to_snapshot(
                vehicle_type=str(vehicle_type),
                blueprint=blueprint,
                physics_control=physics_control,
                provenance=raw_snapshot_payload["provenance"],
            )
            raw_snapshot_payload["vehicles"][blueprint] = raw_snapshot
            # Persist the raw CARLA payload early so we can inspect odd wheel metadata
            # even when later fitting steps fail.
            write_json(output_dir / "raw_physics_snapshot.json", raw_snapshot_payload)
            brake_traces = [
                _capture_brake_trace(
                    world,
                    blueprint,
                    resolved_spawn_index,
                    probe_steps,
                    float(args.brake_entry_speed),
                    settle_steps=spawn_settle_steps,
                )
                for _ in range(int(args.brake_probe_repeats))
            ]
            brake_trace = brake_traces[0]
            steer_rate_traces = [
                _capture_steer_rate_trace(
                    world,
                    blueprint,
                    resolved_spawn_index,
                    dt=float(args.fixed_delta_seconds),
                    target_speed_mps=float(args.steer_rate_target_speed),
                    settle_seconds=float(args.steer_rate_settle_seconds),
                    probe_seconds=float(args.steer_rate_probe_seconds),
                    spawn_settle_steps=spawn_settle_steps,
                )
                for _ in range(int(args.steer_rate_probe_repeats))
            ]
            steer_rate_summary = summarize_steer_rate_repeats(
                steer_rate_traces, float(args.fixed_delta_seconds)
            )
            launch_probes = _capture_launch_probes(
                world,
                blueprint,
                resolved_spawn_index,
                launch_steps,
                args.throttle_grid,
                settle_steps=spawn_settle_steps,
            )
            lateral_probes = []
            lateral_suite_summary = {"skipped": True}
            if not args.skip_lateral_probes:
                lateral_probes = _capture_lateral_probes(
                    world,
                    blueprint,
                    resolved_spawn_index,
                    probe_steps=lateral_probe_steps,
                    target_speed_warmup_steps=lateral_target_warmup_steps,
                    dt=float(args.fixed_delta_seconds),
                    settle_seconds=float(args.lateral_settle_seconds),
                    steer_grid=args.lateral_steer_grid,
                    throttle_grid=args.lateral_throttle_grid,
                    target_speed_grid=args.lateral_target_speed_grid,
                    target_speed_kp=float(args.lateral_target_speed_kp),
                    max_throttle=float(args.lateral_max_throttle),
                    max_brake=float(args.lateral_max_brake),
                    spawn_settle_steps=spawn_settle_steps,
                )
                lateral_suite_summary = summarize_lateral_probe_suite(
                    lateral_probes,
                    low_speed_target_cap_mps=float(args.lateral_low_speed_cap),
                )
            trace_payload["vehicles"][blueprint] = {
                "vehicle_type": str(vehicle_type),
                "blueprint": str(blueprint),
                "spawn_index": int(resolved_spawn_index),
                "spawn_transform": dict(spawn_selection["spawn_transform"]),
                "spawn_settle_seconds": float(args.spawn_settle_seconds),
                "spawn_settle_steps": int(spawn_settle_steps),
                "accel_speed_trace_mps": [float(value) for value in accel_trace],
                "accel_probes": [
                    {"repeat_index": int(index), "speed_trace_mps": [float(value) for value in trace]}
                    for index, trace in enumerate(accel_traces)
                ],
                "brake_speed_trace_mps": [float(value) for value in brake_trace],
                "brake_probes": [
                    {
                        "repeat_index": int(index),
                        "speed_trace_mps": [float(value) for value in trace],
                    }
                    for index, trace in enumerate(brake_traces)
                ],
                "launch_probes": [
                    {
                        "throttle": float(item["throttle"]),
                        "speed_trace_mps": [float(value) for value in item.get("speed_trace_mps", [])],
                    }
                    for item in launch_probes
                ],
                "lateral_probes": lateral_probes,
                "steer_rate_probes": [
                    {"repeat_index": int(index), "wheel_angle_trace_rad": [float(value) for value in trace]}
                    for index, trace in enumerate(steer_rate_traces)
                ],
                "steer_rate_summary": steer_rate_summary,
            }
            write_json(output_dir / "vehicle_dynamics_probe_traces.json", trace_payload)
            entry = build_calibrated_vehicle_entry(
                vehicle_type=str(vehicle_type),
                blueprint=blueprint,
                raw_snapshot=raw_snapshot,
                accel_speed_trace_mps=accel_trace,
                brake_speed_trace_mps=brake_trace,
                launch_throttle_probes=launch_probes,
                legacy_reference=legacy_reference,
                dt=float(args.fixed_delta_seconds),
                low_speed_threshold=float(args.low_speed_threshold),
                brake_speed_traces_mps=brake_traces,
                accel_speed_traces_mps=accel_traces,
                steer_rate_summary=steer_rate_summary,
                strict_physics=bool(args.formal_shared_ppo),
            )
            entry["reference_vehicle_type"] = str(reference_type)
            trace_payload["vehicles"][blueprint]["trace_quality"] = dict(
                entry["fit_summary"]["trace_quality"]
            )
            brake_repeat_qualities = list(
                entry["fit_summary"]["trace_quality"]["brake"].get("repeats", [])
            )
            for brake_probe, brake_quality in zip(
                trace_payload["vehicles"][blueprint]["brake_probes"],
                brake_repeat_qualities,
            ):
                brake_probe["trace_quality"] = dict(brake_quality)
            if args.operating_speed_cap is not None:
                entry["physical"]["speed_max_operating"] = min(
                    float(entry["physical"]["speed_max_operating"]),
                    float(args.operating_speed_cap),
                )
            if args.formal_shared_ppo:
                accel_values = list(entry["fit_summary"]["trace_quality"]["accel"].get("raw_fit_values_mps2", []))
                brake_values = list(entry["fit_summary"]["trace_quality"]["brake"].get("raw_fit_values_mps2", []))
                entry["critic_parameter_sources"] = {
                    "wheelbase": "physics_snapshot",
                    "delta_max": "physics_snapshot",
                    "delta_dot_max": "measured_wheel_angle_step_response",
                    "a_max": "measured_repeat_median",
                    "brake_max": "measured_repeat_median",
                    "speed_max": (
                        "measured_with_explicit_operating_cap"
                        if args.operating_speed_cap is not None
                        else "measured_operating_speed"
                    ),
                }
                entry["critic_repeat_cv"] = {
                    "a_max": coefficient_of_variation(accel_values),
                    "brake_max": coefficient_of_variation(brake_values),
                    "delta_dot_max": float(steer_rate_summary["coefficient_of_variation"]),
                }
                entry["control_heuristics"]["critic_input"] = False
                entry["control_heuristics_provenance"] = {
                    "source": "inherited_reference_template",
                    "reference_vehicle_type": str(reference_type),
                    "critic_input": False,
                }
            entry["lateral_diagnostics"] = (
                {"skipped": True, "reason": "--skip-lateral-probes"}
                if args.skip_lateral_probes
                else _lateral_manifest_payload(lateral_probes, lateral_suite_summary)
            )
            calibrated_manifest["vehicles"][blueprint] = entry

        comparison_report = build_comparison_report(
            legacy_records={record.vehicle_type: record for record in legacy_catalog.records.values()},
            calibrated_manifest=calibrated_manifest,
        )
        write_json(output_dir / "raw_physics_snapshot.json", raw_snapshot_payload)
        write_json(output_dir / "vehicle_dynamics_probe_traces.json", trace_payload)
        if args.formal_shared_ppo:
            validate_formal_dynamics_manifest(
                calibrated_manifest, max_repeat_cv=float(args.max_repeat_cv)
            )
        write_json(output_dir / "calibrated_vehicle_dynamics.json", calibrated_manifest)
        if args.formal_shared_ppo:
            write_json(output_dir / "vehicle_dynamics_manifest_v3.json", calibrated_manifest)
        write_json(output_dir / "vehicle_dynamics_comparison.json", comparison_report)
        return calibrated_manifest
    finally:
        world.apply_settings(original_settings)
        world.tick()


def main() -> None:
    args = parse_args()
    manifest = calibrate_vehicle_dynamics(args)
    print("wrote calibrated_vehicle_dynamics.json for", ", ".join(sorted(manifest["vehicles"])))


if __name__ == "__main__":
    main()
