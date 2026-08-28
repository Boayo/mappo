"""Discover, freeze and validate the Town03 shared-PPO route bank.

The builder intentionally runs against the exact CARLA 0.9.13 map used for
training.  It never invents coordinates when the simulator/map is unavailable.
"""
from __future__ import annotations

import argparse
import html
import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .feasibility_scenarios import TRAJECTORY_FAMILIES, load_scenario_bank
from .formal_asset_protocol import FORMAL_ASSET_VERSION, FORMAL_CARLA_VERSION, sha256_file


SPEED_PEAKS = {
    "left_turn": {"nominal": 4.0, "challenging": 7.0, "boundary": 10.0},
    "right_turn": {"nominal": 3.5, "challenging": 6.0, "boundary": 9.0},
    "sharp_merge": {"nominal": 5.0, "challenging": 8.0, "boundary": 12.0},
    "turn_then_emergency_brake": {"nominal": 4.5, "challenging": 7.5, "boundary": 12.0},
    "straight_accel_stop": {"nominal": 6.0, "challenging": 8.0, "boundary": 12.0},
    "s_curve": {"nominal": 4.0, "challenging": 7.0, "boundary": 12.0},
    "roundabout_entry_circulate_exit": {"nominal": 4.0, "challenging": 6.5, "boundary": 9.0},
}
STOP_FAMILIES = {"turn_then_emergency_brake", "straight_accel_stop"}
SPLIT_BY_INDEX = ("train", "train", "train", "train", "validation", "test")


@dataclass(frozen=True)
class RouteCandidate:
    start_index: int
    end_index: int
    waypoints: tuple[tuple[float, float, float, float], ...]
    topology_signature: str
    road_options: tuple[str, ...]
    length_m: float
    net_turn_deg: float
    total_turn_deg: float
    max_curvature: float
    curvature_sign_changes: int
    start_heading_error_deg: float = 0.0


def _wrap_angle(value: np.ndarray | float) -> np.ndarray | float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def _semantic_turn_direction(net_turn_deg: float, *, threshold_deg: float = 15.0) -> str:
    """Map signed XY heading change to CARLA's left-handed turn semantics.

    In CARLA coordinates negative signed heading change is a left turn and
    positive signed heading change is a right turn.
    """
    value = float(net_turn_deg)
    if value <= -abs(float(threshold_deg)):
        return "left"
    if value >= abs(float(threshold_deg)):
        return "right"
    return "straight"


def _route_metrics(points: np.ndarray) -> dict[str, float | int]:
    delta = np.diff(points[:, :2], axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    valid = lengths > 1e-4
    if int(valid.sum()) < 2:
        raise ValueError("route has fewer than two moving segments")
    headings = np.unwrap(np.arctan2(delta[valid, 1], delta[valid, 0]))
    turns = np.diff(headings)
    curvature = turns / np.maximum(lengths[valid][1:], 1e-4)
    significant = np.sign(curvature[np.abs(curvature) >= 0.005])
    sign_changes = int(np.sum(significant[1:] * significant[:-1] < 0)) if significant.size > 1 else 0
    return {
        "length_m": float(lengths.sum()),
        "net_turn_deg": float(math.degrees(float(_wrap_angle(headings[-1] - headings[0])))),
        "total_turn_deg": float(math.degrees(float(np.abs(turns).sum()))),
        "max_curvature": float(np.max(np.abs(curvature))) if curvature.size else 0.0,
        "curvature_sign_changes": sign_changes,
    }


def _densify_polyline(points: np.ndarray, *, max_spacing_m: float = 0.95) -> np.ndarray:
    """Resample a GRP polyline without changing its declared road geometry."""
    xyz = np.asarray(points[:, :3], dtype=np.float64)
    lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = float(cumulative[-1])
    if total <= 1e-4:
        raise ValueError("cannot densify a zero-length route")
    sample_count = max(int(math.ceil(total / float(max_spacing_m))), 1)
    query = np.linspace(0.0, total, sample_count + 1)
    sampled_xyz = np.stack(
        [np.interp(query, cumulative, xyz[:, axis]) for axis in range(3)], axis=-1
    )
    delta = np.diff(sampled_xyz[:, :2], axis=0)
    yaw = np.arctan2(delta[:, 1], delta[:, 0])
    yaw = np.concatenate([yaw, yaw[-1:]])
    return np.column_stack([sampled_xyz, yaw])


def validate_route_records(records: Sequence[Mapping[str, Any]], report: Mapping[str, Any]) -> None:
    """Apply the map-independent part of the formal route acceptance gate."""
    if len(records) != 126:
        raise ValueError(f"formal route bank must contain 126 scenario records, got {len(records)}")
    routes = list(report.get("routes", []))
    if len(routes) != 42:
        raise ValueError(f"formal route bank must contain 42 geometries, got {len(routes)}")
    signatures = [str(item["topology_signature"]) for item in routes]
    if len(signatures) != len(set(signatures)):
        raise ValueError("formal route topology signatures must be globally unique")
    for item in routes:
        if float(item.get("start_heading_error_deg", float("inf"))) > 5.0:
            raise ValueError(f"{item['route_template_id']}: start heading error exceeds 5 degrees")
    first_by_route: dict[str, Mapping[str, Any]] = {}
    for record in records:
        first_by_route.setdefault(str(record["route_template_id"]), record)
    for route_id, record in first_by_route.items():
        points = np.asarray(record["waypoints"], dtype=np.float64)
        maximum_spacing = float(np.linalg.norm(np.diff(points[:, :3], axis=0), axis=1).max())
        if maximum_spacing > 1.000001:
            raise ValueError(f"{route_id}: waypoint spacing {maximum_spacing:.3f}m exceeds 1m")
        metrics = _route_metrics(points)
        family = str(record["family"])
        synthetic = RouteCandidate(
            start_index=-1,
            end_index=-1,
            waypoints=tuple(),
            topology_signature="",
            road_options=tuple(),
            length_m=float(metrics["length_m"]),
            net_turn_deg=float(metrics["net_turn_deg"]),
            total_turn_deg=float(metrics["total_turn_deg"]),
            max_curvature=float(metrics["max_curvature"]),
            curvature_sign_changes=int(metrics["curvature_sign_changes"]),
        )
        if not _family_match(synthetic, family):
            raise ValueError(f"{route_id}: geometry no longer satisfies family {family}")


def _family_match(candidate: RouteCandidate, family: str) -> bool:
    options = set(candidate.road_options)
    net = candidate.net_turn_deg
    total = candidate.total_turn_deg
    if family == "roundabout_entry_circulate_exit":
        return (
            candidate.length_m >= 70.0
            and total >= 150.0
            and candidate.curvature_sign_changes <= 1
        )
    if family == "s_curve":
        return (
            candidate.length_m >= 55.0
            and candidate.curvature_sign_changes >= 1
            and total >= 35.0
            and abs(net) <= 65.0
        )
    if family == "straight_accel_stop":
        return candidate.length_m >= 70.0 and abs(net) <= 15.0 and total <= 45.0
    if family == "sharp_merge":
        return (
            candidate.length_m >= 35.0
            and 12.0 <= abs(net) <= 65.0
            and candidate.max_curvature >= 0.015
            and "LEFT" not in options
            and "RIGHT" not in options
        )
    if family == "left_turn":
        return -145.0 <= net <= -55.0 and "RIGHT" not in options
    if family == "right_turn":
        return 55.0 <= net <= 145.0 and "LEFT" not in options
    if family == "turn_then_emergency_brake":
        return candidate.length_m >= 45.0 and 40.0 <= abs(net) <= 155.0
    raise ValueError(f"unsupported route family {family!r}")


def _candidate_rank(candidate: RouteCandidate, family: str) -> tuple[Any, ...]:
    target_turn = {
        "left_turn": -90.0,
        "right_turn": 90.0,
        "sharp_merge": 35.0,
        "turn_then_emergency_brake": 90.0,
        "straight_accel_stop": 0.0,
        "s_curve": 0.0,
        "roundabout_entry_circulate_exit": 180.0,
    }[family]
    turn_error = abs(abs(candidate.net_turn_deg) - abs(target_turn))
    if family == "right_turn":
        turn_error = abs(candidate.net_turn_deg - target_turn)
    if family == "left_turn":
        turn_error = abs(candidate.net_turn_deg - target_turn)
    return (turn_error, -candidate.length_m, candidate.start_index, candidate.end_index)


def select_route_geometries(candidates: Sequence[RouteCandidate]) -> dict[str, list[RouteCandidate]]:
    selected: dict[str, list[RouteCandidate]] = {}
    used_signatures: set[str] = set()
    # Consume narrow route families before the broad braking-turn family.
    order = (
        "roundabout_entry_circulate_exit",
        "s_curve",
        "sharp_merge",
        "straight_accel_stop",
        "left_turn",
        "right_turn",
        "turn_then_emergency_brake",
    )
    for family in order:
        pool = sorted(
            [item for item in candidates if _family_match(item, family)],
            key=lambda item: _candidate_rank(item, family),
        )
        chosen = []
        used_endpoints: set[tuple[int, int]] = set()
        for item in pool:
            endpoint_pair = (item.start_index, item.end_index)
            if item.topology_signature in used_signatures or endpoint_pair in used_endpoints:
                continue
            chosen.append(item)
            used_signatures.add(item.topology_signature)
            used_endpoints.add(endpoint_pair)
            if len(chosen) == 6:
                break
        if len(chosen) != 6:
            raise RuntimeError(
                f"Town03 discovery found only {len(chosen)} unique routes for {family}; "
                "inspect the report or provide more spawn-pair candidates"
            )
        selected[family] = chosen
    return selected


def _speed_profile(family: str, difficulty: str) -> list[dict[str, float]]:
    peak = float(SPEED_PEAKS[family][difficulty])
    start = min(1.5, peak * 0.30)
    if family in STOP_FAMILIES:
        return [
            {"progress": 0.0, "speed_mps": start},
            {"progress": 0.20, "speed_mps": peak},
            {"progress": 0.68, "speed_mps": peak},
            {"progress": 0.88, "speed_mps": peak * 0.35},
            {"progress": 1.0, "speed_mps": 0.0},
        ]
    return [
        {"progress": 0.0, "speed_mps": start},
        {"progress": 0.20, "speed_mps": peak},
        {"progress": 0.80, "speed_mps": peak},
        {"progress": 1.0, "speed_mps": max(start, peak * 0.70)},
    ]


def build_bank_payload(selected: dict[str, list[RouteCandidate]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    route_report: list[dict[str, Any]] = []
    for family in TRAJECTORY_FAMILIES:
        routes = selected[family]
        for index, route in enumerate(routes):
            split = SPLIT_BY_INDEX[index]
            route_id = f"town03_{family}_{split}_{index + 1:02d}"
            for difficulty in ("nominal", "challenging", "boundary"):
                records.append(
                    {
                        "route_template_id": route_id,
                        "family": family,
                        "split": split,
                        "difficulty": difficulty,
                        "town": "Town03",
                        "waypoints": [list(item) for item in route.waypoints],
                        "speed_profile": _speed_profile(family, difficulty),
                        "terminal_hold_s": 1.0,
                    }
                )
            route_report.append(
                {
                    "route_template_id": route_id,
                    "family": family,
                    "split": split,
                    "start_spawn_index": route.start_index,
                    "end_spawn_index": route.end_index,
                    "topology_signature": route.topology_signature,
                    "length_m": route.length_m,
                    "net_turn_deg": route.net_turn_deg,
                    "total_turn_deg": route.total_turn_deg,
                    "max_curvature": route.max_curvature,
                    "curvature_sign_changes": route.curvature_sign_changes,
                    "start_heading_error_deg": route.start_heading_error_deg,
                }
            )
    report = {
        "schema_version": 1,
        "asset_version": FORMAL_ASSET_VERSION,
        "turn_sign_convention": "carla_left_handed: negative=left, positive=right",
        "geometry_count": len(route_report),
        "scenario_record_count": len(records),
        "routes": route_report,
    }
    return records, report


def build_anchor_payload(
    records: Sequence[Mapping[str, Any]], report: Mapping[str, Any]
) -> dict[str, Any]:
    records_by_route: dict[str, Mapping[str, Any]] = {}
    for record in records:
        records_by_route.setdefault(str(record["route_template_id"]), record)
    report_by_route = {
        str(item["route_template_id"]): item for item in report.get("routes", [])
    }
    anchors = []
    for route_id in sorted(records_by_route):
        record = records_by_route[route_id]
        route_report = report_by_route[route_id]
        waypoints = list(record["waypoints"])
        indices = sorted(
            set(
                int(round(value))
                for value in np.linspace(0, len(waypoints) - 1, min(9, len(waypoints)))
            )
        )
        anchors.append(
            {
                "route_template_id": route_id,
                "family": record["family"],
                "split": record["split"],
                "start_spawn_index": route_report["start_spawn_index"],
                "end_spawn_index": route_report["end_spawn_index"],
                "topology_signature": route_report["topology_signature"],
                "control_waypoint_indices": indices,
                "control_waypoints": [waypoints[index] for index in indices],
            }
        )
    return {
        "schema_version": 1,
        "asset_version": FORMAL_ASSET_VERSION,
        "town": "Town03",
        "geometry_count": len(anchors),
        "anchors": anchors,
    }


def _topology_signature(trace: Sequence[tuple[Any, Any]]) -> str:
    topology = []
    for waypoint, _ in trace:
        key = (int(waypoint.road_id), int(waypoint.section_id), int(waypoint.lane_id))
        if not topology or topology[-1] != key:
            topology.append(key)
    encoded = json.dumps(topology, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def discover_candidates(
    world: Any,
    *,
    max_pairs: int = 6000,
    discovery_seed: int = 20260715,
) -> list[RouteCandidate]:
    from cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.global_route_planner import GlobalRoutePlanner

    spawn_points = list(world.get_map().get_spawn_points())
    planner = GlobalRoutePlanner(world.get_map(), 1.0)
    candidates = []
    eligible_pairs = []
    for start_index, start in enumerate(spawn_points):
        for end_index, end in enumerate(spawn_points):
            if start_index == end_index:
                continue
            euclidean = start.location.distance(end.location)
            if not 25.0 <= euclidean <= 180.0:
                continue
            eligible_pairs.append((start_index, end_index))
    generator = np.random.RandomState(int(discovery_seed))
    order = generator.permutation(len(eligible_pairs))[: int(max_pairs)]
    for pair_index in order:
        start_index, end_index = eligible_pairs[int(pair_index)]
        start = spawn_points[start_index]
        end = spawn_points[end_index]
        try:
            trace = planner.trace_route(start.location, end.location)
        except Exception:
            continue
        if len(trace) < 3:
            continue
        raw = []
        road_options = []
        for waypoint, option in trace:
            transform = waypoint.transform
            raw.append(
                [
                    float(transform.location.x),
                    float(transform.location.y),
                    float(transform.location.z),
                    math.radians(float(transform.rotation.yaw)),
                ]
            )
            road_options.append(str(getattr(option, "name", option)))
        raw_points = np.asarray(raw, dtype=np.float64)
        source_start_yaw = math.radians(float(start.rotation.yaw))
        points = _densify_polyline(raw_points)
        start_heading_error = abs(
            math.degrees(float(_wrap_angle(points[0, 3] - source_start_yaw)))
        )
        if start_heading_error > 5.0:
            continue
        try:
            metrics = _route_metrics(points)
        except ValueError:
            continue
        if float(metrics["length_m"]) > 250.0:
            continue
        candidates.append(
            RouteCandidate(
                start_index=start_index,
                end_index=end_index,
                waypoints=tuple(tuple(float(value) for value in row) for row in points),
                topology_signature=_topology_signature(trace),
                road_options=tuple(sorted(set(road_options))),
                length_m=float(metrics["length_m"]),
                net_turn_deg=float(metrics["net_turn_deg"]),
                total_turn_deg=float(metrics["total_turn_deg"]),
                max_curvature=float(metrics["max_curvature"]),
                curvature_sign_changes=int(metrics["curvature_sign_changes"]),
                start_heading_error_deg=start_heading_error,
            )
        )
    return candidates


def validate_live_bank(world: Any, bank_path: str | Path, *, draw_seconds: float = 60.0) -> dict[str, Any]:
    import carla

    scenarios = load_scenario_bank(bank_path, require_complete_bank=True)
    routes = {}
    for scenario in scenarios:
        routes.setdefault(scenario.route_template_id, scenario)
    blueprint_library = world.get_blueprint_library()
    firetruck_bp = blueprint_library.find("vehicle.carlamotors.firetruck")
    spawn_failures = []
    colors = {
        family: carla.Color(int(40 + index * 25) % 255, int(220 - index * 20) % 255, int(80 + index * 30) % 255)
        for index, family in enumerate(TRAJECTORY_FAMILIES)
    }
    for route_id, scenario in sorted(routes.items()):
        first = scenario.waypoints[0]
        second = scenario.waypoints[1]
        yaw = math.degrees(math.atan2(second[1] - first[1], second[0] - first[0]))
        transform = carla.Transform(carla.Location(x=first[0], y=first[1], z=first[2] + 0.35), carla.Rotation(yaw=yaw))
        actor = world.try_spawn_actor(firetruck_bp, transform)
        if actor is None:
            spawn_failures.append(route_id)
        else:
            actor.destroy()
        if float(draw_seconds) > 0.0:
            color = colors[scenario.family]
            for start, end in zip(scenario.waypoints, scenario.waypoints[1:]):
                world.debug.draw_line(
                    carla.Location(x=start[0], y=start[1], z=start[2] + 0.5),
                    carla.Location(x=end[0], y=end[1], z=end[2] + 0.5),
                    thickness=0.08,
                    color=color,
                    life_time=float(draw_seconds),
                )
    if spawn_failures:
        raise RuntimeError(f"firetruck failed to spawn at route starts: {spawn_failures}")
    return {"route_count": len(routes), "firetruck_spawn_failures": spawn_failures}


def _camera_image(world: Any, transform: Any, *, width: int, height: int, fov_deg: float, timeout_s: float) -> tuple[Any, Any]:
    """Capture one rendered CARLA frame and return ``(PIL image, transform)``."""
    from PIL import Image

    blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
    blueprint.set_attribute("image_size_x", str(int(width)))
    blueprint.set_attribute("image_size_y", str(int(height)))
    blueprint.set_attribute("fov", str(float(fov_deg)))
    blueprint.set_attribute("sensor_tick", "0.0")
    sensor = world.spawn_actor(blueprint, transform)
    ready = threading.Event()
    captured: dict[str, Any] = {}

    def _receive(image: Any) -> None:
        if ready.is_set():
            return
        array = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
            (int(image.height), int(image.width), 4)
        )
        captured["image"] = Image.fromarray(array[:, :, [2, 1, 0]], mode="RGB")
        ready.set()

    sensor.listen(_receive)
    deadline = time.monotonic() + float(timeout_s)
    try:
        while not ready.is_set() and time.monotonic() < deadline:
            settings = world.get_settings()
            try:
                if bool(settings.synchronous_mode):
                    world.tick(10.0)
                else:
                    world.wait_for_tick(10.0)
            except RuntimeError:
                # Keep the camera-level deadline authoritative; a single slow
                # server tick should not abort an otherwise healthy capture.
                continue
            ready.wait(0.1)
        if not ready.is_set():
            raise TimeoutError(
                "RGB camera did not produce a frame within {0:.0f}s; verify that "
                "CARLA rendering is enabled (do not use no_rendering_mode).".format(timeout_s)
            )
        return captured["image"], sensor.get_transform()
    finally:
        sensor.stop()
        sensor.destroy()


def _project_world_points(
    points: np.ndarray,
    camera_transform: Any,
    *,
    width: int,
    height: int,
    fov_deg: float,
) -> list[tuple[float, float]]:
    """Project CARLA world points into an RGB sensor image."""
    world_to_camera = np.asarray(camera_transform.get_inverse_matrix(), dtype=np.float64)
    homogeneous = np.column_stack([points[:, :3], np.ones(len(points), dtype=np.float64)])
    unreal = (world_to_camera @ homogeneous.T).T
    # Unreal sensor coordinates (forward, right, up) -> camera (right, down, forward).
    camera = np.column_stack([unreal[:, 1], -unreal[:, 2], unreal[:, 0]])
    focal = float(width) / (2.0 * math.tan(math.radians(float(fov_deg)) / 2.0))
    depth = np.maximum(camera[:, 2], 1e-6)
    pixels = np.column_stack(
        [focal * camera[:, 0] / depth + width / 2.0, focal * camera[:, 1] / depth + height / 2.0]
    )
    return [(float(x), float(y)) for x, y in pixels]


def _annotate_route_image(
    image: Any,
    *,
    scenario: Any,
    route_report: Mapping[str, Any],
    camera_transform: Any,
    fov_deg: float,
    speed_profiles: Mapping[str, Sequence[Mapping[str, float]]],
) -> Any:
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    points = np.asarray(scenario.waypoints, dtype=np.float64)
    pixels = _project_world_points(
        points,
        camera_transform,
        width=image.width,
        height=image.height,
        fov_deg=fov_deg,
    )
    # A black halo keeps the route visible over both bright roads and dark roofs.
    draw.line(pixels, fill=(0, 0, 0, 230), width=10, joint="curve")
    draw.line(pixels, fill=(255, 202, 40, 255), width=5, joint="curve")
    stride = max(len(pixels) // 8, 1)
    for index in range(stride, len(pixels), stride):
        x0, y0 = pixels[max(index - stride // 2, 0)]
        x1, y1 = pixels[index]
        angle = math.atan2(y1 - y0, x1 - x0)
        size = 10.0
        arrow = [
            (x1, y1),
            (x1 - size * math.cos(angle - 0.55), y1 - size * math.sin(angle - 0.55)),
            (x1 - size * math.cos(angle + 0.55), y1 - size * math.sin(angle + 0.55)),
        ]
        draw.polygon(arrow, fill=(255, 70, 40, 255))
    for pixel, label, color in (
        (pixels[0], "START", (30, 220, 80, 255)),
        (pixels[-1], "END", (230, 55, 55, 255)),
    ):
        x, y = pixel
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=color, outline=(0, 0, 0, 255), width=2)
        draw.text((x + 12, y - 7), label, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255), font=font)

    peaks = []
    for difficulty in ("nominal", "challenging", "boundary"):
        values = [float(item["speed_mps"]) for item in speed_profiles[difficulty]]
        peaks.append("{0}={1:g}m/s".format(difficulty, max(values)))
    lines = [
        str(scenario.route_template_id),
        "family={0}  split={1}".format(scenario.family, scenario.split),
        "length={0:.1f}m  net_turn={1:.1f}deg".format(
            float(route_report["length_m"]), float(route_report["net_turn_deg"])
        ),
        "semantic_turn={0}".format(
            _semantic_turn_direction(float(route_report["net_turn_deg"]))
        ),
        " | ".join(peaks),
    ]
    line_height = 15
    panel_height = 12 + line_height * len(lines)
    draw.rectangle((8, 8, image.width - 8, 8 + panel_height), fill=(0, 0, 0, 185))
    for line_index, line in enumerate(lines):
        draw.text((16, 14 + line_index * line_height), line, fill=(255, 255, 255, 255), font=font)
    return image


def _write_visual_index(entries: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    thumb_width, thumb_height = 320, 240
    columns = 3
    rows = int(math.ceil(len(entries) / float(columns)))
    sheet = Image.new("RGB", (columns * thumb_width, rows * (thumb_height + 34)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    cards = []
    for index, entry in enumerate(entries):
        path = output_dir / str(entry["filename"])
        with Image.open(path) as source:
            thumbnail = source.convert("RGB")
            thumbnail.thumbnail((thumb_width, thumb_height))
        x = (index % columns) * thumb_width
        y = (index // columns) * (thumb_height + 34)
        sheet.paste(thumbnail, (x + (thumb_width - thumbnail.width) // 2, y))
        draw.text((x + 6, y + thumb_height + 4), str(entry["route_template_id"]), fill="black", font=font)
        cards.append(
            '<figure><a href="{file}"><img src="{file}" loading="lazy"></a>'
            '<figcaption>{route}<br>{family} / {split}</figcaption></figure>'.format(
                file=html.escape(str(entry["filename"])),
                route=html.escape(str(entry["route_template_id"])),
                family=html.escape(str(entry["family"])),
                split=html.escape(str(entry["split"])),
            )
        )
    sheet.save(output_dir / "route_contact_sheet.png")
    page = """<!doctype html><meta charset=\"utf-8\"><title>Town03 route visual audit</title>
<style>body{{font-family:sans-serif;background:#161616;color:#eee}}main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}}figure{{margin:0;background:#282828;padding:10px}}img{{width:100%;height:auto}}figcaption{{padding-top:8px}}</style>
<h1>Town03 shared PPO route visual audit</h1><p>42 route geometries; each image lists all three speed difficulties.</p><main>{cards}</main>""".format(cards="\n".join(cards))
    (output_dir / "index.html").write_text(page, encoding="utf-8")


def capture_route_visual_audit(
    world: Any,
    bank_path: str | Path,
    report: Mapping[str, Any],
    *,
    output_dir: str | Path,
    image_size: int = 1024,
    fov_deg: float = 90.0,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Save one complete top-down audit image for every formal route geometry."""
    import carla

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    incomplete_path = output_dir / "VISUAL_AUDIT_INCOMPLETE.json"
    incomplete_path.write_text(
        json.dumps(
            {
                "status": "incomplete",
                "message": "Screenshot capture is running or the previous run failed; do not accept this directory yet.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for stale_name in ("visual_audit_manifest.json", "route_contact_sheet.png", "index.html"):
        stale_path = output_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()
    scenarios = load_scenario_bank(bank_path, require_complete_bank=True)
    by_route: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        bucket = by_route.setdefault(scenario.route_template_id, {})
        bucket[scenario.difficulty] = scenario
    report_by_route = {
        str(item["route_template_id"]): item for item in report.get("routes", [])
    }
    if len(by_route) != 42:
        raise ValueError("visual audit requires exactly 42 route geometries")

    settings = world.get_settings()
    restore_no_rendering = bool(settings.no_rendering_mode)
    if restore_no_rendering:
        settings.no_rendering_mode = False
        world.apply_settings(settings)
    entries = []
    try:
        for route_index, route_id in enumerate(sorted(by_route), start=1):
            variants = by_route[route_id]
            scenario = variants["nominal"]
            points = np.asarray(scenario.waypoints, dtype=np.float64)
            span_x = float(np.ptp(points[:, 0]))
            span_y = float(np.ptp(points[:, 1]))
            span = max(span_x, span_y, 20.0)
            altitude = max(35.0, 0.68 * span / math.tan(math.radians(float(fov_deg)) / 2.0))
            center_x = float((points[:, 0].min() + points[:, 0].max()) / 2.0)
            center_y = float((points[:, 1].min() + points[:, 1].max()) / 2.0)
            center_z = float(points[:, 2].max() + altitude)
            transform = carla.Transform(
                carla.Location(x=center_x, y=center_y, z=center_z),
                carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0),
            )
            image, actual_transform = _camera_image(
                world,
                transform,
                width=int(image_size),
                height=int(image_size),
                fov_deg=float(fov_deg),
                timeout_s=float(timeout_s),
            )
            speed_profiles = {
                difficulty: [
                    {"progress": float(item.progress), "speed_mps": float(item.speed_mps)}
                    for item in variants[difficulty].speed_profile
                ]
                for difficulty in ("nominal", "challenging", "boundary")
            }
            image = _annotate_route_image(
                image,
                scenario=scenario,
                route_report=report_by_route[route_id],
                camera_transform=actual_transform,
                fov_deg=float(fov_deg),
                speed_profiles=speed_profiles,
            )
            filename = "{0:02d}_{1}.png".format(route_index, route_id)
            image.save(output_dir / filename)
            entry = {
                "route_template_id": route_id,
                "family": scenario.family,
                "split": scenario.split,
                "filename": filename,
                "sha256": sha256_file(output_dir / filename),
                "image_size": [int(image_size), int(image_size)],
                "camera_altitude_m": altitude,
                "speed_profiles": speed_profiles,
            }
            entries.append(entry)
            print("Captured route screenshot {0}/42: {1}".format(route_index, route_id))
    finally:
        if restore_no_rendering:
            restored = world.get_settings()
            restored.no_rendering_mode = True
            world.apply_settings(restored)
    manifest = {
        "schema_version": 1,
        "route_count": len(entries),
        "scenario_record_count": len(scenarios),
        "route_bank_sha256": sha256_file(bank_path),
        "entries": entries,
    }
    manifest_path = output_dir / "visual_audit_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_visual_index(entries, output_dir)
    if incomplete_path.exists():
        incomplete_path.unlink()
    return {
        "visual_audit_dir": str(output_dir),
        "route_screenshot_count": len(entries),
        "visual_audit_manifest": str(manifest_path),
        "visual_audit_manifest_sha256": sha256_file(manifest_path),
        "visual_contact_sheet": str(output_dir / "route_contact_sheet.png"),
        "visual_index": str(output_dir / "index.html"),
    }


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    asset_dir = repo_root / "research" / "offline_critic_pretrain" / "assets" / "shared_ppo_v1"
    parser = argparse.ArgumentParser(description="Build the formal Town03 shared-PPO route bank")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--output", default=str(asset_dir / "town03_route_bank_v1.json"))
    parser.add_argument("--anchors-output", default=str(asset_dir / "town03_route_anchors_v1.json"))
    parser.add_argument("--report", default=str(repo_root / "artifacts" / "shared_ppo_v1" / "route_bank_report.json"))
    parser.add_argument("--visual-audit-dir", default=str(repo_root / "artifacts" / "shared_ppo_v1" / "route_visual_audit"))
    parser.add_argument("--skip-screenshots", action="store_true")
    parser.add_argument("--screenshot-size", type=int, default=1024)
    parser.add_argument("--screenshot-timeout-seconds", type=float, default=90.0)
    parser.add_argument("--max-pairs", type=int, default=6000)
    parser.add_argument("--discovery-seed", type=int, default=20260715)
    parser.add_argument("--draw-seconds", type=float, default=0.0)
    parser.add_argument("--inspection-wait-seconds", type=float, default=0.0)
    parser.add_argument("--map-ready-timeout-seconds", type=float, default=240.0)
    return parser.parse_args()


def connect_town03_world(
    carla_module: Any,
    *,
    host: str,
    port: int,
    rpc_timeout_s: float = 180.0,
    map_ready_timeout_s: float = 240.0,
) -> tuple[Any, Any]:
    """Reconnect until Town03 and its map object are fully queryable."""
    deadline = time.monotonic() + float(map_ready_timeout_s)
    last_error = None
    load_attempts = 0
    last_load_request_at = float("-inf")
    while time.monotonic() < deadline:
        try:
            probe = carla_module.Client(str(host), int(port))
            probe.set_timeout(30.0)
            candidate_world = probe.get_world()
            candidate_carla_map = candidate_world.get_map()
            candidate_map = str(candidate_carla_map.name).split("/")[-1]
            if candidate_map == "Town03":
                # A map name can become visible before its serialized topology
                # is ready. Probe the exact calls used by route discovery so a
                # half-loaded world is never returned to the builder.
                spawn_points = candidate_carla_map.get_spawn_points()
                topology = candidate_carla_map.get_topology()
                if not spawn_points or not topology:
                    raise RuntimeError(
                        "Town03 map object is present but spawn points/topology are not ready"
                    )
                print("Town03 is fully ready.")
                probe.set_timeout(float(rpc_timeout_s))
                return probe, candidate_world
            now = time.monotonic()
            if load_attempts == 0 or now - last_load_request_at >= 45.0:
                load_attempts += 1
                last_load_request_at = now
                print("Loading Town03 (current map: {0})...".format(candidate_map))
                try:
                    # Match the established training environment's map-load
                    # timeout while allowing this reconnect loop to retry.
                    probe.set_timeout(min(float(rpc_timeout_s), 60.0))
                    probe.load_world("Town03")
                except RuntimeError as exc:
                    # CARLA often continues loading after this initiating RPC
                    # times out, so reconnect rather than aborting.
                    last_error = exc
                    print("Town03 load RPC is still pending: {0}".format(exc))
            else:
                last_error = RuntimeError(
                    "CARLA returned map {0} while waiting for Town03 "
                    "(load attempts: {1})".format(candidate_map, load_attempts)
                )
        except RuntimeError as exc:
            last_error = exc
        time.sleep(5.0)
    raise TimeoutError(
        "Town03 did not become queryable within {0:.0f}s; last error: {1}".format(
            map_ready_timeout_s, last_error
        )
    )


def main() -> None:
    import carla

    args = parse_args()
    client, world = connect_town03_world(
        carla,
        host=args.host,
        port=int(args.port),
        rpc_timeout_s=180.0,
        map_ready_timeout_s=float(args.map_ready_timeout_seconds),
    )
    server_version = str(client.get_server_version())
    if not server_version.startswith(FORMAL_CARLA_VERSION):
        raise RuntimeError(
            f"formal route bank requires CARLA {FORMAL_CARLA_VERSION}, got {server_version}"
        )
    candidates = discover_candidates(
        world,
        max_pairs=args.max_pairs,
        discovery_seed=args.discovery_seed,
    )
    selected = select_route_geometries(candidates)
    records, report = build_bank_payload(selected)
    validate_route_records(records, report)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate_output = output.with_name(output.stem + ".candidate.json")
    candidate_output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        live_report = validate_live_bank(world, candidate_output, draw_seconds=args.draw_seconds)
        if args.skip_screenshots:
            visual_report = {"route_screenshot_count": 0, "visual_audit_skipped": True}
        else:
            visual_report = capture_route_visual_audit(
                world,
                candidate_output,
                report,
                output_dir=args.visual_audit_dir,
                image_size=int(args.screenshot_size),
                timeout_s=float(args.screenshot_timeout_seconds),
            )
    except Exception:
        if candidate_output.exists():
            candidate_output.unlink()
        raise
    candidate_output.replace(output)
    anchors = build_anchor_payload(records, report)
    anchors["route_bank_sha256"] = sha256_file(output)
    anchors_output = Path(args.anchors_output)
    anchors_output.parent.mkdir(parents=True, exist_ok=True)
    anchors_output.write_text(json.dumps(anchors, ensure_ascii=False, indent=2), encoding="utf-8")
    report.update(live_report)
    report.update(visual_report)
    report["carla_server_version"] = server_version
    report["route_bank"] = str(output.resolve())
    report["route_bank_sha256"] = sha256_file(output)
    report["route_anchors"] = str(anchors_output.resolve())
    report["route_anchors_sha256"] = sha256_file(anchors_output)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"route_bank": str(output.resolve()), **live_report, **visual_report}, ensure_ascii=False))
    if float(args.inspection_wait_seconds) > 0.0:
        print(
            "Keeping CARLA open for {0:.0f}s for visual route inspection...".format(
                float(args.inspection_wait_seconds)
            )
        )
        time.sleep(float(args.inspection_wait_seconds))


if __name__ == "__main__":
    main()
