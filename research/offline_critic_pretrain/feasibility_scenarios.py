"""Schema-v3 route templates for physics-only critic collection."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


TRAJECTORY_FAMILIES = (
    "left_turn",
    "right_turn",
    "sharp_merge",
    "turn_then_emergency_brake",
    "straight_accel_stop",
    "s_curve",
    "roundabout_entry_circulate_exit",
)
SPLITS = ("train", "validation", "test")
DIFFICULTIES = ("nominal", "challenging", "boundary")


@dataclass(frozen=True)
class SpeedKnot:
    progress: float
    speed_mps: float


@dataclass(frozen=True)
class FeasibilityScenario:
    route_template_id: str
    family: str
    split: str
    difficulty: str
    town: str
    waypoints: tuple[tuple[float, float, float, float], ...]
    speed_profile: tuple[SpeedKnot, ...]
    terminal_hold_s: float = 1.0

    def speed_at(self, progress: float) -> float:
        progress = float(np.clip(progress, 0.0, 1.0))
        xs = np.asarray([item.progress for item in self.speed_profile], dtype=np.float32)
        ys = np.asarray([item.speed_mps for item in self.speed_profile], dtype=np.float32)
        return float(np.interp(progress, xs, ys))


def build_reference_trajectory(
    scenario: FeasibilityScenario,
    *,
    physics_dt: float = 0.025,
    max_steps: int = 8000,
    terminal_snap_tolerance_m: float = 0.05,
) -> np.ndarray:
    """Build an ``[T,4]`` x/y/yaw/speed reference.

    A progress-indexed speed profile that approaches zero at progress 1.0
    otherwise never reaches the endpoint numerically.  The last five
    centimetres are therefore snapped to the declared endpoint and a genuine
    zero-speed terminal hold is appended.  Zero speed before the terminal
    tolerance remains invalid.
    """
    dt = float(physics_dt)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("physics_dt must be finite and positive")
    declared = np.asarray([item[:3] for item in scenario.waypoints], dtype=np.float64)
    segment_lengths = np.linalg.norm(np.diff(declared, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    route_length = float(cumulative[-1])
    if route_length <= 1e-4:
        raise ValueError(f"{scenario.route_template_id}: route template has zero length")

    progress = [0.0]
    speeds = [float(scenario.speed_at(0.0))]
    for _ in range(max(int(max_steps), 1)):
        current = float(progress[-1])
        if current >= 1.0:
            break
        remaining_m = (1.0 - current) * route_length
        speed = float(scenario.speed_at(current))
        if remaining_m <= float(terminal_snap_tolerance_m):
            progress.append(1.0)
            speeds.append(float(scenario.speed_at(1.0)))
            break
        if speed <= 1e-5:
            raise ValueError(
                f"{scenario.route_template_id}: speed profile reaches zero before route end"
            )
        next_progress = min(1.0, current + speed * dt / route_length)
        progress.append(next_progress)
        speeds.append(float(scenario.speed_at(next_progress)))
    if progress[-1] < 1.0:
        raise ValueError(f"{scenario.route_template_id}: route reference exceeds {max_steps} physics steps")

    query = np.asarray(progress, dtype=np.float64) * route_length
    sampled = np.stack(
        [np.interp(query, cumulative, declared[:, axis]) for axis in range(3)], axis=-1
    )
    moving_delta = np.diff(sampled[:, :2], axis=0)
    moving_yaw = np.arctan2(moving_delta[:, 1], moving_delta[:, 0])
    if moving_yaw.size == 0:
        raise ValueError(f"{scenario.route_template_id}: route reference has no motion")
    yaw = np.concatenate([moving_yaw, moving_yaw[-1:]])

    final_speed = float(scenario.speed_at(1.0))
    if final_speed <= 1e-5 and scenario.terminal_hold_s > 0.0:
        hold_steps = max(int(round(float(scenario.terminal_hold_s) / dt)), 1)
        sampled = np.concatenate(
            [sampled, np.repeat(sampled[-1:, :], hold_steps, axis=0)], axis=0
        )
        yaw = np.concatenate([yaw, np.repeat(yaw[-1:], hold_steps)], axis=0)
        speeds.extend([0.0] * hold_steps)

    return np.column_stack(
        [sampled[:, :2], yaw, np.asarray(speeds, dtype=np.float64)]
    ).astype(np.float32)


def _waypoint(raw: Sequence[Any], *, scenario_id: str) -> tuple[float, float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) not in {3, 4}:
        raise ValueError(f"{scenario_id}: every waypoint must be [x,y,z] or [x,y,z,yaw]")
    values = [float(value) for value in raw]
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{scenario_id}: waypoint values must be finite")
    if len(values) == 3:
        values.append(float("nan"))
    return tuple(values)  # type: ignore[return-value]


def parse_scenario(raw: Mapping[str, Any]) -> FeasibilityScenario:
    scenario_id = str(raw.get("route_template_id", "")).strip()
    if not scenario_id:
        raise ValueError("scenario is missing route_template_id")
    family = str(raw.get("family", "")).strip()
    split = str(raw.get("split", "")).strip()
    difficulty = str(raw.get("difficulty", "")).strip()
    if family not in TRAJECTORY_FAMILIES:
        raise ValueError(f"{scenario_id}: unsupported family {family!r}")
    if split not in SPLITS:
        raise ValueError(f"{scenario_id}: split must be one of {SPLITS}")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"{scenario_id}: difficulty must be one of {DIFFICULTIES}")
    raw_waypoints = raw.get("waypoints")
    if not isinstance(raw_waypoints, list) or len(raw_waypoints) < 3:
        raise ValueError(f"{scenario_id}: at least three explicit waypoints are required")
    waypoints = tuple(_waypoint(item, scenario_id=scenario_id) for item in raw_waypoints)
    raw_profile = raw.get("speed_profile")
    if not isinstance(raw_profile, list) or len(raw_profile) < 2:
        raise ValueError(f"{scenario_id}: speed_profile requires at least two knots")
    profile = tuple(
        SpeedKnot(float(item["progress"]), float(item["speed_mps"]))
        for item in raw_profile
    )
    progress = [item.progress for item in profile]
    speeds = [item.speed_mps for item in profile]
    if progress[0] != 0.0 or progress[-1] != 1.0:
        raise ValueError(f"{scenario_id}: speed_profile must start at 0 and end at 1")
    if any(b <= a for a, b in zip(progress, progress[1:])):
        raise ValueError(f"{scenario_id}: speed_profile progress must be strictly increasing")
    if not all(np.isfinite(value) and value >= 0.0 for value in speeds):
        raise ValueError(f"{scenario_id}: speed_profile speeds must be finite and non-negative")
    zero_before_terminal = [
        item.progress for item in profile[:-1] if item.speed_mps <= 1e-5
    ]
    if zero_before_terminal:
        raise ValueError(
            f"{scenario_id}: zero speed is only supported at the terminal speed knot"
        )
    terminal_hold_s = float(raw.get("terminal_hold_s", 1.0))
    if not np.isfinite(terminal_hold_s) or terminal_hold_s < 0.0:
        raise ValueError(f"{scenario_id}: terminal_hold_s must be finite and non-negative")
    peak_speed = max(speeds)
    if difficulty == "nominal" and not 2.5 <= peak_speed <= 6.0:
        raise ValueError(
            f"{scenario_id}: nominal peak speed must be within [2.5,6] m/s"
        )
    if difficulty == "challenging" and not 4.0 <= peak_speed <= 8.0:
        raise ValueError(
            f"{scenario_id}: challenging peak speed must be within [4,8] m/s"
        )
    if difficulty == "boundary" and peak_speed <= 0.0:
        raise ValueError(f"{scenario_id}: boundary demand must contain positive motion")
    return FeasibilityScenario(
        route_template_id=scenario_id,
        family=family,
        split=split,
        difficulty=difficulty,
        town=str(raw.get("town", "Town03")),
        waypoints=waypoints,
        speed_profile=profile,
        terminal_hold_s=terminal_hold_s,
    )


def load_scenario_bank(
    path: str | Path,
    *,
    require_complete_bank: bool = True,
) -> list[FeasibilityScenario]:
    source = Path(path).expanduser().resolve()
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("scenario bank must be a JSON array")
    scenarios = [parse_scenario(item) for item in raw]
    scenario_keys = [
        (item.route_template_id, item.difficulty) for item in scenarios
    ]
    if len(scenario_keys) != len(set(scenario_keys)):
        raise ValueError(
            "each route_template_id + difficulty pair must be unique"
        )
    for family, route_id in {
        (item.family, item.route_template_id) for item in scenarios
    }:
        route_splits = {
            item.split
            for item in scenarios
            if item.family == family and item.route_template_id == route_id
        }
        if len(route_splits) != 1:
            raise ValueError(f"route {route_id!r} cannot cross dataset splits")
    if require_complete_bank:
        for family in TRAJECTORY_FAMILIES:
            family_items = [item for item in scenarios if item.family == family]
            route_ids = {item.route_template_id for item in family_items}
            # A route may appear in all three difficulties, but the bank must
            # contain exactly six independent geometries per family.
            if len(route_ids) != 6:
                raise ValueError(f"family {family!r} must contain six route templates")
            split_routes = {
                split: {
                    item.route_template_id
                    for item in family_items
                    if item.split == split
                }
                for split in SPLITS
            }
            expected = {"train": 4, "validation": 1, "test": 1}
            if {key: len(value) for key, value in split_routes.items()} != expected:
                raise ValueError(
                    f"family {family!r} must use a 4/1/1 route split"
                )
            for route_id in route_ids:
                route_items = [
                    item for item in family_items
                    if item.route_template_id == route_id
                ]
                levels = {
                    item.difficulty
                    for item in route_items
                }
                if levels != set(DIFFICULTIES):
                    raise ValueError(
                        f"route {route_id!r} must define all three difficulty levels"
                    )
    return scenarios
