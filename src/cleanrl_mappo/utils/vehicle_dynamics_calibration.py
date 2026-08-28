from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence

import numpy as np

from cleanrl_mappo.core.vehicle_dynamics import VehicleDynamicsRecord


def _as_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _vector_payload(value: Any) -> Dict[str, float]:
    return {
        "x": float(_as_attr(value, "x", 0.0)),
        "y": float(_as_attr(value, "y", 0.0)),
        "z": float(_as_attr(value, "z", 0.0)),
    }


def _curve_payload(points: Any) -> List[Dict[str, float]]:
    payload: List[Dict[str, float]] = []
    for point in list(points or []):
        payload.append(
            {
                "x": float(_as_attr(point, "x", 0.0)),
                "y": float(_as_attr(point, "y", 0.0)),
            }
        )
    return payload


def _wheel_payload(wheel: Any) -> Dict[str, Any]:
    return {
        "position": _vector_payload(_as_attr(wheel, "position")),
        "max_steer_angle": float(_as_attr(wheel, "max_steer_angle", 0.0)),
        "radius": float(_as_attr(wheel, "radius", 0.0)),
    }


def physics_control_to_snapshot(
    *,
    vehicle_type: str,
    blueprint: str,
    physics_control: Any,
    provenance: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "vehicle_type": str(vehicle_type),
        "blueprint": str(blueprint),
        "provenance": dict(provenance),
        "physics_control": {
            "mass": float(_as_attr(physics_control, "mass", 0.0)),
            "drag_coefficient": float(_as_attr(physics_control, "drag_coefficient", 0.0)),
            "torque_curve": _curve_payload(_as_attr(physics_control, "torque_curve", [])),
            "steering_curve": _curve_payload(_as_attr(physics_control, "steering_curve", [])),
            "wheels": [_wheel_payload(wheel) for wheel in list(_as_attr(physics_control, "wheels", []))],
        },
    }


def _resolve_axle_coordinate_groups(snapshot: Mapping[str, Any]) -> tuple[str, list[float], list[float]]:
    wheels = list(snapshot["physics_control"]["wheels"])
    if len(wheels) < 4:
        raise ValueError("Vehicle physics snapshot must contain four wheel entries to compute wheelbase")

    candidates: list[tuple[float, float, int, str, list[float], list[float]]] = []
    for axis_priority, axis in enumerate(("x", "y")):
        positions = [float(wheel["position"][axis]) for wheel in wheels]
        positive = [value for value in positions if value > 1e-6]
        negative = [value for value in positions if value < -1e-6]
        if positive and negative:
            lower_group = sorted(negative)
            upper_group = sorted(positive)
        else:
            ordered = sorted(positions)
            midpoint = len(ordered) // 2
            lower_group = ordered[:midpoint]
            upper_group = ordered[midpoint:]
        if not lower_group or not upper_group:
            continue
        group_gap = abs(mean(upper_group) - mean(lower_group))
        if group_gap <= 1e-6:
            continue
        # Prefer axes where each axle cluster is tight relative to the axle-to-axle gap.
        lower_span = max(lower_group) - min(lower_group) if len(lower_group) > 1 else 0.0
        upper_span = max(upper_group) - min(upper_group) if len(upper_group) > 1 else 0.0
        cluster_span = max(lower_span, upper_span)
        candidates.append((group_gap, -cluster_span, -axis_priority, axis, lower_group, upper_group))

    if not candidates:
        raise ValueError(
            "Vehicle wheel positions did not expose two separable axle coordinate groups on either x or y axis"
        )
    _, _, _, axis, lower_group, upper_group = max(candidates)
    return axis, lower_group, upper_group


def wheelbase_from_snapshot(snapshot: Mapping[str, Any]) -> float:
    _, lower_group, upper_group = _resolve_axle_coordinate_groups(snapshot)
    # CARLA wheel locations are expressed in Unreal centimeters.
    lower_center = mean(lower_group) / 100.0
    upper_center = mean(upper_group) / 100.0
    wheelbase = abs(upper_center - lower_center)
    if wheelbase <= 0.0:
        raise ValueError(f"Computed non-positive wheelbase {wheelbase}")
    return float(wheelbase)


def delta_max_from_snapshot(snapshot: Mapping[str, Any]) -> float:
    wheels = list(snapshot["physics_control"]["wheels"])
    if len(wheels) < 1:
        raise ValueError("Vehicle physics snapshot must contain at least one wheel entry to compute delta_max")
    steered_wheels = [wheel for wheel in wheels if float(wheel["max_steer_angle"]) > 0.0]
    candidates = steered_wheels or wheels
    max_angle_deg = max(float(wheel["max_steer_angle"]) for wheel in candidates)
    if max_angle_deg <= 0.0:
        raise ValueError(f"Computed non-positive max steer angle {max_angle_deg}")
    return float(math.radians(max_angle_deg))


def _robust_percentile(values: Sequence[float], percentile: float) -> float:
    samples = np.asarray([float(value) for value in values if math.isfinite(float(value))], dtype=np.float32)
    if samples.size == 0:
        raise ValueError("Cannot compute percentile from an empty sample set")
    return float(np.percentile(samples, percentile))


def _sanitize_speed_trace(speed_trace_mps: Sequence[float]) -> np.ndarray:
    speeds = np.asarray([float(value) for value in speed_trace_mps], dtype=np.float32)
    if speeds.size == 0:
        return speeds
    speeds = np.where(np.isfinite(speeds), speeds, 0.0)
    return np.maximum(speeds, 0.0)


def _largest_true_run(mask: np.ndarray) -> slice:
    best_start = 0
    best_end = 0
    current_start: Optional[int] = None
    for index, value in enumerate(mask.tolist()):
        if bool(value):
            if current_start is None:
                current_start = index
            continue
        if current_start is not None and index - current_start > best_end - best_start:
            best_start = current_start
            best_end = index
        current_start = None
    if current_start is not None and mask.size - current_start > best_end - best_start:
        best_start = current_start
        best_end = int(mask.size)
    return slice(best_start, best_end)


def _count_true_runs(mask: np.ndarray) -> int:
    run_count = 0
    previous = False
    for value in mask.tolist():
        current = bool(value)
        if current and not previous:
            run_count += 1
        previous = current
    return int(run_count)


def _dominant_active_speed_segment(
    speed_trace_mps: Sequence[float],
    *,
    active_speed_threshold: float = 0.5,
) -> np.ndarray:
    speeds = _sanitize_speed_trace(speed_trace_mps)
    if speeds.size == 0:
        return speeds
    active_mask = speeds >= float(active_speed_threshold)
    if not np.any(active_mask):
        return speeds
    run = _largest_true_run(active_mask)
    segment = speeds[run]
    return segment if segment.size > 0 else speeds


def _speed_trace_to_accel(
    speed_trace_mps: Sequence[float],
    dt: float,
    *,
    diff_window_seconds: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    speeds = _sanitize_speed_trace(speed_trace_mps)
    if speeds.size < 2:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    window_steps = max(1, int(round(float(diff_window_seconds) / float(dt))))
    window_steps = min(window_steps, max(1, speeds.size - 1))
    accel = (speeds[window_steps:] - speeds[:-window_steps]) / float(window_steps * dt)
    reference_speeds = 0.5 * (speeds[window_steps:] + speeds[:-window_steps])
    return reference_speeds.astype(np.float32), accel.astype(np.float32)


def assess_longitudinal_trace_quality(
    speed_trace_mps: Sequence[float],
    dt: float,
    *,
    trace_kind: str,
    active_speed_threshold: float = 0.5,
) -> Dict[str, Any]:
    if trace_kind not in {"accel", "brake"}:
        raise ValueError(f"trace_kind must be 'accel' or 'brake', got {trace_kind!r}")

    raw_speeds = np.asarray([float(value) for value in speed_trace_mps], dtype=np.float32)
    sanitized_speeds = _sanitize_speed_trace(speed_trace_mps)
    active_motion_run_count = _count_true_runs(
        sanitized_speeds >= float(active_speed_threshold)
    )
    rejection_reasons: List[str] = []
    if raw_speeds.size < 2:
        rejection_reasons.append("trace_too_short")
    if raw_speeds.size and not bool(np.isfinite(raw_speeds).all()):
        rejection_reasons.append("nonfinite_samples")
    if active_motion_run_count > 1:
        rejection_reasons.append("split_active_motion")

    raw_fit_mps2: Optional[float] = None
    raw_fit_error: Optional[str] = None
    try:
        if trace_kind == "accel":
            raw_fit_mps2 = fit_a_max(speed_trace_mps, dt)
        else:
            raw_fit_mps2 = fit_brake_max(speed_trace_mps, dt)
    except ValueError as exc:
        raw_fit_error = str(exc)
        rejection_reasons.append(
            "no_positive_fit_window" if trace_kind == "accel" else "no_negative_fit_window"
        )

    return {
        "valid": not rejection_reasons,
        "rejection_reasons": list(dict.fromkeys(rejection_reasons)),
        "sample_count": int(raw_speeds.size),
        "active_motion_run_count": int(active_motion_run_count),
        "raw_fit_success": raw_fit_mps2 is not None,
        "raw_fit_mps2": float(raw_fit_mps2) if raw_fit_mps2 is not None else None,
        "raw_fit_error": raw_fit_error,
    }


def fit_a_max(
    speed_trace_mps: Sequence[float],
    dt: float,
    *,
    lower_speed: float = 0.0,
    upper_speed: float = 10.0,
    percentile: float = 95.0,
) -> float:
    dominant_speeds = _dominant_active_speed_segment(speed_trace_mps)
    speeds, accel = _speed_trace_to_accel(dominant_speeds, dt)
    if accel.size == 0:
        raise ValueError("Need at least two speed samples to fit a_max")
    mask = (speeds >= lower_speed) & (speeds <= upper_speed) & (accel > 0.0)
    return _robust_percentile(accel[mask], percentile)


def fit_brake_max(
    speed_trace_mps: Sequence[float],
    dt: float,
    *,
    lower_speed: float = 2.0,
    upper_speed: float = 10.0,
    percentile: float = 95.0,
) -> float:
    dominant_speeds = _dominant_active_speed_segment(speed_trace_mps)
    speeds, accel = _speed_trace_to_accel(dominant_speeds, dt)
    if accel.size == 0:
        raise ValueError("Need at least two speed samples to fit brake_max")
    mask = (speeds >= lower_speed) & (speeds <= upper_speed) & (accel < 0.0)
    return _robust_percentile(-accel[mask], percentile)


def fit_speed_max_operating(
    speed_trace_mps: Sequence[float],
    *,
    percentile: float = 90.0,
    legacy_cap: Optional[float] = None,
) -> tuple[float, float]:
    speeds = _dominant_active_speed_segment(speed_trace_mps)
    if speeds.size == 0:
        raise ValueError("Need at least one speed sample to fit speed_max_operating")
    physics_estimate = _robust_percentile(speeds, percentile)
    operating = physics_estimate if legacy_cap is None else min(float(legacy_cap), physics_estimate)
    return float(physics_estimate), float(operating)


def fit_launch_throttle_min(
    throttle_probes: Sequence[Mapping[str, Any]],
    *,
    low_speed_threshold: float,
    settle_fraction: float = 0.2,
) -> float:
    if low_speed_threshold <= 0.0:
        raise ValueError(f"low_speed_threshold must be positive, got {low_speed_threshold}")
    for probe in sorted(throttle_probes, key=lambda item: float(item["throttle"])):
        speeds = [float(value) for value in probe.get("speed_trace_mps", [])]
        if not speeds:
            continue
        settle_steps = max(1, int(len(speeds) * settle_fraction))
        if min(speeds[-settle_steps:]) >= low_speed_threshold:
            return float(probe["throttle"])
    raise ValueError("No throttle probe crossed the requested low-speed threshold")


def _sample_float(sample: Mapping[str, Any], key: str, default: float = float("nan")) -> float:
    try:
        value = float(sample.get(key, default))
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def _circle_fit_radius_m(samples: Sequence[Mapping[str, Any]]) -> Optional[float]:
    points = [
        (_sample_float(sample, "x_m"), _sample_float(sample, "y_m"))
        for sample in samples
    ]
    finite_points = np.asarray(
        [(x, y) for x, y in points if math.isfinite(x) and math.isfinite(y)],
        dtype=np.float64,
    )
    if finite_points.shape[0] < 3:
        return None
    path_span = np.ptp(finite_points, axis=0)
    if float(np.linalg.norm(path_span)) <= 0.25:
        return None

    x = finite_points[:, 0]
    y = finite_points[:, 1]
    design = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    target = x * x + y * y
    center_x, center_y, offset = np.linalg.lstsq(design, target, rcond=None)[0]
    radius_sq = float(offset + center_x * center_x + center_y * center_y)
    if not math.isfinite(radius_sq) or radius_sq <= 0.0:
        return None
    return float(math.sqrt(radius_sq))


def _lateral_yaw_rate_radps(sample: Mapping[str, Any]) -> float:
    return _sample_float(
        sample,
        "yaw_rate_radps",
        default=math.radians(_sample_float(sample, "yaw_rate_degps", default=0.0)),
    )


def _settled_lateral_samples(
    sample_list: Sequence[Mapping[str, Any]],
    settle_seconds: float,
) -> List[Mapping[str, Any]]:
    settled_samples = [
        sample
        for sample in sample_list
        if _sample_float(sample, "time_s", default=-1.0) >= float(settle_seconds)
    ]
    if not settled_samples:
        settled_samples = list(sample_list[max(len(sample_list) // 2, 0):])
    return settled_samples or list(sample_list)


def _summarize_lateral_motion(
    samples: Sequence[Mapping[str, Any]],
    *,
    min_turn_rate_radps: float,
) -> Dict[str, Any]:
    speed_mps = np.asarray([_sample_float(sample, "speed_mps") for sample in samples], dtype=np.float64)
    yaw_rate_radps = np.asarray([_lateral_yaw_rate_radps(sample) for sample in samples], dtype=np.float64)
    turn_mask = (
        np.isfinite(speed_mps)
        & np.isfinite(yaw_rate_radps)
        & (speed_mps >= 0.0)
        & (np.abs(yaw_rate_radps) >= float(min_turn_rate_radps))
    )
    radius_samples = speed_mps[turn_mask] / np.abs(yaw_rate_radps[turn_mask])
    finite_speed = speed_mps[np.isfinite(speed_mps)]
    finite_yaw_rate = yaw_rate_radps[np.isfinite(yaw_rate_radps)]
    mean_speed = float(np.mean(finite_speed)) if finite_speed.size else 0.0
    mean_abs_yaw_rate = float(np.mean(np.abs(finite_yaw_rate))) if finite_yaw_rate.size else 0.0
    return {
        "sample_count": int(len(samples)),
        "turning_sample_count": int(np.count_nonzero(turn_mask)),
        "steady_speed_mean_mps": mean_speed,
        "steady_speed_std_mps": float(np.std(finite_speed)) if finite_speed.size else 0.0,
        "steady_yaw_rate_mean_radps": float(np.mean(finite_yaw_rate)) if finite_yaw_rate.size else 0.0,
        "steady_yaw_rate_mean_degps": float(math.degrees(np.mean(finite_yaw_rate))) if finite_yaw_rate.size else 0.0,
        "steady_yaw_rate_abs_mean_radps": mean_abs_yaw_rate,
        "steady_yaw_rate_abs_median_radps": (
            float(np.median(np.abs(yaw_rate_radps[turn_mask])))
            if np.any(turn_mask)
            else 0.0
        ),
        "turn_radius_from_yaw_rate_m": float(np.median(radius_samples)) if radius_samples.size else None,
        "turn_radius_circle_fit_m": _circle_fit_radius_m(samples),
        "steady_curvature_abs_1pm": (
            float(mean_abs_yaw_rate / mean_speed)
            if mean_speed > 1e-6
            else None
        ),
        "steady_lateral_accel_mps2": float(mean_speed * mean_abs_yaw_rate),
    }


def summarize_lateral_probe(
    samples: Sequence[Mapping[str, Any]],
    *,
    settle_seconds: float,
    min_turn_rate_radps: float = 1e-3,
) -> Dict[str, Any]:
    if not samples:
        raise ValueError("Need at least one lateral probe sample")

    sample_list = [dict(sample) for sample in samples]
    settled_samples = _settled_lateral_samples(sample_list, settle_seconds)
    motion_summary = _summarize_lateral_motion(
        settled_samples,
        min_turn_rate_radps=float(min_turn_rate_radps),
    )
    steady_yaw_rate_abs_radps = float(motion_summary["steady_yaw_rate_abs_median_radps"])
    response_time_s: Optional[float] = None
    if steady_yaw_rate_abs_radps >= float(min_turn_rate_radps):
        threshold = 0.9 * steady_yaw_rate_abs_radps
        response_samples = [
            sample
            for sample in sample_list
            if abs(_lateral_yaw_rate_radps(sample)) >= threshold
        ]
        if response_samples:
            first_time = _sample_float(sample_list[0], "time_s", default=0.0)
            response_time_s = max(_sample_float(response_samples[0], "time_s", default=first_time) - first_time, 0.0)

    on_driving_lane = [
        bool(sample["on_driving_lane"])
        for sample in sample_list
        if "on_driving_lane" in sample and sample["on_driving_lane"] is not None
    ]
    lane_center_offsets = [
        abs(_sample_float(sample, "lane_center_offset_m"))
        for sample in sample_list
        if math.isfinite(_sample_float(sample, "lane_center_offset_m"))
    ]
    first_offroad_time_s = next(
        (
            _sample_float(sample, "time_s")
            for sample in sample_list
            if sample.get("on_driving_lane") is False
        ),
        None,
    )
    pre_offroad_samples = [
        sample
        for sample in settled_samples
        if first_offroad_time_s is None
        or _sample_float(sample, "time_s", default=float("inf")) < float(first_offroad_time_s)
    ]
    pre_offroad_summary = _summarize_lateral_motion(
        pre_offroad_samples,
        min_turn_rate_radps=float(min_turn_rate_radps),
    )
    offroad_seen = bool(on_driving_lane and not all(on_driving_lane))
    fit_rejection_reasons: List[str] = []
    if not on_driving_lane:
        fit_rejection_reasons.append("missing_driving_lane_samples")
    if offroad_seen:
        fit_rejection_reasons.append("offroad_seen")
    if int(pre_offroad_summary["turning_sample_count"]) < 3:
        fit_rejection_reasons.append("insufficient_settled_turning_samples")
    return {
        "sample_count": int(len(sample_list)),
        "settled_sample_count": int(len(settled_samples)),
        "settle_seconds": float(settle_seconds),
        "steady_speed_mean_mps": float(motion_summary["steady_speed_mean_mps"]),
        "steady_speed_std_mps": float(motion_summary["steady_speed_std_mps"]),
        "steady_yaw_rate_mean_radps": float(motion_summary["steady_yaw_rate_mean_radps"]),
        "steady_yaw_rate_mean_degps": float(motion_summary["steady_yaw_rate_mean_degps"]),
        "steady_yaw_rate_abs_mean_radps": float(motion_summary["steady_yaw_rate_abs_mean_radps"]),
        "settled_turning_sample_count": int(motion_summary["turning_sample_count"]),
        "peak_yaw_rate_abs_radps": float(
            max(
                abs(_lateral_yaw_rate_radps(sample))
                for sample in sample_list
            )
        ),
        "yaw_rate_response_time_90_s": response_time_s,
        "turn_radius_from_yaw_rate_m": motion_summary["turn_radius_from_yaw_rate_m"],
        "turn_radius_circle_fit_m": motion_summary["turn_radius_circle_fit_m"],
        "steady_curvature_abs_1pm": motion_summary["steady_curvature_abs_1pm"],
        "steady_lateral_accel_mps2": float(motion_summary["steady_lateral_accel_mps2"]),
        "on_driving_lane_fraction": (
            float(sum(1 for value in on_driving_lane if value) / len(on_driving_lane))
            if on_driving_lane
            else None
        ),
        "offroad_seen": offroad_seen,
        "first_offroad_time_s": first_offroad_time_s,
        "max_lane_center_offset_m": max(lane_center_offsets) if lane_center_offsets else None,
        "pre_offroad_summary": pre_offroad_summary,
        "valid_for_fit": not fit_rejection_reasons,
        "fit_rejection_reasons": fit_rejection_reasons,
    }


def summarize_lateral_probe_suite(
    probes: Sequence[Mapping[str, Any]],
    *,
    low_speed_target_cap_mps: float,
    min_driving_lane_fraction: float = 0.95,
) -> Dict[str, Any]:
    if low_speed_target_cap_mps <= 0.0:
        raise ValueError(f"low_speed_target_cap_mps must be positive, got {low_speed_target_cap_mps}")

    probe_summaries = [
        {
            "mode": str(probe.get("mode", "")),
            "steer": float(probe.get("steer", 0.0)),
            "throttle": probe.get("throttle"),
            "target_speed_mps": probe.get("target_speed_mps"),
            "summary": dict(probe.get("summary", {})),
        }
        for probe in probes
    ]
    followable_by_target_speed: Dict[str, Optional[float]] = {}
    selected_probe: Optional[Dict[str, Any]] = None
    target_speed_values = sorted(
        {
            float(probe["target_speed_mps"])
            for probe in probe_summaries
            if probe["mode"] == "target_speed"
            and probe["target_speed_mps"] is not None
            and float(probe["target_speed_mps"]) <= float(low_speed_target_cap_mps)
        }
    )
    for target_speed in target_speed_values:
        followable = []
        for probe in probe_summaries:
            summary = probe["summary"]
            lane_fraction = summary.get("on_driving_lane_fraction")
            if probe["mode"] != "target_speed" or probe["target_speed_mps"] is None:
                continue
            if float(probe["target_speed_mps"]) != float(target_speed):
                continue
            if lane_fraction is None or float(lane_fraction) < float(min_driving_lane_fraction):
                continue
            if bool(summary.get("offroad_seen", False)):
                continue
            followable.append(probe)
        key = "{0:g}".format(target_speed)
        if not followable:
            followable_by_target_speed[key] = None
            continue
        selected = max(followable, key=lambda probe: abs(float(probe["steer"])))
        followable_by_target_speed[key] = float(selected["steer"])
        if selected_probe is None or abs(float(selected["steer"])) > abs(float(selected_probe["steer"])):
            selected_probe = selected

    return {
        "probe_count": int(len(probe_summaries)),
        "low_speed_target_cap_mps": float(low_speed_target_cap_mps),
        "min_driving_lane_fraction": float(min_driving_lane_fraction),
        "low_speed_max_followable_steer": (
            {
                "steer": float(selected_probe["steer"]),
                "target_speed_mps": float(selected_probe["target_speed_mps"]),
            }
            if selected_probe is not None
            else None
        ),
        "low_speed_max_followable_steer_by_target_speed_mps": followable_by_target_speed,
    }


def _adopt_wheelbase(
    measured: float,
    legacy: float,
    fit_summary: MutableMapping[str, Any],
    *,
    min_ratio: float = 0.8,
    max_ratio: float = 1.25,
) -> float:
    if not math.isfinite(measured) or measured <= 0.0:
        fit_summary["wheelbase_source"] = "legacy_fallback"
        fit_summary["wheelbase_warning"] = f"measured wheelbase was non-positive or non-finite: {measured}"
        return float(legacy)
    lower = float(legacy) * float(min_ratio)
    upper = float(legacy) * float(max_ratio)
    if measured < lower or measured > upper:
        fit_summary["wheelbase_source"] = "legacy_guardrail"
        fit_summary["wheelbase_warning"] = (
            "measured CARLA wheelbase {0:.6g} m exceeded adoption guardrails "
            "[{1:.6g}, {2:.6g}] m; using legacy effective bicycle-model wheelbase {3:.6g} m"
        ).format(float(measured), float(lower), float(upper), float(legacy))
        fit_summary["wheelbase_clip_bounds"] = {"min": float(lower), "max": float(upper)}
        return float(legacy)
    fit_summary["wheelbase_source"] = "snapshot"
    return float(measured)


def _adopt_delta_max(
    measured: float,
    legacy: float,
    fit_summary: MutableMapping[str, Any],
    *,
    max_abs_rad: float = 0.85,
    max_ratio: float = 1.35,
) -> float:
    if not math.isfinite(measured) or measured <= 0.0:
        fit_summary["delta_max_source"] = "legacy_fallback"
        fit_summary["delta_max_warning"] = f"measured delta_max was non-positive or non-finite: {measured}"
        return float(legacy)
    if measured > max_abs_rad or measured > float(legacy) * max_ratio:
        fit_summary["delta_max_source"] = "legacy_guardrail"
        fit_summary["delta_max_warning"] = (
            "measured CARLA wheel steer angle {0:.6g} rad exceeded adoption guardrails; "
            "using legacy effective bicycle-model delta_max {1:.6g} rad"
        ).format(float(measured), float(legacy))
        return float(legacy)
    fit_summary["delta_max_source"] = "snapshot"
    return float(measured)


def _clip_positive_fit(
    *,
    name: str,
    measured: float,
    legacy: float,
    fit_summary: MutableMapping[str, Any],
    min_ratio: float,
    max_ratio: float,
) -> float:
    if not math.isfinite(measured) or measured <= 0.0:
        fit_summary[f"{name}_source"] = "legacy_fallback"
        fit_summary[f"{name}_warning"] = f"measured {name} was non-positive or non-finite: {measured}"
        return float(legacy)
    lower = float(legacy) * float(min_ratio)
    upper = float(legacy) * float(max_ratio)
    adopted = float(np.clip(float(measured), lower, upper))
    if adopted != float(measured):
        fit_summary[f"{name}_source"] = "measured_clipped"
        fit_summary[f"{name}_clip_bounds"] = {"min": float(lower), "max": float(upper)}
    else:
        fit_summary[f"{name}_source"] = "measured"
    return adopted


def _json_optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def summarize_longitudinal_trace_repeats(
    speed_traces_mps: Sequence[Sequence[float]],
    dt: float,
    *,
    trace_kind: str,
) -> Dict[str, Any]:
    traces = [list(trace) for trace in speed_traces_mps]
    repeat_qualities = [
        assess_longitudinal_trace_quality(trace, dt, trace_kind=trace_kind)
        for trace in traces
    ]
    valid_fit_values = [
        float(quality["raw_fit_mps2"])
        for quality in repeat_qualities
        if bool(quality["valid"]) and _json_optional_float(quality.get("raw_fit_mps2")) is not None
    ]
    repeat_count = len(repeat_qualities)
    min_valid_repeats = 1 if repeat_count <= 1 else max(2, int(math.ceil(repeat_count / 2.0)))
    quality_reasons: List[str] = []
    for quality in repeat_qualities:
        for reason in list(quality.get("rejection_reasons", [])):
            if reason not in quality_reasons:
                quality_reasons.append(str(reason))
    valid = len(valid_fit_values) >= min_valid_repeats
    rejection_reasons = [] if valid else list(quality_reasons)
    if not valid and "insufficient_valid_repeats" not in rejection_reasons:
        rejection_reasons.append("insufficient_valid_repeats")

    raw_fit_mps2 = float(np.median(valid_fit_values)) if valid_fit_values else None
    return {
        "valid": bool(valid),
        "rejection_reasons": rejection_reasons,
        "repeat_count": int(repeat_count),
        "min_valid_repeats": int(min_valid_repeats),
        "valid_repeat_count": int(len(valid_fit_values)),
        "raw_fit_success": bool(valid_fit_values),
        "raw_fit_mps2": raw_fit_mps2,
        "raw_fit_values_mps2": [float(value) for value in valid_fit_values],
        "raw_fit_min_mps2": min(valid_fit_values) if valid_fit_values else None,
        "raw_fit_max_mps2": max(valid_fit_values) if valid_fit_values else None,
        "repeats": repeat_qualities,
    }


def summarize_brake_trace_repeats(
    brake_speed_traces_mps: Sequence[Sequence[float]],
    dt: float,
) -> Dict[str, Any]:
    return summarize_longitudinal_trace_repeats(
        brake_speed_traces_mps, dt, trace_kind="brake"
    )


def summarize_steer_rate_repeats(
    angle_traces_rad: Sequence[Sequence[float]],
    dt: float,
) -> Dict[str, Any]:
    repeat_values = []
    repeats = []
    for trace in angle_traces_rad:
        values = np.asarray(list(trace), dtype=np.float64)
        derivatives = np.abs(np.diff(values)) / max(float(dt), 1e-9)
        finite = derivatives[np.isfinite(derivatives)]
        value = float(np.percentile(finite, 95.0)) if finite.size else None
        valid = value is not None and math.isfinite(value) and value > 0.0
        if valid:
            repeat_values.append(float(value))
        repeats.append(
            {
                "valid": bool(valid),
                "sample_count": int(values.size),
                "delta_dot_p95_radps": value,
            }
        )
    minimum = 1 if len(repeats) <= 1 else max(2, int(math.ceil(len(repeats) / 2.0)))
    valid = len(repeat_values) >= minimum
    mean_value = float(np.mean(repeat_values)) if repeat_values else float("nan")
    cv = (
        float(np.std(repeat_values, ddof=0) / mean_value)
        if repeat_values and abs(mean_value) > 1e-12
        else float("inf")
    )
    return {
        "valid": bool(valid),
        "repeat_count": len(repeats),
        "valid_repeat_count": len(repeat_values),
        "delta_dot_max_radps": float(np.median(repeat_values)) if repeat_values else None,
        "raw_values_radps": repeat_values,
        "coefficient_of_variation": cv,
        "repeats": repeats,
    }


def build_calibrated_vehicle_entry(
    *,
    vehicle_type: str,
    blueprint: str,
    raw_snapshot: Mapping[str, Any],
    accel_speed_trace_mps: Sequence[float],
    brake_speed_trace_mps: Sequence[float],
    launch_throttle_probes: Sequence[Mapping[str, Any]],
    legacy_reference: VehicleDynamicsRecord,
    dt: float,
    low_speed_threshold: float,
    brake_speed_traces_mps: Optional[Sequence[Sequence[float]]] = None,
    accel_speed_traces_mps: Optional[Sequence[Sequence[float]]] = None,
    steer_rate_summary: Optional[Mapping[str, Any]] = None,
    strict_physics: bool = False,
) -> Dict[str, Any]:
    accel_traces = [list(trace) for trace in list(accel_speed_traces_mps or [])]
    if not accel_traces:
        accel_traces = [list(accel_speed_trace_mps)]
    brake_traces = [list(trace) for trace in list(brake_speed_traces_mps or [])]
    if not brake_traces:
        brake_traces = [list(brake_speed_trace_mps)]
    fit_summary: Dict[str, Any] = {
        "dt": float(dt),
        "low_speed_threshold": float(low_speed_threshold),
        "accel_probe_steps": int(len(accel_speed_trace_mps)),
        "brake_probe_steps": int(len(brake_speed_trace_mps)),
        "brake_probe_count": int(len(brake_traces)),
        "launch_probe_count": int(len(launch_throttle_probes)),
    }
    try:
        measured_wheelbase = wheelbase_from_snapshot(raw_snapshot)
    except ValueError as exc:
        measured_wheelbase = float("nan")
        fit_summary["wheelbase_warning"] = str(exc)
    if strict_physics:
        if not math.isfinite(measured_wheelbase) or measured_wheelbase <= 0.0:
            raise ValueError(f"{blueprint}: formal wheelbase measurement is invalid")
        wheelbase = float(measured_wheelbase)
        fit_summary["wheelbase_source"] = "physics_snapshot"
    else:
        wheelbase = _adopt_wheelbase(
            measured_wheelbase,
            float(legacy_reference.wheelbase),
            fit_summary,
        )
    try:
        measured_delta_max = delta_max_from_snapshot(raw_snapshot)
    except ValueError as exc:
        measured_delta_max = float("nan")
        fit_summary["delta_max_warning"] = str(exc)
    if strict_physics:
        if not math.isfinite(measured_delta_max) or measured_delta_max <= 0.0:
            raise ValueError(f"{blueprint}: formal delta_max measurement is invalid")
        delta_max = float(measured_delta_max)
        fit_summary["delta_max_source"] = "physics_snapshot"
    else:
        delta_max = _adopt_delta_max(
            measured_delta_max,
            float(legacy_reference.delta_max),
            fit_summary,
        )
    accel_quality = summarize_longitudinal_trace_repeats(
        accel_traces, dt, trace_kind="accel"
    )
    brake_quality = summarize_brake_trace_repeats(brake_traces, dt)
    fit_summary["trace_quality"] = {
        "accel": accel_quality,
        "brake": brake_quality,
    }
    measured_a_max = _json_optional_float(accel_quality["raw_fit_mps2"])
    measured_brake_max = _json_optional_float(brake_quality["raw_fit_mps2"])
    if bool(accel_quality["valid"]) and measured_a_max is not None:
        if strict_physics:
            a_max = float(measured_a_max)
            fit_summary["a_max_source"] = "measured_repeat_median"
        else:
            a_max = _clip_positive_fit(
                name="a_max",
                measured=measured_a_max,
                legacy=float(legacy_reference.a_max),
                fit_summary=fit_summary,
                min_ratio=0.5,
                max_ratio=2.0,
            )
    else:
        if strict_physics:
            raise ValueError(f"{blueprint}: formal acceleration probe is invalid")
        a_max = float(legacy_reference.a_max)
        fit_summary["a_max_source"] = "legacy_invalid_trace"
    if bool(brake_quality["valid"]) and measured_brake_max is not None:
        if strict_physics:
            brake_max = float(measured_brake_max)
            fit_summary["brake_max_source"] = "measured_repeat_median"
        else:
            brake_max = _clip_positive_fit(
                name="brake_max",
                measured=measured_brake_max,
                legacy=float(legacy_reference.brake_max),
                fit_summary=fit_summary,
                min_ratio=0.5,
                max_ratio=1.5,
            )
        if int(brake_quality["repeat_count"]) > 1:
            if fit_summary["brake_max_source"] == "measured_clipped":
                fit_summary["brake_max_source"] = "measured_repeat_median_clipped"
            elif fit_summary["brake_max_source"] == "measured":
                fit_summary["brake_max_source"] = "measured_repeat_median"
    else:
        if strict_physics:
            raise ValueError(f"{blueprint}: formal braking probe is invalid")
        brake_max = float(legacy_reference.brake_max)
        fit_summary["brake_max_source"] = "legacy_invalid_trace"
    speed_fits = []
    speed_fit_errors = []
    for repeat_index, speed_trace in enumerate(accel_traces):
        try:
            physics_estimate, operating_estimate = fit_speed_max_operating(
                speed_trace,
                legacy_cap=legacy_reference.speed_max,
            )
            speed_fits.append((float(physics_estimate), float(operating_estimate)))
        except ValueError as exc:
            speed_fit_errors.append({"repeat_index": repeat_index, "message": str(exc)})
    if speed_fits:
        measured_speed_max_physics_estimate = float(
            np.median([item[0] for item in speed_fits])
        )
        measured_speed_max_operating = float(
            np.median([item[1] for item in speed_fits])
        )
    else:
        measured_speed_max_physics_estimate = None
        measured_speed_max_operating = None
    fit_summary["speed_max_repeat_fits"] = [
        {
            "physics_estimate_mps": item[0],
            "operating_estimate_mps": item[1],
        }
        for item in speed_fits
    ]
    if speed_fit_errors:
        fit_summary["speed_max_repeat_errors"] = speed_fit_errors
    if bool(accel_quality["valid"]) and measured_speed_max_operating is not None:
        speed_max_physics_estimate = float(measured_speed_max_physics_estimate)
        speed_max_operating = float(measured_speed_max_operating)
        fit_summary["speed_max_operating_source"] = "measured"
    else:
        if strict_physics:
            raise ValueError(f"{blueprint}: formal operating-speed probe is invalid")
        speed_max_physics_estimate = float(legacy_reference.speed_max)
        speed_max_operating = float(legacy_reference.speed_max)
        fit_summary["speed_max_operating_source"] = "legacy_invalid_trace"
    launch_throttle_min = fit_launch_throttle_min(
        launch_throttle_probes,
        low_speed_threshold=low_speed_threshold,
    )
    steer_summary = dict(steer_rate_summary or {})
    delta_dot_max = steer_summary.get("delta_dot_max_radps")
    if strict_physics and (
        not bool(steer_summary.get("valid", False))
        or delta_dot_max is None
        or not math.isfinite(float(delta_dot_max))
        or float(delta_dot_max) <= 0.0
    ):
        raise ValueError(f"{blueprint}: formal steering-rate probe is invalid")
    result = {
        "vehicle_type": str(vehicle_type),
        "blueprint": str(blueprint),
        "measured_raw": {
            "wheelbase": float(measured_wheelbase if math.isfinite(measured_wheelbase) else wheelbase),
            "delta_max": float(measured_delta_max),
            "a_max": measured_a_max,
            "brake_max": measured_brake_max,
            "brake_max_repeats": list(brake_quality["raw_fit_values_mps2"]),
            "speed_max_physics_estimate": _json_optional_float(measured_speed_max_physics_estimate),
            "speed_max_operating": _json_optional_float(measured_speed_max_operating),
            "launch_throttle_min": float(launch_throttle_min),
        },
        "physical": {
            "wheelbase": float(wheelbase),
            "delta_max": float(delta_max),
            "a_max": float(a_max),
            "brake_max": float(brake_max),
            "speed_max_operating": float(speed_max_operating),
            "speed_max_physics_estimate": float(speed_max_physics_estimate),
            "launch_throttle_min": float(launch_throttle_min),
        },
        "control_heuristics": {
            "speed_gain": float(legacy_reference.speed_gain),
            "target_gain": float(legacy_reference.target_gain),
            "lookahead_base": float(legacy_reference.lookahead_base),
            "lookahead_gain": float(legacy_reference.lookahead_gain),
        },
        "fit_summary": fit_summary,
    }
    if delta_dot_max is not None:
        result["measured_raw"]["delta_dot_max"] = float(delta_dot_max)
        result["physical"]["delta_dot_max"] = float(delta_dot_max)
        result["fit_summary"]["delta_dot_max_source"] = "measured_wheel_angle_step_response"
        result["fit_summary"]["steer_rate"] = steer_summary
    return result


def build_comparison_report(
    *,
    legacy_records: Mapping[str, VehicleDynamicsRecord],
    calibrated_manifest: Mapping[str, Any],
) -> Dict[str, Any]:
    report: Dict[str, Any] = {"vehicles": {}}
    for blueprint, entry in dict(calibrated_manifest.get("vehicles", {})).items():
        vehicle_type = str(entry.get("vehicle_type", ""))
        reference_vehicle_type = str(entry.get("reference_vehicle_type", vehicle_type))
        legacy = legacy_records[reference_vehicle_type]
        physical = entry["physical"]
        measured_raw = dict(entry.get("measured_raw", {}))
        fit_summary = dict(entry.get("fit_summary", {}))
        trace_quality = dict(fit_summary.get("trace_quality", {}))
        report["vehicles"][blueprint] = {
            "vehicle_type": vehicle_type,
            "reference_vehicle_type": reference_vehicle_type,
            "legacy": {
                "wheelbase": float(legacy.wheelbase),
                "delta_max": float(legacy.delta_max),
                "a_max": float(legacy.a_max),
                "brake_max": float(legacy.brake_max),
                "speed_max": float(legacy.speed_max),
                "launch_throttle_min": float(legacy.launch_throttle_min),
            },
            "calibrated": {
                "wheelbase": float(physical["wheelbase"]),
                "delta_max": float(physical["delta_max"]),
                "a_max": float(physical["a_max"]),
                "brake_max": float(physical["brake_max"]),
                "speed_max_operating": float(physical["speed_max_operating"]),
                "launch_throttle_min": float(physical["launch_throttle_min"]),
            },
            "measured_raw": {
                "a_max": measured_raw.get("a_max"),
                "brake_max": measured_raw.get("brake_max"),
                "brake_max_repeats": list(measured_raw.get("brake_max_repeats", [])),
                "speed_max_physics_estimate": measured_raw.get("speed_max_physics_estimate"),
                "speed_max_operating": measured_raw.get("speed_max_operating"),
            },
            "adoption": {
                "a_max_source": fit_summary.get("a_max_source"),
                "brake_max_source": fit_summary.get("brake_max_source"),
                "speed_max_operating_source": fit_summary.get("speed_max_operating_source"),
            },
            "trace_quality": {
                "accel": {
                    "valid": bool(dict(trace_quality.get("accel", {})).get("valid", False)),
                    "rejection_reasons": list(
                        dict(trace_quality.get("accel", {})).get("rejection_reasons", [])
                    ),
                },
                "brake": {
                    "valid": bool(dict(trace_quality.get("brake", {})).get("valid", False)),
                    "rejection_reasons": list(
                        dict(trace_quality.get("brake", {})).get("rejection_reasons", [])
                    ),
                    "repeat_count": int(dict(trace_quality.get("brake", {})).get("repeat_count", 0)),
                    "valid_repeat_count": int(
                        dict(trace_quality.get("brake", {})).get("valid_repeat_count", 0)
                    ),
                    "min_valid_repeats": int(
                        dict(trace_quality.get("brake", {})).get("min_valid_repeats", 0)
                    ),
                },
            },
        }
    return report


def write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
