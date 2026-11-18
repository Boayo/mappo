"""Simulator-independent definitions for the trajectory-selection ablation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

SCORE_KEYS = (
    "router_goal_progress_weight", "router_heading_alignment_weight",
    "router_launch_turn_penalty_weight", "router_anchor_deviation_penalty_weight",
    "route_center_deviation_penalty_weight",
)
IDENTITY_KEYS = {"run_name", "log_dir", "resume", "router_selection_mode"}


def validate_joint_selection_config(saved, *, center=False):
    """Joint-scoring study; retain all non-selection settings in paired checks."""
    from .module_ablation import validate_reference
    reference = dict(saved)
    if center:
        if reference.get('router_selection_mode') != 'center_candidate':
            raise ValueError('Center checkpoint must explicitly select center_candidate')
        reference['router_selection_mode'] = 'sample_train_argmax_eval'
    validate_reference(reference)


def validate_pure_config(saved, *, center=False):
    expected = {
        "offline_critic_mode": "shared_ppo", "route_candidate_in_loop": True,
        "route_score_gate_enabled": False, "route_feasibility_filter_enabled": False,
    }
    problems = [f"{k}: expected {v!r}, got {saved.get(k)!r}"
                for k, v in expected.items() if saved.get(k) != v]
    for key in SCORE_KEYS:
        value = saved.get(key)
        if value is None or not math.isfinite(float(value)) or float(value) != 0.0:
            problems.append(f"{key} must be explicitly zero, got {value!r}")
    mode = saved.get("router_selection_mode")
    if center and mode != "center_candidate":
        problems.append("B checkpoint must have router_selection_mode='center_candidate'")
    if not center and mode == "center_candidate":
        problems.append("A checkpoint must use value selection, not center_candidate")
    for key in ("seed", "total_timesteps", "fixed_delta_seconds", "num_candidates"):
        if key not in saved:
            problems.append(f"missing {key}")
    if "num_candidates" in saved and int(saved["num_candidates"]) % 2 != 1:
        problems.append("Ablation requires an odd candidate count with an explicit middle candidate")
    if problems:
        raise ValueError("Ablation configuration mismatch:\n" + "\n".join(problems))


def config_differences(a, b):
    """Only selection mode and output/resume identity may differ."""
    return {k: {"A": a.get(k), "B": b.get(k)} for k in sorted(set(a) | set(b))
            if k not in IDENTITY_KEYS and a.get(k) != b.get(k)}


def mean_or_none(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(values) / len(values) if values else None


def weighted_quantile(values, weights, q=0.95):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    if not len(values):
        return None
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    # Inverse time-weighted empirical CDF; no interpolated sample-count P95.
    idx = np.searchsorted(np.cumsum(weights), q * weights.sum(), side="left")
    return float(values[min(idx, len(values) - 1)])


def interpolate_candidate(initial_xy, waypoints_xy, dt, elapsed):
    """Waypoint 0 is at dt, not at time zero. Never extrapolate the horizon."""
    points = np.vstack([np.asarray(initial_xy, float), np.asarray(waypoints_xy, float)])
    if dt <= 0 or elapsed < -1e-9 or elapsed > (len(points) - 1) * dt + 1e-7:
        raise ValueError("Execution timestamp outside candidate prediction horizon")
    times = np.arange(len(points), dtype=float) * dt
    return [float(np.interp(elapsed, times, points[:, axis])) for axis in range(2)]


def summarize_agent(rows):
    valid = [r for r in rows if r["tracking_valid"]]
    errors = [r["tracking_error_m"] for r in valid]
    weights = [r["interval_s"] for r in valid]
    duration = sum(weights)
    decisions = [r for r in rows if r["decision_valid"]]
    switched = [r for r in decisions if r["selected_index"] != r["center_index"]]
    return {
        "mean_tracking_error_m": (sum(e * w for e, w in zip(errors, weights)) / duration
                                  if duration > 0 else None),
        "tracking_p95_m": weighted_quantile(errors, weights),
        "valid_tracking_duration_s": duration, "valid_tracking_samples": len(valid),
        "effective_decisions": len(decisions),
        "noncenter_selection_rate": len(switched) / len(decisions) if decisions else None,
        "mean_abs_delta_steer": mean_or_none(r["abs_delta_steer"] for r in decisions),
        "mean_abs_delta_forward": mean_or_none(r["abs_delta_forward"] for r in decisions),
        "noncenter_mean_abs_delta_steer": mean_or_none(r["abs_delta_steer"] for r in switched),
        "noncenter_mean_abs_delta_forward": mean_or_none(r["abs_delta_forward"] for r in switched),
        "mean_speed_mps": (sum(r["speed_mps"] * r["interval_s"] for r in valid) / duration
                           if duration > 0 else None),
    }


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
