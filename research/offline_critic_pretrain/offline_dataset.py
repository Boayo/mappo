"""Utilities shared by CARLA rollout collection and unified-critic training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .phase2_common import DEFAULT_VEHICLE_DYNAMICS


DATASET_SCHEMA_VERSION = 2
FEASIBILITY_DATASET_SCHEMA_VERSION = 3
ROLLOUT_SOURCE = "carla_rollout"
DISTILLATION_SOURCE = "legacy_critic_distillation"

CRITIC_INPUT_ORDER_V3 = (
    "nx",
    "ny",
    "nyaw",
    "nspeed",
    "ntarget_speed",
    "ncurvature",
    "nwheelbase",
    "ndelta_max",
    "ndelta_dot_max",
    "na_max",
    "nbrake_max",
    "nspeed_max",
)
CRITIC_DYNAMICS_KEYS_V3 = (
    "wheelbase",
    "delta_max",
    "delta_dot_max",
    "a_max",
    "brake_max",
    "speed_max",
)
# Fixed engineering scales.  They are deliberately independent of the vehicle
# split, so held-out vehicles never affect feature normalization.
CRITIC_NORMALIZERS_V3 = {
    "speed": 30.0,
    "target_speed": 30.0,
    "curvature": 0.5,
    "wheelbase": 6.0,
    "delta_max": 1.2,
    "delta_dot_max": 2.0,
    "a_max": 8.0,
    "brake_max": 12.0,
    "speed_max": 30.0,
}
V3_INDEX_KEYS = (
    "episode_id",
    "route_template_id",
    "family",
    "difficulty",
    "candidate_id",
    "blueprint",
    "seed",
    "termination_reason",
)

_DYNAMICS_KEYS = ("wheelbase", "delta_max", "a_max", "brake_max", "speed_max")
_DYNAMICS_NORMALIZERS = {
    key: max(float(value[key]) for value in DEFAULT_VEHICLE_DYNAMICS.values())
    for key in _DYNAMICS_KEYS
}


def load_manifest_dynamics(
    manifest_path: str | Path,
    vehicle_blueprint: str,
) -> tuple[np.ndarray, dict[str, float]]:
    """Resolve the exact normalized vector used by ``build_agent_spec``."""
    path = Path(manifest_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    vehicles = payload.get("vehicles")
    if not isinstance(vehicles, dict) or vehicle_blueprint not in vehicles:
        raise KeyError(f"{path}: no dynamics entry for blueprint {vehicle_blueprint!r}")
    entry = vehicles[vehicle_blueprint]
    physical = entry.get("physical") if isinstance(entry, dict) else None
    if not isinstance(physical, dict):
        raise ValueError(f"{path}: blueprint {vehicle_blueprint!r} has no physical object")
    resolved = {
        "wheelbase": float(physical["wheelbase"]),
        "delta_max": float(physical["delta_max"]),
        "a_max": float(physical["a_max"]),
        "brake_max": float(physical["brake_max"]),
        "speed_max": float(physical["speed_max_operating"]),
    }
    if not all(np.isfinite(value) and value > 0.0 for value in resolved.values()):
        raise ValueError(f"{path}: physical dynamics must be finite and positive")
    vector = np.asarray(
        [resolved[key] / _DYNAMICS_NORMALIZERS[key] for key in _DYNAMICS_KEYS],
        dtype=np.float32,
    )
    return vector, resolved


def load_manifest_critic_dynamics(
    manifest_path: str | Path,
    vehicle_blueprint: str,
) -> tuple[np.ndarray, dict[str, float]]:
    """Load the v3 six-value critic vector without changing actor dynamics."""
    path = Path(manifest_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    vehicles = payload.get("vehicles")
    if not isinstance(vehicles, dict) or vehicle_blueprint not in vehicles:
        raise KeyError(f"{path}: no dynamics entry for blueprint {vehicle_blueprint!r}")
    entry = vehicles[vehicle_blueprint]
    physical = entry.get("physical") if isinstance(entry, dict) else None
    if not isinstance(physical, dict):
        raise ValueError(f"{path}: blueprint {vehicle_blueprint!r} has no physical object")

    vehicle_type = str(entry.get("vehicle_type") or entry.get("vehicle_family") or "")
    reference_type = str(entry.get("reference_vehicle_type") or vehicle_type)
    legacy = DEFAULT_VEHICLE_DYNAMICS.get(reference_type, {})
    delta_dot_max = physical.get("delta_dot_max")
    if delta_dot_max is None:
        control_heuristics = entry.get("control_heuristics", {})
        if isinstance(control_heuristics, dict):
            delta_dot_max = control_heuristics.get("delta_dot_max")
    if delta_dot_max is None:
        delta_dot_max = legacy.get("delta_dot_max")
    if delta_dot_max is None:
        raise ValueError(
            f"{path}: blueprint {vehicle_blueprint!r} has no delta_dot_max and no legacy fallback"
        )

    resolved = {
        "wheelbase": float(physical["wheelbase"]),
        "delta_max": float(physical["delta_max"]),
        "delta_dot_max": float(delta_dot_max),
        "a_max": float(physical["a_max"]),
        "brake_max": float(physical["brake_max"]),
        "speed_max": float(physical["speed_max_operating"]),
    }
    if not all(np.isfinite(value) and value > 0.0 for value in resolved.values()):
        raise ValueError(f"{path}: critic dynamics must be finite and positive")
    vector = np.asarray(
        [resolved[key] / CRITIC_NORMALIZERS_V3[key] for key in CRITIC_DYNAMICS_KEYS_V3],
        dtype=np.float32,
    )
    if isinstance(entry.get("control_heuristics"), dict):
        heuristics = entry["control_heuristics"]
        if "lookahead_base" in heuristics:
            resolved["lookahead_base"] = float(heuristics["lookahead_base"])
        if "lookahead_gain" in heuristics:
            resolved["lookahead_gain"] = float(heuristics["lookahead_gain"])
    return vector, resolved


def curvature_from_waypoints(waypoints_xy: np.ndarray) -> np.ndarray:
    """Return signed local curvature [1/m] for arrays shaped ``[..., H, 2]``."""
    points = np.asarray(waypoints_xy, dtype=np.float32)
    if points.ndim < 2 or points.shape[-1] != 2:
        raise ValueError("waypoints_xy must have shape [...,H,2]")
    horizon = points.shape[-2]
    if horizon < 2:
        return np.zeros(points.shape[:-1], dtype=np.float32)
    segments = np.diff(points, axis=-2)
    headings = np.arctan2(segments[..., 1], segments[..., 0])
    heading_delta = (np.diff(headings, axis=-1) + np.pi) % (2.0 * np.pi) - np.pi
    segment_length = np.linalg.norm(segments[..., 1:, :], axis=-1)
    interior = heading_delta / np.maximum(segment_length, 1e-4)
    curvature = np.zeros(points.shape[:-1], dtype=np.float32)
    curvature[..., 1:-1] = interior.astype(np.float32, copy=False)
    curvature[..., 0] = curvature[..., 1]
    curvature[..., -1] = curvature[..., -2]
    return curvature


def candidate_obs4_from_waypoints(
    initial_states: np.ndarray,
    candidate_states: np.ndarray,
    candidate_waypoints: np.ndarray,
    *,
    lookahead_base_m: np.ndarray,
    lookahead_gain_s: np.ndarray,
    min_lookahead_m: float = 3.0,
    max_lookahead_m: float = 6.0,
) -> np.ndarray:
    """NumPy mirror of ``CandidateGenerator._build_candidate_obs4``.

    This is the collection-side half of the feature-parity contract. Shapes
    are ``initial_states[N,4]``, ``candidate_states[N,H,4]`` and
    ``candidate_waypoints[N,H,3]``.
    """
    initial = np.asarray(initial_states, dtype=np.float32)
    states = np.asarray(candidate_states, dtype=np.float32)
    waypoints = np.asarray(candidate_waypoints, dtype=np.float32)
    if initial.ndim != 2 or initial.shape[-1] != 4:
        raise ValueError("initial_states must have shape [N,4]")
    if states.ndim != 3 or states.shape[-1] != 4:
        raise ValueError("candidate_states must have shape [N,H,4]")
    if waypoints.shape != (*states.shape[:2], 3):
        raise ValueError("candidate_waypoints must have shape [N,H,3]")
    if states.shape[0] != initial.shape[0]:
        raise ValueError("candidate batch dimensions do not match")
    count, horizon = states.shape[:2]
    bases = np.broadcast_to(
        np.asarray(lookahead_base_m, dtype=np.float32).reshape(-1), (count,)
    )
    gains = np.broadcast_to(
        np.asarray(lookahead_gain_s, dtype=np.float32).reshape(-1), (count,)
    )
    obs_states = np.concatenate([initial[:, None, :], states[:, :-1, :]], axis=1)
    result = np.zeros((count, horizon, 4), dtype=np.float32)
    last_index = np.zeros(count, dtype=np.int64)
    indices = np.arange(horizon, dtype=np.int64)
    for step in range(horizon):
        current = obs_states[:, step]
        distance = np.linalg.norm(
            waypoints[..., :2] - current[:, None, :2], axis=-1
        )
        valid = indices[None, :] >= last_index[:, None]
        nearest = np.where(valid, distance, np.inf).argmin(axis=-1)
        lookahead = np.clip(
            bases + gains * np.maximum(current[:, 3], 0.0),
            float(min_lookahead_m),
            float(max_lookahead_m),
        )
        reaches = valid & (distance >= lookahead[:, None])
        first = np.where(reaches, indices[None, :], horizon).min(axis=-1)
        target_index = np.where(first < horizon, first, nearest)
        last_index = target_index
        target = waypoints[np.arange(count), target_index]
        next_index = np.minimum(target_index + 1, horizon - 1)
        next_target = waypoints[np.arange(count), next_index]

        delta = target[:, :2] - current[:, :2]
        cosine = np.cos(current[:, 2])
        sine = np.sin(current[:, 2])
        dx_local = delta[:, 0] * cosine + delta[:, 1] * sine
        dy_local = -delta[:, 0] * sine + delta[:, 1] * cosine
        target_heading = np.arctan2(delta[:, 1], delta[:, 0])
        next_delta = next_target[:, :2] - target[:, :2]
        next_heading = np.arctan2(next_delta[:, 1], next_delta[:, 0])
        fallback_yaw = np.where(next_index > target_index, next_heading, target_heading)
        target_yaw = np.where(np.isfinite(target[:, 2]), target[:, 2], fallback_yaw)
        yaw_error = (target_yaw - current[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
        result[:, step] = np.stack(
            [
                np.clip(dx_local / 50.0, -1.0, 1.0),
                np.clip(dy_local / 50.0, -1.0, 1.0),
                yaw_error / np.pi,
                np.clip(current[:, 3] / 30.0, 0.0, 1.0),
            ],
            axis=-1,
        )
    return result


def build_critic_features_v3(
    obs4: np.ndarray,
    target_speeds_mps: np.ndarray,
    curvatures_per_m: np.ndarray,
    critic_dynamics: np.ndarray,
) -> np.ndarray:
    """Build fixed-normalization v3 features shaped ``[N,H,12]``."""
    obs = np.asarray(obs4, dtype=np.float32)
    if obs.ndim != 3 or obs.shape[-1] != 4:
        raise ValueError("obs4 must have shape [N,H,4]")
    target_speed = np.asarray(target_speeds_mps, dtype=np.float32)
    curvature = np.asarray(curvatures_per_m, dtype=np.float32)
    if target_speed.shape == (obs.shape[0],):
        target_speed = np.broadcast_to(target_speed[:, None], obs.shape[:2])
    if target_speed.shape != obs.shape[:2] or curvature.shape != obs.shape[:2]:
        raise ValueError("target speeds and curvatures must have shape [N,H]")
    dynamics = np.asarray(critic_dynamics, dtype=np.float32)
    if dynamics.shape == (obs.shape[0], 6):
        dynamics = np.broadcast_to(dynamics[:, None, :], (*obs.shape[:2], 6))
    if dynamics.shape != (*obs.shape[:2], 6):
        raise ValueError("critic_dynamics must have shape [N,6] or [N,H,6]")

    demand = np.stack(
        [
            np.clip(target_speed / CRITIC_NORMALIZERS_V3["target_speed"], 0.0, 2.0),
            np.clip(curvature / CRITIC_NORMALIZERS_V3["curvature"], -2.0, 2.0),
        ],
        axis=-1,
    ).astype(np.float32, copy=False)
    features = np.concatenate([obs, demand, dynamics], axis=-1)
    if not np.all(np.isfinite(features)):
        raise ValueError("critic features must contain only finite values")
    return features.astype(np.float32, copy=False)


def feasibility_label(
    *,
    progress_ratio: float,
    max_lateral_error_m: float,
    max_heading_error_rad: float,
    static_collision: bool = False,
    rollover: bool = False,
    stuck: bool = False,
) -> bool:
    """Physics-only label; traffic-rule and map offroad flags are intentionally absent."""
    values = (progress_ratio, max_lateral_error_m, max_heading_error_rad)
    if not all(np.isfinite(float(value)) for value in values):
        return False
    return bool(
        float(progress_ratio) >= 0.8
        and float(max_lateral_error_m) <= 1.5
        and float(max_heading_error_rad) <= 0.75
        and not static_collision
        and not rollover
        and not stuck
    )


def discounted_returns(
    rewards: Sequence[float],
    *,
    gamma: float,
    terminal_bootstrap: float = 0.0,
) -> np.ndarray:
    """Compute reward-to-go targets without crossing an episode boundary."""
    if not 0.0 <= float(gamma) <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    result = np.empty(len(rewards), dtype=np.float32)
    running = float(terminal_bootstrap)
    for index in range(len(rewards) - 1, -1, -1):
        running = float(rewards[index]) + float(gamma) * running
        result[index] = running
    return result


def validate_arrays(
    obs4: np.ndarray,
    dynamics: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs4 = np.asarray(obs4, dtype=np.float32)
    dynamics = np.asarray(dynamics, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32).reshape(-1)
    if obs4.ndim != 2 or obs4.shape[1] != 4:
        raise ValueError("obs4 must have shape [N,4]")
    if dynamics.shape != (obs4.shape[0], 5):
        raise ValueError("dynamics must have shape [N,5]")
    if targets.shape != (obs4.shape[0],):
        raise ValueError("targets must have shape [N]")
    if obs4.shape[0] == 0:
        raise ValueError("dataset must contain at least one sample")
    if not all(np.all(np.isfinite(value)) for value in (obs4, dynamics, targets)):
        raise ValueError("dataset arrays must contain only finite values")
    return obs4, dynamics, targets


def write_dataset(
    output: str | Path,
    *,
    obs4: np.ndarray,
    dynamics: np.ndarray,
    targets: np.ndarray,
    metadata: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Write NPZ arrays plus a human-readable, auditable JSON sidecar."""
    obs4, dynamics, targets = validate_arrays(obs4, dynamics, targets)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload.setdefault("schema_version", DATASET_SCHEMA_VERSION)
    payload["num_samples"] = int(obs4.shape[0])
    metadata_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    np.savez(
        output_path,
        obs4=obs4,
        dynamics=dynamics,
        targets=targets,
        metadata_json=np.asarray(metadata_json),
    )
    sidecar_path = output_path.with_suffix(".meta.json")
    sidecar_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path, sidecar_path


def validate_feasibility_arrays(
    features: np.ndarray,
    valid_mask: np.ndarray,
    feasible: np.ndarray,
    index: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    features = np.asarray(features, dtype=np.float32)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    feasible = np.asarray(feasible, dtype=np.float32).reshape(-1)
    if features.ndim != 3 or features.shape[-1] != len(CRITIC_INPUT_ORDER_V3):
        raise ValueError("features must have shape [N,H,12]")
    if valid_mask.shape != features.shape[:2]:
        raise ValueError("valid_mask must have shape [N,H]")
    if feasible.shape != (features.shape[0],):
        raise ValueError("feasible must have shape [N]")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("feasibility dataset must contain at least one non-empty trajectory")
    if not np.all(valid_mask.any(axis=1)):
        raise ValueError("every trajectory must contain at least one valid step")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(feasible)):
        raise ValueError("features and feasible labels must be finite")
    if not np.all((feasible == 0.0) | (feasible == 1.0)):
        raise ValueError("feasible labels must be binary")

    normalized_index: dict[str, np.ndarray] = {}
    missing = [key for key in V3_INDEX_KEYS if key not in index]
    if missing:
        raise ValueError(f"dataset index is missing required keys: {missing}")
    for key in V3_INDEX_KEYS:
        values = np.asarray(index[key]).reshape(-1)
        if values.shape != (features.shape[0],):
            raise ValueError(f"index field {key!r} must have shape [N]")
        if key == "seed":
            numeric = values.astype(np.float64)
            if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
                raise ValueError("index field 'seed' must contain finite integers")
        elif any(not str(value).strip() for value in values):
            raise ValueError(f"index field {key!r} cannot contain blank values")
        normalized_index[key] = values
    return features, valid_mask, feasible, normalized_index


def write_feasibility_dataset(
    output: str | Path,
    *,
    features: np.ndarray,
    valid_mask: np.ndarray,
    feasible: np.ndarray,
    index: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Write candidate-level schema-v3 data and an auditable sidecar."""
    features, valid_mask, feasible, normalized_index = validate_feasibility_arrays(
        features, valid_mask, feasible, index
    )
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload["schema_version"] = FEASIBILITY_DATASET_SCHEMA_VERSION
    payload["num_samples"] = int(features.shape[0])
    payload["horizon"] = int(features.shape[1])
    payload["input_order"] = list(CRITIC_INPUT_ORDER_V3)
    payload["normalizers"] = dict(CRITIC_NORMALIZERS_V3)
    payload["label_semantics"] = "physics_feasibility_only"
    payload["label_thresholds"] = {
        "minimum_progress_ratio": 0.8,
        "maximum_lateral_tracking_error_m": 1.5,
        "maximum_heading_tracking_error_rad": 0.75,
        "maximum_unexpected_stuck_duration_s": 0.5,
        "reject_static_collision": True,
        "reject_rollover": True,
        "uses_lane_invasion_or_offroad": False,
        "uses_traffic_rules_or_signals": False,
    }
    metadata_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    arrays: dict[str, Any] = {
        "features": features,
        "valid_mask": valid_mask,
        "feasible": feasible,
        "metadata_json": np.asarray(metadata_json),
    }
    for key, values in normalized_index.items():
        arrays[key] = values
    np.savez(output_path, **arrays)
    sidecar_path = output_path.with_suffix(".meta.json")
    sidecar_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_path, sidecar_path


def read_metadata(npz_payload: Mapping[str, Any], path: str | Path) -> dict[str, Any]:
    if "metadata_json" not in npz_payload:
        return {}
    raw = np.asarray(npz_payload["metadata_json"])
    try:
        value = raw.item()
    except ValueError as exc:
        raise ValueError(f"{path}: metadata_json must be a scalar") from exc
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: metadata_json is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{path}: metadata_json must encode an object")
    return parsed


def unique_vehicle_blueprints(metadata: Iterable[Mapping[str, Any]]) -> list[str]:
    return sorted(
        {
            str(item.get("vehicle_blueprint", "")).strip()
            for item in metadata
            if str(item.get("vehicle_blueprint", "")).strip()
        }
    )
