"""Paired route-only candidate replay for shared-PPO value calibration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from .feasibility_scenarios import (
    TRAJECTORY_FAMILIES,
    build_reference_trajectory,
    load_scenario_bank,
)
from .formal_asset_protocol import (
    FORMAL_CARLA_VERSION,
    sha256_file,
    validate_formal_dynamics_manifest,
)


ANCHOR_PROGRESS = (0.05, 0.30, 0.55, 0.80)
PERTURBATIONS = (
    {"seed": 0, "lateral_m": 0.0, "yaw_deg": 0.0, "speed_scale": 1.0, "steer_offset": 0.0},
    {"seed": 1, "lateral_m": 0.25, "yaw_deg": 2.0, "speed_scale": 1.10, "steer_offset": 0.15},
    {"seed": 2, "lateral_m": -0.25, "yaw_deg": -2.0, "speed_scale": 0.90, "steer_offset": -0.15},
)
NUM_CANDIDATES = 5
REPLAY_TICKS = 80
INITIAL_VELOCITY_MAX_ATTEMPTS = 3
INITIAL_DRIVETRAIN_PRIME_TICKS = 20
CENTER_POSITIVE_CANDIDATE_ID = 2
CENTER_PREFLIGHT_MAX_INITIAL_SPEED_REL_ERROR = 0.10
CLEANUP_TIMEOUT_SECONDS = 5.0
PPO_REWARD_GAMMA = 0.99
TRACKING_REWARD_OFFSET_M = 1.5
RELIABLE_TRACKING_ERROR_M = 1.5
GROSS_FAILURE_TRACKING_ERROR_M = 3.0
TRACKING_DIVERGENCE_THRESHOLD_M = 3.0
TRACKING_DIVERGENCE_DURATION_THRESHOLDS_S = (0.25, 0.5, 1.0)
QUALITY_RELIABLE = "reliable"
QUALITY_BORDERLINE = "borderline"
QUALITY_GROSS_FAILURE = "gross_failure"
BEHAVIOR_VALIDATION_EXECUTION_MODE = (
    "target_speed_route+route_only+formal_selected_controls_v6+"
    "critic_speed_profile_v1+registered_drivetrain_state_v1+"
    "return_aligned_validation_v2+waypoint_hit_metrics_v1"
)
LEGACY_BEHAVIOR_VALIDATION_EXECUTION_MODE = (
    "target_speed_route+route_only+formal_selected_controls_v6+"
    "critic_speed_profile_v1+registered_drivetrain_state_v1+"
    "return_aligned_validation_v1"
)
SUPPORTED_BEHAVIOR_VALIDATION_EXECUTION_MODES = {
    LEGACY_BEHAVIOR_VALIDATION_EXECUTION_MODE,
    BEHAVIOR_VALIDATION_EXECUTION_MODE,
}
WAYPOINT_HIT_THRESHOLDS_M = (1.0, 1.5, 2.0)
CRITIC_SPEED_PROFILE_SOURCE = "candidate_states[...,3]"
BEHAVIOR_SCORE_CONFIG = {
    "router_goal_progress_weight": 4.0,
    "router_heading_alignment_weight": 1.0,
    "route_center_deviation_penalty_weight": 0.5,
    "router_launch_turn_penalty_weight": 0.0,
    "router_anchor_deviation_penalty_weight": 0.0,
}
FORMAL_EXECUTOR_CONFIG = {
    "route_control_mode": "target_speed_route",
    "route_follower_execution_mode": "route_only",
    "route_candidate_in_loop": True,
    "route_follower_speed_kp": 0.35,
    "route_follower_max_throttle": 0.45,
    "route_follower_max_brake": 0.35,
    "route_tracking_min_lookahead_m": 4.0,
    "route_tracking_speed_lookahead_gain_s": 1.0,
    "route_tracking_fallback_to_planner": True,
    "selected_steer_feedforward_weight": 0.5,
    "planner_lookahead_steps": 8,
    "candidate_horizon": 96,
    "fixed_delta_seconds": 0.025,
    "initial_drivetrain_prime_ticks": INITIAL_DRIVETRAIN_PRIME_TICKS,
}
VALIDATION_COLUMNS = (
    "episode_id",
    "candidate_id",
    "blueprint",
    "route_template_id",
    "family",
    "difficulty",
    "anchor_progress",
    "perturbation_seed",
    "initial_state_sha256",
    "value",
    "behavior_score",
    "center_deviation",
    "feasible",
    "candidate_quality_class",
    "catastrophic_failure",
    "realized_return_2s",
    "mean_tracking_reward",
    "mean_tracking_error_m",
    "p95_tracking_error_m",
    "max_tracking_error_m",
    "tracking_sample_count",
    "tracking_errors_m_json",
    "tracking_error_dt_s",
    "waypoint_hit_rate_1p0m",
    "waypoint_hit_rate_1p5m",
    "waypoint_hit_rate_2p0m",
    "waypoint_metric_sample_count",
    "noncatastrophic",
    "speed_retention_ratio",
    "speed_bin",
    "calibration_eligible",
    "critic_rank_in_group",
    "return_rank_in_group",
    "candidate_length_m",
    "progress_ratio",
    "max_lateral_error_m",
    "max_heading_error_rad",
    "static_collision",
    "rollover",
    "stuck",
    "termination_reason",
    "mean_planned_speed_mps",
    "executor_target_speed_mps",
    "mean_predicted_speed_mps",
    "initial_actual_speed_mps",
    "first_tick_speed_mps",
    "minimum_actual_speed_mps",
    "mean_actual_speed_mps",
    "mean_abs_speed_error_mps",
    "max_abs_speed_error_mps",
    "mean_throttle",
    "mean_brake",
    "final_speed_mps",
    "drivetrain_prime_throttle",
    "critic_speed_profile_source",
    "critic_input_sha256",
    "executor_config_sha256",
    "checkpoint_sha256",
    "route_bank_sha256",
    "dynamics_manifest_sha256",
    "execution_mode",
)
LEGACY_VALIDATION_COLUMNS = tuple(
    column
    for column in VALIDATION_COLUMNS
    if column
    not in {
        "tracking_errors_m_json",
        "tracking_error_dt_s",
        "waypoint_hit_rate_1p0m",
        "waypoint_hit_rate_1p5m",
        "waypoint_hit_rate_2p0m",
        "waypoint_metric_sample_count",
        "noncatastrophic",
    }
)
PRE_DIVERGENCE_VALIDATION_COLUMNS = tuple(
    column
    for column in VALIDATION_COLUMNS
    if column not in {"tracking_errors_m_json", "tracking_error_dt_s"}
)


def _critic_evaluation_polyline(candidate_points: np.ndarray) -> np.ndarray:
    """Return the same two-second candidate prefix consumed by shared PPO."""
    from cleanrl_mappo.core.shared_waypoint_ppo import CANDIDATE_SOURCE_POINTS

    points = np.asarray(candidate_points)
    if REPLAY_TICKS != CANDIDATE_SOURCE_POINTS:
        raise RuntimeError(
            "Behavior replay ticks must match the shared-PPO candidate prefix: "
            f"{REPLAY_TICKS} != {CANDIDATE_SOURCE_POINTS}"
        )
    if points.ndim != 2 or points.shape[0] < CANDIDATE_SOURCE_POINTS or points.shape[1] < 3:
        raise ValueError(
            "candidate polyline must contain at least "
            f"{CANDIDATE_SOURCE_POINTS} points with x/y/yaw"
        )
    return points[:CANDIDATE_SOURCE_POINTS].copy()


def expected_validation_row_count(
    validation_vehicle_count: int = 2,
    validation_scenario_count: int = 21,
) -> int:
    return (
        int(validation_vehicle_count)
        * int(validation_scenario_count)
        * len(ANCHOR_PROGRESS)
        * len(PERTURBATIONS)
        * NUM_CANDIDATES
    )


def compute_realized_tracking_return(
    tracking_errors_m: Sequence[float],
    *,
    catastrophic_failure: bool,
) -> tuple[float, float]:
    errors = np.asarray(
        [float(value) for value in tracking_errors_m],
        dtype=np.float64,
    )
    if errors.ndim != 1 or errors.size == 0 or not np.all(np.isfinite(errors)):
        raise ValueError("tracking errors must be a non-empty finite vector")
    rewards = TRACKING_REWARD_OFFSET_M - errors
    if catastrophic_failure:
        rewards[-1] = -TRACKING_REWARD_OFFSET_M
    discounts = np.power(
        PPO_REWARD_GAMMA,
        np.arange(errors.size, dtype=np.float64),
    )
    return float(np.sum(discounts * rewards)), float(np.mean(rewards))


def compute_waypoint_hit_rates(
    tracking_errors_m: Sequence[float],
) -> dict[str, float]:
    """Return hit fractions without changing the legacy strict label.

    The rates use every physical tick in the two-second replay, while the
    return remains aligned to the 20 Critic sample points. These rates are
    descriptive metrics; they do not participate
    in training, candidate generation, or the legacy ``feasible`` flag.
    """
    errors = np.asarray([float(value) for value in tracking_errors_m], dtype=np.float64)
    if errors.ndim != 1 or errors.size == 0 or not np.all(np.isfinite(errors)):
        raise ValueError("tracking errors must be a non-empty finite vector")
    return {
        "waypoint_hit_rate_1p0m": float(
            np.mean(errors <= WAYPOINT_HIT_THRESHOLDS_M[0])
        ),
        "waypoint_hit_rate_1p5m": float(
            np.mean(errors <= WAYPOINT_HIT_THRESHOLDS_M[1])
        ),
        "waypoint_hit_rate_2p0m": float(
            np.mean(errors <= WAYPOINT_HIT_THRESHOLDS_M[2])
        ),
        "waypoint_metric_sample_count": int(errors.size),
    }


def parse_tracking_error_series(row: Mapping[str, Any]) -> np.ndarray:
    value = row.get("tracking_errors_m_json", "")
    if value in (None, ""):
        raise ValueError(
            "tracking_errors_m_json is required for duration-based divergence metrics; "
            "rerun the formal candidate replay collector to regenerate the CSV"
        )
    try:
        parsed = json.loads(str(value))
    except ValueError as exc:
        raise ValueError("invalid JSON in tracking_errors_m_json") from exc
    if not isinstance(parsed, list):
        raise ValueError("tracking_errors_m_json must contain a list")
    errors = np.asarray([float(item) for item in parsed], dtype=np.float64)
    if errors.ndim != 1 or errors.size != REPLAY_TICKS:
        raise ValueError(
            "tracking_errors_m_json must contain {0} full-replay samples".format(
                REPLAY_TICKS
            )
        )
    if not bool(np.all(np.isfinite(errors))):
        raise ValueError("tracking_errors_m_json contains non-finite values")
    return errors


def classify_candidate_execution(
    *,
    max_tracking_error_m: float,
    static_collision: bool,
    rollover: bool,
    stuck: bool,
) -> tuple[str, str]:
    if static_collision:
        return QUALITY_GROSS_FAILURE, "static_collision"
    if rollover:
        return QUALITY_GROSS_FAILURE, "rollover"
    if stuck:
        return QUALITY_GROSS_FAILURE, "stuck"
    error = float(max_tracking_error_m)
    if error > GROSS_FAILURE_TRACKING_ERROR_M:
        return QUALITY_GROSS_FAILURE, "gross_tracking_divergence"
    if error <= RELIABLE_TRACKING_ERROR_M:
        return QUALITY_RELIABLE, "reliable"
    return QUALITY_BORDERLINE, "borderline_tracking"


def _speed_bin(target_speed_mps: float) -> tuple[str, bool]:
    speed = max(float(target_speed_mps), 0.0)
    if speed < 1.0:
        return "low_or_stop", False
    if speed <= 4.0:
        return "primary_intersection_1_4", True
    if speed <= 6.0:
        return "extended_4_6", False
    return "stress_gt_6", False


def _descending_rank(values: Sequence[float]) -> list[int]:
    array = np.asarray([float(value) for value in values], dtype=np.float64)
    return [int(1 + np.sum(array > value)) for value in array]


def annotate_group_ranks(rows: Sequence[dict[str, Any]]) -> None:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["episode_id"]), []).append(row)
    for group in groups.values():
        critic_ranks = _descending_rank([float(row["value"]) for row in group])
        return_ranks = _descending_rank(
            [float(row["realized_return_2s"]) for row in group]
        )
        for row, critic_rank, return_rank in zip(
            group,
            critic_ranks,
            return_ranks,
        ):
            row["critic_rank_in_group"] = critic_rank
            row["return_rank_in_group"] = return_rank


def validate_partial_validation_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_blueprints: Sequence[str],
) -> None:
    """Validate a resumable prefix made only of complete five-candidate groups."""
    if not rows:
        return
    allowed_blueprints = set(expected_blueprints)
    observed = {str(row["blueprint"]) for row in rows}
    if not observed.issubset(allowed_blueprints):
        raise ValueError(
            "resumable validation CSV contains a vehicle outside the frozen "
            "validation split"
        )
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["episode_id"]), []).append(row)
    for episode_id, group in groups.items():
        candidate_ids = sorted(int(row["candidate_id"]) for row in group)
        if candidate_ids != list(range(NUM_CANDIDATES)):
            raise ValueError(
                f"{episode_id}: resumable CSV must contain one complete "
                "candidate group with ids 0..4"
            )
        hashes = {str(row["initial_state_sha256"]) for row in group}
        if len(hashes) != 1:
            raise ValueError(
                f"{episode_id}: paired candidates do not share one initial state"
            )
    observed_execution_modes = {str(row["execution_mode"]) for row in rows}
    if len(observed_execution_modes) != 1 or not observed_execution_modes.issubset(
        SUPPORTED_BEHAVIOR_VALIDATION_EXECUTION_MODES
    ):
        raise ValueError(
            "resumable validation CSV execution mode is not a supported formal mode"
        )
    has_waypoint_metrics = (
        next(iter(observed_execution_modes))
        == BEHAVIOR_VALIDATION_EXECUTION_MODE
    )
    has_tracking_series = "tracking_errors_m_json" in rows[0]
    for key in (
        "executor_config_sha256",
        "checkpoint_sha256",
        "route_bank_sha256",
        "dynamics_manifest_sha256",
    ):
        if len({str(row[key]) for row in rows}) != 1:
            raise ValueError(
                f"resumable validation CSV mixes multiple {key} values"
            )
    finite_columns = (
        "value",
        "realized_return_2s",
        "mean_tracking_reward",
        "mean_tracking_error_m",
        "p95_tracking_error_m",
        "max_tracking_error_m",
        "speed_retention_ratio",
        "executor_target_speed_mps",
    )
    if has_waypoint_metrics:
        finite_columns = finite_columns + (
            "waypoint_hit_rate_1p0m",
            "waypoint_hit_rate_1p5m",
            "waypoint_hit_rate_2p0m",
        )
    for row in rows:
        episode_id = str(row["episode_id"])
        for key in finite_columns:
            if not math.isfinite(float(row[key])):
                raise ValueError(f"{episode_id}: non-finite {key}")
        quality = str(row["candidate_quality_class"])
        if quality not in {
            QUALITY_RELIABLE,
            QUALITY_BORDERLINE,
            QUALITY_GROSS_FAILURE,
        }:
            raise ValueError(
                f"{episode_id}: invalid candidate quality class {quality!r}"
            )
        if bool(int(row["feasible"])) != (quality == QUALITY_RELIABLE):
            raise ValueError(
                f"{episode_id}: feasible flag disagrees with quality class"
            )
        if int(row["critic_rank_in_group"]) not in range(
            1,
            NUM_CANDIDATES + 1,
        ):
            raise ValueError(f"{episode_id}: invalid Critic rank")
        if int(row["return_rank_in_group"]) not in range(
            1,
            NUM_CANDIDATES + 1,
        ):
            raise ValueError(f"{episode_id}: invalid realized-return rank")
        if bool(int(row["calibration_eligible"])) != (
            str(row["speed_bin"]) == "primary_intersection_1_4"
        ):
            raise ValueError(
                f"{episode_id}: calibration eligibility disagrees with speed bin"
            )
        if int(row["tracking_sample_count"]) != 20:
            raise ValueError(
                f"{episode_id}: expected 20 tracking-return samples"
            )
        if has_tracking_series:
            errors = parse_tracking_error_series(row)
            dt = float(row.get("tracking_error_dt_s", "nan"))
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError(f"{episode_id}: invalid tracking_error_dt_s")
            if abs(dt - FORMAL_EXECUTOR_CONFIG["fixed_delta_seconds"]) > 1e-9:
                raise ValueError(
                    f"{episode_id}: tracking_error_dt_s disagrees with fixed delta"
                )
        if has_waypoint_metrics:
            for key in (
                "waypoint_hit_rate_1p0m",
                "waypoint_hit_rate_1p5m",
                "waypoint_hit_rate_2p0m",
                "noncatastrophic",
            ):
                value = float(row[key])
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"{episode_id}: invalid {key}={row[key]!r}"
                    )
            if int(row["waypoint_metric_sample_count"]) != REPLAY_TICKS:
                raise ValueError(
                    f"{episode_id}: expected {REPLAY_TICKS} full-replay metric samples"
                )


def validate_validation_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_blueprints: Sequence[str],
    expected_scenario_count: int = 21,
) -> None:
    validate_partial_validation_rows(
        rows,
        expected_blueprints=expected_blueprints,
    )
    if len(rows) != expected_validation_row_count(len(expected_blueprints), expected_scenario_count):
        raise ValueError(
            "Behavior validation CSV row count mismatch: expected {0}, got {1}".format(
                expected_validation_row_count(len(expected_blueprints), expected_scenario_count), len(rows)
            )
        )
    observed = {str(row["blueprint"]) for row in rows}
    if observed != set(expected_blueprints):
        raise ValueError("Behavior validation CSV must contain exactly the frozen validation vehicles")
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["episode_id"]), []).append(row)
    for episode_id, group in groups.items():
        candidate_ids = sorted(int(row["candidate_id"]) for row in group)
        if candidate_ids != list(range(NUM_CANDIDATES)):
            raise ValueError(f"{episode_id}: expected candidate ids 0..4")
        hashes = {str(row["initial_state_sha256"]) for row in group}
        if len(hashes) != 1:
            raise ValueError(f"{episode_id}: paired candidates do not share one initial state")
    expected_group_count = (
        len(expected_blueprints)
        * int(expected_scenario_count)
        * len(ANCHOR_PROGRESS)
        * len(PERTURBATIONS)
    )
    if len(groups) != expected_group_count:
        raise ValueError(
            f"Behavior validation must contain {expected_group_count} paired groups, got {len(groups)}"
        )
    for blueprint in expected_blueprints:
        vehicle_rows = [row for row in rows if str(row["blueprint"]) == str(blueprint)]
        scenario_keys = {
            (str(row["route_template_id"]), str(row["difficulty"]))
            for row in vehicle_rows
        }
        if len(scenario_keys) != int(expected_scenario_count):
            raise ValueError(
                f"{blueprint}: expected {expected_scenario_count} route+difficulty scenarios"
            )
        for route_id, difficulty in scenario_keys:
            combinations = {
                (round(float(row["anchor_progress"]), 6), int(row["perturbation_seed"]))
                for row in vehicle_rows
                if str(row["route_template_id"]) == route_id
                and str(row["difficulty"]) == difficulty
            }
            expected_combinations = {
                (round(float(anchor), 6), int(perturbation["seed"]))
                for anchor in ANCHOR_PROGRESS
                for perturbation in PERTURBATIONS
            }
            if combinations != expected_combinations:
                raise ValueError(
                    f"{blueprint}|{route_id}|{difficulty}: anchor/perturbation coverage mismatch"
                )
    finite_columns = (
        "value",
        "realized_return_2s",
        "mean_tracking_reward",
        "mean_tracking_error_m",
        "p95_tracking_error_m",
        "max_tracking_error_m",
        "speed_retention_ratio",
        "executor_target_speed_mps",
    )
    for row in rows:
        for key in finite_columns:
            if not math.isfinite(float(row[key])):
                raise ValueError(f"{row['episode_id']}: non-finite {key}")
        quality = str(row["candidate_quality_class"])
        if quality not in {
            QUALITY_RELIABLE,
            QUALITY_BORDERLINE,
            QUALITY_GROSS_FAILURE,
        }:
            raise ValueError(
                f"{row['episode_id']}: invalid candidate quality class {quality!r}"
            )
        if bool(int(row["feasible"])) != (quality == QUALITY_RELIABLE):
            raise ValueError(
                f"{row['episode_id']}: feasible flag disagrees with quality class"
            )
        if int(row["critic_rank_in_group"]) not in range(
            1,
            NUM_CANDIDATES + 1,
        ):
            raise ValueError(
                f"{row['episode_id']}: invalid Critic rank"
            )
        if int(row["return_rank_in_group"]) not in range(
            1,
            NUM_CANDIDATES + 1,
        ):
            raise ValueError(
                f"{row['episode_id']}: invalid realized-return rank"
            )
        if bool(int(row["calibration_eligible"])) != (
            str(row["speed_bin"]) == "primary_intersection_1_4"
        ):
            raise ValueError(
                f"{row['episode_id']}: calibration eligibility disagrees with speed bin"
            )
        if int(row["tracking_sample_count"]) != 20:
            raise ValueError(
                f"{row['episode_id']}: expected 20 tracking-return samples"
            )


def validate_center_preflight_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_blueprints: Sequence[str],
) -> None:
    expected_rows = (
        len(expected_blueprints)
        * len(TRAJECTORY_FAMILIES)
        * len(ANCHOR_PROGRESS)
    )
    if len(rows) != expected_rows:
        raise ValueError(
            "center integrity preflight row count mismatch: expected "
            f"{expected_rows}, got {len(rows)}"
        )
    observed = {str(row["blueprint"]) for row in rows}
    if observed != set(expected_blueprints):
        raise ValueError(
            "center integrity preflight must contain exactly the validation vehicles"
        )
    required_hashes = (
        "initial_state_sha256",
        "critic_input_sha256",
        "executor_config_sha256",
        "checkpoint_sha256",
        "route_bank_sha256",
        "dynamics_manifest_sha256",
    )
    for row in rows:
        episode_id = str(row["episode_id"])
        if int(row["candidate_id"]) != CENTER_POSITIVE_CANDIDATE_ID:
            raise ValueError(
                f"{episode_id}: center integrity preflight contains a non-center candidate"
            )
        if (
            str(row["difficulty"]) != "nominal"
            or int(row["perturbation_seed"]) != 0
        ):
            raise ValueError(
                f"{episode_id}: center integrity preflight contains a non-control row"
            )
        for key in (
            "value",
            "realized_return_2s",
            "mean_tracking_error_m",
            "max_tracking_error_m",
            "initial_actual_speed_mps",
            "first_tick_speed_mps",
            "candidate_length_m",
        ):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"{episode_id}: non-finite {key}")
        if float(row["candidate_length_m"]) < 0.0:
            raise ValueError(f"{episode_id}: candidate length is negative")
        if int(row["tracking_sample_count"]) != 20:
            raise ValueError(
                f"{episode_id}: expected 20 tracking-return samples"
            )
        if any(not str(row[key]).strip() for key in required_hashes):
            raise ValueError(f"{episode_id}: required integrity hash is empty")
        initial_speed = max(
            float(row["initial_actual_speed_mps"]),
            0.0,
        )
        first_tick_speed = max(
            float(row["first_tick_speed_mps"]),
            0.0,
        )
        if initial_speed > 0.1:
            relative_error = abs(first_tick_speed - initial_speed) / initial_speed
            if relative_error > CENTER_PREFLIGHT_MAX_INITIAL_SPEED_REL_ERROR:
                raise ValueError(
                    f"{episode_id}: first-tick speed differs from the canonical "
                    f"initial speed by {relative_error:.3f}"
                )
        elif first_tick_speed > 0.2:
            raise ValueError(
                f"{episode_id}: stationary initial state moved at "
                f"{first_tick_speed:.3f} m/s on the first tick"
            )


def _state_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _tensor_sha256(value: Any) -> str:
    array = value.detach().to("cpu", dtype=value.dtype).contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def effective_shared_ppo_critic_features(
    features: Any,
    *,
    dynamics_conditioned: bool,
) -> Any:
    """Return the exact feature tensor consumed by the exported Critic."""
    if bool(dynamics_conditioned):
        return features
    effective = features.clone()
    effective[..., -6:] = 0.0
    if not bool((effective[..., -6:] == 0.0).all().item()):
        raise RuntimeError("no-dynamics Critic features were not zeroed")
    return effective


def _executor_config_sha256() -> str:
    return _state_hash(FORMAL_EXECUTOR_CONFIG)


def _is_static_collision_type(actor_type_id: str) -> bool:
    actor_type = str(actor_type_id)
    return not actor_type.startswith(("vehicle.", "walker.", "sensor."))


def _polyline_metrics(points: np.ndarray, actual_xy: np.ndarray, actual_yaw: float) -> tuple[float, float, float]:
    segment = points[1:, :2] - points[:-1, :2]
    length = np.linalg.norm(segment, axis=1)
    denom = np.maximum(length * length, 1e-9)
    relative = actual_xy[None, :] - points[:-1, :2]
    alpha = np.clip(np.sum(relative * segment, axis=1) / denom, 0.0, 1.0)
    projection = points[:-1, :2] + alpha[:, None] * segment
    distance = np.linalg.norm(projection - actual_xy[None, :], axis=1)
    index = int(np.argmin(distance))
    cumulative = np.concatenate([[0.0], np.cumsum(length)])
    progress_m = float(cumulative[index] + alpha[index] * length[index])
    tangent_yaw = math.atan2(float(segment[index, 1]), float(segment[index, 0]))
    heading_error = abs((float(actual_yaw) - tangent_yaw + math.pi) % (2.0 * math.pi) - math.pi)
    return float(distance[index]), heading_error, progress_m


def _manifest_spec(manifest: Mapping[str, Any], blueprint: str) -> SimpleNamespace:
    entry = manifest["vehicles"][blueprint]
    physical = entry["physical"]
    heuristics = entry["control_heuristics"]
    return SimpleNamespace(
        vehicle_type=str(entry.get("vehicle_type") or blueprint),
        blueprint=blueprint,
        wheelbase=float(physical["wheelbase"]),
        delta_max=float(physical["delta_max"]),
        a_max=float(physical["a_max"]),
        brake_max=float(physical["brake_max"]),
        speed_max=float(physical["speed_max_operating"]),
        speed_gain=float(heuristics["speed_gain"]),
        target_gain=float(heuristics["target_gain"]),
        lookahead_base=float(heuristics["lookahead_base"]),
        lookahead_gain=float(heuristics["lookahead_gain"]),
        launch_throttle_min=float(physical["launch_throttle_min"]),
    )


def _make_generator(spec: SimpleNamespace) -> Any:
    import torch

    from cleanrl_mappo.core.candidate_generator_routeaware import RouteAwareCandidateGenerator

    return RouteAwareCandidateGenerator(
        [spec], NUM_CANDIDATES, 96, 0.025, 0.25, 0.30, 4.0, 2.0,
        2.5, 20.0, 0.5, 4.0, 2.0, 20.0, 1.0, torch.device("cpu"),
        planner_anchor_mix=1.0,
        planner_steer_mode="residual",
        planner_residual_steer_span=0.45,
        planner_launch_steer_limit=1.0,
        planner_launch_steer_limit_speed=2.0,
        selected_steer_feedforward_weight=float(
            FORMAL_EXECUTOR_CONFIG["selected_steer_feedforward_weight"]
        ),
        route_tracking_min_lookahead=float(
            FORMAL_EXECUTOR_CONFIG["route_tracking_min_lookahead_m"]
        ),
        route_tracking_speed_lookahead_gain=float(
            FORMAL_EXECUTOR_CONFIG["route_tracking_speed_lookahead_gain_s"]
        ),
        route_tracking_fallback_to_planner=bool(
            FORMAL_EXECUTOR_CONFIG[
                "route_tracking_fallback_to_planner"
            ]
        ),
        route_candidate_in_loop=True,
        route_control_mode="target_speed_route",
        target_speed_min_mps=0.0,
        target_speed_max_overrides={spec.vehicle_type: spec.speed_max},
    )


def _make_executor_config(spec: SimpleNamespace) -> Any:
    from cleanrl_mappo.core.config import MAPPOConfig

    config = MAPPOConfig(
        controlled_agents=["candidate"],
        agent_specs_data=[
            {
                "agent_id": "candidate",
                "vehicle_type": str(spec.vehicle_type),
                "vehicle_family": str(spec.vehicle_type),
                "blueprint": str(spec.blueprint),
                "dynamics_critic_type": str(spec.vehicle_type),
                "dynamics_vector": [0.0] * 5,
                "wheelbase": float(spec.wheelbase),
                "delta_max": float(spec.delta_max),
                "a_max": float(spec.a_max),
                "brake_max": float(spec.brake_max),
                "speed_max": float(spec.speed_max),
                "speed_gain": float(spec.speed_gain),
                "target_gain": float(spec.target_gain),
                "launch_throttle_min": float(spec.launch_throttle_min),
                "lookahead_base": float(spec.lookahead_base),
                "lookahead_gain": float(spec.lookahead_gain),
                "entity_kind": "car",
            }
        ],
        route_control_mode=str(
            FORMAL_EXECUTOR_CONFIG["route_control_mode"]
        ),
        route_follower_execution_mode=str(
            FORMAL_EXECUTOR_CONFIG["route_follower_execution_mode"]
        ),
        route_candidate_in_loop=bool(
            FORMAL_EXECUTOR_CONFIG["route_candidate_in_loop"]
        ),
        route_follower_speed_kp=float(
            FORMAL_EXECUTOR_CONFIG["route_follower_speed_kp"]
        ),
        route_follower_max_throttle=float(
            FORMAL_EXECUTOR_CONFIG["route_follower_max_throttle"]
        ),
        route_follower_max_brake=float(
            FORMAL_EXECUTOR_CONFIG["route_follower_max_brake"]
        ),
        candidate_horizon=int(
            FORMAL_EXECUTOR_CONFIG["candidate_horizon"]
        ),
        selected_steer_feedforward_weight=float(
            FORMAL_EXECUTOR_CONFIG["selected_steer_feedforward_weight"]
        ),
        route_tracking_min_lookahead=float(
            FORMAL_EXECUTOR_CONFIG["route_tracking_min_lookahead_m"]
        ),
        route_tracking_speed_lookahead_gain=float(
            FORMAL_EXECUTOR_CONFIG["route_tracking_speed_lookahead_gain_s"]
        ),
        route_tracking_fallback_to_planner=bool(
            FORMAL_EXECUTOR_CONFIG[
                "route_tracking_fallback_to_planner"
            ]
        ),
        target_speed_min_mps=0.0,
        rl_steer_residual_span=0.45,
        fixed_delta_seconds=float(
            FORMAL_EXECUTOR_CONFIG["fixed_delta_seconds"]
        ),
    )
    return config


def _planner_ref_from_agent(agent: Any) -> Any:
    import torch

    from cleanrl_mappo.core.planner_refs import PlannerRefBatch

    local_planner = getattr(agent, "_local_planner", None)
    waypoint_queue = (
        getattr(local_planner, "_waypoints_queue", None)
        if local_planner is not None
        else None
    )
    queue_len = len(waypoint_queue) if waypoint_queue is not None else 0
    target_waypoint = (
        getattr(local_planner, "target_waypoint", None)
        if local_planner is not None
        else None
    )
    target_option = (
        getattr(local_planner, "target_road_option", None)
        if local_planner is not None
        else None
    )
    if target_waypoint is None and queue_len > 0:
        target_waypoint, target_option = waypoint_queue[0]

    lookahead_waypoint = None
    lookahead_option = None
    if (
        local_planner is not None
        and hasattr(local_planner, "get_incoming_waypoint_and_direction")
    ):
        lookahead_waypoint, lookahead_option = (
            local_planner.get_incoming_waypoint_and_direction(
                steps=int(
                    FORMAL_EXECUTOR_CONFIG["planner_lookahead_steps"]
                )
            )
        )
    if lookahead_waypoint is None and queue_len > 0:
        lookahead_waypoint, lookahead_option = waypoint_queue[-1]

    def _payload(waypoint: Any) -> tuple[float, float, float]:
        if waypoint is None:
            return 0.0, 0.0, 0.0
        transform = waypoint.transform
        return (
            float(transform.location.x),
            float(transform.location.y),
            math.radians(float(transform.rotation.yaw)),
        )

    target_x, target_y, target_yaw = _payload(target_waypoint)
    lookahead_x, lookahead_y, lookahead_yaw = _payload(
        lookahead_waypoint
    )
    option = (
        lookahead_option
        if lookahead_option is not None
        else target_option
    )
    return PlannerRefBatch(
        target_xy=torch.tensor(
            [[[target_x, target_y]]],
            dtype=torch.float32,
        ),
        target_yaw=torch.tensor([[target_yaw]], dtype=torch.float32),
        lookahead_xy=torch.tensor(
            [[[lookahead_x, lookahead_y]]],
            dtype=torch.float32,
        ),
        lookahead_yaw=torch.tensor(
            [[lookahead_yaw]],
            dtype=torch.float32,
        ),
        queue_len=torch.tensor([[queue_len]], dtype=torch.float32),
        road_option_id=torch.tensor(
            [[int(getattr(option, "value", -1))]],
            dtype=torch.long,
        ),
    )


class BehaviorRouteOnlyCollector:
    physics_dt = 0.025

    def __init__(self, args: argparse.Namespace) -> None:
        import carla
        import torch

        from cleanrl_mappo.core.shared_waypoint_ppo import ExportedSharedWaypointValue

        self.carla = carla
        self.torch = torch
        self.args = args
        self.route_bank = Path(args.scenario_bank).expanduser().resolve()
        self.dynamics_path = Path(args.vehicle_dynamics_manifest).expanduser().resolve()
        self.split_path = Path(args.vehicle_split_manifest).expanduser().resolve()
        self.critic_manifest_path = Path(args.critic_manifest).expanduser().resolve()
        self.scenarios = [
            item for item in load_scenario_bank(self.route_bank, require_complete_bank=True)
            if item.split == "validation"
        ]
        self.split = json.loads(self.split_path.read_text(encoding="utf-8"))
        self.validation_blueprints = list(self.split["validation"])
        if len(self.validation_blueprints) != 2:
            raise ValueError("formal Behavior validation requires exactly two validation vehicles")
        if len(self.scenarios) != 21:
            raise ValueError("formal Behavior validation requires exactly 21 validation scenarios")
        if self.split.get("dynamics_manifest_sha256") != sha256_file(self.dynamics_path):
            raise ValueError("vehicle split and dynamics manifest hashes do not match")
        if self.split.get("route_bank_sha256") != sha256_file(self.route_bank):
            raise ValueError("vehicle split and route bank hashes do not match")
        self.dynamics_manifest = json.loads(self.dynamics_path.read_text(encoding="utf-8"))
        validate_formal_dynamics_manifest(self.dynamics_manifest)
        critic_manifest = json.loads(self.critic_manifest_path.read_text(encoding="utf-8"))
        for key, expected in (
            ("route_bank_sha256", sha256_file(self.route_bank)),
            ("dynamics_manifest_sha256", sha256_file(self.dynamics_path)),
            ("vehicle_split_manifest_sha256", sha256_file(self.split_path)),
        ):
            if critic_manifest.get(key) != expected:
                raise ValueError(f"shared-PPO manifest {key} does not match the formal assets")
        if set(critic_manifest.get("validation_vehicle_blueprints", [])) != set(
            self.validation_blueprints
        ):
            raise ValueError("shared-PPO manifest validation vehicles do not match frozen split")
        self.critic = ExportedSharedWaypointValue(str(self.critic_manifest_path), torch.device("cpu"))
        self.client = carla.Client(args.host, int(args.port))
        self.client.set_timeout(60.0)
        server_version = str(self.client.get_server_version())
        if not server_version.startswith(FORMAL_CARLA_VERSION):
            raise RuntimeError(
                f"formal Behavior validation requires CARLA {FORMAL_CARLA_VERSION}, got {server_version}"
            )
        self.world = self.client.get_world()
        if self.world.get_map().name.split("/")[-1] != "Town03":
            self.world = self.client.load_world("Town03")
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.physics_dt
        settings.no_rendering_mode = bool(args.no_rendering)
        self.world.apply_settings(settings)
        self.world.tick()
        self.lights = []
        for light in self.world.get_actors().filter("traffic.traffic_light*"):
            self.lights.append((light, light.get_state()))
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)

    def close(self) -> None:
        warnings = []
        try:
            self.client.set_timeout(CLEANUP_TIMEOUT_SECONDS)
            self.client.get_server_version()
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "cleanup_warning": (
                            "CARLA endpoint is no longer responsive; "
                            "world restoration was skipped"
                        ),
                        "error": str(exc),
                        "persisted_validation_data_unchanged": True,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return
        for light, state in self.lights:
            try:
                if light.is_alive:
                    light.set_state(state)
                    light.freeze(False)
            except Exception as exc:
                warnings.append(
                    f"traffic-light restoration failed: {exc}"
                )
        try:
            self.world.apply_settings(self.original_settings)
            self.world.tick()
        except Exception as exc:
            warnings.append(f"world restoration failed: {exc}")
        if warnings:
            print(
                json.dumps(
                    {
                        "cleanup_warning": warnings,
                        "persisted_validation_data_unchanged": True,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    def _spawn(
        self,
        blueprint: str,
        state: Mapping[str, float],
        *,
        drivetrain_prime_throttle: float,
    ):
        transform = self.carla.Transform(
            self.carla.Location(x=state["x"], y=state["y"], z=state["z"]),
            self.carla.Rotation(yaw=math.degrees(state["yaw"])),
        )
        actor = self.world.try_spawn_actor(self.world.get_blueprint_library().find(blueprint), transform)
        if actor is None:
            raise RuntimeError(f"failed to spawn {blueprint} for paired replay")

        # Match the formal environment ordering: complete one normal-physics
        # registration tick before assigning initial velocity.  Assigning it
        # while physics is disabled caused CARLA to discard most of the speed
        # on the first replay tick.
        self.world.tick()
        self._activate(
            actor,
            state,
            drivetrain_prime_throttle=drivetrain_prime_throttle,
        )
        return actor

    def _activate(
        self,
        actor: Any,
        state: Mapping[str, float],
        *,
        drivetrain_prime_throttle: float,
    ) -> None:
        """Restore one registered actor to the declared paired replay state.

        CARLA 0.9.13 may let a transform command override a velocity command
        submitted in the same frame.  Establish the transform on its own tick,
        then establish velocity on a second tick, matching the formal
        environment's spawn-then-initial-speed ordering.  The resulting state
        is the canonical paired snapshot.
        """
        transform = self.carla.Transform(
            self.carla.Location(x=state["x"], y=state["y"], z=state["z"]),
            self.carla.Rotation(yaw=math.degrees(state["yaw"])),
        )
        actor.set_simulate_physics(True)
        actor.set_enable_gravity(True)
        actor.set_transform(transform)
        actor.set_target_angular_velocity(self.carla.Vector3D(0.0, 0.0, 0.0))
        actor.apply_control(
            self.carla.VehicleControl(
                throttle=0.0,
                brake=0.0,
                steer=state["steer"],
            )
        )
        # Phase 1: let the requested pose and vehicle physics settle.
        self.world.tick()

        # Phase 2: apply initial velocity only after the pose is active.
        # CARLA may occasionally defer one vehicle velocity command while its
        # suspension is settling.  Reissue the same command for a bounded
        # number of ticks and stop as soon as the declared planar velocity is
        # observable.
        desired_vx = float(state["speed"] * math.cos(state["yaw"]))
        desired_vy = float(state["speed"] * math.sin(state["yaw"]))
        for _ in range(INITIAL_VELOCITY_MAX_ATTEMPTS):
            actor.set_target_velocity(
                self.carla.Vector3D(
                    desired_vx,
                    desired_vy,
                    0.0,
                )
            )
            actor.set_target_angular_velocity(
                self.carla.Vector3D(0.0, 0.0, 0.0)
            )
            self.world.tick()
            velocity = actor.get_velocity()
            if (
                abs(float(velocity.x) - desired_vx) <= 1e-2
                and abs(float(velocity.y) - desired_vy) <= 1e-2
            ):
                break

        # Phase 3: register the hidden drivetrain/wheel state as well as the
        # visible chassis velocity.  set_target_velocity() alone leaves CARLA
        # with stationary wheels.  On the first uncontrolled tick that state
        # discarded roughly half the requested speed, while the formal
        # controller's 0.45 throttle cap was below the measured launch
        # thresholds of both validation vehicles.  Reissuing chassis velocity
        # while applying the vehicle's calibrated launch throttle gives every
        # fresh actor the same physically moving drivetrain state.
        prime_throttle = float(
            np.clip(drivetrain_prime_throttle, 0.0, 1.0)
            if float(state["speed"]) > 0.1
            else 0.0
        )
        for _ in range(INITIAL_DRIVETRAIN_PRIME_TICKS):
            actor.set_target_velocity(
                self.carla.Vector3D(
                    desired_vx,
                    desired_vy,
                    0.0,
                )
            )
            actor.set_target_angular_velocity(
                self.carla.Vector3D(0.0, 0.0, 0.0)
            )
            actor.apply_control(
                self.carla.VehicleControl(
                    throttle=prime_throttle,
                    brake=0.0,
                    steer=state["steer"],
                )
            )
            self.world.tick()

        # Synchronize the visible chassis speed once more without erasing the
        # wheel rotation accumulated above, then clear the priming command.
        actor.set_target_velocity(
            self.carla.Vector3D(
                desired_vx,
                desired_vy,
                0.0,
            )
        )
        actor.apply_control(
            self.carla.VehicleControl(
                throttle=0.0,
                brake=0.0,
                steer=state["steer"],
            )
        )
        self.world.tick()

    @staticmethod
    def _assert_declared_planar_state(
        desired: Mapping[str, float],
        observed: Mapping[str, float],
    ) -> None:
        desired_vx = float(desired["speed"] * math.cos(desired["yaw"]))
        desired_vy = float(desired["speed"] * math.sin(desired["yaw"]))
        yaw_error = abs(
            (
                float(observed["yaw"])
                - float(desired["yaw"])
                + math.pi
            )
            % (2.0 * math.pi)
            - math.pi
        )
        mismatches = {}
        for key, expected, tolerance in (
            ("yaw", float(desired["yaw"]), 1e-4),
            ("vx", desired_vx, 1e-2),
            ("vy", desired_vy, 1e-2),
            ("steer", float(desired["steer"]), 1e-4),
        ):
            actual = float(observed[key])
            error = yaw_error if key == "yaw" else abs(actual - expected)
            if error > tolerance:
                mismatches[key] = {
                    "expected": expected,
                    "actual": actual,
                    "error": error,
                    "tolerance": tolerance,
                }
        if mismatches:
            raise RuntimeError(
                "CARLA did not establish the declared replay motion after "
                "physics registration: {0}".format(mismatches)
            )

    @staticmethod
    def _observed_state(actor: Any) -> dict[str, float]:
        transform = actor.get_transform()
        velocity = actor.get_velocity()
        angular_velocity = actor.get_angular_velocity()
        control = actor.get_control()
        return {
            "x": float(transform.location.x),
            "y": float(transform.location.y),
            "z": float(transform.location.z),
            "yaw": math.radians(float(transform.rotation.yaw)),
            "pitch": math.radians(float(transform.rotation.pitch)),
            "roll": math.radians(float(transform.rotation.roll)),
            "vx": float(velocity.x),
            "vy": float(velocity.y),
            "vz": float(velocity.z),
            "angular_vx": float(angular_velocity.x),
            "angular_vy": float(angular_velocity.y),
            "angular_vz": float(angular_velocity.z),
            "throttle": float(control.throttle),
            "brake": float(control.brake),
            "steer": float(control.steer),
            "gear": float(control.gear),
        }

    @staticmethod
    def _paired_planar_snapshot(
        snapshot: Mapping[str, float],
    ) -> dict[str, float]:
        # These are exactly the initial quantities consumed by the candidate
        # generator, shared-PPO feature builder, and formal planar executor.
        # Suspension compression makes z/pitch/roll/vz non-repeatable at the
        # millimetre level and they are deliberately outside this comparison.
        return {
            key: float(snapshot[key])
            for key in (
                "x",
                "y",
                "yaw",
                "vx",
                "vy",
                "steer",
                "gear",
            )
        }

    @classmethod
    def _assert_same_snapshot(
        cls,
        reference: Mapping[str, float],
        observed: Mapping[str, float],
    ) -> None:
        reference_planar = cls._paired_planar_snapshot(reference)
        observed_planar = cls._paired_planar_snapshot(observed)
        tolerances = {
            "x": 1e-3,
            "y": 1e-3,
            "yaw": 1e-4,
            "vx": 1e-2,
            "vy": 1e-2,
            "steer": 1e-4,
            "gear": 1e-4,
        }
        def snapshot_error(key: str) -> float:
            difference = (
                float(observed_planar[key])
                - float(reference_planar[key])
            )
            if key == "yaw":
                difference = (
                    difference + math.pi
                ) % (2.0 * math.pi) - math.pi
            return abs(difference)

        mismatches = {
            key: (
                float(reference_planar[key]),
                float(observed_planar[key]),
            )
            for key, tolerance in tolerances.items()
            if snapshot_error(key) > tolerance
        }
        if mismatches:
            raise RuntimeError(
                "paired replay did not reproduce the planar control snapshot: "
                f"{mismatches}"
            )

    def _behavior_agent(self, actor: Any, scenario: Any, start_index: int) -> Any:
        from cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.behavior_agent import BehaviorAgent
        from cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.local_planner import RoadOption

        agent = BehaviorAgent(actor, behavior="cautious", ignore_obstacles=True, ignore_traffic_lights=True)
        plan = []
        world_map = self.world.get_map()
        for waypoint in scenario.waypoints[max(start_index, 0):]:
            mapped = world_map.get_waypoint(self.carla.Location(x=waypoint[0], y=waypoint[1], z=waypoint[2]))
            if mapped is not None:
                plan.append((mapped, RoadOption.LANEFOLLOW))
        if len(plan) < 2:
            raise RuntimeError(f"{scenario.route_template_id}: BehaviorAgent plan is empty")
        agent.set_global_plan(plan)
        # set_global_plan() replaces the queue but leaves target_waypoint at
        # the value created by LocalPlanner.__init__.  Prime the route-only
        # queue once so candidate generation sees the declared route; discard
        # the returned BehaviorAgent PID control.
        agent._local_planner.run_step(debug=False)
        return agent

    def _initial_state(self, scenario: Any, anchor: float, perturbation: Mapping[str, float]) -> tuple[dict[str, float], np.ndarray, int]:
        reference = build_reference_trajectory(scenario, physics_dt=self.physics_dt)
        moving = np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(moving)])
        target = float(anchor) * float(cumulative.max())
        index = int(np.searchsorted(cumulative, target, side="left"))
        index = min(max(index, 0), len(reference) - 2)
        yaw = float(reference[index, 2]) + math.radians(float(perturbation["yaw_deg"]))
        lateral = float(perturbation["lateral_m"])
        x = float(reference[index, 0]) - lateral * math.sin(float(reference[index, 2]))
        y = float(reference[index, 1]) + lateral * math.cos(float(reference[index, 2]))
        speed = max(float(reference[index, 3]) * float(perturbation["speed_scale"]), 0.0)
        nearest_route_waypoint = min(
            scenario.waypoints,
            key=lambda waypoint: (
                (float(waypoint[0]) - x) ** 2
                + (float(waypoint[1]) - y) ** 2
            ),
        )
        fallback_surface_z = float(nearest_route_waypoint[2])
        road_waypoint = self.world.get_map().get_waypoint(
            self.carla.Location(
                x=x,
                y=y,
                z=fallback_surface_z,
            ),
            project_to_road=True,
        )
        surface_z = (
            float(road_waypoint.transform.location.z)
            if road_waypoint is not None
            else fallback_surface_z
        )
        state = {
            "x": x,
            "y": y,
            "z": surface_z + 0.35,
            "yaw": yaw, "speed": speed,
            "steer": float(np.clip(perturbation["steer_offset"], -1.0, 1.0)),
        }
        return state, reference, index

    def collect(
        self,
        *,
        center_positive_only: bool = False,
        completed_episode_ids: Iterable[str] = (),
        on_group_complete: (
            Callable[[Sequence[dict[str, Any]]], None] | None
        ) = None,
    ) -> list[dict[str, Any]]:
        torch = self.torch
        from cleanrl_mappo.core.dynamics_router_routeaware import compose_route_only_behavior_scores
        from cleanrl_mappo.core.route_control import select_routeaware_controls
        from cleanrl_mappo.core.shared_waypoint_ppo import (
            CANDIDATE_SAMPLE_INDICES,
            build_shared_ppo_candidate_features,
        )

        rows = []
        completed = {str(value) for value in completed_episode_ids}
        checkpoint_value = json.loads(self.critic_manifest_path.read_text(encoding="utf-8"))["critic_weights"]
        checkpoint_path = Path(checkpoint_value)
        if not checkpoint_path.is_absolute():
            checkpoint_path = self.critic_manifest_path.parent / checkpoint_path
        hashes = {
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "route_bank_sha256": sha256_file(self.route_bank),
            "dynamics_manifest_sha256": sha256_file(self.dynamics_path),
        }
        for blueprint in self.validation_blueprints:
            spec = _manifest_spec(self.dynamics_manifest, blueprint)
            generator = _make_generator(spec)
            executor_config = _make_executor_config(spec)
            physical = self.dynamics_manifest["vehicles"][blueprint]["physical"]
            critic_dynamics = torch.tensor([[
                physical["wheelbase"], physical["delta_max"], physical["delta_dot_max"],
                physical["a_max"], physical["brake_max"], physical["speed_max_operating"],
            ]], dtype=torch.float32)
            for scenario in self.scenarios:
                if center_positive_only and str(scenario.difficulty) != "nominal":
                    continue
                for anchor in ANCHOR_PROGRESS:
                    for perturbation in PERTURBATIONS:
                        if center_positive_only and int(perturbation["seed"]) != 0:
                            continue
                        desired, reference, reference_index = self._initial_state(scenario, anchor, perturbation)
                        episode_id = "{0}|{1}|{2}|{3:.2f}|{4}".format(
                            blueprint,
                            scenario.route_template_id,
                            scenario.difficulty,
                            anchor,
                            perturbation["seed"],
                        )
                        if episode_id in completed:
                            continue
                        group_start_index = len(rows)
                        drivetrain_prime_throttle = float(
                            np.clip(spec.launch_throttle_min, 0.0, 1.0)
                            if float(desired["speed"]) > 0.1
                            else 0.0
                        )
                        actor = self._spawn(
                            blueprint,
                            desired,
                            drivetrain_prime_throttle=(
                                drivetrain_prime_throttle
                            ),
                        )
                        try:
                            baseline_snapshot = self._observed_state(actor)
                            try:
                                self._assert_declared_planar_state(
                                    desired,
                                    baseline_snapshot,
                                )
                            except RuntimeError as exc:
                                raise RuntimeError(
                                    "{0}: {1}; declared_z={2:.6f}, "
                                    "observed_z={3:.6f}".format(
                                        episode_id,
                                        exc,
                                        float(desired["z"]),
                                        float(baseline_snapshot["z"]),
                                    )
                                ) from exc
                            canonical_yaw = float(
                                baseline_snapshot["yaw"]
                            )
                            canonical_vx = float(
                                baseline_snapshot["vx"]
                            )
                            canonical_vy = float(
                                baseline_snapshot["vy"]
                            )
                            canonical_speed = math.hypot(
                                canonical_vx,
                                canonical_vy,
                            )
                            canonical_v_long = (
                                canonical_vx * math.cos(canonical_yaw)
                                + canonical_vy * math.sin(canonical_yaw)
                            )
                            canonical_v_lat = (
                                -canonical_vx * math.sin(canonical_yaw)
                                + canonical_vy * math.cos(canonical_yaw)
                            )
                            canonical_state = {
                                "x": float(baseline_snapshot["x"]),
                                "y": float(baseline_snapshot["y"]),
                                "yaw": canonical_yaw,
                                "speed": canonical_speed,
                                "steer": float(
                                    baseline_snapshot["steer"]
                                ),
                            }
                            # Drivetrain priming advances the vehicle along the
                            # declared route.  Re-anchor both the speed profile
                            # and BehaviorAgent queue to the canonical observed
                            # position rather than retaining the pre-prime
                            # route index.
                            reference_index = int(
                                np.argmin(
                                    np.linalg.norm(
                                        reference[:, :2]
                                        - np.asarray(
                                            [
                                                canonical_state["x"],
                                                canonical_state["y"],
                                            ],
                                            dtype=np.float64,
                                        ),
                                        axis=1,
                                    )
                                )
                            )
                            declared_start = int(
                                min(
                                    range(len(scenario.waypoints)),
                                    key=lambda waypoint_index: (
                                        (
                                            float(
                                                scenario.waypoints[
                                                    waypoint_index
                                                ][0]
                                            )
                                            - canonical_state["x"]
                                        )
                                        ** 2
                                        + (
                                            float(
                                                scenario.waypoints[
                                                    waypoint_index
                                                ][1]
                                            )
                                            - canonical_state["y"]
                                        )
                                        ** 2
                                    ),
                                )
                            )
                            initial_hash = _state_hash(
                                {
                                    key: round(value, 8)
                                    for key, value in (
                                        self._paired_planar_snapshot(
                                            baseline_snapshot
                                        ).items()
                                    )
                                }
                            )
                            state_tensor = torch.tensor([[[
                                canonical_state["x"],
                                canonical_state["y"],
                                canonical_state["yaw"],
                                canonical_state["speed"],
                            ]]], dtype=torch.float32)
                            motion = torch.tensor([[[
                                canonical_v_long,
                                canonical_v_lat,
                                float(baseline_snapshot["gear"]),
                                canonical_state["steer"],
                            ]]], dtype=torch.float32)
                            generation_agent = self._behavior_agent(
                                actor,
                                scenario,
                                declared_start,
                            )
                            planner_ref = _planner_ref_from_agent(
                                generation_agent
                            )
                            target_speed = float(reference[reference_index, 3])
                            raw_forward = float(np.clip(2.0 * target_speed / max(spec.speed_max, 1e-6) - 1.0, -1.0, 1.0))
                            center = torch.tensor([[[raw_forward, 0.0]]], dtype=torch.float32)
                            candidate_batch = generator.generate(state_tensor, center, planner_refs=planner_ref, backend_actions=center)
                            features = build_shared_ppo_candidate_features(
                                state_tensor,
                                motion,
                                candidate_batch.candidate_states,
                                candidate_batch.candidate_waypoints,
                                critic_dynamics,
                            )
                            critic_features = effective_shared_ppo_critic_features(
                                features,
                                dynamics_conditioned=(
                                    self.critic.dynamics_conditioned
                                ),
                            )
                            with torch.no_grad():
                                values = self.critic.model(
                                    critic_features
                                ).view(-1)
                            backend = candidate_batch.candidate_backend_actions
                            center_deviation = torch.abs(backend - center.unsqueeze(2)).sum(dim=-1)
                            behavior = compose_route_only_behavior_scores(
                                state_tensor,
                                candidate_batch.candidate_waypoints,
                                planner_ref.lookahead_yaw,
                                center_deviation,
                                goal_progress_weight=BEHAVIOR_SCORE_CONFIG["router_goal_progress_weight"],
                                heading_alignment_weight=BEHAVIOR_SCORE_CONFIG["router_heading_alignment_weight"],
                                center_deviation_penalty_weight=BEHAVIOR_SCORE_CONFIG[
                                    "route_center_deviation_penalty_weight"
                                ],
                            ).view(-1)
                            frozen_waypoints = candidate_batch.candidate_waypoints.detach().clone()
                            frozen_speed_profiles = (
                                candidate_batch.candidate_states[..., :, 3]
                                .detach()
                                .clone()
                            )
                            frozen_target_speeds = (
                                candidate_batch.candidate_target_speeds
                                .detach()
                                .clone()
                            )
                        finally:
                            actor.destroy()
                            self.world.tick()

                        candidate_ids = (
                            (CENTER_POSITIVE_CANDIDATE_ID,)
                            if center_positive_only
                            else range(NUM_CANDIDATES)
                        )
                        for candidate_id in candidate_ids:
                            actor = self._spawn(
                                blueprint,
                                desired,
                                drivetrain_prime_throttle=(
                                    drivetrain_prime_throttle
                                ),
                            )
                            replay_snapshot = self._observed_state(actor)
                            try:
                                self._assert_same_snapshot(
                                    baseline_snapshot,
                                    replay_snapshot,
                                )
                                self._assert_declared_planar_state(
                                    desired,
                                    replay_snapshot,
                                )
                            except RuntimeError as exc:
                                raise RuntimeError(
                                    "{0}|candidate={1}: {2}".format(
                                        episode_id,
                                        candidate_id,
                                        exc,
                                    )
                                ) from exc
                            collision_events = []
                            collision_sensor = self.world.spawn_actor(
                                self.world.get_blueprint_library().find("sensor.other.collision"),
                                self.carla.Transform(self.carla.Location(z=1.0)), attach_to=actor,
                            )
                            collision_sensor.listen(lambda event, target=collision_events: target.append(str(event.other_actor.type_id)))
                            agent = self._behavior_agent(actor, scenario, declared_start)
                            max_lateral = 0.0
                            max_heading = 0.0
                            max_drift = 0.0
                            stuck_ticks = 0
                            max_stuck_ticks = 0
                            rollover = False
                            start_xy = np.asarray(
                                [
                                    canonical_state["x"],
                                    canonical_state["y"],
                                ],
                                dtype=np.float64,
                            )
                            # The MAPPO candidate remains 96 points for control, while the
                            # shared PPO value and the formal replay label both cover its
                            # first 80 points (2.0 s at dt=0.025).  Using all 96 points as
                            # the progress denominator would compare a 2.0-s replay with a
                            # 2.4-s route and systematically suppress progress_ratio.
                            candidate_points = _critic_evaluation_polyline(
                                frozen_waypoints[0, 0, candidate_id].numpy()
                            )
                            predicted_speed_profile = (
                                frozen_speed_profiles[
                                    0,
                                    0,
                                    candidate_id,
                                    :REPLAY_TICKS,
                                ]
                                .numpy()
                                .copy()
                            )
                            executor_target_speed = float(
                                frozen_target_speeds[
                                    0,
                                    0,
                                    candidate_id,
                                ]
                            )
                            candidate_length = float(np.linalg.norm(np.diff(candidate_points[:, :2], axis=0), axis=1).sum())
                            progress_m = 0.0
                            planned_speed_samples = []
                            actual_speed_samples = []
                            abs_speed_error_samples = []
                            throttle_samples = []
                            brake_samples = []
                            post_tick_speed_samples = []
                            tracking_errors = []
                            all_tracking_errors = []
                            tracking_sample_indices = set(
                                int(value)
                                for value in CANDIDATE_SAMPLE_INDICES
                            )
                            initial_actual_speed = float(
                                canonical_state["speed"]
                            )
                            first_tick_speed = initial_actual_speed
                            final_speed = initial_actual_speed
                            try:
                                for replay_tick in range(REPLAY_TICKS):
                                    if replay_tick == 0:
                                        current_x = float(
                                            canonical_state["x"]
                                        )
                                        current_y = float(
                                            canonical_state["y"]
                                        )
                                        current_yaw = float(
                                            canonical_state["yaw"]
                                        )
                                        speed = float(
                                            canonical_state["speed"]
                                        )
                                    else:
                                        transform = actor.get_transform()
                                        velocity = actor.get_velocity()
                                        current_x = float(transform.location.x)
                                        current_y = float(transform.location.y)
                                        current_yaw = math.radians(float(transform.rotation.yaw))
                                        speed = math.sqrt(
                                            velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2
                                        )
                                    target_speed_i = float(
                                        predicted_speed_profile[replay_tick]
                                    )
                                    current_state_tensor = torch.tensor(
                                        [[[
                                            current_x,
                                            current_y,
                                            current_yaw,
                                            speed,
                                        ]]],
                                        dtype=torch.float32,
                                    )
                                    selected_index = torch.tensor(
                                        [[candidate_id]],
                                        dtype=torch.long,
                                    )
                                    routing = SimpleNamespace(
                                        selected_candidate_idx=selected_index,
                                        all_blocked=torch.zeros(
                                            (1, 1),
                                            dtype=torch.bool,
                                        ),
                                        center_fallback=torch.zeros(
                                            (1, 1),
                                            dtype=torch.bool,
                                        ),
                                    )
                                    control_selection = select_routeaware_controls(
                                        executor_config,
                                        generator,
                                        current_state_tensor,
                                        candidate_batch,
                                        routing,
                                        effective_actions=center,
                                        center_backend_actions=center,
                                        planner_refs=_planner_ref_from_agent(
                                            agent
                                        ),
                                    )
                                    forward = float(
                                        control_selection.env_controls[
                                            0,
                                            0,
                                            0,
                                        ]
                                    )
                                    steer = float(
                                        control_selection.env_controls[
                                            0,
                                            0,
                                            1,
                                        ]
                                    )
                                    throttle = max(forward, 0.0)
                                    brake = max(-forward, 0.0)
                                    actor.apply_control(self.carla.VehicleControl(
                                        throttle=throttle,
                                        brake=brake,
                                        steer=steer,
                                    ))
                                    planned_speed_samples.append(target_speed_i)
                                    actual_speed_samples.append(speed)
                                    abs_speed_error_samples.append(abs(target_speed_i - speed))
                                    throttle_samples.append(throttle)
                                    brake_samples.append(brake)
                                    # Route-only execution advances BehaviorAgent's route
                                    # queue but deliberately does not use its PID control.
                                    try:
                                        agent._local_planner.run_step(debug=False)
                                    except Exception:
                                        pass
                                    self.world.tick()
                                    transform = actor.get_transform()
                                    velocity = actor.get_velocity()
                                    final_speed = math.sqrt(
                                        velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2
                                    )
                                    post_tick_speed_samples.append(final_speed)
                                    if replay_tick == 0:
                                        first_tick_speed = final_speed
                                    actual_xy = np.asarray([transform.location.x, transform.location.y])
                                    lateral, heading, current_progress_m = _polyline_metrics(
                                        candidate_points, actual_xy, math.radians(transform.rotation.yaw)
                                    )
                                    point_tracking_error = float(
                                        np.linalg.norm(
                                            actual_xy
                                            - candidate_points[replay_tick, :2]
                                        )
                                    )
                                    all_tracking_errors.append(point_tracking_error)
                                    if replay_tick in tracking_sample_indices:
                                        tracking_errors.append(point_tracking_error)
                                    progress_m = max(progress_m, current_progress_m)
                                    max_lateral = max(max_lateral, lateral)
                                    max_heading = max(max_heading, heading)
                                    max_drift = max(max_drift, float(np.linalg.norm(actual_xy - start_xy)))
                                    rollover = rollover or abs(transform.rotation.roll) > 60.0 or abs(transform.rotation.pitch) > 60.0
                                    stuck_ticks = stuck_ticks + 1 if target_speed_i > 1.0 and speed < 0.1 else 0
                                    max_stuck_ticks = max(max_stuck_ticks, stuck_ticks)
                            finally:
                                collision_sensor.stop()
                                collision_sensor.destroy()
                                actor.destroy()
                                self.world.tick()
                            progress_ratio = progress_m / max(candidate_length, 1e-6)
                            stuck = max_stuck_ticks >= int(round(0.5 / self.physics_dt))
                            static_collision = any(
                                _is_static_collision_type(actor_type)
                                for actor_type in collision_events
                            )
                            if len(tracking_errors) != len(
                                CANDIDATE_SAMPLE_INDICES
                            ):
                                raise RuntimeError(
                                    "{0}|candidate={1}: expected {2} tracking "
                                    "samples, got {3}".format(
                                        episode_id,
                                        candidate_id,
                                        len(CANDIDATE_SAMPLE_INDICES),
                                        len(tracking_errors),
                                    )
                                )
                            if len(all_tracking_errors) != REPLAY_TICKS:
                                raise RuntimeError(
                                    "{0}|candidate={1}: expected {2} full-replay "
                                    "tracking samples, got {3}".format(
                                        episode_id,
                                        candidate_id,
                                        REPLAY_TICKS,
                                        len(all_tracking_errors),
                                    )
                                )
                            catastrophic_failure = bool(
                                static_collision or rollover or stuck
                            )
                            realized_return_2s, mean_tracking_reward = (
                                compute_realized_tracking_return(
                                    tracking_errors,
                                    catastrophic_failure=(
                                        catastrophic_failure
                                    ),
                                )
                            )
                            mean_tracking_error = float(
                                np.mean(tracking_errors)
                            )
                            p95_tracking_error = float(
                                np.percentile(tracking_errors, 95)
                            )
                            max_tracking_error = float(
                                np.max(tracking_errors)
                            )
                            waypoint_hit_rates = compute_waypoint_hit_rates(
                                all_tracking_errors
                            )
                            quality_class, reason = classify_candidate_execution(
                                max_tracking_error_m=max_tracking_error,
                                static_collision=static_collision,
                                rollover=rollover,
                                stuck=stuck,
                            )
                            feasible = quality_class == QUALITY_RELIABLE
                            speed_bin, calibration_eligible = _speed_bin(
                                executor_target_speed
                            )
                            mean_actual_speed = float(
                                np.mean(actual_speed_samples)
                            )
                            if executor_target_speed > 0.1:
                                speed_retention_ratio = (
                                    mean_actual_speed
                                    / executor_target_speed
                                )
                            else:
                                speed_retention_ratio = (
                                    1.0
                                    if mean_actual_speed <= 0.1
                                    else 0.0
                                )
                            rows.append({
                                "episode_id": episode_id, "candidate_id": candidate_id,
                                "blueprint": blueprint, "route_template_id": scenario.route_template_id,
                                "family": scenario.family, "difficulty": scenario.difficulty,
                                "anchor_progress": anchor, "perturbation_seed": perturbation["seed"],
                                "initial_state_sha256": initial_hash,
                                "value": float(values[candidate_id]), "behavior_score": float(behavior[candidate_id]),
                                "center_deviation": float(center_deviation.view(-1)[candidate_id]),
                                "feasible": int(feasible),
                                "candidate_quality_class": quality_class,
                                "catastrophic_failure": int(
                                    catastrophic_failure
                                ),
                                "realized_return_2s": realized_return_2s,
                                "mean_tracking_reward": mean_tracking_reward,
                                "mean_tracking_error_m": mean_tracking_error,
                                "p95_tracking_error_m": p95_tracking_error,
                                "max_tracking_error_m": max_tracking_error,
                                "tracking_sample_count": len(
                                    tracking_errors
                                ),
                                "tracking_errors_m_json": json.dumps(
                                    [float(value) for value in all_tracking_errors],
                                    separators=(",", ":"),
                                ),
                                "tracking_error_dt_s": self.physics_dt,
                                **waypoint_hit_rates,
                                "noncatastrophic": int(
                                    not catastrophic_failure
                                ),
                                "speed_retention_ratio": (
                                    speed_retention_ratio
                                ),
                                "speed_bin": speed_bin,
                                "calibration_eligible": int(
                                    calibration_eligible
                                ),
                                "critic_rank_in_group": 1,
                                "return_rank_in_group": 1,
                                "candidate_length_m": candidate_length,
                                "progress_ratio": progress_ratio,
                                "max_lateral_error_m": max_lateral, "max_heading_error_rad": max_heading,
                                "static_collision": int(static_collision), "rollover": int(rollover),
                                "stuck": int(stuck), "termination_reason": reason,
                                "mean_planned_speed_mps": float(np.mean(planned_speed_samples)),
                                "executor_target_speed_mps": executor_target_speed,
                                "mean_predicted_speed_mps": float(
                                    np.mean(predicted_speed_profile)
                                ),
                                "initial_actual_speed_mps": initial_actual_speed,
                                "first_tick_speed_mps": first_tick_speed,
                                "minimum_actual_speed_mps": float(
                                    np.min(
                                        [
                                            *actual_speed_samples,
                                            *post_tick_speed_samples,
                                        ]
                                    )
                                ),
                                "mean_actual_speed_mps": mean_actual_speed,
                                "mean_abs_speed_error_mps": float(np.mean(abs_speed_error_samples)),
                                "max_abs_speed_error_mps": float(np.max(abs_speed_error_samples)),
                                "mean_throttle": float(np.mean(throttle_samples)),
                                "mean_brake": float(np.mean(brake_samples)),
                                "final_speed_mps": final_speed,
                                "drivetrain_prime_throttle": (
                                    drivetrain_prime_throttle
                                ),
                                "critic_speed_profile_source": CRITIC_SPEED_PROFILE_SOURCE,
                                "critic_input_sha256": _tensor_sha256(
                                    critic_features[0, 0, candidate_id]
                                ),
                                "executor_config_sha256": _executor_config_sha256(),
                                **hashes,
                                "execution_mode": BEHAVIOR_VALIDATION_EXECUTION_MODE,
                            })
                        group_rows = rows[group_start_index:]
                        annotate_group_ranks(group_rows)
                        if on_group_complete is not None:
                            on_group_complete(group_rows)
        if center_positive_only:
            validate_center_preflight_rows(
                rows,
                expected_blueprints=self.validation_blueprints,
            )
        else:
            validate_partial_validation_rows(
                rows,
                expected_blueprints=self.validation_blueprints,
            )
        return rows


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Collect paired validation with the formal MAPPO selected-controls "
            "executor"
        )
    )
    parser.add_argument("--scenario-bank", default=str(root / "research/offline_critic_pretrain/assets/shared_ppo_v1/town03_route_bank_v1.json"))
    parser.add_argument("--vehicle-dynamics-manifest", default=str(root / "artifacts/shared_ppo_v1/dynamics/vehicle_dynamics_manifest_v3.json"))
    parser.add_argument("--vehicle-split-manifest", default=str(root / "artifacts/shared_ppo_v1/vehicle_split_8_2_4_v1.json"))
    parser.add_argument("--critic-manifest", required=True)
    parser.add_argument(
        "--output",
        default=str(
            root
            / "artifacts/shared_ppo_v1/calibration"
            / "behavior_route_only_validation_formal_executor_v8.csv"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--no-rendering", action="store_true")
    parser.add_argument(
        "--skip-center-preflight",
        action="store_true",
        help="skip the 56-row center-candidate data-integrity preflight",
    )
    parser.add_argument(
        "--flush-every-groups",
        type=int,
        default=10,
        help=(
            "atomically persist every N complete five-candidate groups "
            "(default: 10 groups / 50 rows)"
        ),
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="discard an existing v8 output CSV instead of resuming it",
    )
    return parser.parse_args()


def _write_validation_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(VALIDATION_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def _read_resumable_validation_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        observed_columns = tuple(reader.fieldnames or ())
        if observed_columns not in {
            VALIDATION_COLUMNS,
            PRE_DIVERGENCE_VALIDATION_COLUMNS,
            LEGACY_VALIDATION_COLUMNS,
        }:
            raise ValueError(
                "existing validation CSV columns do not match the supported formal schema; "
                "use --restart only if intentionally discarding it"
            )
        return [dict(row) for row in reader]


class BatchedValidationCsvWriter:
    """Atomic, resumable CSV snapshots flushed after complete group batches."""

    def __init__(
        self,
        path: Path,
        *,
        flush_every_groups: int,
        expected_blueprints: Sequence[str],
        restart: bool,
    ) -> None:
        if int(flush_every_groups) <= 0:
            raise ValueError("--flush-every-groups must be positive")
        self.path = path
        self.flush_every_groups = int(flush_every_groups)
        self.expected_blueprints = tuple(expected_blueprints)
        if restart and self.path.exists():
            self.path.unlink()
        self.persisted_rows = _read_resumable_validation_csv(
            self.path
        )
        validate_partial_validation_rows(
            self.persisted_rows,
            expected_blueprints=self.expected_blueprints,
        )
        self.completed_episode_ids = {
            str(row["episode_id"]) for row in self.persisted_rows
        }
        self.pending_rows: list[dict[str, Any]] = []
        self.pending_episode_ids: set[str] = set()
        self.total_expected_groups = (
            len(self.expected_blueprints)
            * 21
            * len(ANCHOR_PROGRESS)
            * len(PERTURBATIONS)
        )

    def add_group(
        self,
        group_rows: Sequence[dict[str, Any]],
    ) -> None:
        if len(group_rows) != NUM_CANDIDATES:
            raise ValueError(
                "incremental writer only accepts complete five-candidate groups"
            )
        episode_ids = {
            str(row["episode_id"]) for row in group_rows
        }
        if len(episode_ids) != 1:
            raise ValueError(
                "incremental writer received rows from multiple episodes"
            )
        episode_id = next(iter(episode_ids))
        if (
            episode_id in self.completed_episode_ids
            or episode_id in self.pending_episode_ids
        ):
            raise ValueError(
                f"incremental writer received duplicate episode {episode_id}"
            )
        validate_partial_validation_rows(
            group_rows,
            expected_blueprints=self.expected_blueprints,
        )
        self.pending_rows.extend(dict(row) for row in group_rows)
        self.pending_episode_ids.add(episode_id)
        if len(self.pending_episode_ids) >= self.flush_every_groups:
            self.flush()

    def flush(self) -> None:
        if not self.pending_rows:
            return
        combined = [*self.persisted_rows, *self.pending_rows]
        validate_partial_validation_rows(
            combined,
            expected_blueprints=self.expected_blueprints,
        )
        _write_validation_csv(self.path, combined)
        self.persisted_rows = combined
        self.completed_episode_ids.update(
            self.pending_episode_ids
        )
        self.pending_rows = []
        self.pending_episode_ids = set()
        completed_groups = len(self.completed_episode_ids)
        print(
            json.dumps(
                {
                    "checkpoint_written": str(self.path.resolve()),
                    "completed_groups": completed_groups,
                    "total_groups": self.total_expected_groups,
                    "rows_on_disk": len(self.persisted_rows),
                    "remaining_groups": max(
                        self.total_expected_groups - completed_groups,
                        0,
                    ),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    print(
        "BehaviorAgent PID disabled / formal selected-controls active",
        flush=True,
    )
    collector = BehaviorRouteOnlyCollector(args)
    writer: BatchedValidationCsvWriter | None = None
    resumed_groups = 0
    new_rows: list[dict[str, Any]] = []
    try:
        writer = BatchedValidationCsvWriter(
            output,
            flush_every_groups=args.flush_every_groups,
            expected_blueprints=collector.validation_blueprints,
            restart=bool(args.restart),
        )
        resumed_groups = len(writer.completed_episode_ids)
        if resumed_groups:
            print(
                json.dumps(
                    {
                        "resume_output": str(output.resolve()),
                        "completed_groups_on_disk": resumed_groups,
                        "rows_on_disk": len(writer.persisted_rows),
                        "flush_every_groups": (
                            writer.flush_every_groups
                        ),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        preflight_output = output.with_name(
            output.stem + "_center_preflight.csv"
        )
        reusable_preflight = False
        if (
            resumed_groups
            and not args.skip_center_preflight
            and preflight_output.exists()
        ):
            saved_preflight = _read_resumable_validation_csv(
                preflight_output
            )
            validate_center_preflight_rows(
                saved_preflight,
                expected_blueprints=collector.validation_blueprints,
            )
            for key in (
                "executor_config_sha256",
                "checkpoint_sha256",
                "route_bank_sha256",
                "dynamics_manifest_sha256",
            ):
                if {
                    str(row[key]) for row in saved_preflight
                } != {
                    str(row[key]) for row in writer.persisted_rows
                }:
                    raise ValueError(
                        "saved center preflight does not match the "
                        f"resumable full-validation {key}"
                    )
            reusable_preflight = True
        if not args.skip_center_preflight and not reusable_preflight:
            preflight_rows = collector.collect(center_positive_only=True)
            _write_validation_csv(preflight_output, preflight_rows)
            quality_counts = {
                quality: sum(
                    str(row["candidate_quality_class"]) == quality
                    for row in preflight_rows
                )
                for quality in (
                    QUALITY_RELIABLE,
                    QUALITY_BORDERLINE,
                    QUALITY_GROSS_FAILURE,
                )
            }
            print(
                json.dumps(
                    {
                        "center_preflight_output": str(preflight_output.resolve()),
                        "rows": len(preflight_rows),
                        "integrity_status": "passed",
                        "quality_counts_diagnostic_only": quality_counts,
                        "termination_reasons": {
                            reason: sum(
                                1
                                for row in preflight_rows
                                if str(row["termination_reason"]) == reason
                            )
                            for reason in sorted(
                                {
                                    str(row["termination_reason"])
                                    for row in preflight_rows
                                }
                            )
                        },
                        "mean_progress_ratio": float(
                            np.mean(
                                [
                                    float(row["progress_ratio"])
                                    for row in preflight_rows
                                ]
                            )
                        ),
                        "mean_realized_return_2s": float(
                            np.mean(
                                [
                                    float(row["realized_return_2s"])
                                    for row in preflight_rows
                                ]
                            )
                        ),
                        "mean_tracking_error_m": float(
                            np.mean(
                                [
                                    float(row["mean_tracking_error_m"])
                                    for row in preflight_rows
                                ]
                            )
                        ),
                        "mean_target_speed_mps": float(
                            np.mean(
                                [
                                    float(row["executor_target_speed_mps"])
                                    for row in preflight_rows
                                ]
                            )
                        ),
                        "mean_actual_speed_mps": float(
                            np.mean(
                                [
                                    float(row["mean_actual_speed_mps"])
                                    for row in preflight_rows
                                ]
                            )
                        ),
                        "mean_first_tick_speed_mps": float(
                            np.mean(
                                [
                                    float(row["first_tick_speed_mps"])
                                    for row in preflight_rows
                                ]
                            )
                        ),
                        "mean_minimum_speed_mps": float(
                            np.mean(
                                [
                                    float(row["minimum_actual_speed_mps"])
                                    for row in preflight_rows
                                ]
                            )
                        ),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        elif reusable_preflight:
            print(
                "Resume detected: reusing the matching center "
                "data-integrity preflight.",
                flush=True,
            )
        new_rows = collector.collect(
            completed_episode_ids=writer.completed_episode_ids,
            on_group_complete=writer.add_group,
        )
    finally:
        try:
            if writer is not None:
                writer.flush()
        finally:
            collector.close()
    if writer is None:
        raise RuntimeError("incremental validation writer was not initialized")
    all_rows = writer.persisted_rows
    validate_validation_rows(
        all_rows,
        expected_blueprints=collector.validation_blueprints,
    )
    print(
        json.dumps(
            {
                "output": str(output.resolve()),
                "rows": len(all_rows),
                "paired_groups": len(
                    {
                        str(row["episode_id"])
                        for row in all_rows
                    }
                ),
                "resumed_groups": resumed_groups,
                "new_rows": len(new_rows),
                "status": "complete",
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
