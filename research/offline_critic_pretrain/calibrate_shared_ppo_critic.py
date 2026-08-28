"""Calibrate shared-PPO value normalization for continuous Router scoring."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .behavior_route_only_validation import (
    BEHAVIOR_SCORE_CONFIG,
    BEHAVIOR_VALIDATION_EXECUTION_MODE,
    LEGACY_BEHAVIOR_VALIDATION_EXECUTION_MODE,
    CENTER_POSITIVE_CANDIDATE_ID,
    CRITIC_SPEED_PROFILE_SOURCE,
    FORMAL_EXECUTOR_CONFIG,
    NUM_CANDIDATES,
    QUALITY_BORDERLINE,
    QUALITY_GROSS_FAILURE,
    QUALITY_RELIABLE,
    VALIDATION_COLUMNS,
    LEGACY_VALIDATION_COLUMNS,
    _executor_config_sha256,
    validate_validation_rows,
)
from .formal_asset_protocol import sha256_file


CONTINUOUS_BEHAVIOR_TEMPERATURE = 1.0
CONTINUOUS_VALUE_TEMPERATURE = 1.0
PRIMARY_SPEED_BIN = "primary_intersection_1_4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate shared-PPO return ranking and calibrate continuous "
            "value scoring on validation vehicles"
        )
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--validation-csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--min-reliable-coverage",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--min-ranking-auc",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--min-groups-retaining-reliable",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--min-lowest-value-lower-return-rate",
        type=float,
        default=0.50,
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=1)
    return parser.parse_args()


def _load_rows(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    # Both the legacy v6 CSV and the new metric-augmented v8 CSV are valid
    # calibration inputs.  The additional waypoint-hit fields are descriptive
    # metrics and are not required by the value calibration itself.
    required = set(LEGACY_VALIDATION_COLUMNS)
    if not rows or not required.issubset(rows[0]):
        raise ValueError(
            "validation CSV does not satisfy the legacy or metric-augmented formal-executor schema"
        )
    return rows


def _binary_auroc(values: np.ndarray, positive_mask: np.ndarray) -> float:
    positive = values[positive_mask]
    negative = values[~positive_mask]
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    comparisons = (
        (positive[:, None] > negative[None, :]).mean()
        + 0.5 * (positive[:, None] == negative[None, :]).mean()
    )
    return float(comparisons)


def _average_precision(values: np.ndarray, positive_mask: np.ndarray) -> float:
    if not np.any(positive_mask):
        return float("nan")
    order = np.argsort(-values, kind="mergesort")
    labels = positive_mask[order].astype(np.float64)
    precision = np.cumsum(labels) / np.arange(1, len(labels) + 1)
    return float(np.sum(precision * labels) / labels.sum())


def _rank_average(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.size < 2 or np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    return _correlation(_rank_average(left), _rank_average(right))


def _pairwise_concordance(
    values: np.ndarray,
    realized_returns: np.ndarray,
) -> float | None:
    scores = []
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            return_delta = realized_returns[left] - realized_returns[right]
            if abs(float(return_delta)) <= 1e-12:
                continue
            value_delta = values[left] - values[right]
            if abs(float(value_delta)) <= 1e-12:
                scores.append(0.5)
            else:
                scores.append(
                    1.0
                    if np.sign(value_delta) == np.sign(return_delta)
                    else 0.0
                )
    return float(np.mean(scores)) if scores else None


def _group_indices(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(str(row["episode_id"]), []).append(index)
    return {
        episode_id: np.asarray(indices, dtype=np.int64)
        for episode_id, indices in groups.items()
    }


def _primary_group_mask(
    rows: Sequence[Mapping[str, Any]],
    groups: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    mask = np.zeros(len(rows), dtype=bool)
    primary_episode_ids = []
    candidate_ids = np.asarray(
        [int(row["candidate_id"]) for row in rows],
        dtype=np.int64,
    )
    for episode_id, indices in groups.items():
        center = indices[
            np.flatnonzero(
                candidate_ids[indices] == CENTER_POSITIVE_CANDIDATE_ID
            )[0]
        ]
        if str(rows[int(center)]["speed_bin"]) == PRIMARY_SPEED_BIN:
            mask[indices] = True
            primary_episode_ids.append(episode_id)
    return mask, primary_episode_ids


def _choose_screening_gate(
    normalized_values: np.ndarray,
    reliable: np.ndarray,
    gross_failure: np.ndarray,
    *,
    row_mask: np.ndarray,
    min_reliable_coverage: float,
) -> tuple[float, float, float]:
    reliable_mask = row_mask & reliable
    gross_mask = row_mask & gross_failure
    if not np.any(reliable_mask) or not np.any(gross_mask):
        raise ValueError(
            "primary-speed calibration requires both reliable and gross-failure candidates"
        )
    fit_values = normalized_values[row_mask & (reliable | gross_failure)]
    candidates = np.unique(
        np.concatenate(
            [
                fit_values,
                [fit_values.min() - 1e-6, fit_values.max() + 1e-6],
            ]
        )
    )
    best = None
    for threshold in candidates:
        released = normalized_values >= threshold
        reliable_coverage = float(np.mean(released[reliable_mask]))
        gross_rejection = float(np.mean(~released[gross_mask]))
        candidate = (
            float(threshold),
            reliable_coverage,
            gross_rejection,
        )
        if reliable_coverage >= min_reliable_coverage and (
            best is None
            or (gross_rejection, reliable_coverage, -float(threshold))
            > (best[2], best[1], -best[0])
        ):
            best = candidate
    if best is None:
        raise ValueError(
            "no value threshold satisfies the reliable-candidate coverage constraint"
        )
    return best


def _group_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    values: np.ndarray,
    realized_returns: np.ndarray,
    quality: np.ndarray,
    *,
    row_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    groups = _group_indices(rows)
    candidate_ids = np.asarray(
        [int(row["candidate_id"]) for row in rows],
        dtype=np.int64,
    )
    pair_scores = []
    spearman_scores = []
    lowest_value_lower_return = []
    top_critic_returns = []
    center_returns = []
    bottom1_reliable_before = 0
    bottom1_reliable_after = 0
    bottom1_gross_before = 0
    bottom1_gross_removed = 0
    groups_with_reliable = 0
    groups_retaining_reliable = 0
    evaluated_groups = 0
    complete_group_ids = []
    for episode_id, full_indices in groups.items():
        if row_mask is not None:
            if not np.all(row_mask[full_indices]):
                continue
        if len(full_indices) != NUM_CANDIDATES:
            continue
        indices = full_indices
        evaluated_groups += 1
        complete_group_ids.append(episode_id)
        group_values = values[indices]
        group_returns = realized_returns[indices]
        pair_score = _pairwise_concordance(
            group_values,
            group_returns,
        )
        if pair_score is not None:
            pair_scores.append(pair_score)
        group_spearman = _spearman(group_values, group_returns)
        if np.isfinite(group_spearman):
            spearman_scores.append(group_spearman)
        lowest = int(np.argmin(group_values))
        retained = np.ones(NUM_CANDIDATES, dtype=bool)
        retained[lowest] = False
        lowest_value_lower_return.append(
            bool(group_returns[lowest] < np.mean(group_returns[retained]))
        )
        top_critic_returns.append(float(group_returns[np.argmax(group_values)]))
        center_position = np.flatnonzero(
            candidate_ids[indices] == CENTER_POSITIVE_CANDIDATE_ID
        )
        if center_position.size:
            center_returns.append(
                float(group_returns[int(center_position[0])])
            )
        group_reliable = quality[indices] == QUALITY_RELIABLE
        group_gross = quality[indices] == QUALITY_GROSS_FAILURE
        bottom1_reliable_before += int(group_reliable.sum())
        bottom1_reliable_after += int(group_reliable[retained].sum())
        bottom1_gross_before += int(group_gross.sum())
        bottom1_gross_removed += int(group_gross[lowest])
        if np.any(group_reliable):
            groups_with_reliable += 1
            groups_retaining_reliable += int(
                np.any(group_reliable[retained])
            )
    return {
        "paired_episode_groups": evaluated_groups,
        "evaluated_group_ids": complete_group_ids,
        "within_group_pairwise_auc": (
            float(np.mean(pair_scores)) if pair_scores else float("nan")
        ),
        "group_pairwise_auc_values": pair_scores,
        "mean_within_group_spearman": (
            float(np.mean(spearman_scores))
            if spearman_scores
            else float("nan")
        ),
        "lowest_value_lower_than_retained_mean_return_rate": (
            float(np.mean(lowest_value_lower_return))
            if lowest_value_lower_return
            else float("nan")
        ),
        "mean_top_critic_realized_return": (
            float(np.mean(top_critic_returns))
            if top_critic_returns
            else float("nan")
        ),
        "mean_center_realized_return": (
            float(np.mean(center_returns))
            if center_returns
            else float("nan")
        ),
        "bottom1_reliable_coverage": (
            bottom1_reliable_after / bottom1_reliable_before
            if bottom1_reliable_before
            else float("nan")
        ),
        "bottom1_gross_failure_rejection_rate": (
            bottom1_gross_removed / bottom1_gross_before
            if bottom1_gross_before
            else float("nan")
        ),
        "random_bottom1_expected_rejection_rate": (
            1.0 / NUM_CANDIDATES
        ),
        "groups_with_reliable": groups_with_reliable,
        "groups_retaining_reliable_rate": (
            groups_retaining_reliable / groups_with_reliable
            if groups_with_reliable
            else float("nan")
        ),
    }


def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    samples: int,
    seed: int,
) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "mean": float("nan"),
            "lower_95": float("nan"),
            "upper_95": float("nan"),
        }
    rng = np.random.default_rng(int(seed))
    draws = rng.choice(
        array,
        size=(max(int(samples), 1), array.size),
        replace=True,
    ).mean(axis=1)
    return {
        "mean": float(array.mean()),
        "lower_95": float(np.quantile(draws, 0.025)),
        "upper_95": float(np.quantile(draws, 0.975)),
    }


def _gate_group_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    released: np.ndarray,
    quality: np.ndarray,
    *,
    row_mask: np.ndarray,
) -> dict[str, float | int]:
    groups = _group_indices(rows)
    groups_with_reliable = 0
    groups_retaining_reliable = 0
    all_blocked = 0
    for indices in groups.values():
        if not np.all(row_mask[indices]):
            continue
        reliable = quality[indices] == QUALITY_RELIABLE
        if np.any(reliable):
            groups_with_reliable += 1
            groups_retaining_reliable += int(
                np.any(released[indices] & reliable)
            )
        all_blocked += int(not np.any(released[indices]))
    return {
        "groups_with_reliable": groups_with_reliable,
        "groups_retaining_reliable_rate": (
            groups_retaining_reliable / groups_with_reliable
            if groups_with_reliable
            else float("nan")
        ),
        "all_blocked_group_count": all_blocked,
    }


def _breakdown(
    rows: Sequence[Mapping[str, Any]],
    values: np.ndarray,
    realized_returns: np.ndarray,
    quality: np.ndarray,
    key: str,
) -> dict[str, dict[str, float | int]]:
    def optional_mean(index: np.ndarray, key: str) -> float:
        values = []
        for row, selected in zip(rows, index):
            if selected and row.get(key, "") not in (None, ""):
                values.append(float(row[key]))
        return float(np.mean(values)) if values else float("nan")

    result = {}
    labels = sorted({str(row[key]) for row in rows})
    for label in labels:
        index = np.asarray(
            [str(row[key]) == label for row in rows],
            dtype=bool,
        )
        result[label] = {
            "rows": int(index.sum()),
            "reliable_rate": float(
                np.mean(quality[index] == QUALITY_RELIABLE)
            ),
            "borderline_rate": float(
                np.mean(quality[index] == QUALITY_BORDERLINE)
            ),
            "gross_failure_rate": float(
                np.mean(quality[index] == QUALITY_GROSS_FAILURE)
            ),
            "mean_value": float(values[index].mean()),
            "mean_realized_return_2s": float(
                realized_returns[index].mean()
            ),
            "value_return_spearman": _spearman(
                values[index],
                realized_returns[index],
            ),
            "mean_waypoint_hit_rate_1p0m": optional_mean(
                index, "waypoint_hit_rate_1p0m"
            ),
            "mean_waypoint_hit_rate_1p5m": optional_mean(
                index, "waypoint_hit_rate_1p5m"
            ),
            "mean_waypoint_hit_rate_2p0m": optional_mean(
                index, "waypoint_hit_rate_2p0m"
            ),
            "noncatastrophic_rate": optional_mean(
                index, "noncatastrophic"
            ),
        }
    return result


def _calibrate(args: argparse.Namespace) -> None:
    from cleanrl_mappo.core.shared_waypoint_ppo import (
        CANDIDATE_SAMPLE_INDICES,
    )

    manifest_path = Path(args.manifest).expanduser().resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = _load_rows(args.validation_csv)
    expected = set(payload.get("validation_vehicle_blueprints", []))
    observed = {str(row["blueprint"]) for row in rows}
    if expected and observed != expected:
        raise ValueError(
            "validation CSV blueprints do not exactly match the frozen validation split"
        )
    validate_validation_rows(
        rows,
        expected_blueprints=sorted(expected or observed),
    )
    execution_modes = {str(row["execution_mode"]) for row in rows}
    if len(execution_modes) != 1 or not execution_modes.issubset(
        {
            LEGACY_BEHAVIOR_VALIDATION_EXECUTION_MODE,
            BEHAVIOR_VALIDATION_EXECUTION_MODE,
        }
    ):
        raise ValueError(
            "validation CSV execution mode is not a supported formal selected-controls chain"
        )
    speed_sources = {
        str(row["critic_speed_profile_source"]) for row in rows
    }
    if speed_sources != {CRITIC_SPEED_PROFILE_SOURCE}:
        raise ValueError(
            "validation CSV does not use the formal candidate-state speed profile"
        )
    executor_hashes = {
        str(row["executor_config_sha256"]) for row in rows
    }
    if executor_hashes != {_executor_config_sha256()}:
        raise ValueError(
            "validation CSV formal executor configuration hash mismatch"
        )
    for csv_key, manifest_key in (
        ("route_bank_sha256", "route_bank_sha256"),
        ("dynamics_manifest_sha256", "dynamics_manifest_sha256"),
    ):
        observed_hashes = {str(row[csv_key]) for row in rows}
        if (
            len(observed_hashes) != 1
            or next(iter(observed_hashes))
            != str(payload.get(manifest_key))
        ):
            raise ValueError(
                f"validation CSV {csv_key} does not match shared-PPO manifest"
            )
    checkpoint_value = Path(str(payload["critic_weights"]))
    if not checkpoint_value.is_absolute():
        checkpoint_value = manifest_path.parent / checkpoint_value
    checkpoint_hashes = {
        str(row["checkpoint_sha256"]) for row in rows
    }
    if checkpoint_hashes != {sha256_file(checkpoint_value)}:
        raise ValueError(
            "validation CSV checkpoint hash does not match shared-PPO manifest"
        )

    values = np.asarray(
        [float(row["value"]) for row in rows],
        dtype=np.float64,
    )
    realized_returns = np.asarray(
        [float(row["realized_return_2s"]) for row in rows],
        dtype=np.float64,
    )
    quality = np.asarray(
        [str(row["candidate_quality_class"]) for row in rows],
        dtype=object,
    )
    reliable = quality == QUALITY_RELIABLE
    gross_failure = quality == QUALITY_GROSS_FAILURE
    borderline = quality == QUALITY_BORDERLINE
    groups = _group_indices(rows)
    primary_mask, primary_episode_ids = _primary_group_mask(rows, groups)
    if not np.any(primary_mask):
        raise ValueError(
            "validation CSV contains no complete primary-speed candidate groups"
        )
    value_mean = float(values[primary_mask].mean())
    value_std = max(float(values[primary_mask].std()), 1e-6)
    normalized = (values - value_mean) / value_std
    threshold, reliable_coverage, gross_rejection = (
        _choose_screening_gate(
            normalized,
            reliable,
            gross_failure,
            row_mask=primary_mask,
            min_reliable_coverage=float(
                args.min_reliable_coverage
            ),
        )
    )
    released = normalized >= threshold
    primary_label_mask = primary_mask & (reliable | gross_failure)
    primary_reliable = reliable[primary_label_mask]
    group_diagnostics = _group_diagnostics(
        rows,
        values,
        realized_returns,
        quality,
        row_mask=primary_mask,
    )
    pairwise_ci = _bootstrap_mean_ci(
        group_diagnostics.pop("group_pairwise_auc_values"),
        samples=int(args.bootstrap_samples),
        seed=int(args.bootstrap_seed),
    )
    gate_group_diagnostics = _gate_group_diagnostics(
        rows,
        released,
        quality,
        row_mask=primary_mask,
    )

    def optional_mean(key: str) -> float:
        values_for_key = [
            float(row[key])
            for row, selected in zip(rows, primary_mask)
            if selected and row.get(key, "") not in (None, "")
        ]
        return float(np.mean(values_for_key)) if values_for_key else float("nan")

    diagnostics = _json_safe({
        "validation_objective": (
            "two_second_realized_tracking_return_and_continuous_value_ranking"
        ),
        "primary_speed_group_rule": (
            "center candidate executor target speed in [1,4] m/s"
        ),
        "primary_episode_groups": len(primary_episode_ids),
        "primary_rows": int(primary_mask.sum()),
        "primary_reliable_rows": int(
            np.sum(primary_mask & reliable)
        ),
        "primary_borderline_rows": int(
            np.sum(primary_mask & borderline)
        ),
        "primary_gross_failure_rows": int(
            np.sum(primary_mask & gross_failure)
        ),
        "value_realized_return_pearson": _correlation(
            values[primary_mask],
            realized_returns[primary_mask],
        ),
        "value_realized_return_spearman": _spearman(
            values[primary_mask],
            realized_returns[primary_mask],
        ),
        "reliable_vs_gross_auroc": _binary_auroc(
            values[primary_label_mask],
            primary_reliable,
        ),
        "reliable_vs_gross_auprc": _average_precision(
            values[primary_label_mask],
            primary_reliable,
        ),
        "within_group_pairwise_auc_bootstrap": pairwise_ci,
        **group_diagnostics,
        "gate_reliable_coverage": reliable_coverage,
        "gate_reliable_false_rejection_rate": (
            1.0 - reliable_coverage
        ),
        "gate_gross_failure_rejection_rate": gross_rejection,
        "mean_waypoint_hit_rate_1p0m": optional_mean(
            "waypoint_hit_rate_1p0m"
        ),
        "mean_waypoint_hit_rate_1p5m": optional_mean(
            "waypoint_hit_rate_1p5m"
        ),
        "mean_waypoint_hit_rate_2p0m": optional_mean(
            "waypoint_hit_rate_2p0m"
        ),
        "noncatastrophic_rate": optional_mean("noncatastrophic"),
        **{
            f"gate_{key}": value
            for key, value in gate_group_diagnostics.items()
        },
        "by_vehicle": _breakdown(
            rows,
            values,
            realized_returns,
            quality,
            "blueprint",
        ),
        "by_family": _breakdown(
            rows,
            values,
            realized_returns,
            quality,
            "family",
        ),
        "by_difficulty": _breakdown(
            rows,
            values,
            realized_returns,
            quality,
            "difficulty",
        ),
        "by_speed_bin": _breakdown(
            rows,
            values,
            realized_returns,
            quality,
            "speed_bin",
        ),
    })
    acceptance = {
        "primary_contains_reliable_and_gross_failure": bool(
            np.any(primary_mask & reliable)
            and np.any(primary_mask & gross_failure)
        ),
        "within_group_pairwise_auc": bool(
            np.isfinite(
                group_diagnostics["within_group_pairwise_auc"]
            )
            and group_diagnostics["within_group_pairwise_auc"]
            > float(args.min_ranking_auc)
        ),
        "lowest_value_has_lower_realized_return": bool(
            np.isfinite(
                group_diagnostics[
                    "lowest_value_lower_than_retained_mean_return_rate"
                ]
            )
            and group_diagnostics[
                "lowest_value_lower_than_retained_mean_return_rate"
            ]
            > float(args.min_lowest_value_lower_return_rate)
        ),
    }
    accepted = all(acceptance.values())
    validation_protocol_version = (
        "formal_executor_v8_waypoint_hit_metrics"
        if BEHAVIOR_VALIDATION_EXECUTION_MODE in execution_modes
        else "formal_executor_v6_legacy_metrics"
    )
    payload["calibration"] = {
        "calibrated_with_formal_executor": bool(accepted),
        "formal_executor_validation_completed": True,
        "validation_protocol_version": validation_protocol_version,
        "validation_csv": str(
            Path(args.validation_csv).expanduser().resolve()
        ),
        "validation_csv_sha256": sha256_file(
            args.validation_csv
        ),
        "validation_rows": len(rows),
        "paired_episode_groups": len(groups),
        "value_mean": value_mean,
        "value_std": value_std,
        "T_B": CONTINUOUS_BEHAVIOR_TEMPERATURE,
        "T_V": CONTINUOUS_VALUE_TEMPERATURE,
        "selection_policy": "continuous_value_score_no_hard_gate",
        "route_score_gate_enabled": False,
        "critic_value_selection_influence_disabled": False,
        "diagnostic_low_value_threshold_normalized": threshold,
        "diagnostic_gate_reliable_coverage": reliable_coverage,
        "diagnostic_gate_gross_failure_rejection_rate": gross_rejection,
        "behavior_score_config": dict(BEHAVIOR_SCORE_CONFIG),
        "formal_executor_config": dict(FORMAL_EXECUTOR_CONFIG),
        "formal_executor_config_sha256": (
            _executor_config_sha256()
        ),
        "critic_speed_profile_source": (
            CRITIC_SPEED_PROFILE_SOURCE
        ),
        "critic_speed_sample_indices": list(
            CANDIDATE_SAMPLE_INDICES
        ),
        "diagnostics": diagnostics,
        "acceptance": acceptance,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload["critic_weights"] = str(checkpoint_value.resolve())
    report_path = output.with_name(output.stem + "_report.json")
    report_path.write_text(
        json.dumps(
            {
                "status": "passed" if accepted else "failed",
                "router_manifest": (
                    str(output.resolve()) if accepted else None
                ),
                **payload["calibration"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if not accepted:
        failed = [
            name
            for name, passed in acceptance.items()
            if not passed
        ]
        raise ValueError(
            "formal return-ranking calibration acceptance failed: "
            + ", ".join(failed)
        )
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(payload["calibration"], ensure_ascii=False)
    )


def main() -> None:
    args = parse_args()
    output = Path(args.output).expanduser()
    stale_report = output.with_name(output.stem + "_report.json")
    stale_failure = output.with_name(output.stem + ".failure.json")
    if output.exists():
        output.unlink()
    if stale_report.exists():
        stale_report.unlink()
    if stale_failure.exists():
        stale_failure.unlink()
    try:
        _calibrate(args)
    except Exception as exc:
        if output.exists():
            output.unlink()
        failure = output.with_name(output.stem + ".failure.json")
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(
            json.dumps(
                {
                    "status": "failed",
                    "reason": type(exc).__name__,
                    "message": str(exc),
                    "validation_csv": str(
                        Path(args.validation_csv)
                        .expanduser()
                        .resolve()
                    ),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
