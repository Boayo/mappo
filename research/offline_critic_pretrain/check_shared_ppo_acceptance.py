"""Enforce pre-MAPPO ranking checks for shared waypoint PPO."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _rows(path: str):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(rows, key):
    if not rows or key not in rows[0]:
        raise ValueError("acceptance CSV is missing required column {0!r}".format(key))
    return np.asarray([float(row[key]) for row in rows], dtype=np.float64)


def _correlation(rows):
    value = _float(rows, "value")
    realized_return = _float(rows, "realized_return")
    if value.std() <= 1e-8 or realized_return.std() <= 1e-8:
        raise ValueError("value/return correlation is undefined because a column is constant")
    return float(np.corrcoef(value, realized_return)[0, 1])


def _mirror_gate(rows):
    required = {"mirror_pair_id", "mirror_side", "actor_steer"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("acceptance CSV must contain mirror-pair Actor checks")
    groups = {}
    for row in rows:
        if row["mirror_pair_id"]:
            groups.setdefault(row["mirror_pair_id"], {})[row["mirror_side"]] = float(row["actor_steer"])
    if not groups:
        raise ValueError("no mirror trajectory pairs were recorded")
    passed = [
        "left" in pair and "right" in pair and pair["left"] * pair["right"] < 0.0
        for pair in groups.values()
    ]
    return float(np.mean(passed))


def _ordering(rows, column, positive, negative):
    if not rows or column not in rows[0]:
        raise ValueError("acceptance CSV is missing {0!r}".format(column))
    positive_values = [float(row["value"]) for row in rows if row[column] == positive]
    negative_values = [float(row["value"]) for row in rows if row[column] == negative]
    if not positive_values or not negative_values:
        raise ValueError("acceptance CSV lacks both {0}/{1} cases for {2}".format(positive, negative, column))
    return float(np.mean(positive_values)), float(np.mean(negative_values))


def _completion_ordering(rows, column, positive, negative):
    positive_values = [float(row["completed"]) for row in rows if row[column] == positive]
    negative_values = [float(row["completed"]) for row in rows if row[column] == negative]
    if not positive_values or not negative_values:
        raise ValueError("acceptance CSV lacks completion cases for {0}".format(column))
    return float(np.mean(positive_values)), float(np.mean(negative_values))


def main() -> None:
    parser = argparse.ArgumentParser(description="Check shared PPO ranking before full MAPPO")
    parser.add_argument("--conditioned-csv", required=True)
    parser.add_argument("--no-dynamics-csv", required=True)
    parser.add_argument("--calibrated-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-value-return-correlation", type=float, default=0.30)
    args = parser.parse_args()
    conditioned = _rows(args.conditioned_csv)
    no_dynamics = _rows(args.no_dynamics_csv)
    calibration = json.loads(Path(args.calibrated_manifest).read_text(encoding="utf-8")).get(
        "calibration", {}
    )
    correlation = _correlation(conditioned)
    conditioned_completion = float(_float(conditioned, "completed").mean())
    no_dynamics_completion = float(_float(no_dynamics, "completed").mean())
    mirror_rate = _mirror_gate(conditioned)
    aligned_value, reverse_value = _ordering(conditioned, "steer_relation", "aligned", "reverse")
    strong_brake_value, weak_brake_value = _ordering(conditioned, "brake_group", "strong", "weak")
    strong_brake_completion, weak_brake_completion = _completion_ordering(
        conditioned, "brake_group", "strong", "weak"
    )
    diagnostics = calibration.get("diagnostics", {})
    reliable_coverage = float(
        calibration.get("diagnostic_gate_reliable_coverage", 0.0)
    )
    gate_gross_rejection = float(
        calibration.get("diagnostic_gate_gross_failure_rejection_rate", 0.0)
    )
    bottom1_gross_rejection = float(
        diagnostics.get(
            "bottom1_gross_failure_rejection_rate",
            0.0,
        )
    )
    ranking_auc = float(
        diagnostics.get("within_group_pairwise_auc", 0.0)
    )
    bottom1_reliable_coverage = float(
        diagnostics.get("bottom1_reliable_coverage", 0.0)
    )
    random_rejection = float(
        diagnostics.get(
            "random_bottom1_expected_rejection_rate",
            0.20,
        )
    )
    checks = {
        "conditioned_outperforms_no_dynamics": conditioned_completion > no_dynamics_completion,
        "positive_value_return_correlation": correlation >= args.min_value_return_correlation,
        "within_group_ranking_auc_gt_random": ranking_auc > 0.50,
        "continuous_value_scoring_enabled": (
            calibration.get("selection_policy")
            == "continuous_value_score_no_hard_gate"
            and calibration.get("route_score_gate_enabled") is False
            and calibration.get("critic_value_selection_influence_disabled") is False
        ),
        "mirror_actor_steer_opposite": mirror_rate == 1.0,
        "aligned_steer_value_higher": aligned_value > reverse_value,
        "strong_brake_value_higher": strong_brake_value > weak_brake_value,
        "strong_brake_completion_higher": strong_brake_completion > weak_brake_completion,
    }
    report = {
        "checks": checks,
        "metrics": {
            "conditioned_completion": conditioned_completion,
            "no_dynamics_completion": no_dynamics_completion,
            "value_return_correlation": correlation,
            "reliable_coverage": reliable_coverage,
            "gate_gross_failure_rejection_rate": (
                gate_gross_rejection
            ),
            "bottom1_gross_failure_rejection_rate": (
                bottom1_gross_rejection
            ),
            "within_group_pairwise_auc": ranking_auc,
            "bottom1_reliable_coverage": (
                bottom1_reliable_coverage
            ),
            "random_bottom1_expected_rejection_rate": (
                random_rejection
            ),
            "mirror_pass_rate": mirror_rate,
            "aligned_value": aligned_value,
            "reverse_value": reverse_value,
            "strong_brake_value": strong_brake_value,
            "weak_brake_value": weak_brake_value,
            "strong_brake_completion": strong_brake_completion,
            "weak_brake_completion": weak_brake_completion,
        },
        "passed": all(checks.values()),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit("shared PPO ranking acceptance failed; full MAPPO must not start")


if __name__ == "__main__":
    main()
