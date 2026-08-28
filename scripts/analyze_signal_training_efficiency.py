"""Summarize E2/E3 training efficiency from trainer metrics CSV files."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_THRESHOLDS = (0.20, 0.30, 0.40)


def _parse_curve_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("curve must be METHOD=PATH")
    method, path = value.split("=", 1)
    if not method.strip() or not path.strip():
        raise argparse.ArgumentTypeError("curve must be METHOD=PATH")
    return method.strip(), Path(path).expanduser()


def _finite_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_curve(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    by_step: dict[int, list[float]] = {}
    wall_clock = 0.0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            step_value = _finite_float(row.get("global_step"))
            rate_value = _finite_float(row.get("episode_npc_to_ego_collision_rate"))
            duration = _finite_float(row.get("update_duration_sec"))
            if duration is not None and duration >= 0.0:
                wall_clock += duration
            if step_value is None or rate_value is None:
                continue
            by_step.setdefault(int(step_value), []).append(float(rate_value))
    if not by_step:
        raise ValueError(
            f"{path} contains no finite global_step/episode_npc_to_ego_collision_rate pairs"
        )
    steps = np.asarray(sorted(by_step), dtype=np.float64)
    rates = np.asarray([np.mean(by_step[int(step)]) for step in steps], dtype=np.float64)
    return steps, rates, wall_clock


def summarize_curve(
    method: str,
    path: Path,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
) -> dict[str, object]:
    steps, rates, wall_clock = load_curve(path)
    span = float(steps[-1] - steps[0])
    auc = float(np.trapz(rates, steps) / span) if span > 0.0 else float(rates[-1])
    result: dict[str, object] = {
        "method": method,
        "metrics_csv": str(path.resolve()),
        "first_step": int(steps[0]),
        "final_step": int(steps[-1]),
        "curve_points": int(steps.size),
        "collision_rate_auc": auc,
        "final_collision_rate": float(rates[-1]),
        "wall_clock_seconds": wall_clock,
        "mean_env_steps_per_second": (
            float((steps[-1] - steps[0]) / wall_clock) if wall_clock > 0.0 else None
        ),
    }
    for threshold in thresholds:
        matching = np.flatnonzero(rates >= float(threshold))
        key = f"steps_to_collision_rate_{int(round(float(threshold) * 100))}pct"
        result[key] = int(steps[matching[0]]) if matching.size else None
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Direct-L2 and curriculum training efficiency")
    parser.add_argument("--curve", action="append", type=_parse_curve_spec, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/signal_curriculum/training_efficiency.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = [summarize_curve(method, path) for method, path in args.curve]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"methods": summaries}, indent=2), encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
