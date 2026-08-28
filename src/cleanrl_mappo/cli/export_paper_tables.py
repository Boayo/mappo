from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


_THIS_FILE = Path(__file__).resolve()
_SRC_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[3]

if __package__ in (None, ''):
    for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

import plot_cleanrl_metrics as plot_metrics


SCENE_SWEEP_ROOT = _REPO_ROOT / "logs" / "cleanrl_mappo" / "scene_sweeps"
MAIN_RESULT_COLUMNS = [
    ("display_mean_raw_env_reward", "Mean Raw Env Reward"),
    ("display_mean_shaped_reward", "Mean Shaped Reward"),
]
ROUTING_RESULT_COLUMNS = [
    ("mean_selected_route_score", "Mean Selected Route Score"),
    ("mean_safe_candidate_count", "Mean Safe Candidate Count"),
    ("all_blocked_rate", "All Blocked Rate"),
]
TABLE_COLUMN_GROUPS = (
    ("paper_table", plot_metrics.COMPARE_COLUMNS),
    ("paper_table_main", MAIN_RESULT_COLUMNS),
    ("paper_table_routing", ROUTING_RESULT_COLUMNS),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export paper-ready CSV tables from a CleanRL MAPPO scene sweep."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Sweep directory. Defaults to the latest logs/cleanrl_mappo/scene_sweeps run.",
    )
    return parser.parse_args()


def find_latest_sweep_root() -> Path:
    if not SCENE_SWEEP_ROOT.exists():
        raise FileNotFoundError("Scene sweep root not found: {0}".format(SCENE_SWEEP_ROOT))
    candidates = sorted(
        [path for path in SCENE_SWEEP_ROOT.iterdir() if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        if any(path.rglob("metrics.csv")):
            return path
    raise FileNotFoundError("No sweep directory with metrics.csv found under {0}".format(SCENE_SWEEP_ROOT))


def _resolve_root(raw_path: Optional[str]) -> Path:
    if raw_path is None:
        return find_latest_sweep_root()
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def _group_runs(
    root: Path,
) -> Tuple[List[Tuple[str, str, str, List[plot_metrics.RunMetrics]]], Sequence[Tuple[str, str]]]:
    manifest_lookup = plot_metrics._load_manifest_lookup(root)
    csv_paths = plot_metrics._discover_compare_csvs(root)
    if not csv_paths:
        raise FileNotFoundError("No metrics.csv found under {0}".format(root))
    runs = [plot_metrics.load_run_metrics(csv_path, root, manifest_lookup) for csv_path in csv_paths]
    columns = plot_metrics._available_compare_columns(runs)
    if not columns:
        raise ValueError("No paper-table metrics found under {0}".format(root))

    grouped = {}
    for run in runs:
        bucket = grouped.setdefault(
            run.scene_key,
            {
                "scene_label": run.scene_label,
                "env_id": run.env_id,
                "runs": [],
            },
        )
        bucket["runs"].append(run)
    manifest = plot_metrics._load_json(root / "sweep_manifest.json")
    scene_order = {}
    for index, scene_payload in enumerate(manifest.get("scenes", [])):
        if not isinstance(scene_payload, dict):
            continue
        scene_key = scene_payload.get("key")
        if isinstance(scene_key, str):
            scene_order[scene_key] = index

    grouped_runs = [
        (scene_key, value["scene_label"], value["env_id"], value["runs"])
        for scene_key, value in grouped.items()
    ]
    grouped_runs.sort(
        key=lambda item: (
            scene_order.get(item[0], len(scene_order)),
            item[1],
        )
    )
    return grouped_runs, columns


def _scene_metric_stats(
    runs: Sequence[plot_metrics.RunMetrics],
    columns: Sequence[Tuple[str, str]],
) -> Dict[str, float]:
    stats = {}
    final_steps = []
    for run in runs:
        final_step, _ = plot_metrics._final_valid_point(
            run.data.get("global_step", []),
            run.display_data.get(next(iter(columns))[0], []),
        )
        if final_step == final_step:
            final_steps.append(final_step)
    stats["final_global_step_mean"] = plot_metrics._nanmean(final_steps)
    for column, _ in columns:
        final_values = []
        for run in runs:
            _, final_value = plot_metrics._final_valid_point(
                run.data.get("global_step", []),
                run.display_data.get(column, []),
            )
            if final_value == final_value:
                final_values.append(final_value)
        stats[column + "_mean"] = plot_metrics._nanmean(final_values)
        stats[column + "_std"] = plot_metrics._nanstd(final_values)
    return stats


def _available_export_columns(
    runs: Sequence[plot_metrics.RunMetrics],
    spec: Sequence[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    return [
        (column, title)
        for column, title in spec
        if any(column in run.display_data for run in runs)
    ]


def _format_mean_std(mean_value: float, std_value: float) -> str:
    if math.isnan(mean_value):
        return ""
    if math.isnan(std_value):
        return "{0:.3f}".format(mean_value)
    return "{0:.3f} ± {1:.3f}".format(mean_value, std_value)


def _write_numeric_table(
    path: Path,
    grouped_runs: Sequence[Tuple[str, str, str, List[plot_metrics.RunMetrics]]],
    columns: Sequence[Tuple[str, str]],
) -> Path:
    numeric_header = ["scene_key", "scene_label", "env_id", "run_count", "final_global_step_mean"]
    for column, _ in columns:
        numeric_header.extend([column + "_mean", column + "_std"])

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=numeric_header)
        writer.writeheader()
        for scene_key, scene_label, env_id, runs in grouped_runs:
            row = {
                "scene_key": scene_key,
                "scene_label": scene_label,
                "env_id": env_id,
                "run_count": len(runs),
            }
            row.update(_scene_metric_stats(runs, columns))
            writer.writerow(row)
    return path


def _write_formatted_table(
    path: Path,
    grouped_runs: Sequence[Tuple[str, str, str, List[plot_metrics.RunMetrics]]],
    columns: Sequence[Tuple[str, str]],
) -> Path:
    formatted_header = ["metric"] + [scene_label for _, scene_label, _, _ in grouped_runs]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=formatted_header)
        writer.writeheader()
        for column, title in columns:
            row = {"metric": title}
            for _, scene_label, _, runs in grouped_runs:
                stats = _scene_metric_stats(runs, [(column, title)])
                mean_value = stats[column + "_mean"]
                std_value = stats[column + "_std"]
                row[scene_label] = _format_mean_std(mean_value, std_value)
            writer.writerow(row)
    return path


def export_paper_tables(root: Path) -> List[Path]:
    grouped_runs, combined_columns = _group_runs(root)
    all_runs = [run for _, _, _, runs in grouped_runs for run in runs]
    saved_paths: List[Path] = []

    for table_prefix, spec in TABLE_COLUMN_GROUPS:
        columns = _available_export_columns(all_runs, spec)
        if not columns:
            continue
        numeric_path = root / "{0}_numeric.csv".format(table_prefix)
        formatted_path = root / "{0}_formatted.csv".format(table_prefix)
        saved_paths.append(_write_numeric_table(numeric_path, grouped_runs, columns))
        saved_paths.append(_write_formatted_table(formatted_path, grouped_runs, columns))
        print("Exported numeric table:", numeric_path)
        print("Exported formatted table:", formatted_path)

    if not saved_paths and combined_columns:
        numeric_path = root / "paper_table_numeric.csv"
        formatted_path = root / "paper_table_formatted.csv"
        saved_paths.append(_write_numeric_table(numeric_path, grouped_runs, combined_columns))
        saved_paths.append(_write_formatted_table(formatted_path, grouped_runs, combined_columns))
        print("Exported numeric table:", numeric_path)
        print("Exported formatted table:", formatted_path)
    return saved_paths


def main() -> None:
    args = parse_args()
    root = _resolve_root(args.path)
    export_paper_tables(root)


if __name__ == "__main__":
    main()
