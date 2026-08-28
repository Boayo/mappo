from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt


DOWNLOAD_DIR = Path.home() / "\u4e0b\u8f7d"
DEFAULT_RUNS = [
    (
        DOWNLOAD_DIR / "config.json",
        DOWNLOAD_DIR / "metrics.csv",
        DOWNLOAD_DIR / "episode_metrics.csv",
    ),
    (
        DOWNLOAD_DIR / "config (1).json",
        DOWNLOAD_DIR / "metrics (1).csv",
        DOWNLOAD_DIR / "episode_metrics (1).csv",
    ),
    (
        DOWNLOAD_DIR / "config (2).json",
        DOWNLOAD_DIR / "metrics (2).csv",
        DOWNLOAD_DIR / "episode_metrics (2).csv",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge split MAPPO route-aware training logs and plot continuous curves."
    )
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        metavar=("CONFIG", "METRICS", "EPISODE_METRICS"),
        help="One run triple. May be repeated. Defaults to the three downloaded config/CSV triples.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs/cleanrl_mappo/merged_routeaware_curves"),
        help="Directory for merged CSVs, figures, and summary.",
    )
    parser.add_argument(
        "--rolling-updates",
        type=int,
        default=100,
        help="Window size for update-level rolling averages.",
    )
    parser.add_argument(
        "--rolling-episodes",
        type=int,
        default=100,
        help="Window size for episode-level rolling averages.",
    )
    parser.add_argument(
        "--keep-overlap",
        action="store_true",
        help="Keep overlapping global_step rows from earlier split logs. By default later runs override overlaps.",
    )
    return parser.parse_args()


def _float_or_nan(value: object) -> float:
    if value is None:
        return math.nan
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def _mean(values: Iterable[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else math.nan


def _rolling_mean(values: list[float], window: int) -> list[float]:
    if window <= 1:
        return list(values)
    result: list[float] = []
    finite_window: list[float] = []
    for value in values:
        finite_window.append(value)
        if len(finite_window) > window:
            finite_window.pop(0)
        result.append(_mean(finite_window))
    return result


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_run(index: int, config_path: Path, metrics_path: Path, episode_path: Path) -> dict[str, object]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_name = str(config.get("run_name") or f"run_{index}")
    label = f"{index + 1}: {run_name}"
    metrics_rows = _read_csv(metrics_path)
    episode_rows = _read_csv(episode_path)
    for row in metrics_rows:
        row["_segment"] = str(index)
        row["_run_name"] = run_name
        row["_run_label"] = label
        row["_source_metrics"] = str(metrics_path)
    for row in episode_rows:
        row["_segment"] = str(index)
        row["_run_name"] = run_name
        row["_run_label"] = label
        row["_source_episode_metrics"] = str(episode_path)
    return {
        "index": index,
        "config": config,
        "run_name": run_name,
        "label": label,
        "metrics": metrics_rows,
        "episodes": episode_rows,
    }


def _global_step(row: dict[str, object]) -> int:
    return int(float(str(row.get("global_step", "0") or 0)))


def _merge_rows(runs: list[dict[str, object]], key: str, keep_overlap: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    max_seen_step = -1
    for run in runs:
        run_rows = sorted(run[key], key=_global_step)  # type: ignore[index]
        if keep_overlap:
            selected = run_rows
        else:
            selected = [row for row in run_rows if _global_step(row) > max_seen_step]
        rows.extend(selected)
        if selected:
            max_seen_step = max(max_seen_step, max(_global_step(row) for row in selected))
        elif run_rows:
            max_seen_step = max(max_seen_step, max(_global_step(row) for row in run_rows))
    return sorted(rows, key=lambda row: (_global_step(row), int(str(row.get("_segment", 0)))))


def _series(rows: list[dict[str, object]], column: str, *, rolling: int = 1) -> tuple[list[float], list[float]]:
    x = [_float_or_nan(row.get("global_step")) for row in rows]
    y = [_float_or_nan(row.get(column)) for row in rows]
    if rolling > 1:
        y = _rolling_mean(y, rolling)
    return x, y


def _episode_collision_flags(rows: list[dict[str, object]], agent: str | None = None) -> list[float]:
    flags: list[float] = []
    for row in rows:
        if agent is None:
            hit = row.get("car1_end_reason") == "collision" or row.get("car2_end_reason") == "collision"
        else:
            hit = row.get(f"{agent}_end_reason") == "collision"
        flags.append(1.0 if hit else 0.0)
    return flags


def _plot_lines(
    path: Path,
    rows: list[dict[str, object]],
    columns: list[tuple[str, str]],
    *,
    title: str,
    rolling: int,
    ylabel: str = "",
) -> None:
    fig, axes = plt.subplots(len(columns), 1, figsize=(11, max(2.4 * len(columns), 4.0)), sharex=True)
    if len(columns) == 1:
        axes = [axes]
    for ax, (column, label) in zip(axes, columns):
        x, y = _series(rows, column, rolling=rolling)
        ax.plot(x, y, linewidth=1.5)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
    axes[0].set_title(title)
    axes[-1].set_xlabel("global_step")
    if ylabel:
        fig.supylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_episode_outcomes(path: Path, rows: list[dict[str, object]], rolling: int) -> None:
    x = [_float_or_nan(row.get("global_step")) for row in rows]
    any_cr = _rolling_mean(_episode_collision_flags(rows), rolling)
    car1_cr = _rolling_mean(_episode_collision_flags(rows, "car1"), rolling)
    car2_cr = _rolling_mean(_episode_collision_flags(rows, "car2"), rolling)
    episode_length = _rolling_mean([_float_or_nan(row.get("episode_length")) for row in rows], rolling)
    team_return = _rolling_mean([_float_or_nan(row.get("team_return_raw_sum")) for row in rows], rolling)
    car1_return = _rolling_mean([_float_or_nan(row.get("car1_return_raw")) for row in rows], rolling)
    car2_return = _rolling_mean([_float_or_nan(row.get("car2_return_raw")) for row in rows], rolling)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(x, any_cr, label="Any NPC collision")
    axes[0].plot(x, car1_cr, label="car1 collision")
    axes[0].plot(x, car2_cr, label="car2 collision")
    axes[0].set_ylabel("Episode collision rate")
    axes[0].legend()

    axes[1].plot(x, episode_length, label="Episode length")
    axes[1].set_ylabel("Episode length")

    axes[2].plot(x, team_return, label="Team raw return")
    axes[2].plot(x, car1_return, label="car1 raw return")
    axes[2].plot(x, car2_return, label="car2 raw return")
    axes[2].set_ylabel("Raw return")
    axes[2].legend()

    for ax in axes:
        ax.grid(True, alpha=0.25)
    axes[0].set_title(f"Episode Outcomes, rolling {rolling} episodes")
    axes[-1].set_xlabel("global_step")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _summarize_episode_window(rows: list[dict[str, object]], window: int) -> dict[str, object]:
    tail = rows[-window:] if len(rows) > window else rows
    if not tail:
        return {}
    return {
        "episodes": len(tail),
        "step_start": _global_step(tail[0]),
        "step_end": _global_step(tail[-1]),
        "any_collision_rate": _mean(_episode_collision_flags(tail)),
        "car1_collision_rate": _mean(_episode_collision_flags(tail, "car1")),
        "car2_collision_rate": _mean(_episode_collision_flags(tail, "car2")),
        "mean_episode_length": _mean(_float_or_nan(row.get("episode_length")) for row in tail),
        "team_return_raw_sum_mean": _mean(_float_or_nan(row.get("team_return_raw_sum")) for row in tail),
        "car1_return_raw_mean": _mean(_float_or_nan(row.get("car1_return_raw")) for row in tail),
        "car2_return_raw_mean": _mean(_float_or_nan(row.get("car2_return_raw")) for row in tail),
    }


def _write_summary(path: Path, runs: list[dict[str, object]], episodes: list[dict[str, object]]) -> None:
    rows: list[dict[str, object]] = []
    for run in runs:
        run_episodes = sorted(run["episodes"], key=_global_step)  # type: ignore[index]
        summary = _summarize_episode_window(run_episodes, 100)
        config = run["config"]  # type: ignore[assignment]
        summary.update(
            {
                "segment": run["index"],
                "run_name": run["run_name"],
                "resume": config.get("resume"),  # type: ignore[union-attr]
                "total_timesteps": config.get("total_timesteps"),  # type: ignore[union-attr]
            }
        )
        rows.append(summary)
    merged_summary = _summarize_episode_window(episodes, 100)
    merged_summary.update({"segment": "merged_tail", "run_name": "merged_last_100"})
    rows.append(merged_summary)
    _write_csv(path, rows)


def main() -> None:
    args = parse_args()
    triples = args.run or DEFAULT_RUNS
    runs = [
        _load_run(index, Path(config), Path(metrics), Path(episodes))
        for index, (config, metrics, episodes) in enumerate(triples)
    ]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    merged_metrics = _merge_rows(runs, "metrics", keep_overlap=args.keep_overlap)
    merged_episodes = _merge_rows(runs, "episodes", keep_overlap=args.keep_overlap)

    _write_csv(output_dir / "merged_metrics.csv", merged_metrics)
    _write_csv(output_dir / "merged_episode_metrics.csv", merged_episodes)
    _write_summary(output_dir / "merged_training_summary.csv", runs, merged_episodes)

    _plot_lines(
        output_dir / "merged_reward_and_collision.png",
        merged_metrics,
        [
            ("mean_raw_env_reward", "Raw reward"),
            ("mean_reward_collision_to_ego", "Collision-to-ego reward"),
            ("mean_reward_ego_proximity", "Proximity reward"),
            ("min_distance_to_ego", "Min distance to ego"),
        ],
        title=f"Reward/Collision Signals, rolling {args.rolling_updates} updates",
        rolling=args.rolling_updates,
    )
    _plot_lines(
        output_dir / "merged_routing.png",
        merged_metrics,
        [
            ("mean_selected_route_score", "Route score"),
            ("mean_safe_candidate_count", "Safe candidates"),
            ("all_blocked_rate", "All blocked rate"),
            ("tesla_all_blocked_rate", "Tesla all blocked"),
            ("carlacola_all_blocked_rate", "Carlacola all blocked"),
        ],
        title=f"Routing Signals, rolling {args.rolling_updates} updates",
        rolling=args.rolling_updates,
    )
    _plot_lines(
        output_dir / "merged_agent_speed.png",
        merged_metrics,
        [
            ("tesla_mean_speed_mps", "Tesla speed"),
            ("tesla_mean_selected_target_speed_mps", "Tesla target speed"),
            ("carlacola_mean_speed_mps", "Carlacola speed"),
            ("carlacola_mean_selected_target_speed_mps", "Carlacola target speed"),
        ],
        title=f"Agent Speed Signals, rolling {args.rolling_updates} updates",
        rolling=args.rolling_updates,
    )
    _plot_episode_outcomes(
        output_dir / "merged_episode_outcomes.png",
        merged_episodes,
        rolling=args.rolling_episodes,
    )

    print(f"Merged {len(merged_metrics)} update rows and {len(merged_episodes)} episode rows.")
    print(f"Wrote figures and merged CSVs to: {output_dir}")
    print("Last 100 merged episodes:")
    for key, value in _summarize_episode_window(merged_episodes, 100).items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
