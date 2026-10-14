from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

# Use a non-interactive backend so plotting works on servers without a GUI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parent
LOG_ROOT = REPO_ROOT / "logs" / "cleanrl_mappo"
REWARD_COLUMNS = [
    ("display_mean_raw_env_reward", "Mean Raw Env Reward"),
    ("display_mean_shaped_reward", "Mean Shaped Reward"),
    ("display_reward_shaping_gap", "Reward Shaping Gap"),
]
ROUTING_COLUMNS = [
    ("mean_selected_route_score", "Mean Selected Route Score"),
    ("mean_route_score_std", "Route Score Std"),
    ("mean_selected_route_margin", "Selected Route Margin"),
    ("mean_best_selected_route_gap", "Best vs Selected Route Gap"),
    ("mean_safe_candidate_count", "Mean Safe Candidate Count"),
    ("all_blocked_rate", "All Blocked Rate"),
]
OPTIMIZATION_COLUMNS = [
    ("policy_loss", "Policy Loss"),
    ("value_loss", "Value Loss"),
    ("entropy_loss", "Entropy Loss"),
    ("valid_samples", "Valid Samples"),
]
TERMINATION_COLUMNS = [
    ("episodes_completed", "Episodes Completed"),
    ("terminated_collision_count", "Terminated: Collision"),
    ("terminated_goal_count", "Terminated: Goal"),
    ("terminated_other_count", "Terminated: Other"),
    ("truncated_timeout_count", "Truncated: Timeout"),
]
REWARD_COMPONENT_COLUMNS = [
    ("mean_reward_distance", "Distance"),
    ("mean_reward_speed", "Speed"),
    ("mean_reward_collision_to_ego", "Collision To Ego"),
    ("mean_reward_ego_offroad", "Ego Offroad"),
    ("mean_reward_ego_otherlane", "Ego Otherlane"),
    ("mean_reward_npc_collision_other", "NPC Collision Other"),
    ("mean_reward_npc_collision_vehicles", "NPC Collision Vehicles"),
    ("mean_reward_npc_offroad_penalty", "NPC Offroad Penalty"),
    ("mean_reward_npc_otherlane_penalty", "NPC Otherlane Penalty"),
    ("mean_reward_interceptor_penalty", "Interceptor Penalty"),
]
COMPARE_COLUMNS = [
    ("display_mean_shaped_reward", "Mean Shaped Reward"),
    ("mean_selected_route_score", "Mean Selected Route Score"),
    ("mean_safe_candidate_count", "Mean Safe Candidate Count"),
    ("all_blocked_rate", "All Blocked Rate"),
]
SCENE_LABELS = {
    "Town03I3C2_measure_continuous-v0": "T-junction 2NPC",
    "Town03I4C2_measure_continuous-v0": "4-way intersection 2NPC",
    "Town03I4C3_measure_continuous-v0": "4-way intersection 3NPC",
    "Town03Roundabout2NPC_measure_continuous-v0": "Roundabout 2NPC",
}


@dataclass
class RunMetrics:
    csv_path: Path
    data: Dict[str, List[float]]
    display_data: Dict[str, List[float]]
    config_data: Dict[str, object]
    scene_key: str
    scene_label: str
    env_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot a single CleanRL MAPPO run or aggregate a sweep directory."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Path to metrics.csv, a run directory, or a sweep directory. Defaults to the latest metrics.csv.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        default=False,
        help="Force directory aggregation mode.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        default=False,
        help="Save figures without opening an interactive matplotlib window.",
    )
    parser.add_argument(
        "--rolling-updates",
        type=int,
        default=100,
        help="Rolling window for update-level curves (default: 100). Use 1 to disable smoothing.",
    )
    parser.add_argument(
        "--rolling-episodes",
        type=int,
        default=100,
        help="Rolling window for episode-level curves (default: 100). Use 1 to disable smoothing.",
    )
    return parser.parse_args()


def find_latest_metrics_csv() -> Path:
    candidates = sorted(
        LOG_ROOT.rglob("metrics.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No metrics.csv found under {0}".format(LOG_ROOT))
    return candidates[0]


def load_metrics(csv_path: Path) -> Dict[str, List[float]]:
    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header: {0}".format(csv_path))

        numeric_fields = set(reader.fieldnames)
        data = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name in reader.fieldnames:
                if name not in numeric_fields:
                    continue
                value = row.get(name, "")
                if value is None or value == "":
                    data[name].append(float("nan"))
                    continue
                try:
                    data[name].append(float(value))
                except ValueError:
                    numeric_fields.discard(name)
                    data.pop(name, None)
        return data


def _field_series(data: Dict[str, List[float]], field: str, length: int) -> List[float]:
    values = data.get(field)
    if values is None:
        return [float("nan")] * length
    if len(values) >= length:
        return values[:length]
    return values + [float("nan")] * (length - len(values))


def _merge_fill(primary: List[float], fallback: List[float]) -> List[float]:
    merged = []
    for primary_value, fallback_value in zip(primary, fallback):
        merged.append(fallback_value if math.isnan(primary_value) else primary_value)
    return merged


def _has_real_values(values: Sequence[float]) -> bool:
    return any(not math.isnan(value) for value in values)


def _difference_series(left: Sequence[float], right: Sequence[float]) -> List[float]:
    diff = []
    for left_value, right_value in zip(left, right):
        if math.isnan(left_value) or math.isnan(right_value):
            diff.append(float("nan"))
        else:
            diff.append(left_value - right_value)
    return diff


def _available_columns(
    display_data: Dict[str, List[float]],
    spec: Sequence[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    return [(column, title) for column, title in spec if column in display_data]


def _load_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _load_sibling_config(csv_path: Path) -> Dict[str, object]:
    return _load_json(csv_path.with_name("config.json"))


def _rolling_mean(values: Sequence[float], window: int) -> List[float]:
    if window <= 1:
        return [float(value) for value in values]
    result = []
    running_sum = 0.0
    valid_count = 0
    history: List[Optional[float]] = []
    for value in values:
        numeric_value = float(value)
        valid_value = None if math.isnan(numeric_value) else numeric_value
        history.append(valid_value)
        if valid_value is not None:
            running_sum += valid_value
            valid_count += 1
        if len(history) > window:
            removed = history[-window - 1]
            if removed is not None:
                running_sum -= removed
                valid_count -= 1
        result.append(running_sum / valid_count if valid_count else float("nan"))
    return result


def _plot_raw_and_smoothed(
    axis: object,
    x_values: Sequence[float],
    y_values: Sequence[float],
    *,
    label: str,
    rolling_window: int,
    color: Optional[str] = None,
) -> None:
    raw_label = label if rolling_window <= 1 else None
    raw_line = axis.plot(
        x_values,
        y_values,
        linewidth=0.8 if rolling_window > 1 else 1.8,
        alpha=0.16 if rolling_window > 1 else 1.0,
        color=color,
        label=raw_label,
    )[0]
    if rolling_window > 1:
        axis.plot(
            x_values,
            _rolling_mean(y_values, rolling_window),
            linewidth=2.2,
            color=raw_line.get_color(),
            label="{0} ({1}-point mean)".format(label, rolling_window),
        )


def _plot_grid(
    x_values: Sequence[float],
    display_data: Dict[str, List[float]],
    columns: Sequence[Tuple[str, str]],
    figure_title: str,
    output_path: Path,
    rolling_window: int,
) -> bool:
    if not columns:
        return False
    num_plots = len(columns)
    num_cols = 2
    num_rows = (num_plots + num_cols - 1) // num_cols
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(12, 4 * num_rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for axis, (column, title) in zip(axes, columns):
        _plot_raw_and_smoothed(
            axis,
            x_values,
            display_data[column],
            label=title,
            rolling_window=rolling_window,
        )
        axis.set_title(title)
        axis.set_xlabel("global_step")
        axis.grid(True, alpha=0.3)
        if rolling_window > 1:
            axis.legend(loc="best", fontsize=8)

    for axis in axes[num_plots:]:
        axis.axis("off")

    fig.suptitle(figure_title, fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return True


def _discover_episode_agents(episode_data: Dict[str, List[float]]) -> List[str]:
    agent_ids = set()
    for key in episode_data:
        if key.startswith("team_"):
            continue
        if key.endswith("_return_raw"):
            agent_ids.add(key[: -len("_return_raw")])
        elif key.endswith("_return_shaped"):
            agent_ids.add(key[: -len("_return_shaped")])
    return sorted(agent_ids)


def _resolve_episode_x(episode_data: Dict[str, List[float]]) -> Tuple[List[float], str]:
    if "global_step" in episode_data:
        return episode_data["global_step"], "global_step"
    if "episode_id" in episode_data:
        return episode_data["episode_id"], "episode_id"
    count = len(next(iter(episode_data.values()))) if episode_data else 0
    return list(range(count)), "index"


def _plot_episode_returns(
    episode_data: Dict[str, List[float]],
    csv_path: Path,
    rolling_window: int,
) -> Optional[Path]:
    if not episode_data:
        return None
    agent_ids = _discover_episode_agents(episode_data)
    if not agent_ids and "team_return_raw_sum" not in episode_data and "team_return_shaped_sum" not in episode_data:
        return None

    x_values, x_label = _resolve_episode_x(episode_data)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    used_axes = 0

    if "team_return_raw_sum" in episode_data or "team_return_shaped_sum" in episode_data:
        axis = axes[used_axes]
        if "team_return_raw_sum" in episode_data:
            _plot_raw_and_smoothed(
                axis,
                x_values,
                episode_data["team_return_raw_sum"],
                label="Team Raw Sum",
                rolling_window=rolling_window,
            )
        if "team_return_shaped_sum" in episode_data:
            _plot_raw_and_smoothed(
                axis,
                x_values,
                episode_data["team_return_shaped_sum"],
                label="Team Shaped Sum",
                rolling_window=rolling_window,
            )
        axis.set_title("Team Return Sum")
        axis.set_xlabel(x_label)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
        used_axes += 1

    if "team_return_raw_mean" in episode_data or "team_return_shaped_mean" in episode_data:
        axis = axes[used_axes]
        if "team_return_raw_mean" in episode_data:
            _plot_raw_and_smoothed(
                axis,
                x_values,
                episode_data["team_return_raw_mean"],
                label="Team Raw Mean",
                rolling_window=rolling_window,
            )
        if "team_return_shaped_mean" in episode_data:
            _plot_raw_and_smoothed(
                axis,
                x_values,
                episode_data["team_return_shaped_mean"],
                label="Team Shaped Mean",
                rolling_window=rolling_window,
            )
        axis.set_title("Team Return Mean")
        axis.set_xlabel(x_label)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
        used_axes += 1

    if agent_ids:
        axis = axes[used_axes]
        for agent_id in agent_ids:
            key = "{0}_return_raw".format(agent_id)
            if key in episode_data:
                _plot_raw_and_smoothed(
                    axis,
                    x_values,
                    episode_data[key],
                    label="{0} Raw".format(agent_id),
                    rolling_window=rolling_window,
                )
        axis.set_title("Per-Agent Raw Return")
        axis.set_xlabel(x_label)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
        used_axes += 1

        axis = axes[used_axes]
        for agent_id in agent_ids:
            key = "{0}_return_shaped".format(agent_id)
            if key in episode_data:
                _plot_raw_and_smoothed(
                    axis,
                    x_values,
                    episode_data[key],
                    label="{0} Shaped".format(agent_id),
                    rolling_window=rolling_window,
                )
        axis.set_title("Per-Agent Shaped Return")
        axis.set_xlabel(x_label)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
        used_axes += 1

    if used_axes == 0:
        plt.close(fig)
        return None

    for axis in axes[used_axes:]:
        axis.axis("off")

    fig.suptitle("{0} - Episode Returns".format(csv_path.parent.name), fontsize=14)
    fig.tight_layout()
    output_path = csv_path.with_name("episode_return_curves.png")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return output_path


def _plot_episode_outcomes(
    episode_data: Dict[str, List[float]],
    csv_path: Path,
    rolling_window: int,
) -> Optional[Path]:
    collision_fields = [
        ("npc_to_ego_collision", "Any NPC-to-Ego Collision"),
        ("episode_has_valid_collision", "Valid NPC-to-Ego Collision"),
        ("episode_has_invalid_red_collision", "Invalid Red-Light Collision"),
    ]
    available_collision_fields = [
        (field, label) for field, label in collision_fields if field in episode_data
    ]
    if not available_collision_fields and "episode_length" not in episode_data:
        return None

    x_values, x_label = _resolve_episode_x(episode_data)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    collision_axis = axes[0]
    for index, (field, label) in enumerate(available_collision_fields):
        values = episode_data[field]
        if index == 0 and rolling_window > 1:
            collision_axis.plot(
                x_values,
                values,
                linewidth=0.6,
                alpha=0.12,
                color="tab:blue",
            )
        collision_axis.plot(
            x_values,
            _rolling_mean(values, rolling_window),
            linewidth=2.2,
            label="{0} ({1}-episode mean)".format(label, rolling_window),
        )
    collision_axis.set_title("Episode Collision Success Rate")
    collision_axis.set_ylabel("rate")
    collision_axis.set_ylim(-0.02, 1.02)
    collision_axis.grid(True, alpha=0.3)
    if available_collision_fields:
        collision_axis.legend(loc="best", fontsize=9)
    else:
        collision_axis.axis("off")

    length_axis = axes[1]
    if "episode_length" in episode_data:
        _plot_raw_and_smoothed(
            length_axis,
            x_values,
            episode_data["episode_length"],
            label="Episode Length",
            rolling_window=rolling_window,
        )
        length_axis.set_title("Episode Length")
        length_axis.set_ylabel("steps")
        length_axis.grid(True, alpha=0.3)
        length_axis.legend(loc="best", fontsize=9)
    else:
        length_axis.axis("off")
    length_axis.set_xlabel(x_label)

    fig.suptitle("{0} - Episode Outcomes".format(csv_path.parent.name), fontsize=14)
    fig.tight_layout()
    output_path = csv_path.with_name("episode_outcome_curves.png")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return output_path


def build_display_data(
    data: Dict[str, List[float]],
    config_data: Dict[str, object],
) -> Dict[str, List[float]]:
    if "global_step" not in data:
        raise KeyError("'global_step' column not found in metrics data")

    point_count = len(data["global_step"])
    display_data = dict(data)
    legacy_shaped = _field_series(data, "mean_env_reward", point_count)
    shaped_series = _merge_fill(
        _field_series(data, "mean_shaped_reward", point_count),
        legacy_shaped,
    )
    raw_series = _field_series(data, "mean_raw_env_reward", point_count)
    if _has_real_values(shaped_series):
        display_data["display_mean_shaped_reward"] = shaped_series
    if _has_real_values(raw_series):
        display_data["display_mean_raw_env_reward"] = raw_series
    if "display_mean_shaped_reward" in display_data and "display_mean_raw_env_reward" in display_data:
        display_data["display_reward_shaping_gap"] = _difference_series(
            display_data["display_mean_shaped_reward"],
            display_data["display_mean_raw_env_reward"],
        )
    if "mean_selected_route_margin" not in display_data and "mean_selected_route_score" in data:
        tau_block = config_data.get("tau_block")
        if isinstance(tau_block, (int, float)):
            route_scores = _field_series(data, "mean_selected_route_score", point_count)
            display_data["mean_selected_route_margin"] = [
                value - float(tau_block) if not math.isnan(value) else float("nan")
                for value in route_scores
            ]
    return display_data


def _resolve_path_arg(raw_path: Optional[str]) -> Path:
    if raw_path is None:
        return find_latest_metrics_csv()
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def plot_single_run(
    csv_path: Path,
    rolling_updates: int = 100,
    rolling_episodes: int = 100,
) -> List[Path]:
    if not csv_path.exists():
        raise FileNotFoundError("Metrics file not found: {0}".format(csv_path))

    data = load_metrics(csv_path)
    config_data = _load_sibling_config(csv_path)
    display_data = build_display_data(data, config_data)

    reward_columns = _available_columns(display_data, REWARD_COLUMNS)
    routing_columns = _available_columns(display_data, ROUTING_COLUMNS)
    optimization_columns = _available_columns(display_data, OPTIMIZATION_COLUMNS)
    termination_columns = _available_columns(display_data, TERMINATION_COLUMNS)
    reward_component_columns = _available_columns(display_data, REWARD_COMPONENT_COLUMNS)

    if not (reward_columns or routing_columns or optimization_columns or termination_columns or reward_component_columns):
        raise ValueError("No plottable metric columns found in {0}".format(csv_path))

    x_values = data["global_step"]
    saved_paths = []
    if _plot_grid(
        x_values,
        display_data,
        reward_columns,
        "{0} - Reward".format(csv_path.parent.name),
        csv_path.with_name("reward_curves.png"),
        rolling_updates,
    ):
        saved_paths.append(csv_path.with_name("reward_curves.png"))
    if _plot_grid(
        x_values,
        display_data,
        routing_columns,
        "{0} - Routing".format(csv_path.parent.name),
        csv_path.with_name("routing_curves.png"),
        rolling_updates,
    ):
        saved_paths.append(csv_path.with_name("routing_curves.png"))
    if _plot_grid(
        x_values,
        display_data,
        optimization_columns,
        "{0} - Optimization".format(csv_path.parent.name),
        csv_path.with_name("optimization_curves.png"),
        rolling_updates,
    ):
        saved_paths.append(csv_path.with_name("optimization_curves.png"))
    if _plot_grid(
        x_values,
        display_data,
        termination_columns,
        "{0} - Termination".format(csv_path.parent.name),
        csv_path.with_name("termination_curves.png"),
        rolling_updates,
    ):
        saved_paths.append(csv_path.with_name("termination_curves.png"))

    if reward_component_columns:
        reward_fig, reward_axis = plt.subplots(figsize=(12, 6))
        for column, title in reward_component_columns:
            _plot_raw_and_smoothed(
                reward_axis,
                x_values,
                display_data[column],
                label=title,
                rolling_window=rolling_updates,
            )
        reward_axis.set_title(
            "{0} - Reward Components ({1}-update mean)".format(
                csv_path.parent.name,
                rolling_updates,
            )
        )
        reward_axis.set_xlabel("global_step")
        reward_axis.grid(True, alpha=0.3)
        reward_axis.legend(loc="best")
        reward_fig.tight_layout()
        reward_output_path = csv_path.with_name("reward_components.png")
        reward_fig.savefig(reward_output_path, dpi=150, bbox_inches="tight")
        saved_paths.append(reward_output_path)

    episode_metrics_path = csv_path.with_name("episode_metrics.csv")
    if episode_metrics_path.exists():
        episode_data = load_metrics(episode_metrics_path)
        episode_output_path = _plot_episode_returns(
            episode_data,
            csv_path,
            rolling_window=rolling_episodes,
        )
        if episode_output_path is not None:
            saved_paths.append(episode_output_path)
        episode_outcome_path = _plot_episode_outcomes(
            episode_data,
            csv_path,
            rolling_window=rolling_episodes,
        )
        if episode_outcome_path is not None:
            saved_paths.append(episode_outcome_path)

    print("Loaded metrics:", csv_path)
    for saved_path in saved_paths:
        print("Saved figure:", saved_path)
    if "mean_env_reward" in data and "display_mean_shaped_reward" in display_data:
        print("Legacy mean_env_reward values were merged into Mean Shaped Reward where needed.")
    if "mean_selected_route_margin" not in data and "mean_selected_route_margin" in display_data:
        tau_block = config_data.get("tau_block")
        print(
            "Derived legacy Mean Selected Route Margin from mean_selected_route_score and tau_block={0}.".format(
                tau_block
            )
        )
    return saved_paths


def _safe_scene_label(env_id: str, scene_key: str) -> str:
    return SCENE_LABELS.get(env_id, scene_key or env_id)


def _load_manifest_lookup(root: Path) -> Dict[Path, Dict[str, object]]:
    manifest_path = root / "sweep_manifest.json"
    manifest = _load_json(manifest_path)
    lookup = {}
    for entry in manifest.get("runs", []):
        if not isinstance(entry, dict):
            continue
        run_dir = entry.get("run_dir")
        if isinstance(run_dir, str):
            lookup[Path(run_dir).resolve()] = entry
    return lookup


def _discover_compare_csvs(root: Path) -> List[Path]:
    return sorted(path.resolve() for path in root.rglob("metrics.csv"))


def _resolve_scene_metadata(
    root: Path,
    run_dir: Path,
    config_data: Dict[str, object],
    manifest_lookup: Dict[Path, Dict[str, object]],
) -> Tuple[str, str, str]:
    manifest_entry = manifest_lookup.get(run_dir.resolve())
    if manifest_entry is not None:
        scene_key = str(manifest_entry.get("scene_key", run_dir.parent.name))
        env_id = str(manifest_entry.get("env_id", config_data.get("env_id", scene_key)))
        scene_label = str(manifest_entry.get("scene_label", _safe_scene_label(env_id, scene_key)))
        return scene_key, scene_label, env_id

    env_id = config_data.get("env_id")
    env_id = env_id if isinstance(env_id, str) else run_dir.name
    relative_parts = run_dir.relative_to(root).parts
    if len(relative_parts) >= 2 and relative_parts[-1].startswith("seed_"):
        scene_key = relative_parts[-2]
    elif relative_parts:
        scene_key = relative_parts[0]
    else:
        scene_key = run_dir.name
    return scene_key, _safe_scene_label(env_id, scene_key), env_id


def _iter_valid_step_values(
    x_values: Sequence[float],
    y_values: Sequence[float],
) -> Iterable[Tuple[float, float]]:
    for step, value in zip(x_values, y_values):
        if math.isnan(step) or math.isnan(value):
            continue
        yield float(step), float(value)


def _nanmean(values: Sequence[float]) -> float:
    valid = [value for value in values if not math.isnan(value)]
    if not valid:
        return float("nan")
    return float(sum(valid) / len(valid))


def _nanstd(values: Sequence[float]) -> float:
    valid = [value for value in values if not math.isnan(value)]
    if len(valid) <= 1:
        return 0.0 if valid else float("nan")
    mean_value = _nanmean(valid)
    return float(math.sqrt(sum((value - mean_value) ** 2 for value in valid) / len(valid)))


def _final_valid_point(
    x_values: Sequence[float],
    y_values: Sequence[float],
) -> Tuple[float, float]:
    for step, value in reversed(list(zip(x_values, y_values))):
        if math.isnan(step) or math.isnan(value):
            continue
        return float(step), float(value)
    return float("nan"), float("nan")


def load_run_metrics(
    csv_path: Path,
    root: Path,
    manifest_lookup: Dict[Path, Dict[str, object]],
) -> RunMetrics:
    data = load_metrics(csv_path)
    config_data = _load_sibling_config(csv_path)
    display_data = build_display_data(data, config_data)
    scene_key, scene_label, env_id = _resolve_scene_metadata(
        root=root,
        run_dir=csv_path.parent,
        config_data=config_data,
        manifest_lookup=manifest_lookup,
    )
    return RunMetrics(
        csv_path=csv_path,
        data=data,
        display_data=display_data,
        config_data=config_data,
        scene_key=scene_key,
        scene_label=scene_label,
        env_id=env_id,
    )


def _aggregate_scene_series(
    runs: Sequence[RunMetrics],
    column: str,
) -> Tuple[List[float], List[float], List[float]]:
    step_union = sorted(
        {
            step
            for run in runs
            for step, _ in _iter_valid_step_values(
                run.data.get("global_step", []),
                run.display_data.get(column, []),
            )
        }
    )
    if not step_union:
        return [], [], []

    step_to_index = {step: index for index, step in enumerate(step_union)}
    aligned_rows = []
    for run in runs:
        row = [float("nan")] * len(step_union)
        for step, value in _iter_valid_step_values(
            run.data.get("global_step", []),
            run.display_data.get(column, []),
        ):
            row[step_to_index[step]] = value
        aligned_rows.append(row)

    mean_series = []
    std_series = []
    for index in range(len(step_union)):
        column_values = [row[index] for row in aligned_rows]
        mean_series.append(_nanmean(column_values))
        std_series.append(_nanstd(column_values))
    return step_union, mean_series, std_series


def _available_compare_columns(runs: Sequence[RunMetrics]) -> List[Tuple[str, str]]:
    return [
        (column, title)
        for column, title in COMPARE_COLUMNS
        if any(column in run.display_data for run in runs)
    ]


def _write_compare_summary(
    root: Path,
    grouped_runs: Sequence[Tuple[str, str, str, List[RunMetrics]]],
    columns: Sequence[Tuple[str, str]],
) -> Path:
    summary_path = root / "scene_compare_summary.csv"
    header = ["scene_key", "scene_label", "env_id", "run_count", "final_global_step_mean"]
    for column, _ in columns:
        header.extend([column + "_final_mean", column + "_final_std"])

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for scene_key, scene_label, env_id, runs in grouped_runs:
            row = {
                "scene_key": scene_key,
                "scene_label": scene_label,
                "env_id": env_id,
                "run_count": len(runs),
            }
            final_steps = []
            for column, _ in columns:
                final_values = []
                for run in runs:
                    final_step, final_value = _final_valid_point(
                        run.data.get("global_step", []),
                        run.display_data.get(column, []),
                    )
                    if not math.isnan(final_step):
                        final_steps.append(final_step)
                    if not math.isnan(final_value):
                        final_values.append(final_value)
                row[column + "_final_mean"] = _nanmean(final_values)
                row[column + "_final_std"] = _nanstd(final_values)
            row["final_global_step_mean"] = _nanmean(final_steps)
            writer.writerow(row)
    return summary_path


def plot_compare_directory(root: Path) -> List[Path]:
    manifest_lookup = _load_manifest_lookup(root)
    csv_paths = _discover_compare_csvs(root)
    if not csv_paths:
        raise FileNotFoundError("No metrics.csv found under {0}".format(root))

    runs = [load_run_metrics(csv_path, root, manifest_lookup) for csv_path in csv_paths]
    compare_columns = _available_compare_columns(runs)
    if not compare_columns:
        raise ValueError("No plottable comparison columns found under {0}".format(root))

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

    grouped_runs = [
        (scene_key, value["scene_label"], value["env_id"], value["runs"])
        for scene_key, value in grouped.items()
    ]

    num_plots = len(compare_columns)
    num_cols = 2
    num_rows = (num_plots + num_cols - 1) // num_cols
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(13, 4.5 * num_rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for axis, (column, title) in zip(axes, compare_columns):
        for scene_key, scene_label, _, scene_runs in grouped_runs:
            x_values, mean_series, std_series = _aggregate_scene_series(scene_runs, column)
            if not x_values:
                continue
            label = "{0} (n={1})".format(scene_label, len(scene_runs))
            axis.plot(x_values, mean_series, linewidth=2, label=label)
            if any(not math.isnan(value) and value > 0.0 for value in std_series):
                lower = []
                upper = []
                for mean_value, std_value in zip(mean_series, std_series):
                    if math.isnan(mean_value) or math.isnan(std_value):
                        lower.append(float("nan"))
                        upper.append(float("nan"))
                    else:
                        lower.append(mean_value - std_value)
                        upper.append(mean_value + std_value)
                axis.fill_between(x_values, lower, upper, alpha=0.15)
        axis.set_title(title)
        axis.set_xlabel("global_step")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")

    for axis in axes[num_plots:]:
        axis.axis("off")

    fig.suptitle("{0} - Scene Comparison".format(root.name), fontsize=14)
    fig.tight_layout()
    compare_output_path = root / "scene_compare_curves.png"
    fig.savefig(compare_output_path, dpi=150, bbox_inches="tight")

    summary_output_path = _write_compare_summary(root, grouped_runs, compare_columns)
    print("Loaded {0} runs from {1}".format(len(runs), root))
    print("Saved figure:", compare_output_path)
    print("Saved summary:", summary_output_path)
    return [compare_output_path, summary_output_path]


def _resolve_single_run_csv(path: Path) -> Path:
    if path.is_file():
        return path
    csv_path = path / "metrics.csv"
    if csv_path.exists():
        return csv_path
    raise FileNotFoundError("Could not find metrics.csv in {0}".format(path))


def main() -> None:
    args = parse_args()
    if args.rolling_updates < 1:
        raise ValueError("--rolling-updates must be at least 1")
    if args.rolling_episodes < 1:
        raise ValueError("--rolling-episodes must be at least 1")
    path = _resolve_path_arg(args.path)

    if path.is_dir():
        if args.compare or not (path / "metrics.csv").exists():
            plot_compare_directory(path)
        else:
            plot_single_run(
                _resolve_single_run_csv(path),
                rolling_updates=args.rolling_updates,
                rolling_episodes=args.rolling_episodes,
            )
    else:
        plot_single_run(
            _resolve_single_run_csv(path),
            rolling_updates=args.rolling_updates,
            rolling_episodes=args.rolling_episodes,
        )

    if args.no_show:
        plt.close("all")
        return
    plt.show()


if __name__ == "__main__":
    main()
