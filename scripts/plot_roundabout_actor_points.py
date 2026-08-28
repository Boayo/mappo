from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_ACTORS = ("ego", "car1", "car2")
DEFAULT_OUTPUT = _REPO_ROOT / "artifacts" / "roundabout_actor_points.png"

VEHICLE_TYPE_COLORS: Dict[str, str] = {
    "tesla": "#1f77b4",
    "carlacola": "#ff7f0e",
    "pedestrian": "#2ca02c",
    "unknown": "#7f7f7f",
}

ROUNDABOUT_VEHICLE_TYPES: Dict[str, str] = {
    "ego": "tesla",
    "car1": "tesla",
    "car2": "carlacola",
    "car3": "tesla",
    "pedestrain1": "pedestrian",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot ROUND_TOWN3 actor start/end points with colors by vehicle type."
    )
    parser.add_argument(
        "--actors",
        default=",".join(DEFAULT_ACTORS),
        help="Comma-separated actor ids to draw. Default: ego,car1,car2",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help="Path to save the rendered PNG.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Town03 Roundabout Actor Start/End Points",
        help="Plot title.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open an interactive window after saving. Requires a GUI backend.",
    )
    return parser.parse_args()


def _load_roundabout_scenario() -> Dict[str, object]:
    scenarios_path = _SRC_ROOT / "cleanrl_mappo" / "runtime" / "carla" / "scenarios.py"
    spec = importlib.util.spec_from_file_location("_roundabout_scenarios", scenarios_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load scenario definitions from {scenarios_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.Scenarios.ROUND_TOWN3)


def _parse_actor_ids(raw: str) -> List[str]:
    return [actor_id.strip() for actor_id in str(raw).split(",") if actor_id.strip()]


def _actor_points(
    actor_ids: Iterable[str],
) -> List[Tuple[str, str, List[float], List[List[float]], List[float]]]:
    scenario = _load_roundabout_scenario()
    points: List[Tuple[str, str, List[float], List[List[float]], List[float]]] = []
    for actor_id in actor_ids:
        actor_spec = scenario["actors"].get(actor_id)
        if actor_spec is None:
            raise KeyError(f"Unknown actor_id {actor_id!r} for ROUND_TOWN3")
        points.append(
            (
                actor_id,
                ROUNDABOUT_VEHICLE_TYPES.get(actor_id, "unknown"),
                list(actor_spec["start"]),
                [list(via) for via in actor_spec.get("route_via", [])],
                list(actor_spec["end"]),
            )
        )
    return points


def _color_for_vehicle_type(vehicle_type: str) -> str:
    return VEHICLE_TYPE_COLORS.get(vehicle_type, VEHICLE_TYPE_COLORS["unknown"])


def _draw_plot(
    actor_points: List[Tuple[str, str, List[float], List[List[float]], List[float]]],
    *,
    title: str,
    output_path: Path,
    show: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=140)
    legend_seen = set()

    for actor_id, vehicle_type, start, route_via, end in actor_points:
        color = _color_for_vehicle_type(vehicle_type)
        label = vehicle_type if vehicle_type not in legend_seen else None
        legend_seen.add(vehicle_type)

        start_x, start_y = float(start[0]), float(start[1])
        end_x, end_y = float(end[0]), float(end[1])
        route_points = [start] + list(route_via) + [end]

        ax.plot(
            [float(point[0]) for point in route_points],
            [float(point[1]) for point in route_points],
            linestyle="--",
            linewidth=1.5,
            color=color,
            alpha=0.75,
        )
        ax.scatter(
            [start_x],
            [start_y],
            s=90,
            color=color,
            marker="o",
            label=label,
            zorder=3,
        )
        ax.scatter(
            [end_x],
            [end_y],
            s=110,
            color=color,
            marker="x",
            linewidths=2.0,
            zorder=3,
        )
        for via_index, via in enumerate(route_via, start=1):
            via_x, via_y = float(via[0]), float(via[1])
            ax.scatter(
                [via_x],
                [via_y],
                s=84,
                color=color,
                marker="D",
                edgecolors="white",
                linewidths=0.8,
                zorder=3,
            )
            ax.annotate(
                f"{actor_id} V{via_index}",
                (via_x, via_y),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=9,
                color=color,
            )
        ax.annotate(
            f"{actor_id} S",
            (start_x, start_y),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
            color=color,
            weight="bold",
        )
        ax.annotate(
            f"{actor_id} G",
            (end_x, end_y),
            textcoords="offset points",
            xytext=(6, -14),
            fontsize=9,
            color=color,
        )

    ax.set_title(title)
    ax.set_xlabel("World X")
    ax.set_ylabel("World Y")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.axis("equal")
    ax.invert_yaxis()
    ax.legend(title="Vehicle Type")

    fig.tight_layout()
    fig.savefig(output_path)

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    args = parse_args()
    actor_ids = _parse_actor_ids(args.actors)
    actor_points = _actor_points(actor_ids)
    _draw_plot(
        actor_points,
        title=str(args.title),
        output_path=Path(args.output).resolve(),
        show=bool(args.show),
    )
    print("wrote", Path(args.output).resolve())


if __name__ == "__main__":
    main()
