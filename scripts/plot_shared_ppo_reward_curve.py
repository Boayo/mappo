"""Plot exact shared-PPO episode rewards recorded during training.

This script does not require CARLA. Right-click automatically selects the
newest timestamped formal run; CLI arguments can select any run directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


SCRIPT_RUNS_ROOT = _REPO_ROOT / "artifacts/shared_ppo_v1"
SCRIPT_RUN_PREFIX = "shared_ppo_formal_v2_seed1_"
SCRIPT_SMOOTHING_EPISODES = 100


def latest_timestamped_run(
    runs_root: Path = SCRIPT_RUNS_ROOT, prefix: str = SCRIPT_RUN_PREFIX
) -> Path:
    def is_timestamped(path: Path) -> bool:
        suffix = path.name[len(prefix) :]
        return (
            len(suffix) == 15
            and suffix[8] == "_"
            and suffix[:8].isdigit()
            and suffix[9:].isdigit()
        )

    candidates = sorted(
        path
        for path in Path(runs_root).glob(prefix + "*")
        if path.is_dir() and is_timestamped(path)
    )
    if not candidates:
        raise FileNotFoundError(
            "No timestamped shared-PPO run matching {0}* exists in {1}."
            .format(prefix, runs_root)
        )
    return candidates[-1]


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, min(int(window), int(values.size)))
    if values.size == 0:
        return values.copy()
    cumulative = np.cumsum(np.insert(values.astype(np.float64), 0, 0.0))
    return (cumulative[window:] - cumulative[:-window]) / float(window)


def load_episode_metrics(path: Path) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(
            "No per-episode reward history was found at {0}. The original 200k "
            "trainer did not save this data, so its curve cannot be reconstructed "
            "from a checkpoint or manifest; rerun with the updated trainer."
            .format(path)
        )
    rows: List[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows.extend(csv.DictReader(handle))
    if not rows:
        raise ValueError("episode metrics CSV contains no completed episodes: {0}".format(path))
    required = {
        "global_step", "episode_return", "episode_length",
        "mean_reward_per_step", "route_complete",
    }
    missing = required.difference(rows[0])
    if missing:
        raise ValueError("episode metrics CSV is missing columns: {0}".format(sorted(missing)))
    return {
        "global_step": np.asarray([int(row["global_step"]) for row in rows], dtype=np.int64),
        "episode_return": np.asarray([float(row["episode_return"]) for row in rows]),
        "episode_length": np.asarray([int(row["episode_length"]) for row in rows]),
        "mean_reward_per_step": np.asarray(
            [float(row["mean_reward_per_step"]) for row in rows]
        ),
        "route_complete": np.asarray([int(row["route_complete"]) for row in rows]),
    }


def plot_reward_curve(run_dir: Path, smoothing_episodes: int = 100) -> Path:
    # Import lazily so CSV validation and error reporting work even on a
    # machine where the optional plotting package has not been installed.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir).expanduser().resolve()
    metrics = load_episode_metrics(run_dir / "training_episode_metrics.csv")
    count = int(metrics["global_step"].size)
    window = max(1, min(int(smoothing_episodes), count))
    smooth_x = metrics["global_step"][window - 1 :]
    smooth_return = _moving_average(metrics["episode_return"], window)
    smooth_step_reward = _moving_average(metrics["mean_reward_per_step"], window)
    smooth_completion = _moving_average(metrics["route_complete"], window)

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(
        metrics["global_step"], metrics["episode_return"],
        color="#9aa0a6", alpha=0.22, linewidth=0.7, label="episode return",
    )
    axes[0].plot(
        smooth_x, smooth_return, color="#1565c0", linewidth=2.0,
        label="{0}-episode moving average".format(window),
    )
    axes[0].set_ylabel("Episode return")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        smooth_x, smooth_step_reward, color="#00897b", linewidth=2.0,
    )
    axes[1].set_ylabel("Mean reward / step")
    axes[1].grid(alpha=0.25)

    axes[2].plot(
        smooth_x, smooth_completion, color="#ef6c00", linewidth=2.0,
    )
    axes[2].set_ylabel("Completion rate")
    axes[2].set_xlabel("PPO decision steps")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].grid(alpha=0.25)

    fig.suptitle("Shared waypoint PPO training curves")
    fig.tight_layout()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    output = plots_dir / "training_reward_curve.png"
    fig.savefig(str(output), dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "episodes": count,
        "last_global_step": int(metrics["global_step"][-1]),
        "smoothing_episodes": window,
        "final_smoothed_episode_return": float(smooth_return[-1]),
        "final_smoothed_mean_reward_per_step": float(smooth_step_reward[-1]),
        "final_smoothed_completion_rate": float(smooth_completion[-1]),
        "source": "training_episode_metrics.csv",
        "figure": str(output),
    }
    (plots_dir / "training_reward_curve_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return output


def plot_ppo_diagnostics(run_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir).expanduser().resolve()
    path = run_dir / "ppo_update_metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(
            "No PPO update diagnostics were found at {0}; rerun with the updated trainer."
            .format(path)
        )
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("PPO update metrics CSV contains no updates: {0}".format(path))

    steps = np.asarray([int(row["global_step"]) for row in rows])

    def values(name: str) -> np.ndarray:
        return np.asarray([float(row[name]) for row in rows], dtype=np.float64)

    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True)
    axes[0, 0].plot(steps, values("policy_loss"), color="#1565c0")
    axes[0, 0].set_ylabel("Policy loss")

    axes[0, 1].plot(steps, values("value_loss"), color="#c62828")
    axes[0, 1].set_ylabel("Value loss")
    axes[0, 1].set_yscale("symlog", linthresh=1e-3)

    entropy_axis = axes[1, 0]
    entropy_loss_axis = entropy_axis.twinx()
    entropy_axis.plot(
        steps, values("gaussian_entropy"), color="#6a1b9a", label="Gaussian entropy"
    )
    entropy_loss_axis.plot(
        steps,
        values("entropy_loss_contribution"),
        color="#ad1457",
        linestyle="--",
        label="Entropy loss contribution",
    )
    entropy_axis.set_ylabel("Gaussian entropy")
    entropy_loss_axis.set_ylabel("-ent_coef × entropy")
    entropy_axis.legend(loc="upper left")
    entropy_loss_axis.legend(loc="upper right")

    kl_axis = axes[1, 1]
    clip_axis = kl_axis.twinx()
    kl_axis.plot(steps, values("approx_kl"), color="#00897b", label="Approx KL")
    clip_axis.plot(
        steps, values("clip_fraction"), color="#ef6c00", linestyle="--",
        label="Clip fraction",
    )
    kl_axis.set_ylabel("Approx KL")
    clip_axis.set_ylabel("Clip fraction")
    kl_axis.legend(loc="upper left")
    clip_axis.legend(loc="upper right")

    axes[2, 0].plot(
        steps, values("explained_variance_before_update"),
        color="#9e9e9e", label="Before update",
    )
    axes[2, 0].plot(
        steps, values("explained_variance_after_update"),
        color="#2e7d32", label="After update",
    )
    axes[2, 0].axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
    axes[2, 0].set_ylabel("Explained variance")
    axes[2, 0].set_xlabel("PPO decision steps")
    axes[2, 0].legend(loc="best")

    axes[2, 1].plot(
        steps, values("steer_action_std"), color="#3949ab", label="Steer std"
    )
    axes[2, 1].plot(
        steps, values("longitudinal_action_std"),
        color="#f4511e", label="Throttle/brake std",
    )
    axes[2, 1].set_ylabel("Sampled action std")
    axes[2, 1].set_xlabel("PPO decision steps")
    axes[2, 1].legend(loc="best")

    for axis in axes.flat:
        axis.grid(alpha=0.25)
    fig.suptitle("Shared waypoint PPO optimization diagnostics")
    fig.tight_layout()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    output = plots_dir / "ppo_diagnostics.png"
    fig.savefig(str(output), dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot shared-PPO training rewards")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="run directory; right-click defaults to the newest timestamped formal run",
    )
    parser.add_argument(
        "--smoothing-episodes", type=int, default=SCRIPT_SMOOTHING_EPISODES
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_dir = args.run_dir or latest_timestamped_run()
    print("Selected shared-PPO run: {0}".format(run_dir))
    figure = plot_reward_curve(run_dir, args.smoothing_episodes)
    print("Shared-PPO reward curve: {0}".format(figure))
    diagnostics = plot_ppo_diagnostics(run_dir)
    print("Shared-PPO diagnostics: {0}".format(diagnostics))
