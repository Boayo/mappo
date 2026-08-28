import csv
from pathlib import Path

import numpy as np

from scripts.plot_shared_ppo_reward_curve import (
    _moving_average,
    latest_timestamped_run,
    load_episode_metrics,
)


def test_moving_average_uses_complete_trailing_windows():
    observed = _moving_average(np.asarray([1.0, 2.0, 3.0, 4.0]), 3)
    np.testing.assert_allclose(observed, np.asarray([2.0, 3.0]))


def test_load_episode_metrics(tmp_path: Path):
    path = tmp_path / "training_episode_metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "global_step", "episode_return", "episode_length",
                "mean_reward_per_step", "route_complete",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "global_step": 20,
                "episode_return": 10.0,
                "episode_length": 20,
                "mean_reward_per_step": 0.5,
                "route_complete": 1,
            }
        )
    metrics = load_episode_metrics(path)
    assert metrics["global_step"].tolist() == [20]
    assert metrics["episode_return"].tolist() == [10.0]
    assert metrics["route_complete"].tolist() == [1]


def test_latest_timestamped_run_uses_lexicographically_latest_timestamp(tmp_path: Path):
    older = tmp_path / "shared_ppo_formal_v2_seed1_20260720_120000"
    newer = tmp_path / "shared_ppo_formal_v2_seed1_20260720_130000"
    unrelated = tmp_path / "shared_ppo_pilot_seed1_20260720_140000"
    for path in (older, newer, unrelated):
        path.mkdir()
    assert latest_timestamped_run(tmp_path) == newer
