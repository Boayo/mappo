#!/usr/bin/env python3
"""Static sanity checks for exported critics."""

from __future__ import annotations

import argparse
import math
from typing import List, Tuple

import numpy as np

try:
    from .phase2_common import ExportedNumpyCritic
except ImportError:
    from phase2_common import ExportedNumpyCritic


def build_sanity_observations() -> List[Tuple[str, np.ndarray]]:
    return [
        ("smooth_straight", np.array([0.20, 0.00, 0.00, 0.20], dtype=np.float32)),
        ("mild_turn", np.array([0.18, 0.08, 0.15, 0.30], dtype=np.float32)),
        ("sharp_turn_fast", np.array([0.10, 0.35, 0.55, 0.70], dtype=np.float32)),
        ("very_fast_sharp_turn", np.array([0.08, 0.45, 0.75, 0.90], dtype=np.float32)),
        ("overspeed_straight", np.array([0.20, 0.00, 0.00, 1.00], dtype=np.float32)),
        ("behind_target", np.array([-0.20, 0.00, 0.00, 0.20], dtype=np.float32)),
        ("sideways_target", np.array([0.05, 0.40, 0.50, 0.35], dtype=np.float32)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run static sanity checks on an exported critic.")
    parser.add_argument("--critic-weights", required=True, help="Path to exported critic .npz weights.")
    parser.add_argument("--critic-meta", required=False, default=None, help="Path to critic metadata JSON.")
    args = parser.parse_args()

    critic = ExportedNumpyCritic(args.critic_weights, args.critic_meta)
    cases = build_sanity_observations()
    for name, obs in cases:
        score = critic.score_observation(obs)
        print(f"{name:24s} score={score: .6f} obs={obs.tolist()}")


if __name__ == "__main__":
    main()
