"""Create a legacy *distillation* dataset from a vehicle-specific critic.

This is retained as an experimental baseline.  Paper results for the unified
critic should use ``collect_unified_critic_rollouts.py`` instead.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from .phase2_common import ExportedNumpyCritic, load_json, rollout_candidate_states
    from .offline_dataset import DISTILLATION_SOURCE, write_dataset
except ImportError:
    from phase2_common import ExportedNumpyCritic, load_json, rollout_candidate_states
    from offline_dataset import DISTILLATION_SOURCE, write_dataset


def parse_dynamics_vector(value: str) -> np.ndarray:
    values = np.asarray([float(item.strip()) for item in value.split(",")], dtype=np.float32)
    if values.shape != (5,) or not np.all(np.isfinite(values)):
        raise ValueError("--dynamics-vector must contain five finite normalized values")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--critic-weights", required=True)
    parser.add_argument("--critic-meta")
    parser.add_argument("--dynamics-vector", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vehicle-blueprint", required=True)
    parser.add_argument("--vehicle-label", required=True)
    parser.add_argument("--target-len", type=int)
    parser.add_argument("--target-dt", type=float)
    args = parser.parse_args()

    candidates = load_json(args.candidates)
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidate JSON must contain a non-empty list")
    dynamics = parse_dynamics_vector(args.dynamics_vector)
    critic = ExportedNumpyCritic(args.critic_weights, args.critic_meta)
    observations = []
    targets = []
    for candidate in candidates:
        prepared = rollout_candidate_states(
            candidate,
            target_len=args.target_len,
            target_dt=args.target_dt,
        )
        for obs in prepared["observations"]:
            observations.append(np.asarray(obs, dtype=np.float32))
            targets.append(float(critic.score_observation(obs)))
    obs4 = np.stack(observations)
    output, _sidecar = write_dataset(
        args.output,
        obs4=obs4,
        dynamics=np.broadcast_to(dynamics, (len(obs4), 5)).copy(),
        targets=np.asarray(targets, dtype=np.float32),
        metadata={
            "data_source": DISTILLATION_SOURCE,
            "vehicle_label": args.vehicle_label,
            "vehicle_blueprint": args.vehicle_blueprint,
            "candidate_source": str(Path(args.candidates).resolve()),
            "teacher_critic_weights": str(Path(args.critic_weights).resolve()),
            "teacher_critic_meta": (
                str(Path(args.critic_meta).resolve()) if args.critic_meta else None
            ),
            "dynamics_vector": dynamics.tolist(),
        },
    )
    print(f"wrote {len(obs4)} samples to {output}")


if __name__ == "__main__":
    main()
