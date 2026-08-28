#!/usr/bin/env python3
"""Score candidate trajectories with a local-frame critic."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from .phase2_common import (
        ExportedNumpyCritic,
        load_json,
        rollout_candidate_states,
        save_json,
    )
except ImportError:
    from phase2_common import ExportedNumpyCritic, load_json, rollout_candidate_states, save_json


def score_trajectory(
    candidate: Dict[str, Any],
    critic: ExportedNumpyCritic,
    tau_block_local: float,
    target_len: Optional[int] = None,
    target_dt: Optional[float] = None,
    keep_local_values: bool = True,
) -> Dict[str, Any]:
    prepared = rollout_candidate_states(candidate, target_len=target_len, target_dt=target_dt)

    local_values: List[float] = []
    min_value = float("inf")
    route_score = 0.0
    block_step = None

    for step_idx, obs in enumerate(prepared["observations"], start=1):
        value = float(critic.score_observation(obs))
        local_values.append(value)
        min_value = min(min_value, value)
        if value < tau_block_local:
            block_step = step_idx
            route_score = float("-inf")
            break
        route_score += value

    values_array = np.asarray(local_values, dtype=np.float32)
    mean_value = float(np.mean(values_array)) if len(values_array) > 0 else float("nan")

    scored = {
        "vehicle_type": prepared["vehicle_type"],
        "T_requested": prepared["T_requested"],
        "T_evaluated": int(len(local_values)),
        "dt": prepared["dt"],
        "min_value": float(min_value if min_value != float("inf") else float("nan")),
        "route_score": float(route_score),
        "mean_value": mean_value,
        "blocked": bool(block_step is not None),
        "block_step": block_step,
        "dynamics": prepared["dynamics"],
        "selected_weight": 0.0,
    }
    if keep_local_values:
        scored["local_values"] = [float(v) for v in local_values]
    return scored


def score_candidates(
    candidates: List[Dict[str, Any]],
    critic: ExportedNumpyCritic,
    tau_block_local: float,
    target_len: Optional[int] = None,
    target_dt: Optional[float] = None,
    keep_local_values: bool = True,
) -> List[Dict[str, Any]]:
    if target_len is None:
        lengths = {len(item["waypoints"]) for item in candidates}
        if len(lengths) > 1:
            raise ValueError("candidate trajectories must share the same length unless --target-len is provided")
    if target_dt is None:
        dts = {float(item["dt"]) for item in candidates}
        if len(dts) > 1:
            raise ValueError("candidate trajectories must share the same dt unless --target-dt is provided")

    results: List[Dict[str, Any]] = []
    for idx, candidate in enumerate(candidates):
        scored = score_trajectory(
            candidate,
            critic=critic,
            tau_block_local=tau_block_local,
            target_len=target_len,
            target_dt=target_dt,
            keep_local_values=keep_local_values,
        )
        scored["candidate_index"] = idx
        if candidate.get("label") is not None:
            scored["label"] = candidate["label"]
        results.append(scored)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score candidate trajectories with a local-frame critic.")
    parser.add_argument("--candidates", required=True, help="Path to candidate trajectory JSON.")
    parser.add_argument("--critic-weights", required=True, help="Path to exported critic .npz weights.")
    parser.add_argument("--critic-meta", required=False, default=None, help="Path to critic metadata JSON.")
    parser.add_argument("--tau-block", required=True, type=float, help="Blocking threshold on local critic value.")
    parser.add_argument("--target-len", type=int, default=None, help="Optional fixed trajectory length T.")
    parser.add_argument("--target-dt", type=float, default=None, help="Optional fixed dt override.")
    parser.add_argument("--drop-local-values", action="store_true", help="Do not include per-step values in output.")
    parser.add_argument("--output", required=True, help="Path to scored trajectory JSON.")
    args = parser.parse_args()

    candidates = load_json(args.candidates)
    if not isinstance(candidates, list):
        raise TypeError("candidate file must contain a list of candidate trajectories")

    critic = ExportedNumpyCritic(args.critic_weights, args.critic_meta)
    scored = score_candidates(
        candidates,
        critic=critic,
        tau_block_local=args.tau_block,
        target_len=args.target_len,
        target_dt=args.target_dt,
        keep_local_values=not args.drop_local_values,
    )
    save_json(args.output, scored)


if __name__ == "__main__":
    main()
