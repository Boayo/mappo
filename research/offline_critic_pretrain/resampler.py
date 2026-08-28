#!/usr/bin/env python3
"""Importance resampling for Phase 2 scored trajectories."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np

try:
    from .phase2_common import AEB_ACTION, DEFAULT_ALL_BLOCK_PENALTY, load_json, save_json
except ImportError:
    from phase2_common import AEB_ACTION, DEFAULT_ALL_BLOCK_PENALTY, load_json, save_json


def resample_scored_candidates(
    scored_candidates: List[Dict[str, Any]],
    sample_count: int = 1,
    seed: int = 0,
    temperature: float = 1.0,
    all_block_penalty: float = DEFAULT_ALL_BLOCK_PENALTY,
) -> Dict[str, Any]:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")

    results = [dict(item) for item in scored_candidates]
    valid_indices = [idx for idx, item in enumerate(results) if not bool(item.get("blocked", False))]

    for item in results:
        item["selected_weight"] = 0.0

    if not valid_indices:
        return {
            "selected_indices": [],
            "all_blocked": True,
            "aeb_triggered": True,
            "aeb_action": dict(AEB_ACTION),
            "penalty_applied": float(all_block_penalty),
            "done": True,
            "numeric_fallback_used": False,
            "candidates": results,
        }

    scores = np.asarray([float(results[idx]["route_score"]) for idx in valid_indices], dtype=np.float64)
    beta = 1.0 / max(float(temperature), 1e-6)
    scaled_scores = scores * beta
    max_score = float(np.max(scaled_scores))
    raw_weights = np.exp(scaled_scores - max_score)
    total = float(np.sum(raw_weights))

    if (not np.isfinite(total)) or total <= 0.0:
        best_valid = valid_indices[int(np.argmax(scores))]
        results[best_valid]["selected_weight"] = 1.0
        return {
            "selected_indices": [best_valid] * sample_count,
            "all_blocked": False,
            "aeb_triggered": False,
            "aeb_action": None,
            "penalty_applied": 0.0,
            "done": False,
            "numeric_fallback_used": True,
            "candidates": results,
        }

    weights = raw_weights / total
    for offset, idx in enumerate(valid_indices):
        results[idx]["selected_weight"] = float(weights[offset])

    rng = np.random.RandomState(seed)
    sampled_offsets = rng.choice(len(valid_indices), size=sample_count, replace=True, p=weights)
    selected_indices = [valid_indices[int(offset)] for offset in sampled_offsets.tolist()]

    return {
        "selected_indices": selected_indices,
        "all_blocked": False,
        "aeb_triggered": False,
        "aeb_action": None,
        "penalty_applied": 0.0,
        "done": False,
        "numeric_fallback_used": False,
        "candidates": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Resample Phase 2 scored trajectories.")
    parser.add_argument("--scored", required=True, help="Path to scored trajectory JSON.")
    parser.add_argument("--sample-count", type=int, default=1, help="Number of samples to draw.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampling.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature; lower is sharper, higher is flatter.")
    parser.add_argument("--all-block-penalty", type=float, default=DEFAULT_ALL_BLOCK_PENALTY, help="Penalty when all candidates are blocked.")
    parser.add_argument("--output", required=True, help="Path to resampled output JSON.")
    args = parser.parse_args()

    scored_candidates = load_json(args.scored)
    if not isinstance(scored_candidates, list):
        raise TypeError("scored file must contain a list of scored candidates")

    payload = resample_scored_candidates(
        scored_candidates,
        sample_count=args.sample_count,
        seed=args.seed,
        temperature=args.temperature,
        all_block_penalty=args.all_block_penalty,
    )
    save_json(args.output, payload)


if __name__ == "__main__":
    main()
