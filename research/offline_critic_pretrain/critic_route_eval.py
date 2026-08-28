#!/usr/bin/env python3
"""Offline route-score analysis and threshold calibration."""

from __future__ import annotations

import argparse
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

try:
    from .phase2_common import load_json, save_json
except ImportError:
    from phase2_common import load_json, save_json


def _is_infeasible(label: Any) -> bool:
    if isinstance(label, bool):
        return not label
    if label is None:
        raise ValueError("threshold calibration requires labels")
    label_text = str(label).strip().lower()
    return label_text in {"infeasible", "invalid", "blocked", "false", "0"}


def suggest_tau_block(scored_candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    labeled = [item for item in scored_candidates if item.get("label") is not None]
    if not labeled:
        raise ValueError("no labels found; add `label` to scored candidates before calibration")

    min_values = np.asarray([float(item["min_value"]) for item in labeled], dtype=np.float64)
    infeasible_mask = np.asarray([_is_infeasible(item["label"]) for item in labeled], dtype=bool)
    feasible_mask = ~infeasible_mask

    best_payload = None
    for tau in np.unique(np.sort(min_values)):
        predicted_block = min_values < tau
        infeasible_recall = float(np.mean(predicted_block[infeasible_mask])) if np.any(infeasible_mask) else 0.0
        feasible_false_block = float(np.mean(predicted_block[feasible_mask])) if np.any(feasible_mask) else 0.0
        candidate = {
            "tau_block": float(tau),
            "infeasible_recall": infeasible_recall,
            "feasible_false_block": feasible_false_block,
        }
        if best_payload is None:
            best_payload = candidate
            continue
        current_score = (best_payload["infeasible_recall"] >= 0.9, -best_payload["feasible_false_block"], best_payload["tau_block"])
        next_score = (candidate["infeasible_recall"] >= 0.9, -candidate["feasible_false_block"], candidate["tau_block"])
        if next_score > current_score:
            best_payload = candidate

    assert best_payload is not None
    return best_payload


def summarize_scores(scored_candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    blocked = [item for item in scored_candidates if bool(item.get("blocked", False))]
    usable = [item for item in scored_candidates if not bool(item.get("blocked", False))]
    return {
        "count": len(scored_candidates),
        "blocked_count": len(blocked),
        "usable_count": len(usable),
        "mean_route_score": float(np.mean([float(item["route_score"]) for item in scored_candidates])) if scored_candidates else 0.0,
        "mean_min_value": float(np.mean([float(item["min_value"]) for item in scored_candidates])) if scored_candidates else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate scored routes and suggest tau_block.")
    parser.add_argument("--scored", required=True, help="Path to scored trajectory JSON.")
    parser.add_argument("--output", required=True, help="Path to evaluation output JSON.")
    args = parser.parse_args()

    scored_candidates = load_json(args.scored)
    if not isinstance(scored_candidates, list):
        raise TypeError("scored file must contain a list of scored candidates")

    payload = {
        "summary": summarize_scores(scored_candidates),
    }
    labels_present = any(item.get("label") is not None for item in scored_candidates)
    if labels_present:
        payload["tau_block_suggestion"] = suggest_tau_block(scored_candidates)

    save_json(args.output, payload)


if __name__ == "__main__":
    main()
