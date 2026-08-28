"""Freeze and validate the 8/2/4 vehicle split before rollout collection."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .formal_asset_protocol import (
    FORMAL_ASSET_VERSION,
    FORMAL_CARLA_VERSION,
    FORMAL_VEHICLE_POOL,
    MANDATORY_TRAIN_BLUEPRINTS,
    load_strict_formal_vectors,
    sha256_file,
    validate_formal_dynamics_manifest,
)
from .feasibility_scenarios import load_scenario_bank
from .offline_dataset import CRITIC_DYNAMICS_KEYS_V3, load_manifest_critic_dynamics


def _parse_list(value: str | None) -> list[str]:
    return [] if not value else [item.strip() for item in value.split(",") if item.strip()]


def validate_split(
    *,
    training: Sequence[str],
    validation: Sequence[str],
    interpolation_test: Sequence[str],
    extreme_test: Sequence[str],
    available: Sequence[str],
) -> None:
    expected = {
        "training": (training, 8),
        "validation": (validation, 2),
        "interpolation_test": (interpolation_test, 2),
        "extreme_test": (extreme_test, 2),
    }
    for name, (values, count) in expected.items():
        if len(values) != count or len(set(values)) != count:
            raise ValueError(f"{name} must contain exactly {count} unique blueprints")
    all_values = [item for values, _ in expected.values() for item in values]
    if len(all_values) != len(set(all_values)):
        raise ValueError("vehicle split groups must be pairwise disjoint")
    missing = sorted(set(all_values) - set(available))
    if missing:
        raise ValueError(f"vehicle dynamics manifest is missing split blueprints: {missing}")


def _scaled_vectors(
    dynamics_manifest: str, blueprints: Sequence[str]
) -> tuple[np.ndarray, dict[str, Mapping[str, float]]]:
    vectors = []
    physical: dict[str, Mapping[str, float]] = {}
    for blueprint in blueprints:
        vector, values = load_manifest_critic_dynamics(dynamics_manifest, blueprint)
        vectors.append(vector)
        physical[blueprint] = values
    return np.stack(vectors), physical


def propose_split(
    dynamics_manifest: str, blueprints: Sequence[str]
) -> dict[str, list[str]]:
    """Apply the frozen 8/2/4 physics split without outcome information."""
    names = sorted(set(str(item) for item in blueprints))
    expected = sorted(item["blueprint"] for item in FORMAL_VEHICLE_POOL)
    if names != expected:
        raise ValueError("formal vehicle split requires the frozen 14-blueprint pool")
    vectors, _ = load_strict_formal_vectors(dynamics_manifest, names)
    by_name = {name: vectors[index] for index, name in enumerate(names)}
    center = np.median(vectors, axis=0)
    mandatory = set(MANDATORY_TRAIN_BLUEPRINTS)
    eligible_extreme = [name for name in names if name not in mandatory]
    extreme = sorted(
        eligible_extreme,
        key=lambda name: (-float(np.linalg.norm(by_name[name] - center)), name),
    )[:2]
    remaining = [name for name in names if name not in set(extreme)]
    selectable = [name for name in remaining if name not in mandatory]

    candidates = []
    for additional in itertools.combinations(selectable, 6):
        training = sorted(mandatory | set(additional))
        held_out = sorted(set(remaining) - set(training))
        train_vectors = np.stack([by_name[name] for name in training])
        lower = train_vectors.min(axis=0) - 1e-9
        upper = train_vectors.max(axis=0) + 1e-9
        if not all(np.all(by_name[name] >= lower) and np.all(by_name[name] <= upper) for name in held_out):
            continue
        ranges = train_vectors.max(axis=0) - train_vectors.min(axis=0)
        coverage_volume = float(np.log(np.maximum(ranges, 1e-9)).sum())
        pairwise = np.linalg.norm(
            train_vectors[:, None, :] - train_vectors[None, :, :], axis=-1
        )
        pairwise[pairwise <= 1e-12] = np.inf
        minimum_separation = float(pairwise.min())
        candidates.append((coverage_volume, minimum_separation, training, held_out))
    if not candidates:
        raise ValueError(
            "no legal formal 8/2/4 split keeps all four non-extreme holdouts inside the training envelope"
        )
    candidates.sort(key=lambda item: (-item[0], -item[1], tuple(item[2])))
    _, _, training, held_out = candidates[0]
    train_center = np.stack([by_name[name] for name in training]).mean(axis=0)
    by_center_distance = sorted(
        held_out,
        key=lambda name: (float(np.linalg.norm(by_name[name] - train_center)), name),
    )
    validation = by_center_distance[:2]
    interpolation = by_center_distance[2:]
    return {
        "training": list(training),
        "validation": list(validation),
        "test_interpolation": list(interpolation),
        "test_extreme": sorted(extreme),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze unified-critic vehicle splits")
    parser.add_argument("--dynamics-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--route-bank")
    parser.add_argument("--training")
    parser.add_argument("--validation")
    parser.add_argument("--test-interpolation")
    parser.add_argument("--test-extreme")
    args = parser.parse_args()
    source = Path(args.dynamics_manifest).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    vehicles = payload.get("vehicles")
    if not isinstance(vehicles, dict):
        raise ValueError("dynamics manifest must contain a vehicles mapping")
    validate_formal_dynamics_manifest(payload)
    if args.route_bank:
        load_scenario_bank(args.route_bank, require_complete_bank=True)
    explicit = any(
        value is not None
        for value in (args.training, args.validation, args.test_interpolation, args.test_extreme)
    )
    if explicit:
        if not all(
            value is not None
            for value in (args.training, args.validation, args.test_interpolation, args.test_extreme)
        ):
            raise ValueError("either provide all four explicit split arguments or none")
        split = {
            "training": _parse_list(args.training),
            "validation": _parse_list(args.validation),
            "test_interpolation": _parse_list(args.test_interpolation),
            "test_extreme": _parse_list(args.test_extreme),
        }
    else:
        split = propose_split(str(source), sorted(vehicles))
    validate_split(
        training=split["training"],
        validation=split["validation"],
        interpolation_test=split["test_interpolation"],
        extreme_test=split["test_extreme"],
        available=sorted(vehicles),
    )
    selected = [item for values in split.values() for item in values]
    _, physical = _scaled_vectors(str(source), selected)
    output_payload: dict[str, Any] = {
        "schema_version": 2,
        "asset_version": FORMAL_ASSET_VERSION,
        "carla_version": FORMAL_CARLA_VERSION,
        "frozen": True,
        "dynamics_manifest": str(source),
        "dynamics_manifest_sha256": sha256_file(source),
        "route_bank": None if not args.route_bank else str(Path(args.route_bank).expanduser().resolve()),
        "route_bank_sha256": None if not args.route_bank else sha256_file(args.route_bank),
        "critic_dynamics_order": list(CRITIC_DYNAMICS_KEYS_V3),
        "split_rule": {
            "mandatory_training": list(MANDATORY_TRAIN_BLUEPRINTS),
            "extreme": "two largest normalized distances from the 14-vehicle median, excluding mandatory training anchors",
            "training": "maximum regularized componentwise-hyperrectangle log-volume among eight-vehicle envelopes containing all four non-extreme holdouts",
            "validation": "two holdouts closest to the training centroid",
            "interpolation_test": "two remaining holdouts inside the training componentwise envelope",
            "tie_break": "blueprint lexical order",
        },
        **split,
        "resolved_physical_dynamics": physical,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output.resolve()), **split}, ensure_ascii=False))


if __name__ == "__main__":
    main()
