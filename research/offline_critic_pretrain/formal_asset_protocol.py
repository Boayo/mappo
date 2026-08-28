"""Frozen protocol constants and validation for shared-PPO formal assets."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .offline_dataset import CRITIC_DYNAMICS_KEYS_V3, load_manifest_critic_dynamics


FORMAL_ASSET_VERSION = "shared_ppo_assets_v1"
FORMAL_CARLA_VERSION = "0.9.13"
MANDATORY_TRAIN_BLUEPRINTS = (
    "vehicle.tesla.model3",
    "vehicle.carlamotors.carlacola",
)
FORMAL_VEHICLE_POOL = (
    {"label": "microlino", "blueprint": "vehicle.micro.microlino", "reference_type": "tesla"},
    {"label": "audi_a2", "blueprint": "vehicle.audi.a2", "reference_type": "tesla"},
    {"label": "audi_tt", "blueprint": "vehicle.audi.tt", "reference_type": "tesla"},
    {"label": "citroen_c3", "blueprint": "vehicle.citroen.c3", "reference_type": "tesla"},
    {"label": "toyota_prius", "blueprint": "vehicle.toyota.prius", "reference_type": "tesla"},
    {"label": "tesla_model3", "blueprint": "vehicle.tesla.model3", "reference_type": "tesla"},
    {"label": "ford_mustang", "blueprint": "vehicle.ford.mustang", "reference_type": "tesla"},
    {"label": "bmw_grandtourer", "blueprint": "vehicle.bmw.grandtourer", "reference_type": "tesla"},
    {"label": "jeep_wrangler", "blueprint": "vehicle.jeep.wrangler_rubicon", "reference_type": "tesla"},
    {"label": "nissan_patrol", "blueprint": "vehicle.nissan.patrol", "reference_type": "tesla"},
    {"label": "mercedes_sprinter", "blueprint": "vehicle.mercedes.sprinter", "reference_type": "carlacola"},
    {"label": "volkswagen_t2", "blueprint": "vehicle.volkswagen.t2", "reference_type": "carlacola"},
    {"label": "carlacola", "blueprint": "vehicle.carlamotors.carlacola", "reference_type": "carlacola"},
    {"label": "firetruck", "blueprint": "vehicle.carlamotors.firetruck", "reference_type": "firetruck"},
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_formal_vehicle_pool(path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "asset_version": FORMAL_ASSET_VERSION,
        "carla_version": FORMAL_CARLA_VERSION,
        "four_wheel_only": True,
        "vehicles": list(FORMAL_VEHICLE_POOL),
    }
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination.resolve()


def coefficient_of_variation(values: Sequence[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size < 2 or not np.all(np.isfinite(array)):
        return float("inf")
    mean = float(np.mean(array))
    if abs(mean) <= 1e-12:
        return float("inf")
    return float(np.std(array, ddof=0) / abs(mean))


def validate_formal_dynamics_manifest(
    payload: Mapping[str, Any],
    *,
    max_repeat_cv: float = 0.20,
) -> None:
    if int(payload.get("schema_version", 0)) < 3:
        raise ValueError("formal shared-PPO dynamics manifest requires schema_version >= 3")
    if str(payload.get("asset_version")) != FORMAL_ASSET_VERSION:
        raise ValueError("formal dynamics manifest asset_version mismatch")
    if str(payload.get("carla_version")) != FORMAL_CARLA_VERSION:
        raise ValueError("formal dynamics manifest must declare CARLA 0.9.13")
    vehicles = payload.get("vehicles")
    if not isinstance(vehicles, Mapping):
        raise ValueError("formal dynamics manifest requires a vehicles mapping")
    expected = {item["blueprint"] for item in FORMAL_VEHICLE_POOL}
    observed = set(vehicles)
    if observed != expected:
        raise ValueError(
            "formal dynamics manifest vehicle pool mismatch; missing={0}, extra={1}".format(
                sorted(expected - observed), sorted(observed - expected)
            )
        )
    for blueprint in sorted(expected):
        entry = vehicles[blueprint]
        if not isinstance(entry, Mapping):
            raise ValueError(f"{blueprint}: dynamics entry must be an object")
        physical = entry.get("physical")
        if not isinstance(physical, Mapping):
            raise ValueError(f"{blueprint}: missing physical dynamics")
        resolved = {
            "wheelbase": physical.get("wheelbase"),
            "delta_max": physical.get("delta_max"),
            "delta_dot_max": physical.get("delta_dot_max"),
            "a_max": physical.get("a_max"),
            "brake_max": physical.get("brake_max"),
            "speed_max": physical.get("speed_max_operating"),
        }
        for key, value in resolved.items():
            number = float(value)
            if not math.isfinite(number) or number <= 0.0:
                raise ValueError(f"{blueprint}: {key} must be finite and positive")
        if float(resolved["speed_max"]) > 15.0 + 1e-9:
            raise ValueError(f"{blueprint}: speed_max exceeds the formal 15m/s operating cap")
        sources = entry.get("critic_parameter_sources")
        if not isinstance(sources, Mapping):
            raise ValueError(f"{blueprint}: missing critic_parameter_sources")
        missing_sources = [
            key for key in CRITIC_DYNAMICS_KEYS_V3 if not str(sources.get(key, "")).strip()
        ]
        if missing_sources:
            raise ValueError(f"{blueprint}: missing critic parameter sources: {missing_sources}")
        fallback_sources = [
            key
            for key in CRITIC_DYNAMICS_KEYS_V3
            if any(
                token in str(sources.get(key, "")).lower()
                for token in ("legacy", "fallback", "default")
            )
        ]
        if fallback_sources:
            raise ValueError(
                f"{blueprint}: formal critic parameters cannot use fallback sources: {fallback_sources}"
            )
        repeat_cv = entry.get("critic_repeat_cv")
        if not isinstance(repeat_cv, Mapping):
            raise ValueError(f"{blueprint}: missing critic_repeat_cv")
        for key in ("a_max", "brake_max", "delta_dot_max"):
            value = float(repeat_cv.get(key, float("inf")))
            if not math.isfinite(value) or value > float(max_repeat_cv):
                raise ValueError(
                    f"{blueprint}: {key} repeat CV {value:.4f} exceeds {max_repeat_cv:.4f}"
                )
        heuristics_provenance = entry.get("control_heuristics_provenance")
        if not isinstance(heuristics_provenance, Mapping) or bool(
            heuristics_provenance.get("critic_input", True)
        ):
            raise ValueError(
                f"{blueprint}: control heuristics must be explicitly marked outside the critic input"
            )


def load_strict_formal_vectors(
    manifest_path: str | Path,
    blueprints: Sequence[str],
) -> tuple[np.ndarray, dict[str, Mapping[str, float]]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    validate_formal_dynamics_manifest(payload)
    vectors = []
    resolved = {}
    for blueprint in blueprints:
        vector, physical = load_manifest_critic_dynamics(manifest_path, blueprint)
        vectors.append(vector.astype(np.float64))
        resolved[blueprint] = physical
    return np.stack(vectors), resolved
