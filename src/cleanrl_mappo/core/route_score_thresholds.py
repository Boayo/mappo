from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SUPPORTED_ROUTE_SCORE_THRESHOLD_VEHICLES = ("tesla", "carlacola")


@dataclass(frozen=True)
class RouteScoreThresholdManifest:
    thresholds: dict[str, float]
    metadata: dict[str, Any]

    def threshold_for(self, vehicle_type: str, default: float) -> float:
        return float(self.thresholds.get(str(vehicle_type), default))


def load_route_score_threshold_manifest(path: str | Path) -> RouteScoreThresholdManifest:
    manifest_path = Path(path).expanduser().resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    thresholds: dict[str, float] = {}
    for vehicle_type in SUPPORTED_ROUTE_SCORE_THRESHOLD_VEHICLES:
        if vehicle_type not in payload:
            raise ValueError(
                f'Route score threshold manifest {manifest_path} is missing key {vehicle_type!r}'
            )
        value = float(payload[vehicle_type])
        if not math.isfinite(value):
            raise ValueError(
                f'Route score threshold manifest {manifest_path} has a non-finite value for {vehicle_type!r}'
            )
        thresholds[vehicle_type] = value
    metadata = payload.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError(
            f'Route score threshold manifest {manifest_path} must store metadata as an object when provided'
        )
    return RouteScoreThresholdManifest(thresholds=thresholds, metadata=dict(metadata))


def compute_route_score_threshold_payload(
    score_samples_by_vehicle: Mapping[str, Sequence[float]],
    *,
    quantile: float,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    quantile = float(quantile)
    if not 0.0 < quantile < 1.0:
        raise ValueError(f'quantile must be in (0, 1), got {quantile}')

    payload: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    for vehicle_type in SUPPORTED_ROUTE_SCORE_THRESHOLD_VEHICLES:
        samples = [float(value) for value in score_samples_by_vehicle.get(vehicle_type, ()) if math.isfinite(float(value))]
        if not samples:
            raise ValueError(
                f'No finite route score samples were provided for {vehicle_type!r}; cannot calibrate thresholds'
            )
        array = np.asarray(samples, dtype=np.float64)
        payload[vehicle_type] = float(np.quantile(array, quantile))
        stats[vehicle_type] = {
            "count": int(array.size),
            "p10": float(np.quantile(array, 0.10)),
            "p25": float(np.quantile(array, 0.25)),
            "p50": float(np.quantile(array, 0.50)),
        }
    payload["metadata"] = dict(metadata or {})
    payload["metadata"]["quantile"] = quantile
    payload["metadata"]["sample_stats"] = stats
    return payload


def write_route_score_threshold_manifest(
    path: str | Path,
    score_samples_by_vehicle: Mapping[str, Sequence[float]],
    *,
    quantile: float,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = compute_route_score_threshold_payload(
        score_samples_by_vehicle,
        quantile=quantile,
        metadata=metadata,
    )
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return output_path
