from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from research.offline_critic_pretrain.phase2_common import DEFAULT_VEHICLE_DYNAMICS


SUPPORTED_VEHICLE_DYNAMICS_SOURCES = (
    "legacy",
    "carla_calibrated",
)

DEFAULT_BLUEPRINT_BY_VEHICLE_TYPE = {
    "carlacola": "vehicle.carlamotors.carlacola",
    "tesla": "vehicle.tesla.model3",
    "firetruck": "vehicle.carlamotors.firetruck",
}

DEFAULT_LAUNCH_THROTTLE_MIN = {
    "carlacola": 0.85,
    "tesla": 0.45,
    "firetruck": 0.85,
}


def normalize_vehicle_dynamics_source(value: str | None) -> str:
    normalized = "legacy" if value is None else str(value).strip().lower()
    if normalized not in SUPPORTED_VEHICLE_DYNAMICS_SOURCES:
        raise ValueError(
            "vehicle_dynamics_source must be one of {0}, got {1!r}".format(
                sorted(SUPPORTED_VEHICLE_DYNAMICS_SOURCES),
                value,
            )
        )
    return normalized


@dataclass(frozen=True)
class VehicleDynamicsRecord:
    vehicle_type: str
    blueprint: str
    wheelbase: float
    delta_max: float
    a_max: float
    brake_max: float
    speed_max: float
    speed_gain: float
    target_gain: float
    lookahead_base: float
    lookahead_gain: float
    launch_throttle_min: float


class VehicleDynamicsCatalog:
    def __init__(self, records: Mapping[str, VehicleDynamicsRecord]) -> None:
        if not records:
            raise ValueError("VehicleDynamicsCatalog requires at least one record")
        self._records_by_blueprint = dict(records)
        self._records_by_vehicle_type: Dict[str, VehicleDynamicsRecord] = {}
        for record in records.values():
            self._records_by_vehicle_type.setdefault(record.vehicle_type, record)

    @property
    def records(self) -> Mapping[str, VehicleDynamicsRecord]:
        return self._records_by_blueprint

    def default_blueprint(self, vehicle_type: str) -> str:
        if vehicle_type in self._records_by_vehicle_type:
            return self._records_by_vehicle_type[vehicle_type].blueprint
        return DEFAULT_BLUEPRINT_BY_VEHICLE_TYPE[vehicle_type]

    def resolve(
        self,
        *,
        vehicle_type: str,
        blueprint: Optional[str] = None,
    ) -> VehicleDynamicsRecord:
        if blueprint:
            record = self._records_by_blueprint.get(str(blueprint))
            if record is not None:
                return record
        record = self._records_by_vehicle_type.get(str(vehicle_type))
        if record is not None:
            return record
        if blueprint:
            raise KeyError(
                "No vehicle dynamics record matched blueprint {0!r} or vehicle_type {1!r}".format(
                    blueprint,
                    vehicle_type,
                )
            )
        raise KeyError(f"No vehicle dynamics record matched vehicle_type {vehicle_type!r}")


def resolve_vehicle_role_override(
    overrides: Mapping[str, float] | None,
    spec: Any,
    default: float,
) -> float:
    """Resolve a role-level control override with vehicle-specific precedence.

    Physical dynamics remain blueprint-specific; this helper is only for
    control semantics intentionally shared by a vehicle family.
    """
    values = dict(overrides or {})
    vehicle_type = str(getattr(spec, "vehicle_type", ""))
    vehicle_family = str(getattr(spec, "vehicle_family", ""))
    if vehicle_type in values:
        return float(values[vehicle_type])
    if vehicle_family in values:
        return float(values[vehicle_family])
    return float(default)


def resolve_vehicle_role_override_with_source(
    overrides: Mapping[str, float] | None,
    spec: Any,
    default: float,
) -> Tuple[float, str]:
    """Return a role override and whether it came from type, family, or default."""
    values = dict(overrides or {})
    vehicle_type = str(getattr(spec, "vehicle_type", ""))
    vehicle_family = str(getattr(spec, "vehicle_family", ""))
    if vehicle_type in values:
        return float(values[vehicle_type]), "vehicle_type"
    if vehicle_family in values:
        return float(values[vehicle_family]), "vehicle_family"
    return float(default), "default"


def _legacy_catalog() -> VehicleDynamicsCatalog:
    records: Dict[str, VehicleDynamicsRecord] = {}
    for vehicle_type, dyn in DEFAULT_VEHICLE_DYNAMICS.items():
        blueprint = DEFAULT_BLUEPRINT_BY_VEHICLE_TYPE.get(vehicle_type, vehicle_type)
        records[blueprint] = VehicleDynamicsRecord(
            vehicle_type=vehicle_type,
            blueprint=blueprint,
            wheelbase=float(dyn["wheelbase"]),
            delta_max=float(dyn["delta_max"]),
            a_max=float(dyn["a_max"]),
            brake_max=float(dyn["brake_max"]),
            speed_max=float(dyn["speed_max"]),
            speed_gain=float(dyn["speed_gain"]),
            target_gain=float(dyn["target_gain"]),
            lookahead_base=float(dyn["lookahead_base"]),
            lookahead_gain=float(dyn["lookahead_gain"]),
            launch_throttle_min=float(DEFAULT_LAUNCH_THROTTLE_MIN.get(vehicle_type, 0.0)),
        )
    return VehicleDynamicsCatalog(records)


def _manifest_path_key(path: str | None) -> str:
    if path is None:
        return ""
    return str(Path(path).expanduser().resolve())


@lru_cache(maxsize=None)
def _load_calibrated_catalog_cached(manifest_path_key: str) -> VehicleDynamicsCatalog:
    if not manifest_path_key:
        raise ValueError(
            "vehicle_dynamics_manifest must be provided when vehicle_dynamics_source='carla_calibrated'"
        )
    manifest_path = Path(manifest_path_key)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    vehicles = payload.get("vehicles")
    if not isinstance(vehicles, dict) or not vehicles:
        raise ValueError(
            f"Vehicle dynamics manifest {manifest_path} must contain a non-empty top-level 'vehicles' mapping"
        )
    records: Dict[str, VehicleDynamicsRecord] = {}
    for blueprint, raw_entry in vehicles.items():
        if not isinstance(raw_entry, dict):
            raise ValueError(
                f"Vehicle dynamics manifest entry for {blueprint!r} must be an object"
            )
        physical = raw_entry.get("physical")
        heuristics = raw_entry.get("control_heuristics")
        if not isinstance(physical, dict) or not isinstance(heuristics, dict):
            raise ValueError(
                f"Vehicle dynamics manifest entry for {blueprint!r} must contain 'physical' and 'control_heuristics' objects"
            )
        vehicle_type = str(raw_entry.get("vehicle_type") or raw_entry.get("vehicle_family") or "")
        if not vehicle_type:
            raise ValueError(
                f"Vehicle dynamics manifest entry for {blueprint!r} is missing 'vehicle_type'"
            )
        records[str(blueprint)] = VehicleDynamicsRecord(
            vehicle_type=vehicle_type,
            blueprint=str(raw_entry.get("blueprint", blueprint)),
            wheelbase=float(physical["wheelbase"]),
            delta_max=float(physical["delta_max"]),
            a_max=float(physical["a_max"]),
            brake_max=float(physical["brake_max"]),
            speed_max=float(physical["speed_max_operating"]),
            speed_gain=float(heuristics["speed_gain"]),
            target_gain=float(heuristics["target_gain"]),
            lookahead_base=float(heuristics["lookahead_base"]),
            lookahead_gain=float(heuristics["lookahead_gain"]),
            launch_throttle_min=float(physical["launch_throttle_min"]),
        )
    return VehicleDynamicsCatalog(records)


def resolve_vehicle_dynamics_catalog(
    *,
    source: str | None,
    manifest_path: str | None = None,
) -> VehicleDynamicsCatalog:
    normalized = normalize_vehicle_dynamics_source(source)
    if normalized == "legacy":
        return _legacy_catalog()
    return _load_calibrated_catalog_cached(_manifest_path_key(manifest_path))
