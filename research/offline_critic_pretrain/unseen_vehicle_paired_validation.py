"""Paired unseen-vehicle validation with correct, zeroed, and wrong dynamics.

This module is deliberately additive.  It composes the existing formal v6
collector instead of changing the training, routing, or validation paths used
by existing experiments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from .behavior_route_only_validation import (
    ANCHOR_PROGRESS,
    NUM_CANDIDATES,
    PERTURBATIONS,
    QUALITY_GROSS_FAILURE,
    QUALITY_RELIABLE,
    TRACKING_DIVERGENCE_THRESHOLD_M,
    TRACKING_DIVERGENCE_DURATION_THRESHOLDS_S,
    TRAJECTORY_FAMILIES,
    VALIDATION_COLUMNS,
    BehaviorRouteOnlyCollector,
    _descending_rank,
    parse_tracking_error_series,
    validate_center_preflight_rows,
    validate_partial_validation_rows,
    validate_validation_rows,
)
from .formal_asset_protocol import sha256_file


COMPARISON_PROTOCOL = "paired_correct_zero_mismatched_single_replay_v2"
MISMATCH_PROTOCOL = "all_other_frozen_unseen_blueprints_v1"
ROUTE_SPLIT = "validation"
EXPECTED_SCENARIO_COUNT = 21
EXPECTED_INTERPOLATION_COUNT = 2
EXPECTED_EXTREME_COUNT = 2
FORMAL_UNSEEN_CATEGORIES = {
    "vehicle.volkswagen.t2": "interpolation",
    "vehicle.citroen.c3": "interpolation",
    "vehicle.micro.microlino": "extreme",
    "vehicle.nissan.patrol": "extreme",
}

PAIRED_EXTRA_COLUMNS = (
    "vehicle_test_category",
    "route_split",
    "comparison_protocol",
    "value_conditioned",
    "value_no_dynamics",
    "value_mismatched_mean",
    "critic_rank_conditioned",
    "critic_rank_no_dynamics",
    "critic_rank_mismatched_mean",
    "conditioned_input_sha256",
    "no_dynamics_input_sha256",
    "true_dynamics_blueprint",
    "mismatch_protocol",
    "mismatched_count",
    "mismatched_source_blueprints_json",
    "mismatched_values_json",
    "mismatched_ranks_json",
    "mismatched_input_sha256_json",
    "conditioned_checkpoint_sha256",
    "no_dynamics_checkpoint_sha256",
    "conditioned_manifest_sha256",
    "no_dynamics_manifest_sha256",
    "no_dynamics_last6_zero",
)
PAIRED_COLUMNS = tuple(VALIDATION_COLUMNS) + PAIRED_EXTRA_COLUMNS
PRE_DIVERGENCE_PAIRED_COLUMNS = tuple(
    column
    for column in PAIRED_COLUMNS
    if column not in {"tracking_errors_m_json", "tracking_error_dt_s"}
)

PAIR_COMPATIBILITY_KEYS = (
    "schema_version",
    "asset_version",
    "training_revision",
    "input_dim",
    "input_groups",
    "normalization",
    "candidate_source",
    "candidate_sample_indices",
    "sample_times_s",
    "network",
    "ppo",
    "curriculum",
    "reward",
    "carla",
    "seed",
    "training_vehicle_blueprints",
    "validation_vehicle_blueprints",
    "held_out_vehicle_blueprints",
    "route_bank_sha256",
    "vehicle_split_manifest_sha256",
    "dynamics_manifest_sha256",
    "training_route_template_ids",
    "validation_route_template_ids",
)


def _json_equal(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, separators=(",", ":")) == json.dumps(
        right, sort_keys=True, separators=(",", ":")
    )


def _weights_path(manifest_path: Path, manifest: Mapping[str, Any]) -> Path:
    value = manifest.get("critic_weights") or manifest.get("weights")
    if not value:
        raise ValueError("shared-PPO manifest has no Critic weights")
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = manifest_path.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError("shared-PPO Critic weights do not exist: {0}".format(path))
    if "2000000" not in path.name:
        raise ValueError(
            "unseen-vehicle comparison requires the frozen 2M checkpoint, got {0}".format(
                path.name
            )
        )
    return path


def validate_manifest_pair(
    conditioned_path: Path,
    no_dynamics_path: Path,
) -> Dict[str, Any]:
    conditioned_path = conditioned_path.expanduser().resolve()
    no_dynamics_path = no_dynamics_path.expanduser().resolve()
    conditioned = json.loads(conditioned_path.read_text(encoding="utf-8"))
    no_dynamics = json.loads(no_dynamics_path.read_text(encoding="utf-8"))
    if not bool(conditioned.get("dynamics_conditioned", True)):
        raise ValueError("conditioned manifest must declare dynamics_conditioned=true")
    if bool(no_dynamics.get("dynamics_conditioned", True)):
        raise ValueError("ablation manifest must declare dynamics_conditioned=false")
    for key in PAIR_COMPATIBILITY_KEYS:
        if not _json_equal(conditioned.get(key), no_dynamics.get(key)):
            raise ValueError(
                "conditioned and no-dynamics manifests disagree on {0}".format(key)
            )
    conditioned_weights = _weights_path(conditioned_path, conditioned)
    no_dynamics_weights = _weights_path(no_dynamics_path, no_dynamics)
    return {
        "conditioned_path": conditioned_path,
        "no_dynamics_path": no_dynamics_path,
        "conditioned": conditioned,
        "no_dynamics": no_dynamics,
        "conditioned_weights": conditioned_weights,
        "no_dynamics_weights": no_dynamics_weights,
        "conditioned_checkpoint_sha256": sha256_file(conditioned_weights),
        "no_dynamics_checkpoint_sha256": sha256_file(no_dynamics_weights),
        "conditioned_manifest_sha256": sha256_file(conditioned_path),
        "no_dynamics_manifest_sha256": sha256_file(no_dynamics_path),
    }


def frozen_unseen_blueprints(
    split: Mapping[str, Any],
) -> Tuple[List[str], Dict[str, str]]:
    interpolation = [str(value) for value in split.get("test_interpolation", [])]
    extreme = [str(value) for value in split.get("test_extreme", [])]
    if len(interpolation) != EXPECTED_INTERPOLATION_COUNT:
        raise ValueError("frozen split must contain exactly two interpolation test vehicles")
    if len(extreme) != EXPECTED_EXTREME_COUNT:
        raise ValueError("frozen split must contain exactly two extreme test vehicles")
    blueprints = interpolation + extreme
    if len(set(blueprints)) != 4:
        raise ValueError("frozen unseen-vehicle groups must be disjoint")
    forbidden = set(str(value) for value in split.get("training", [])) | set(
        str(value) for value in split.get("validation", [])
    )
    overlap = sorted(set(blueprints) & forbidden)
    if overlap:
        raise ValueError("unseen test vehicles overlap train/validation: {0}".format(overlap))
    categories = dict((value, "interpolation") for value in interpolation)
    categories.update(dict((value, "extreme") for value in extreme))
    if categories != FORMAL_UNSEEN_CATEGORIES:
        raise ValueError(
            "frozen split does not contain the declared 2 interpolation and "
            "2 extreme unseen vehicles"
        )
    return blueprints, categories


def _tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def normalized_unseen_dynamics(
    manifest: Mapping[str, Any], blueprints: Sequence[str]
) -> Dict[str, torch.Tensor]:
    """Return the exact normalized six-vector consumed by the shared Critic."""
    from cleanrl_mappo.core.shared_waypoint_ppo import normalize_dynamics

    physical_rows = []
    ordered_blueprints = [str(value) for value in blueprints]
    for blueprint in ordered_blueprints:
        try:
            physical = manifest["vehicles"][blueprint]["physical"]
        except KeyError as exc:
            raise ValueError(
                "dynamics manifest has no physical record for {0}".format(blueprint)
            ) from exc
        physical_rows.append(
            [
                float(physical["wheelbase"]),
                float(physical["delta_max"]),
                float(physical["delta_dot_max"]),
                float(physical["a_max"]),
                float(physical["brake_max"]),
                float(physical["speed_max_operating"]),
            ]
        )
    normalized = normalize_dynamics(torch.tensor(physical_rows, dtype=torch.float32))
    result = dict(
        (blueprint, normalized[index].detach().clone())
        for index, blueprint in enumerate(ordered_blueprints)
    )
    for left_index, left in enumerate(ordered_blueprints):
        for right in ordered_blueprints[left_index + 1 :]:
            if bool(torch.allclose(result[left], result[right], atol=1e-7, rtol=0.0)):
                raise ValueError(
                    "mismatched-dynamics experiment requires distinct vectors: "
                    "{0} and {1}".format(left, right)
                )
    return result


class DualCriticForwardAdapter(nn.Module):
    """Score correct, zeroed, and all three wrong dynamics without replaying CARLA."""

    def __init__(
        self,
        conditioned_model: nn.Module,
        no_dynamics_model: nn.Module,
        normalized_dynamics: Mapping[str, torch.Tensor],
    ) -> None:
        super(DualCriticForwardAdapter, self).__init__()
        self.conditioned_model = conditioned_model
        self.no_dynamics_model = no_dynamics_model
        if set(normalized_dynamics) != set(FORMAL_UNSEEN_CATEGORIES):
            raise ValueError("mismatched scoring requires all four frozen unseen vehicles")
        self.normalized_dynamics = dict(
            (str(key), value.detach().cpu().to(dtype=torch.float32).clone())
            for key, value in normalized_dynamics.items()
        )
        for blueprint, vector in self.normalized_dynamics.items():
            if tuple(vector.shape) != (6,) or not bool(torch.isfinite(vector).all().item()):
                raise ValueError(
                    "invalid normalized dynamics vector for {0}".format(blueprint)
                )
        self._pending: Optional[List[Dict[str, Any]]] = None
        self.forward_calls = 0
        self.conditioned_model_forward_passes = 0
        self.no_dynamics_model_forward_passes = 0

    def _true_blueprint(self, features: torch.Tensor) -> str:
        observed = features[0, 0, 0, -6:]
        expanded = observed.view(1, 1, 1, 6).expand_as(features[..., -6:])
        if not bool(torch.allclose(features[..., -6:], expanded, atol=1e-6, rtol=0.0)):
            raise RuntimeError("five candidates do not share one true dynamics vector")
        matches = []
        for blueprint, vector in self.normalized_dynamics.items():
            expected = vector.to(device=observed.device, dtype=observed.dtype)
            if bool(torch.allclose(observed, expected, atol=1e-6, rtol=0.0)):
                matches.append(blueprint)
        if len(matches) != 1:
            raise RuntimeError(
                "could not uniquely match Critic dynamics to a frozen unseen vehicle: {0}".format(
                    matches
                )
            )
        return matches[0]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or int(features.shape[-1]) != 90:
            raise ValueError("paired Critic input must have shape [B,A,K,90]")
        if tuple(features.shape[:3]) != (1, 1, NUM_CANDIDATES):
            raise ValueError("paired validation requires one five-candidate batch")
        true_blueprint = self._true_blueprint(features)
        no_dynamics_features = features.clone()
        no_dynamics_features[..., -6:] = 0.0
        if not bool((no_dynamics_features[..., -6:] == 0.0).all().item()):
            raise RuntimeError("no-dynamics Critic input was not zeroed")
        conditioned_values = self.conditioned_model(features).view(-1)
        no_dynamics_values = self.no_dynamics_model(no_dynamics_features).view(-1)
        mismatch_values_by_source: Dict[str, torch.Tensor] = {}
        mismatch_features_by_source: Dict[str, torch.Tensor] = {}
        for source_blueprint in sorted(self.normalized_dynamics):
            if source_blueprint == true_blueprint:
                continue
            mismatched_features = features.clone()
            wrong_vector = self.normalized_dynamics[source_blueprint].to(
                device=features.device, dtype=features.dtype
            )
            mismatched_features[..., -6:] = wrong_vector.view(1, 1, 1, 6)
            mismatch_features_by_source[source_blueprint] = mismatched_features
            mismatch_values_by_source[source_blueprint] = self.conditioned_model(
                mismatched_features
            ).view(-1)
        if len(mismatch_values_by_source) != 3:
            raise RuntimeError("each unseen vehicle must have exactly three mismatch sources")
        if conditioned_values.numel() != NUM_CANDIDATES:
            raise RuntimeError("conditioned Critic did not return five values")
        if no_dynamics_values.numel() != NUM_CANDIDATES:
            raise RuntimeError("no-dynamics Critic did not return five values")
        if not bool(torch.isfinite(conditioned_values).all().item()):
            raise RuntimeError("conditioned Critic returned a non-finite value")
        if not bool(torch.isfinite(no_dynamics_values).all().item()):
            raise RuntimeError("no-dynamics Critic returned a non-finite value")
        for source_blueprint, values in mismatch_values_by_source.items():
            if values.numel() != NUM_CANDIDATES:
                raise RuntimeError(
                    "mismatched Critic for {0} did not return five values".format(
                        source_blueprint
                    )
                )
            if not bool(torch.isfinite(values).all().item()):
                raise RuntimeError(
                    "mismatched Critic for {0} returned a non-finite value".format(
                        source_blueprint
                    )
                )
        conditioned_list = [float(value) for value in conditioned_values.detach().cpu()]
        no_dynamics_list = [float(value) for value in no_dynamics_values.detach().cpu()]
        mismatch_lists = dict(
            (
                source,
                [float(value) for value in values.detach().cpu()],
            )
            for source, values in mismatch_values_by_source.items()
        )
        mismatch_mean_list = [
            float(np.mean([values[candidate_id] for values in mismatch_lists.values()]))
            for candidate_id in range(NUM_CANDIDATES)
        ]
        conditioned_ranks = _descending_rank(conditioned_list)
        no_dynamics_ranks = _descending_rank(no_dynamics_list)
        mismatch_ranks = dict(
            (source, _descending_rank(values)) for source, values in mismatch_lists.items()
        )
        mismatch_mean_ranks = _descending_rank(mismatch_mean_list)
        mismatch_sources = sorted(mismatch_lists)
        self._pending = []
        for candidate_id in range(NUM_CANDIDATES):
            candidate_mismatch_values = dict(
                (source, mismatch_lists[source][candidate_id])
                for source in mismatch_sources
            )
            candidate_mismatch_ranks = dict(
                (source, mismatch_ranks[source][candidate_id])
                for source in mismatch_sources
            )
            candidate_mismatch_hashes = dict(
                (
                    source,
                    _tensor_sha256(
                        mismatch_features_by_source[source][0, 0, candidate_id]
                    ),
                )
                for source in mismatch_sources
            )
            self._pending.append(
                {
                    "candidate_id": candidate_id,
                    "value_conditioned": conditioned_list[candidate_id],
                    "value_no_dynamics": no_dynamics_list[candidate_id],
                    "value_mismatched_mean": mismatch_mean_list[candidate_id],
                    "critic_rank_conditioned": conditioned_ranks[candidate_id],
                    "critic_rank_no_dynamics": no_dynamics_ranks[candidate_id],
                    "critic_rank_mismatched_mean": mismatch_mean_ranks[candidate_id],
                    "conditioned_input_sha256": _tensor_sha256(
                        features[0, 0, candidate_id]
                    ),
                    "no_dynamics_input_sha256": _tensor_sha256(
                        no_dynamics_features[0, 0, candidate_id]
                    ),
                    "true_dynamics_blueprint": true_blueprint,
                    "mismatch_protocol": MISMATCH_PROTOCOL,
                    "mismatched_count": len(mismatch_sources),
                    "mismatched_source_blueprints_json": json.dumps(
                        mismatch_sources, separators=(",", ":")
                    ),
                    "mismatched_values_json": json.dumps(
                        candidate_mismatch_values,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "mismatched_ranks_json": json.dumps(
                        candidate_mismatch_ranks,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "mismatched_input_sha256_json": json.dumps(
                        candidate_mismatch_hashes,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "no_dynamics_last6_zero": 1,
                }
            )
        self.forward_calls += 1
        self.conditioned_model_forward_passes += 1 + len(mismatch_sources)
        self.no_dynamics_model_forward_passes += 1
        return conditioned_values.view(1, 1, NUM_CANDIDATES, 1)

    def consume(self, candidate_ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        if self._pending is None:
            raise RuntimeError("paired group completed without a dual-Critic forward pass")
        records = dict((int(item["candidate_id"]), item) for item in self._pending)
        requested = set(int(value) for value in candidate_ids)
        if not requested.issubset(set(records)):
            raise RuntimeError("candidate rows do not match the pending dual-Critic batch")
        self._pending = None
        return dict((candidate_id, records[candidate_id]) for candidate_id in requested)


class UnseenVehiclePairedCollector(BehaviorRouteOnlyCollector):
    """Existing formal executor plus paired correct/zero/mismatch scoring."""

    def __init__(self, args: argparse.Namespace) -> None:
        from cleanrl_mappo.core.shared_waypoint_ppo import ExportedSharedWaypointValue

        pair = validate_manifest_pair(
            Path(args.conditioned_manifest),
            Path(args.no_dynamics_manifest),
        )
        base_args = argparse.Namespace(**vars(args))
        base_args.critic_manifest = str(pair["conditioned_path"])
        super(UnseenVehiclePairedCollector, self).__init__(base_args)
        blueprints, categories = frozen_unseen_blueprints(self.split)
        expected_held_out = set(
            str(value)
            for value in pair["conditioned"].get("held_out_vehicle_blueprints", [])
        )
        if expected_held_out != set(blueprints):
            raise ValueError("Critic manifests and frozen split disagree on held-out vehicles")
        self.validation_blueprints = blueprints
        self.vehicle_test_categories = categories
        self.pair = pair
        self.no_dynamics_critic = ExportedSharedWaypointValue(
            str(pair["no_dynamics_path"]), torch.device("cpu")
        )
        if bool(self.no_dynamics_critic.dynamics_conditioned):
            raise ValueError("loaded ablation Critic is unexpectedly dynamics-conditioned")
        original_conditioned_model = self.critic.model
        normalized_dynamics = normalized_unseen_dynamics(
            self.dynamics_manifest, blueprints
        )
        self.dual_adapter = DualCriticForwardAdapter(
            original_conditioned_model,
            self.no_dynamics_critic.model,
            normalized_dynamics,
        )
        self.critic.model = self.dual_adapter

    def augment_group(
        self, group_rows: Sequence[Dict[str, Any]]
    ) -> Sequence[Dict[str, Any]]:
        candidate_ids = [int(row["candidate_id"]) for row in group_rows]
        records = self.dual_adapter.consume(candidate_ids)
        for row in group_rows:
            candidate_id = int(row["candidate_id"])
            record = records[candidate_id]
            conditioned_value = float(record["value_conditioned"])
            if abs(float(row["value"]) - conditioned_value) > 1e-6:
                raise RuntimeError("legacy value column is not the conditioned value")
            if str(row["critic_input_sha256"]) != str(
                record["conditioned_input_sha256"]
            ):
                raise RuntimeError("conditioned feature hash changed before row emission")
            row.update(record)
            row["value"] = conditioned_value
            row["critic_rank_in_group"] = int(record["critic_rank_conditioned"])
            row["vehicle_test_category"] = self.vehicle_test_categories[
                str(row["blueprint"])
            ]
            row["route_split"] = ROUTE_SPLIT
            row["comparison_protocol"] = COMPARISON_PROTOCOL
            row["conditioned_checkpoint_sha256"] = self.pair[
                "conditioned_checkpoint_sha256"
            ]
            row["no_dynamics_checkpoint_sha256"] = self.pair[
                "no_dynamics_checkpoint_sha256"
            ]
            row["conditioned_manifest_sha256"] = self.pair[
                "conditioned_manifest_sha256"
            ]
            row["no_dynamics_manifest_sha256"] = self.pair[
                "no_dynamics_manifest_sha256"
            ]
        return group_rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PAIRED_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        observed_columns = tuple(reader.fieldnames or ())
        if observed_columns == PRE_DIVERGENCE_PAIRED_COLUMNS:
            raise ValueError(
                "existing paired CSV lacks tracking_errors_m_json required for "
                "D3m/STD metrics; rerun collection with --restart"
            )
        if observed_columns != PAIRED_COLUMNS:
            raise ValueError(
                "existing paired CSV schema mismatch; use --restart only when discarding it"
            )
        return [dict(row) for row in reader]


def _json_field(value: Any, field_name: str, expected_type: Any) -> Any:
    parsed = value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError as exc:
            raise ValueError("invalid JSON in {0}".format(field_name)) from exc
    if not isinstance(parsed, expected_type):
        raise ValueError("{0} has the wrong JSON type".format(field_name))
    return parsed


def validate_paired_rows(
    rows: Sequence[Mapping[str, Any]],
    expected_blueprints: Sequence[str],
    pair: Mapping[str, Any],
    complete: bool = False,
) -> None:
    validate_partial_validation_rows(rows, expected_blueprints=expected_blueprints)
    allowed = set(expected_blueprints)
    expected_categories = set(("interpolation", "extreme"))
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        if str(row["blueprint"]) not in allowed:
            raise ValueError("paired CSV contains a non-test vehicle")
        if str(row["vehicle_test_category"]) not in expected_categories:
            raise ValueError("paired CSV contains an invalid test category")
        if str(row["comparison_protocol"]) != COMPARISON_PROTOCOL:
            raise ValueError("paired CSV comparison protocol mismatch")
        if str(row["route_split"]) != ROUTE_SPLIT:
            raise ValueError("paired CSV route split mismatch")
        if int(row["no_dynamics_last6_zero"]) != 1:
            raise ValueError("paired CSV does not certify zeroed ablation dynamics")
        true_blueprint = str(row["blueprint"])
        if str(row["true_dynamics_blueprint"]) != true_blueprint:
            raise ValueError("paired CSV true dynamics do not match executed blueprint")
        if str(row["mismatch_protocol"]) != MISMATCH_PROTOCOL:
            raise ValueError("paired CSV mismatch protocol mismatch")
        expected_sources = sorted(allowed - {true_blueprint})
        mismatch_sources = _json_field(
            row["mismatched_source_blueprints_json"],
            "mismatched_source_blueprints_json",
            list,
        )
        if mismatch_sources != expected_sources or int(row["mismatched_count"]) != 3:
            raise ValueError("paired CSV must score all three other unseen vehicles")
        mismatch_values = _json_field(
            row["mismatched_values_json"], "mismatched_values_json", dict
        )
        mismatch_ranks = _json_field(
            row["mismatched_ranks_json"], "mismatched_ranks_json", dict
        )
        mismatch_hashes = _json_field(
            row["mismatched_input_sha256_json"],
            "mismatched_input_sha256_json",
            dict,
        )
        for field_name, mapping in (
            ("mismatched_values_json", mismatch_values),
            ("mismatched_ranks_json", mismatch_ranks),
            ("mismatched_input_sha256_json", mismatch_hashes),
        ):
            if sorted(mapping) != expected_sources:
                raise ValueError("{0} does not contain the expected sources".format(field_name))
        for source in expected_sources:
            if not math.isfinite(float(mismatch_values[source])):
                raise ValueError("paired CSV contains a non-finite mismatch value")
            if int(mismatch_ranks[source]) not in range(1, NUM_CANDIDATES + 1):
                raise ValueError("paired CSV contains an invalid mismatch rank")
            if not str(mismatch_hashes[source]):
                raise ValueError("paired CSV contains an empty mismatch input hash")
        expected_mismatch_mean = float(
            np.mean([float(mismatch_values[source]) for source in expected_sources])
        )
        if abs(float(row["value_mismatched_mean"]) - expected_mismatch_mean) > 1e-5:
            raise ValueError("paired CSV mismatched mean does not match its three scores")
        for key in (
            "value",
            "value_conditioned",
            "value_no_dynamics",
            "value_mismatched_mean",
        ):
            if not math.isfinite(float(row[key])):
                raise ValueError("paired CSV contains non-finite {0}".format(key))
        if abs(float(row["value"]) - float(row["value_conditioned"])) > 1e-6:
            raise ValueError("legacy value is not the conditioned value alias")
        for key in (
            "critic_rank_conditioned",
            "critic_rank_no_dynamics",
            "critic_rank_mismatched_mean",
        ):
            if int(row[key]) not in range(1, NUM_CANDIDATES + 1):
                raise ValueError("paired CSV contains an invalid {0}".format(key))
        expected_hashes = {
            "conditioned_checkpoint_sha256": pair["conditioned_checkpoint_sha256"],
            "no_dynamics_checkpoint_sha256": pair["no_dynamics_checkpoint_sha256"],
            "conditioned_manifest_sha256": pair["conditioned_manifest_sha256"],
            "no_dynamics_manifest_sha256": pair["no_dynamics_manifest_sha256"],
        }
        for key, expected in expected_hashes.items():
            if str(row[key]) != str(expected):
                raise ValueError("paired CSV {0} mismatch".format(key))
        if str(row["conditioned_input_sha256"]) != str(row["critic_input_sha256"]):
            raise ValueError("conditioned input hash disagrees with formal v6 feature hash")
        if str(row["conditioned_input_sha256"]) == str(
            row["no_dynamics_input_sha256"]
        ):
            raise ValueError("conditioned and zeroed-ablation input hashes are identical")
        forbidden_hashes = {
            str(row["conditioned_input_sha256"]),
            str(row["no_dynamics_input_sha256"]),
        }
        observed_mismatch_hashes = [str(mismatch_hashes[source]) for source in expected_sources]
        if any(value in forbidden_hashes for value in observed_mismatch_hashes):
            raise ValueError("mismatched dynamics input duplicated correct or zero input")
        if len(set(observed_mismatch_hashes)) != 3:
            raise ValueError("mismatched dynamics inputs are not distinct")
        groups.setdefault(str(row["episode_id"]), []).append(row)
    for episode_id, group in groups.items():
        if sorted(int(row["candidate_id"]) for row in group) != list(
            range(NUM_CANDIDATES)
        ):
            raise ValueError("{0}: resumable paired data must contain a full group".format(episode_id))
        if len(set(str(row["initial_state_sha256"]) for row in group)) != 1:
            raise ValueError("{0}: candidate replays do not share one snapshot".format(episode_id))
    if complete:
        validate_validation_rows(
            rows,
            expected_blueprints=expected_blueprints,
            expected_scenario_count=EXPECTED_SCENARIO_COUNT,
        )
        expected_rows = (
            len(expected_blueprints)
            * EXPECTED_SCENARIO_COUNT
            * len(ANCHOR_PROGRESS)
            * len(PERTURBATIONS)
            * NUM_CANDIDATES
        )
        if len(rows) != expected_rows:
            raise ValueError(
                "unseen paired CSV must contain {0} rows, got {1}".format(
                    expected_rows, len(rows)
                )
            )


class PairedCsvWriter(object):
    def __init__(
        self,
        path: Path,
        flush_every_groups: int,
        expected_blueprints: Sequence[str],
        pair: Mapping[str, Any],
        restart: bool,
    ) -> None:
        if int(flush_every_groups) <= 0:
            raise ValueError("--flush-every-groups must be positive")
        self.path = path
        self.flush_every_groups = int(flush_every_groups)
        self.expected_blueprints = tuple(expected_blueprints)
        self.pair = pair
        if restart and path.exists():
            path.unlink()
        self.persisted_rows = _read_csv(path)
        validate_paired_rows(
            self.persisted_rows,
            self.expected_blueprints,
            self.pair,
        )
        self.completed_episode_ids = set(
            str(row["episode_id"]) for row in self.persisted_rows
        )
        self.pending_rows: List[Dict[str, Any]] = []
        self.pending_episode_ids: set = set()
        self.total_expected_groups = (
            len(self.expected_blueprints)
            * EXPECTED_SCENARIO_COUNT
            * len(ANCHOR_PROGRESS)
            * len(PERTURBATIONS)
        )

    def add_group(self, group_rows: Sequence[Dict[str, Any]]) -> None:
        if len(group_rows) != NUM_CANDIDATES:
            raise ValueError("paired writer only accepts complete five-candidate groups")
        episode_ids = set(str(row["episode_id"]) for row in group_rows)
        if len(episode_ids) != 1:
            raise ValueError("paired writer received multiple episode ids")
        episode_id = next(iter(episode_ids))
        if episode_id in self.completed_episode_ids or episode_id in self.pending_episode_ids:
            raise ValueError("paired writer received duplicate episode {0}".format(episode_id))
        validate_paired_rows(group_rows, self.expected_blueprints, self.pair)
        self.pending_rows.extend(dict(row) for row in group_rows)
        self.pending_episode_ids.add(episode_id)
        if len(self.pending_episode_ids) >= self.flush_every_groups:
            self.flush()

    def flush(self) -> None:
        if not self.pending_rows:
            return
        combined = self.persisted_rows + self.pending_rows
        validate_paired_rows(combined, self.expected_blueprints, self.pair)
        _write_csv(self.path, combined)
        self.persisted_rows = combined
        self.completed_episode_ids.update(self.pending_episode_ids)
        self.pending_rows = []
        self.pending_episode_ids = set()
        completed = len(self.completed_episode_ids)
        print(
            json.dumps(
                {
                    "checkpoint_written": str(self.path.resolve()),
                    "completed_groups": completed,
                    "total_groups": self.total_expected_groups,
                    "rows_on_disk": len(self.persisted_rows),
                    "remaining_groups": max(self.total_expected_groups - completed, 0),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def parse_collect_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Collect correct, zeroed, and mismatched dynamics scores on four unseen vehicles"
        )
    )
    parser.add_argument("--conditioned-manifest", required=True)
    parser.add_argument("--no-dynamics-manifest", required=True)
    parser.add_argument(
        "--scenario-bank",
        default=str(
            root
            / "research/offline_critic_pretrain/assets/shared_ppo_v1/town03_route_bank_v1.json"
        ),
    )
    parser.add_argument(
        "--vehicle-dynamics-manifest",
        default=str(root / "artifacts/shared_ppo_v1/dynamics/vehicle_dynamics_manifest_v3.json"),
    )
    parser.add_argument(
        "--vehicle-split-manifest",
        default=str(root / "artifacts/shared_ppo_v1/vehicle_split_8_2_4_v1.json"),
    )
    parser.add_argument(
        "--output",
        default=str(
            root
            / "artifacts/shared_ppo_v1/unseen_vehicle/shared_ppo_unseen_vehicle_paired_v4.csv"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--no-rendering", action="store_true")
    parser.add_argument("--skip-center-preflight", action="store_true")
    parser.add_argument("--flush-every-groups", type=int, default=10)
    parser.add_argument("--restart", action="store_true")
    return parser.parse_args(argv)


def collect_main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_collect_args(argv)
    output = Path(args.output).expanduser().resolve()
    print(
        "BehaviorAgent PID disabled / formal selected-controls active / "
        "correct + zero + three-way mismatched dynamics scoring active",
        flush=True,
    )
    collector = UnseenVehiclePairedCollector(args)
    writer: Optional[PairedCsvWriter] = None
    new_rows: List[Dict[str, Any]] = []
    resumed_groups = 0
    try:
        writer = PairedCsvWriter(
            output,
            args.flush_every_groups,
            collector.validation_blueprints,
            collector.pair,
            bool(args.restart),
        )
        resumed_groups = len(writer.completed_episode_ids)
        if resumed_groups:
            print(
                json.dumps(
                    {
                        "resume_output": str(output),
                        "completed_groups_on_disk": resumed_groups,
                        "rows_on_disk": len(writer.persisted_rows),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        preflight_output = output.with_name(output.stem + "_center_preflight.csv")
        if not args.skip_center_preflight and not resumed_groups:
            preflight_rows = collector.collect(
                center_positive_only=True,
                on_group_complete=collector.augment_group,
            )
            validate_center_preflight_rows(
                preflight_rows,
                expected_blueprints=collector.validation_blueprints,
            )
            _write_csv(preflight_output, preflight_rows)
            print(
                json.dumps(
                    {
                        "center_preflight_output": str(preflight_output.resolve()),
                        "rows": len(preflight_rows),
                        "integrity_status": "passed",
                        "feasibility_is_diagnostic_only": True,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        new_rows = collector.collect(
            completed_episode_ids=writer.completed_episode_ids,
            on_group_complete=lambda rows: writer.add_group(
                collector.augment_group(rows)
            ),
        )
    finally:
        try:
            if writer is not None:
                writer.flush()
        finally:
            collector.close()
    if writer is None:
        raise RuntimeError("paired CSV writer was not initialized")
    validate_paired_rows(
        writer.persisted_rows,
        collector.validation_blueprints,
        collector.pair,
        complete=True,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "rows": len(writer.persisted_rows),
                "paired_groups": len(writer.completed_episode_ids),
                "resumed_groups": resumed_groups,
                "new_rows": len(new_rows),
                "candidate_group_scoring_calls": collector.dual_adapter.forward_calls,
                "conditioned_model_forward_passes": (
                    collector.dual_adapter.conditioned_model_forward_passes
                ),
                "no_dynamics_model_forward_passes": (
                    collector.dual_adapter.no_dynamics_model_forward_passes
                ),
                "carla_candidate_replays_unchanged": True,
                "status": "complete",
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def _rank_average(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.size < 2 or float(left.std()) <= 1e-12 or float(right.std()) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    return _correlation(_rank_average(left), _rank_average(right))


def _pairwise_concordance(values: np.ndarray, returns: np.ndarray) -> float:
    scores = []
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            return_delta = float(returns[left] - returns[right])
            if abs(return_delta) <= 1e-12:
                continue
            value_delta = float(values[left] - values[right])
            if abs(value_delta) <= 1e-12:
                scores.append(0.5)
            else:
                scores.append(float(np.sign(value_delta) == np.sign(return_delta)))
    return float(np.mean(scores)) if scores else float("nan")


def _binary_auroc(values: np.ndarray, positive: np.ndarray) -> float:
    positive_values = values[positive]
    negative_values = values[~positive]
    if positive_values.size == 0 or negative_values.size == 0:
        return float("nan")
    return float(
        (positive_values[:, None] > negative_values[None, :]).mean()
        + 0.5 * (positive_values[:, None] == negative_values[None, :]).mean()
    )


def _max_true_run(mask: np.ndarray) -> int:
    longest = 0
    current = 0
    for value in np.asarray(mask, dtype=bool):
        if bool(value):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def _tracking_divergence_metrics(row: Mapping[str, Any]) -> Dict[str, float]:
    errors = parse_tracking_error_series(row)
    dt = float(row.get("tracking_error_dt_s", "nan"))
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("invalid tracking_error_dt_s")
    over = errors > float(TRACKING_DIVERGENCE_THRESHOLD_M)
    longest_duration = float(_max_true_run(over)) * dt
    metrics = {
        "tracking_divergence_duration_ratio_3m": float(np.mean(over)),
        "peak_tracking_deviation_gt_3m": float(bool(np.any(over))),
    }
    for threshold_s in TRACKING_DIVERGENCE_DURATION_THRESHOLDS_S:
        key = "sustained_divergence_3m_{0}s".format(
            str(threshold_s).replace(".", "p")
        )
        metrics[key] = float(longest_duration + 1e-12 >= float(threshold_s))
    return metrics


def metric_bundle(
    rows: Sequence[Mapping[str, Any]], value_key: str
) -> Dict[str, Any]:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["episode_id"]), []).append(row)
    pair_scores = []
    pair_scores_by_episode: Dict[str, float] = {}
    group_spearman = []
    top_bottom_gaps = []
    lowest_is_lower = []
    reliable_before = 0
    reliable_after = 0
    gross_before = 0
    gross_removed = 0
    all_values = []
    all_returns = []
    all_quality = []
    all_hit_rates = {key: [] for key in (
        "waypoint_hit_rate_1p0m",
        "waypoint_hit_rate_1p5m",
        "waypoint_hit_rate_2p0m",
    )}
    all_noncatastrophic = []

    def optional_float(row: Mapping[str, Any], key: str) -> float:
        value = row.get(key, "")
        if value in (None, ""):
            return float("nan")
        return float(value)
    for episode_id, group in groups.items():
        if len(group) != NUM_CANDIDATES:
            continue
        ordered = sorted(group, key=lambda row: int(row["candidate_id"]))
        values = np.asarray([float(row[value_key]) for row in ordered])
        returns = np.asarray([float(row["realized_return_2s"]) for row in ordered])
        quality = np.asarray([str(row["candidate_quality_class"]) for row in ordered])
        pair_score = _pairwise_concordance(values, returns)
        pair_scores.append(pair_score)
        pair_scores_by_episode[episode_id] = pair_score
        group_spearman.append(_spearman(values, returns))
        lowest = int(np.argmin(values))
        highest = int(np.argmax(values))
        retained = np.ones(NUM_CANDIDATES, dtype=bool)
        retained[lowest] = False
        top_bottom_gaps.append(float(returns[highest] - returns[lowest]))
        lowest_is_lower.append(bool(returns[lowest] < returns[retained].mean()))
        reliable = quality == QUALITY_RELIABLE
        gross = quality == QUALITY_GROSS_FAILURE
        reliable_before += int(reliable.sum())
        reliable_after += int(reliable[retained].sum())
        gross_before += int(gross.sum())
        gross_removed += int(gross[lowest])
        all_values.extend(values.tolist())
        all_returns.extend(returns.tolist())
        all_quality.extend(quality.tolist())
        for key in all_hit_rates:
            all_hit_rates[key].extend(
                optional_float(row, key) for row in ordered
            )
        all_noncatastrophic.extend(
            optional_float(row, "noncatastrophic") for row in ordered
        )
    values_array = np.asarray(all_values, dtype=np.float64)
    returns_array = np.asarray(all_returns, dtype=np.float64)
    quality_array = np.asarray(all_quality, dtype=object)
    labelled = (quality_array == QUALITY_RELIABLE) | (
        quality_array == QUALITY_GROSS_FAILURE
    )
    return {
        "groups": len(pair_scores),
        "rows": len(all_values),
        "within_group_pairwise_auc": float(np.nanmean(pair_scores)),
        "group_pairwise_auc_by_episode": pair_scores_by_episode,
        "mean_within_group_spearman": float(np.nanmean(group_spearman)),
        "global_value_return_spearman": _spearman(values_array, returns_array),
        "global_value_return_pearson": _correlation(values_array, returns_array),
        "reliable_vs_gross_auroc": _binary_auroc(
            values_array[labelled],
            quality_array[labelled] == QUALITY_RELIABLE,
        ),
        "mean_top_bottom_realized_return_gap": float(np.mean(top_bottom_gaps)),
        "lowest_value_lower_than_retained_mean_rate": float(np.mean(lowest_is_lower)),
        "bottom1_reliable_coverage": (
            float(reliable_after) / reliable_before if reliable_before else float("nan")
        ),
        "bottom1_gross_failure_rejection_rate": (
            float(gross_removed) / gross_before if gross_before else float("nan")
        ),
        "reliable_candidates": reliable_before,
        "gross_failure_candidates": gross_before,
        "mean_waypoint_hit_rate_1p0m": float(
            np.nanmean(all_hit_rates["waypoint_hit_rate_1p0m"])
        ),
        "mean_waypoint_hit_rate_1p5m": float(
            np.nanmean(all_hit_rates["waypoint_hit_rate_1p5m"])
        ),
        "mean_waypoint_hit_rate_2p0m": float(
            np.nanmean(all_hit_rates["waypoint_hit_rate_2p0m"])
        ),
        "noncatastrophic_rate": float(np.nanmean(all_noncatastrophic)),
    }


def _primary_speed_rows(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["episode_id"]), []).append(row)
    selected = []
    for group in groups.values():
        center = [row for row in group if int(row["candidate_id"]) == 2]
        if len(center) == 1 and str(center[0]["speed_bin"]) == "primary_intersection_1_4":
            selected.extend(group)
    return selected


def _bootstrap_delta(
    conditioned: Sequence[float],
    no_dynamics: Sequence[float],
    samples: int,
    seed: int,
) -> Dict[str, float]:
    left = np.asarray(conditioned, dtype=np.float64)
    right = np.asarray(no_dynamics, dtype=np.float64)
    valid = np.isfinite(left) & np.isfinite(right)
    delta = left[valid] - right[valid]
    if delta.size == 0:
        return {"mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    rng = np.random.RandomState(int(seed))
    means = np.empty(int(samples), dtype=np.float64)
    chunk_size = 256
    for start in range(0, int(samples), chunk_size):
        end = min(start + chunk_size, int(samples))
        sampled = rng.randint(
            0,
            delta.size,
            size=(end - start, delta.size),
        )
        means[start:end] = delta[sampled].mean(axis=1)
    return {
        "mean": float(delta.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
    }


SELECTION_METHODS = (
    ("random_uniform", None),
    ("center_candidate", "candidate_id==2"),
    ("behavior_score_top1", "behavior_score"),
    ("conditioned_critic_top1", "value_conditioned"),
    ("no_dynamics_critic_top1", "value_no_dynamics"),
    ("mismatched_mean_critic_top1", "value_mismatched_mean"),
    ("oracle_return_top1", "realized_return_2s"),
)

SELECTION_METRIC_KEYS = (
    "score_ranking_auc",
    "score_return_spearman",
    "score_std_3m_0p25s_auroc",
    "mean_normalized_return_2s",
    "selected_feasible_rate",
    "selected_reliable_rate",
    "selected_gross_failure_rate",
    "selected_peak_tracking_deviation_gt_3m_rate",
    "selected_tracking_divergence_duration_ratio_3m",
    "selected_sustained_divergence_3m_0p25s_rate",
    "selected_sustained_divergence_3m_0p5s_rate",
    "selected_sustained_divergence_3m_1p0s_rate",
    "selected_unintended_catastrophic_failure_rate",
    "selected_catastrophic_failure_rate",
    "selected_progress_ge_0_8_rate",
    "mean_realized_return_2s",
    "mean_progress_ratio",
    "mean_tracking_error_m",
    "mean_max_lateral_error_m",
    "mean_max_heading_error_rad",
    "mean_oracle_return_regret",
    "oracle_return_match_rate",
    "selected_waypoint_hit_rate_1p0m",
    "selected_waypoint_hit_rate_1p5m",
    "selected_waypoint_hit_rate_2p0m",
    "selected_noncatastrophic_rate",
)

PAIRED_SELECTION_COMPARISON_KEYS = (
    "selected_feasible_rate",
    "selected_gross_failure_rate",
    "mean_realized_return_2s",
)


def _selection_weights(
    ordered: Sequence[Mapping[str, Any]], method: str, score_key: Optional[str]
) -> np.ndarray:
    if method == "random_uniform":
        return np.full(NUM_CANDIDATES, 1.0 / NUM_CANDIDATES, dtype=np.float64)
    if method == "center_candidate":
        candidate_ids = [int(row["candidate_id"]) for row in ordered]
        if candidate_ids.count(2) != 1:
            raise ValueError("selection comparison requires exactly one center candidate")
        selected = candidate_ids.index(2)
    else:
        if score_key is None:
            raise ValueError("deterministic selection method has no score key")
        scores = np.asarray([float(row[score_key]) for row in ordered], dtype=np.float64)
        if not bool(np.isfinite(scores).all()):
            raise ValueError("selection comparison contains a non-finite score")
        selected = int(np.argmax(scores))
    weights = np.zeros(NUM_CANDIDATES, dtype=np.float64)
    weights[selected] = 1.0
    return weights


def _selection_score_metrics(
    ordered: Sequence[Mapping[str, Any]], method: str, score_key: Optional[str]
) -> Dict[str, float]:
    returns = np.asarray(
        [float(row["realized_return_2s"]) for row in ordered], dtype=np.float64
    )
    divergence_good = np.asarray(
        [
            _tracking_divergence_metrics(row)[
                "sustained_divergence_3m_0p25s"
            ]
            < 0.5
            for row in ordered
        ],
        dtype=bool,
    )
    if method == "random_uniform":
        return {
            "score_ranking_auc": 0.5,
            "score_return_spearman": 0.0,
            "score_std_3m_0p25s_auroc": 0.5,
        }
    if method == "center_candidate":
        return {
            "score_ranking_auc": float("nan"),
            "score_return_spearman": float("nan"),
            "score_std_3m_0p25s_auroc": float("nan"),
        }
    if score_key is None:
        return {
            "score_ranking_auc": float("nan"),
            "score_return_spearman": float("nan"),
            "score_std_3m_0p25s_auroc": float("nan"),
        }
    scores = np.asarray([float(row[score_key]) for row in ordered], dtype=np.float64)
    if not bool(np.isfinite(scores).all()):
        raise ValueError("selection comparison contains a non-finite score")
    return {
        "score_ranking_auc": _pairwise_concordance(scores, returns),
        "score_return_spearman": _spearman(scores, returns),
        "score_std_3m_0p25s_auroc": _binary_auroc(scores, divergence_good),
    }


def _weighted_group_outcomes(
    ordered: Sequence[Mapping[str, Any]], weights: np.ndarray
) -> Dict[str, float]:
    def optional_float(row: Mapping[str, Any], key: str) -> float:
        value = row.get(key, "")
        if value in (None, ""):
            return float("nan")
        return float(value)

    returns = np.asarray(
        [float(row["realized_return_2s"]) for row in ordered], dtype=np.float64
    )
    quality = [str(row["candidate_quality_class"]) for row in ordered]
    feasible = np.asarray([float(int(row["feasible"])) for row in ordered])
    reliable = np.asarray(
        [float(value == QUALITY_RELIABLE) for value in quality], dtype=np.float64
    )
    gross = np.asarray(
        [float(value == QUALITY_GROSS_FAILURE) for value in quality], dtype=np.float64
    )
    catastrophic = np.asarray(
        [float(int(row["catastrophic_failure"])) for row in ordered],
        dtype=np.float64,
    )
    divergence_metrics = [_tracking_divergence_metrics(row) for row in ordered]
    peak_divergence = np.asarray(
        [item["peak_tracking_deviation_gt_3m"] for item in divergence_metrics],
        dtype=np.float64,
    )
    d3m_ratio = np.asarray(
        [
            item["tracking_divergence_duration_ratio_3m"]
            for item in divergence_metrics
        ],
        dtype=np.float64,
    )
    sustained_0p25 = np.asarray(
        [item["sustained_divergence_3m_0p25s"] for item in divergence_metrics],
        dtype=np.float64,
    )
    sustained_0p5 = np.asarray(
        [item["sustained_divergence_3m_0p5s"] for item in divergence_metrics],
        dtype=np.float64,
    )
    sustained_1p0 = np.asarray(
        [item["sustained_divergence_3m_1p0s"] for item in divergence_metrics],
        dtype=np.float64,
    )
    progress = np.asarray(
        [float(row["progress_ratio"]) for row in ordered], dtype=np.float64
    )
    mean_tracking_error = np.asarray(
        [float(row["mean_tracking_error_m"]) for row in ordered], dtype=np.float64
    )
    max_lateral = np.asarray(
        [float(row["max_lateral_error_m"]) for row in ordered], dtype=np.float64
    )
    max_heading = np.asarray(
        [float(row["max_heading_error_rad"]) for row in ordered], dtype=np.float64
    )
    hit_rate_1p0 = np.asarray(
        [optional_float(row, "waypoint_hit_rate_1p0m") for row in ordered],
        dtype=np.float64,
    )
    hit_rate_1p5 = np.asarray(
        [optional_float(row, "waypoint_hit_rate_1p5m") for row in ordered],
        dtype=np.float64,
    )
    hit_rate_2p0 = np.asarray(
        [optional_float(row, "waypoint_hit_rate_2p0m") for row in ordered],
        dtype=np.float64,
    )
    noncatastrophic = np.asarray(
        [optional_float(row, "noncatastrophic") for row in ordered],
        dtype=np.float64,
    )
    oracle_return = float(np.max(returns))
    worst_return = float(np.min(returns))
    return_range = oracle_return - worst_return
    if return_range <= 1e-12:
        normalized_return = np.ones_like(returns, dtype=np.float64)
    else:
        normalized_return = (returns - worst_return) / return_range
    oracle_mask = np.isclose(returns, oracle_return, atol=1e-12, rtol=0.0).astype(
        np.float64
    )

    def weighted(values: np.ndarray) -> float:
        return float(np.dot(weights, values))

    selected_return = weighted(returns)
    return {
        "selected_feasible_rate": weighted(feasible),
        "selected_reliable_rate": weighted(reliable),
        "selected_gross_failure_rate": weighted(gross),
        "selected_peak_tracking_deviation_gt_3m_rate": weighted(peak_divergence),
        "selected_tracking_divergence_duration_ratio_3m": weighted(d3m_ratio),
        "selected_sustained_divergence_3m_0p25s_rate": weighted(sustained_0p25),
        "selected_sustained_divergence_3m_0p5s_rate": weighted(sustained_0p5),
        "selected_sustained_divergence_3m_1p0s_rate": weighted(sustained_1p0),
        "selected_unintended_catastrophic_failure_rate": weighted(catastrophic),
        "selected_catastrophic_failure_rate": weighted(catastrophic),
        "selected_progress_ge_0_8_rate": weighted((progress >= 0.8).astype(np.float64)),
        "mean_realized_return_2s": selected_return,
        "mean_normalized_return_2s": weighted(normalized_return),
        "mean_progress_ratio": weighted(progress),
        "mean_tracking_error_m": weighted(mean_tracking_error),
        "mean_max_lateral_error_m": weighted(max_lateral),
        "mean_max_heading_error_rad": weighted(max_heading),
        "mean_oracle_return_regret": oracle_return - selected_return,
        "oracle_return_match_rate": weighted(oracle_mask),
        "selected_waypoint_hit_rate_1p0m": weighted(hit_rate_1p0),
        "selected_waypoint_hit_rate_1p5m": weighted(hit_rate_1p5),
        "selected_waypoint_hit_rate_2p0m": weighted(hit_rate_2p0),
        "selected_noncatastrophic_rate": weighted(noncatastrophic),
    }


def selection_baseline_report(
    rows: Sequence[Mapping[str, Any]],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> Dict[str, Any]:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["episode_id"]), []).append(row)
    episode_ids = sorted(groups)
    method_episode_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    method_histograms: Dict[str, np.ndarray] = {}
    for method, score_key in SELECTION_METHODS:
        method_episode_metrics[method] = {}
        method_histograms[method] = np.zeros(NUM_CANDIDATES, dtype=np.float64)
        for episode_id in episode_ids:
            group = groups[episode_id]
            if len(group) != NUM_CANDIDATES:
                raise ValueError(
                    "{0}: selection comparison requires five candidates".format(
                        episode_id
                    )
                )
            ordered = sorted(group, key=lambda row: int(row["candidate_id"]))
            if [int(row["candidate_id"]) for row in ordered] != list(
                range(NUM_CANDIDATES)
            ):
                raise ValueError(
                    "{0}: selection comparison candidate ids are not 0..4".format(
                        episode_id
                    )
                )
            weights = _selection_weights(ordered, method, score_key)
            method_histograms[method] += weights
            outcomes = _weighted_group_outcomes(ordered, weights)
            outcomes.update(_selection_score_metrics(ordered, method, score_key))
            method_episode_metrics[method][episode_id] = outcomes
    results = {}
    for method, _ in SELECTION_METHODS:
        episode_metrics = method_episode_metrics[method]
        metrics = {}
        for metric_key in SELECTION_METRIC_KEYS:
            values = np.asarray(
                [episode_metrics[value][metric_key] for value in episode_ids],
                dtype=np.float64,
            )
            finite = values[np.isfinite(values)]
            metrics[metric_key] = (
                float(np.mean(finite)) if finite.size else float("nan")
            )
        histogram = method_histograms[method]
        results[method] = {
            "groups": len(episode_ids),
            "metrics": metrics,
            "candidate_selection_distribution": dict(
                (str(index), float(histogram[index] / max(len(episode_ids), 1)))
                for index in range(NUM_CANDIDATES)
            ),
        }
    conditioned_episode = method_episode_metrics["conditioned_critic_top1"]
    paired_comparisons = {}
    for baseline, _ in SELECTION_METHODS:
        if baseline in ("conditioned_critic_top1", "oracle_return_top1"):
            continue
        baseline_episode = method_episode_metrics[baseline]
        metric_deltas = {}
        for metric_key in PAIRED_SELECTION_COMPARISON_KEYS:
            metric_deltas[metric_key] = _bootstrap_delta(
                [conditioned_episode[value][metric_key] for value in episode_ids],
                [baseline_episode[value][metric_key] for value in episode_ids],
                bootstrap_samples,
                bootstrap_seed,
            )
        paired_comparisons[
            "conditioned_critic_top1_minus_{0}".format(baseline)
        ] = metric_deltas
    return {
        "selection_unit": "one five-candidate episode group",
        "random_definition": "exact uniform expectation over the five replayed candidates",
        "tie_breaking": "lowest candidate_id for deterministic argmax ties",
        "feasible_semantics": "formal v6 reliable trajectory label, not full-route completion",
        "methods": results,
        "paired_comparisons_to_conditioned": paired_comparisons,
    }


def _paired_bundle_delta(
    left_by_episode: Mapping[str, float],
    right_by_episode: Mapping[str, float],
    samples: int,
    seed: int,
) -> Dict[str, float]:
    if set(left_by_episode) != set(right_by_episode):
        raise RuntimeError("paired scoring modes do not contain the same episode ids")
    episode_ids = sorted(left_by_episode)
    return _bootstrap_delta(
        [left_by_episode[value] for value in episode_ids],
        [right_by_episode[value] for value in episode_ids],
        samples,
        seed,
    )


def _dynamics_identity_metrics(
    rows: Sequence[Mapping[str, Any]],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> Dict[str, Any]:
    episode_margins: Dict[str, List[float]] = {}
    all_mean_margins = []
    correct_above_mean = []
    correct_above_all = []
    source_margins: Dict[str, List[float]] = {}
    source_wins: Dict[str, List[bool]] = {}
    for row in rows:
        values = _json_field(
            row["mismatched_values_json"], "mismatched_values_json", dict
        )
        conditioned = float(row["value_conditioned"])
        mismatched = [float(value) for value in values.values()]
        mean_margin = conditioned - float(np.mean(mismatched))
        all_mean_margins.append(mean_margin)
        correct_above_mean.append(conditioned > float(np.mean(mismatched)))
        correct_above_all.append(all(conditioned > value for value in mismatched))
        episode_margins.setdefault(str(row["episode_id"]), []).append(mean_margin)
        for source, value in values.items():
            source_margins.setdefault(str(source), []).append(conditioned - float(value))
            source_wins.setdefault(str(source), []).append(conditioned > float(value))
    episode_means = [float(np.mean(value)) for value in episode_margins.values()]
    zeroes = [0.0] * len(episode_means)
    source_results = {}
    for source in sorted(source_margins):
        margins = source_margins[source]
        source_results[source] = {
            "candidate_comparisons": len(margins),
            "mean_correct_minus_mismatched_value": float(np.mean(margins)),
            "correct_value_higher_rate": float(np.mean(source_wins[source])),
        }
    return {
        "rows": len(rows),
        "mean_correct_minus_mismatched_mean_value": float(np.mean(all_mean_margins)),
        "correct_value_higher_than_mismatched_mean_rate": float(
            np.mean(correct_above_mean)
        ),
        "correct_value_higher_than_all_three_mismatches_rate": float(
            np.mean(correct_above_all)
        ),
        "episode_bootstrap_correct_minus_mismatched_mean_value": _bootstrap_delta(
            episode_means,
            zeroes,
            bootstrap_samples,
            bootstrap_seed,
        ),
        "per_mismatched_source": source_results,
    }


def _mismatch_source_rows(
    rows: Sequence[Mapping[str, Any]], source: str
) -> List[Dict[str, Any]]:
    selected = []
    for row in rows:
        values = _json_field(
            row["mismatched_values_json"], "mismatched_values_json", dict
        )
        if source not in values:
            continue
        copied = dict(row)
        copied["value_mismatched_source"] = float(values[source])
        selected.append(copied)
    return selected


def analyze_rows(
    rows: Sequence[Mapping[str, Any]],
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 1,
) -> Dict[str, Any]:
    formal_rows = list(rows)
    subsets: List[Tuple[str, List[Mapping[str, Any]]]] = [("overall", formal_rows)]
    for category in ("interpolation", "extreme"):
        subsets.append(
            (
                category,
                [
                    row
                    for row in formal_rows
                    if str(row["vehicle_test_category"]) == category
                ],
            )
        )
    for blueprint in sorted(set(str(row["blueprint"]) for row in formal_rows)):
        subsets.append(
            (
                blueprint,
                [row for row in formal_rows if str(row["blueprint"]) == blueprint],
            )
        )
    report: Dict[str, Any] = {}
    for name, subset_rows in subsets:
        conditioned = metric_bundle(subset_rows, "value_conditioned")
        no_dynamics = metric_bundle(subset_rows, "value_no_dynamics")
        mismatched_mean = metric_bundle(subset_rows, "value_mismatched_mean")
        conditioned_by_episode = conditioned.pop("group_pairwise_auc_by_episode")
        no_dynamics_by_episode = no_dynamics.pop("group_pairwise_auc_by_episode")
        mismatched_by_episode = mismatched_mean.pop(
            "group_pairwise_auc_by_episode"
        )
        zero_delta = _paired_bundle_delta(
            conditioned_by_episode,
            no_dynamics_by_episode,
            bootstrap_samples,
            bootstrap_seed,
        )
        mismatch_delta = _paired_bundle_delta(
            conditioned_by_episode,
            mismatched_by_episode,
            bootstrap_samples,
            bootstrap_seed,
        )
        mismatch_source_breakdown = {}
        all_sources = sorted(
            set(
                source
                for row in subset_rows
                for source in _json_field(
                    row["mismatched_values_json"], "mismatched_values_json", dict
                )
            )
        )
        for source in all_sources:
            source_rows = _mismatch_source_rows(subset_rows, source)
            correct_source = metric_bundle(source_rows, "value_conditioned")
            mismatch_source = metric_bundle(source_rows, "value_mismatched_source")
            correct_source_by_episode = correct_source.pop(
                "group_pairwise_auc_by_episode"
            )
            mismatch_source_by_episode = mismatch_source.pop(
                "group_pairwise_auc_by_episode"
            )
            mismatch_source_breakdown[source] = {
                "conditioned_on_same_rows": correct_source,
                "mismatched": mismatch_source,
                "paired_auc_delta_conditioned_minus_mismatched": (
                    _paired_bundle_delta(
                        correct_source_by_episode,
                        mismatch_source_by_episode,
                        bootstrap_samples,
                        bootstrap_seed,
                    )
                ),
            }
        report[name] = {
            "conditioned": conditioned,
            "no_dynamics": no_dynamics,
            "mismatched_mean": mismatched_mean,
            "paired_auc_delta_conditioned_minus_no_dynamics": zero_delta,
            "paired_auc_delta_conditioned_minus_mismatched_mean": mismatch_delta,
            "dynamics_identity": _dynamics_identity_metrics(
                subset_rows, bootstrap_samples, bootstrap_seed
            ),
            "mismatched_source_breakdown": mismatch_source_breakdown,
            "selection_baselines": selection_baseline_report(
                subset_rows, bootstrap_samples, bootstrap_seed
            ),
        }
    return report


def validate_analysis_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    """Reject incomplete or mixed-provenance inputs before computing results."""
    expected_blueprints = set(FORMAL_UNSEEN_CATEGORIES)
    observed_blueprints = set(str(row["blueprint"]) for row in rows)
    if observed_blueprints != expected_blueprints:
        raise ValueError(
            "analysis input must contain exactly the four frozen unseen vehicles"
        )
    expected_rows = (
        len(expected_blueprints)
        * EXPECTED_SCENARIO_COUNT
        * len(ANCHOR_PROGRESS)
        * len(PERTURBATIONS)
        * NUM_CANDIDATES
    )
    if len(rows) != expected_rows:
        raise ValueError(
            "analysis input must contain {0} rows, got {1}".format(
                expected_rows, len(rows)
            )
        )
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        blueprint = str(row["blueprint"])
        if str(row["vehicle_test_category"]) != FORMAL_UNSEEN_CATEGORIES[blueprint]:
            raise ValueError("analysis input contains an incorrect unseen-vehicle category")
        if str(row["comparison_protocol"]) != COMPARISON_PROTOCOL:
            raise ValueError("analysis input comparison protocol mismatch")
        if str(row["route_split"]) != ROUTE_SPLIT:
            raise ValueError("analysis input must use validation routes")
        if int(row["no_dynamics_last6_zero"]) != 1:
            raise ValueError("analysis input does not certify zeroed dynamics features")
        if str(row["true_dynamics_blueprint"]) != blueprint:
            raise ValueError("analysis input uses the wrong true dynamics blueprint")
        if str(row["mismatch_protocol"]) != MISMATCH_PROTOCOL:
            raise ValueError("analysis input mismatch protocol mismatch")
        expected_sources = sorted(expected_blueprints - {blueprint})
        sources = _json_field(
            row["mismatched_source_blueprints_json"],
            "mismatched_source_blueprints_json",
            list,
        )
        values = _json_field(
            row["mismatched_values_json"], "mismatched_values_json", dict
        )
        ranks = _json_field(
            row["mismatched_ranks_json"], "mismatched_ranks_json", dict
        )
        hashes = _json_field(
            row["mismatched_input_sha256_json"],
            "mismatched_input_sha256_json",
            dict,
        )
        if (
            sources != expected_sources
            or sorted(values) != expected_sources
            or sorted(ranks) != expected_sources
            or sorted(hashes) != expected_sources
        ):
            raise ValueError("analysis input does not contain all three mismatches")
        if int(row["mismatched_count"]) != 3:
            raise ValueError("analysis input mismatched count is not three")
        for source in expected_sources:
            if not math.isfinite(float(values[source])):
                raise ValueError("analysis input contains a non-finite mismatch score")
            if int(ranks[source]) not in range(1, NUM_CANDIDATES + 1):
                raise ValueError("analysis input contains an invalid mismatch rank")
            if not str(hashes[source]):
                raise ValueError("analysis input contains an empty mismatch hash")
        if int(row["critic_rank_mismatched_mean"]) not in range(
            1, NUM_CANDIDATES + 1
        ):
            raise ValueError("analysis input contains an invalid mismatch-mean rank")
        if abs(
            float(row["value_mismatched_mean"])
            - float(np.mean([float(value) for value in values.values()]))
        ) > 1e-5:
            raise ValueError("analysis input mismatch mean is inconsistent")
        for key in (
            "value_conditioned",
            "value_no_dynamics",
            "value_mismatched_mean",
            "realized_return_2s",
        ):
            if not math.isfinite(float(row[key])):
                raise ValueError("analysis input contains non-finite {0}".format(key))
        try:
            errors = parse_tracking_error_series(row)
        except ValueError as exc:
            raise ValueError(
                "analysis input lacks full-tick tracking errors required for "
                "D3m/STD metrics; rerun collect_shared_ppo_unseen_vehicle_validation.py"
            ) from exc
        dt = float(row.get("tracking_error_dt_s", "nan"))
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("analysis input contains an invalid tracking_error_dt_s")
        groups.setdefault(str(row["episode_id"]), []).append(row)
    expected_groups = expected_rows // NUM_CANDIDATES
    if len(groups) != expected_groups:
        raise ValueError(
            "analysis input must contain {0} paired groups, got {1}".format(
                expected_groups, len(groups)
            )
        )
    for episode_id, group in groups.items():
        candidate_ids = sorted(int(row["candidate_id"]) for row in group)
        if candidate_ids != list(range(NUM_CANDIDATES)):
            raise ValueError("{0}: candidate ids are not 0..4".format(episode_id))
        if len(set(str(row["initial_state_sha256"]) for row in group)) != 1:
            raise ValueError("{0}: paired candidates use different snapshots".format(episode_id))
        if len(set(str(row["conditioned_checkpoint_sha256"]) for row in group)) != 1:
            raise ValueError("{0}: conditioned checkpoint changed inside group".format(episode_id))
        if len(set(str(row["no_dynamics_checkpoint_sha256"]) for row in group)) != 1:
            raise ValueError("{0}: no-dynamics checkpoint changed inside group".format(episode_id))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return dict((key, _json_safe(item)) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def parse_analysis_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Analyze paired unseen-vehicle Critic values")
    parser.add_argument(
        "--input",
        default=str(
            root
            / "artifacts/shared_ppo_v1/unseen_vehicle/shared_ppo_unseen_vehicle_paired_v4.csv"
        ),
    )
    parser.add_argument(
        "--output-json",
        default=str(
            root
            / "artifacts/shared_ppo_v1/unseen_vehicle/unseen_vehicle_paired_report_v4.json"
        ),
    )
    parser.add_argument(
        "--output-csv",
        default=str(
            root
            / "artifacts/shared_ppo_v1/unseen_vehicle/unseen_vehicle_paired_summary_v4.csv"
        ),
    )
    parser.add_argument(
        "--output-selection-csv",
        default=str(
            root
            / "artifacts/shared_ppo_v1/unseen_vehicle/unseen_vehicle_selection_baselines_v4.csv"
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=1)
    return parser.parse_args(argv)


def analysis_main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_analysis_args(argv)
    input_path = Path(args.input).expanduser().resolve()
    rows = _read_csv(input_path)
    if not rows:
        raise ValueError("paired unseen-vehicle CSV is empty")
    validate_analysis_rows(rows)
    report = analyze_rows(rows, args.bootstrap_samples, args.bootstrap_seed)
    payload = {
        "material_passport": {
            "origin": "experiment-agent/paired-unseen-vehicle-validation",
            "verification_status": "ANALYZED",
            "version": "unseen_vehicle_paired_v3_waypoint_metrics",
        },
        "input": str(input_path),
        "input_sha256": sha256_file(input_path),
        "comparison_protocol": COMPARISON_PROTOCOL,
        "mismatch_protocol": MISMATCH_PROTOCOL,
        "route_split": ROUTE_SPLIT,
        "analysis_population": "all 5040 rows / all 1008 paired groups",
        "evaluation_metrics": {
            "strict_legacy_label": "max_tracking_error_m <= 1.5m plus no catastrophe",
            "waypoint_hit_rates": ["<=1.0m", "<=1.5m", "<=2.0m"],
            "continuous_metrics": [
                "realized_return_2s",
                "mean_tracking_error_m",
                "progress_ratio",
                "tracking_divergence_duration_ratio_3m",
            ],
            "primary_divergence_metric": (
                "D3m: fraction of the 2s replay whose full-tick tracking error "
                "exceeds 3m"
            ),
            "sustained_divergence_sensitivity": [
                "STD@3m/0.25s",
                "STD@3m/0.5s",
                "STD@3m/1.0s",
            ],
            "peak_diagnostic_metric": "Peak Tracking Deviation >3m",
            "catastrophic_metric": "unintended catastrophic failure",
        },
        "carla_execution_count_multiplier_for_mismatch": 1,
        "bootstrap_samples": int(args.bootstrap_samples),
        "bootstrap_seed": int(args.bootstrap_seed),
        "results": report,
    }
    json_path = Path(args.output_json).expanduser().resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(
            _json_safe(payload),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    summary_rows = []
    for subset, result in report.items():
        zero_delta = result["paired_auc_delta_conditioned_minus_no_dynamics"]
        mismatch_delta = result[
            "paired_auc_delta_conditioned_minus_mismatched_mean"
        ]
        identity = result["dynamics_identity"]
        identity_ci = identity[
            "episode_bootstrap_correct_minus_mismatched_mean_value"
        ]
        for model_name in ("conditioned", "no_dynamics", "mismatched_mean"):
            metrics = result[model_name]
            summary_rows.append(
                {
                    "subset": subset,
                    "model": model_name,
                    "groups": metrics["groups"],
                    "within_group_pairwise_auc": metrics["within_group_pairwise_auc"],
                    "global_value_return_spearman": metrics[
                        "global_value_return_spearman"
                    ],
                    "reliable_vs_gross_auroc": metrics["reliable_vs_gross_auroc"],
                    "mean_top_bottom_realized_return_gap": metrics[
                        "mean_top_bottom_realized_return_gap"
                    ],
                    "bottom1_reliable_coverage": metrics["bottom1_reliable_coverage"],
                    "bottom1_gross_failure_rejection_rate": metrics[
                        "bottom1_gross_failure_rejection_rate"
                    ],
                    "mean_waypoint_hit_rate_1p0m": metrics[
                        "mean_waypoint_hit_rate_1p0m"
                    ],
                    "mean_waypoint_hit_rate_1p5m": metrics[
                        "mean_waypoint_hit_rate_1p5m"
                    ],
                    "mean_waypoint_hit_rate_2p0m": metrics[
                        "mean_waypoint_hit_rate_2p0m"
                    ],
                    "noncatastrophic_rate": metrics["noncatastrophic_rate"],
                    "conditioned_minus_no_dynamics_auc_delta": (
                        zero_delta["mean"] if model_name == "conditioned" else ""
                    ),
                    "conditioned_minus_no_dynamics_ci95_low": (
                        zero_delta["ci95_low"] if model_name == "conditioned" else ""
                    ),
                    "conditioned_minus_no_dynamics_ci95_high": (
                        zero_delta["ci95_high"] if model_name == "conditioned" else ""
                    ),
                    "conditioned_minus_mismatched_auc_delta": (
                        mismatch_delta["mean"] if model_name == "conditioned" else ""
                    ),
                    "conditioned_minus_mismatched_ci95_low": (
                        mismatch_delta["ci95_low"] if model_name == "conditioned" else ""
                    ),
                    "conditioned_minus_mismatched_ci95_high": (
                        mismatch_delta["ci95_high"] if model_name == "conditioned" else ""
                    ),
                    "mean_correct_minus_mismatched_value": (
                        identity["mean_correct_minus_mismatched_mean_value"]
                        if model_name == "conditioned"
                        else ""
                    ),
                    "mean_value_margin_ci95_low": (
                        identity_ci["ci95_low"] if model_name == "conditioned" else ""
                    ),
                    "mean_value_margin_ci95_high": (
                        identity_ci["ci95_high"] if model_name == "conditioned" else ""
                    ),
                    "correct_above_mismatched_mean_rate": (
                        identity["correct_value_higher_than_mismatched_mean_rate"]
                        if model_name == "conditioned"
                        else ""
                    ),
                    "correct_above_all_three_mismatches_rate": (
                        identity[
                            "correct_value_higher_than_all_three_mismatches_rate"
                        ]
                        if model_name == "conditioned"
                        else ""
                    ),
                }
            )
    csv_path = Path(args.output_csv).expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    selection_rows = []
    for subset, result in report.items():
        selection = result["selection_baselines"]
        comparisons = selection["paired_comparisons_to_conditioned"]
        for method, method_result in selection["methods"].items():
            metrics = method_result["metrics"]
            comparison = comparisons.get(
                "conditioned_critic_top1_minus_{0}".format(method), {}
            )
            row = {
                "subset": subset,
                "selection_method": method,
                "groups": method_result["groups"],
                "score_ranking_auc": metrics["score_ranking_auc"],
                "score_return_spearman": metrics["score_return_spearman"],
                "score_std_3m_0p25s_auroc": metrics[
                    "score_std_3m_0p25s_auroc"
                ],
                "selected_feasible_rate": metrics["selected_feasible_rate"],
                "selected_gross_failure_rate": metrics[
                    "selected_gross_failure_rate"
                ],
                "selected_peak_tracking_deviation_gt_3m_rate": metrics[
                    "selected_peak_tracking_deviation_gt_3m_rate"
                ],
                "selected_tracking_divergence_duration_ratio_3m": metrics[
                    "selected_tracking_divergence_duration_ratio_3m"
                ],
                "selected_sustained_divergence_3m_0p25s_rate": metrics[
                    "selected_sustained_divergence_3m_0p25s_rate"
                ],
                "selected_sustained_divergence_3m_0p5s_rate": metrics[
                    "selected_sustained_divergence_3m_0p5s_rate"
                ],
                "selected_sustained_divergence_3m_1p0s_rate": metrics[
                    "selected_sustained_divergence_3m_1p0s_rate"
                ],
                "selected_unintended_catastrophic_failure_rate": metrics[
                    "selected_unintended_catastrophic_failure_rate"
                ],
                "selected_catastrophic_failure_rate": metrics[
                    "selected_catastrophic_failure_rate"
                ],
                "selected_progress_ge_0_8_rate": metrics[
                    "selected_progress_ge_0_8_rate"
                ],
                "mean_realized_return_2s": metrics["mean_realized_return_2s"],
                "mean_normalized_return_2s": metrics[
                    "mean_normalized_return_2s"
                ],
                "mean_progress_ratio": metrics["mean_progress_ratio"],
                "mean_tracking_error_m": metrics["mean_tracking_error_m"],
                "mean_max_lateral_error_m": metrics["mean_max_lateral_error_m"],
                "mean_max_heading_error_rad": metrics[
                    "mean_max_heading_error_rad"
                ],
                "selected_waypoint_hit_rate_1p0m": metrics[
                    "selected_waypoint_hit_rate_1p0m"
                ],
                "selected_waypoint_hit_rate_1p5m": metrics[
                    "selected_waypoint_hit_rate_1p5m"
                ],
                "selected_waypoint_hit_rate_2p0m": metrics[
                    "selected_waypoint_hit_rate_2p0m"
                ],
                "selected_noncatastrophic_rate": metrics[
                    "selected_noncatastrophic_rate"
                ],
                "mean_oracle_return_regret": metrics[
                    "mean_oracle_return_regret"
                ],
                "oracle_return_match_rate": metrics["oracle_return_match_rate"],
                "candidate_selection_distribution_json": json.dumps(
                    method_result["candidate_selection_distribution"],
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            }
            for metric_key in PAIRED_SELECTION_COMPARISON_KEYS:
                delta = comparison.get(metric_key, {})
                prefix = "conditioned_minus_method_{0}".format(metric_key)
                row[prefix] = delta.get("mean", "")
                row[prefix + "_ci95_low"] = delta.get("ci95_low", "")
                row[prefix + "_ci95_high"] = delta.get("ci95_high", "")
            selection_rows.append(row)
    selection_csv_path = Path(args.output_selection_csv).expanduser().resolve()
    selection_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with selection_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selection_rows[0]))
        writer.writeheader()
        writer.writerows(selection_rows)
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "report": str(json_path),
                "summary": str(csv_path),
                "selection_baselines": str(selection_csv_path),
                "overall": report["overall"],
            },
            ensure_ascii=False,
        )
    )
