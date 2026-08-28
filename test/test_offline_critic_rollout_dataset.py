from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from research.offline_critic_pretrain.offline_dataset import (
    CRITIC_INPUT_ORDER_V3,
    ROLLOUT_SOURCE,
    build_critic_features_v3,
    candidate_obs4_from_waypoints,
    curvature_from_waypoints,
    discounted_returns,
    feasibility_label,
    read_metadata,
    validate_arrays,
    write_feasibility_dataset,
    write_dataset,
)
from research.offline_critic_pretrain.feasibility_scenarios import (
    TRAJECTORY_FAMILIES,
    load_scenario_bank,
)


def test_discounted_returns_respect_episode_boundary():
    result = discounted_returns([1.0, 2.0, 3.0], gamma=0.5)
    np.testing.assert_allclose(result, [2.75, 3.5, 3.0])


def test_dataset_round_trip_includes_provenance(tmp_path):
    path = tmp_path / "tesla.npz"
    write_dataset(
        path,
        obs4=np.zeros((2, 4), dtype=np.float32),
        dynamics=np.ones((2, 5), dtype=np.float32),
        targets=np.asarray([1.0, 0.5], dtype=np.float32),
        metadata={
            "data_source": ROLLOUT_SOURCE,
            "vehicle_blueprint": "vehicle.tesla.model3",
        },
    )
    with np.load(path) as payload:
        metadata = read_metadata(payload, path)
    assert metadata["data_source"] == ROLLOUT_SOURCE
    assert metadata["vehicle_blueprint"] == "vehicle.tesla.model3"
    assert metadata["num_samples"] == 2
    sidecar = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert sidecar == metadata


def test_dataset_rejects_nonfinite_targets():
    with pytest.raises(ValueError, match="finite"):
        validate_arrays(
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((1, 5), dtype=np.float32),
            np.asarray([np.nan], dtype=np.float32),
        )


def _v3_index(count: int) -> dict[str, np.ndarray]:
    return {
        "episode_id": np.asarray([f"episode-{i // 2}" for i in range(count)]),
        "route_template_id": np.asarray([f"route-{i // 2}" for i in range(count)]),
        "family": np.asarray(["left_turn"] * count),
        "difficulty": np.asarray(["nominal"] * count),
        "candidate_id": np.asarray([f"candidate-{i}" for i in range(count)]),
        "blueprint": np.asarray(["vehicle.test"] * count),
        "seed": np.arange(count),
        "termination_reason": np.asarray(["completed"] * count),
    }


def test_schema_v3_round_trip_is_candidate_level(tmp_path):
    path = tmp_path / "v3.npz"
    features = np.zeros((4, 80, 12), dtype=np.float32)
    mask = np.ones((4, 80), dtype=bool)
    labels = np.asarray([0, 1, 1, 0], dtype=np.float32)
    write_feasibility_dataset(
        path,
        features=features,
        valid_mask=mask,
        feasible=labels,
        index=_v3_index(4),
        metadata={"data_source": ROLLOUT_SOURCE, "dt": 0.025},
    )
    with np.load(path) as payload:
        metadata = read_metadata(payload, path)
        assert payload["features"].shape == (4, 80, 12)
        assert payload["valid_mask"].dtype == np.bool_
        assert payload["route_template_id"].shape == (4,)
    assert metadata["schema_version"] == 3
    assert metadata["input_order"] == list(CRITIC_INPUT_ORDER_V3)
    assert metadata["label_semantics"] == "physics_feasibility_only"


def test_physics_label_has_no_traffic_rule_or_offroad_dependency():
    assert feasibility_label(
        progress_ratio=0.8,
        max_lateral_error_m=1.5,
        max_heading_error_rad=0.75,
    )
    assert not feasibility_label(
        progress_ratio=0.79,
        max_lateral_error_m=0.0,
        max_heading_error_rad=0.0,
    )
    for failure in ("static_collision", "rollover", "stuck"):
        assert not feasibility_label(
            progress_ratio=1.0,
            max_lateral_error_m=0.0,
            max_heading_error_rad=0.0,
            **{failure: True},
        )
    with pytest.raises(TypeError):
        feasibility_label(
            progress_ratio=1.0,
            max_lateral_error_m=0.0,
            max_heading_error_rad=0.0,
            offroad=True,
        )


def test_curvature_and_fixed_engineering_normalization():
    theta = np.linspace(0.0, 0.5, 9, dtype=np.float32)
    radius = 10.0
    waypoints = np.stack([radius * np.sin(theta), radius * (1.0 - np.cos(theta))], axis=-1)[None]
    curvature = curvature_from_waypoints(waypoints)
    assert np.median(curvature[0, 1:-1]) == pytest.approx(0.1, rel=0.08)
    obs = np.zeros((1, 9, 4), dtype=np.float32)
    dynamics = np.asarray([[3.0 / 6.0, 0.6 / 1.2, 0.8 / 2.0, 4.0 / 8.0, 6.0 / 12.0, 15.0 / 30.0]], dtype=np.float32)
    features = build_critic_features_v3(
        obs,
        np.full((1, 9), 15.0, dtype=np.float32),
        curvature,
        dynamics,
    )
    np.testing.assert_allclose(features[0, 0, 4], 0.5)
    np.testing.assert_allclose(features[0, 0, 6:], 0.5)


@pytest.mark.skip(reason="binary feasibility dataset training was removed")
def test_group_split_never_separates_route_episode_across_blueprints():
    index = _v3_index(8)
    index["route_template_id"] = np.asarray(["r0", "r0", "r0", "r0", "r1", "r1", "r1", "r1"])
    index["episode_id"] = np.asarray(["e0", "e0", "e0", "e0", "e1", "e1", "e1", "e1"])
    index["blueprint"] = np.asarray(["a", "a", "b", "b", "a", "a", "b", "b"])
    train, validation = grouped_train_val_split(index, seed=3, validation_fraction=0.5)
    keys = group_keys(index)
    assert set(keys[train]).isdisjoint(set(keys[validation]))
    sampled = bootstrap_group_indices(np.arange(8), index, seed=5)
    for key in set(keys[sampled]):
        assert int(np.sum(keys[sampled] == key)) % int(np.sum(keys == key)) == 0


@pytest.mark.skip(reason="binary feasibility-logit aggregation was removed")
def test_training_and_online_aggregation_are_identical_and_handle_empty_mask():
    logits = torch.tensor([[1.0, 2.0, -3.0, 4.0], [5.0, 5.0, 5.0, 5.0]])
    mask = torch.tensor([[True, True, True, True], [False, False, False, False]])
    expected = aggregate_route_logits(logits, mask)
    actual = aggregate_feasibility_logits(logits, mask)
    assert torch.allclose(actual, expected)
    assert torch.isfinite(actual).all()


def test_collection_obs_builder_matches_candidate_generator_contract():
    initial = np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    x = np.arange(1, 7, dtype=np.float32)
    waypoints = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1)[None]
    states = np.concatenate(
        [waypoints, np.full((1, 6, 1), 1.0, dtype=np.float32)], axis=-1
    )
    obs = candidate_obs4_from_waypoints(
        initial,
        states,
        waypoints,
        lookahead_base_m=np.asarray([3.0]),
        lookahead_gain_s=np.asarray([0.0]),
    )
    assert obs.shape == (1, 6, 4)
    np.testing.assert_allclose(obs[0, :, 0], np.asarray([3, 3, 3, 3, 2, 1]) / 50.0)


@pytest.mark.skip(reason="binary pointwise feature chain was removed")
def test_collection_and_online_features_match_for_generated_candidates():
    pass


def test_complete_scenario_bank_requires_six_routes_and_all_difficulties(tmp_path):
    rows = []
    for family in TRAJECTORY_FAMILIES:
        for route_index in range(6):
            split = "train" if route_index < 4 else ("validation" if route_index == 4 else "test")
            for difficulty in ("nominal", "challenging", "boundary"):
                peak_speed = 4.0 if difficulty == "nominal" else (6.0 if difficulty == "challenging" else 9.0)
                rows.append({
                    "route_template_id": f"{family}-{route_index}",
                    "family": family,
                    "split": split,
                    "difficulty": difficulty,
                    "town": "Town03",
                    "waypoints": [[0, 0, 0], [1, route_index + 1, 0], [2, 2, 0]],
                    "speed_profile": [
                        {"progress": 0.0, "speed_mps": 3.0},
                        {"progress": 1.0, "speed_mps": peak_speed},
                    ],
                })
    path = tmp_path / "bank.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    scenarios = load_scenario_bank(path)
    assert len(scenarios) == 7 * 6 * 3
    assert scenarios[0].speed_at(0.5) == pytest.approx(3.5)


def test_scenario_route_cannot_cross_splits(tmp_path):
    rows = []
    for difficulty, split in zip(
        ("nominal", "challenging", "boundary"),
        ("train", "train", "test"),
    ):
        peak_speed = 4.0 if difficulty == "nominal" else (6.0 if difficulty == "challenging" else 9.0)
        rows.append({
            "route_template_id": "route-a",
            "family": "left_turn",
            "split": split,
            "difficulty": difficulty,
            "waypoints": [[0, 0, 0], [1, 1, 0], [2, 1, 0]],
            "speed_profile": [
                {"progress": 0.0, "speed_mps": 3.0},
                {"progress": 1.0, "speed_mps": peak_speed},
            ],
        })
    path = tmp_path / "bad-bank.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot cross dataset splits"):
        load_scenario_bank(path, require_complete_bank=True)
