from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from cleanrl_mappo.core.config import MAPPOConfig
from cleanrl_mappo.core.dynamics_router_routeaware import RouteAwareDynamicsRouter
from cleanrl_mappo.core.exported_critic_torch import ExportedTorchCritic
from research.offline_critic_pretrain.offline_dataset import ROLLOUT_SOURCE
from research.offline_critic_pretrain.train_unified_critic import (
    load_datasets,
    validate_dataset_provenance,
)


def test_vehicle_splits_must_be_disjoint():
    with pytest.raises(ValueError, match="must be disjoint"):
        MAPPOConfig(
            training_vehicle_blueprints=["vehicle.test"],
            held_out_vehicle_blueprints=["vehicle.test"],
        )


def test_vehicle_pool_requires_single_environment():
    with pytest.raises(ValueError, match="requires num_envs=1"):
        MAPPOConfig(num_envs=2, training_vehicle_blueprints=["vehicle.test"])


def test_unified_mode_requires_artifacts():
    with pytest.raises(ValueError, match="unified_critic_weights"):
        MAPPOConfig(offline_critic_mode="unified")


def test_unified_ensemble_mode_requires_manifest():
    with pytest.raises(ValueError, match="must be one of"):
        MAPPOConfig(offline_critic_mode="unified_ensemble")


def test_vehicle_specific_v3_mode_requires_manifest():
    with pytest.raises(ValueError, match="must be one of"):
        MAPPOConfig(offline_critic_mode="vehicle_specific_v3")


@pytest.mark.skip(reason="binary LCB calibration was removed in favor of return-value calibration")
def test_lcb_calibration_uses_validation_labels_and_enforces_both_classes():
    probabilities = np.asarray([
        [0.9, 0.8, 0.2, 0.1],
        [0.85, 0.75, 0.25, 0.15],
    ])
    result = calibrate_lcb(probabilities, np.asarray([1, 1, 0, 0], dtype=np.float32))
    assert result["acceptance_gate_passed"] is True
    assert result["false_safe_rate"] <= 0.05
    assert result["feasible_coverage"] >= 0.80
    with pytest.raises(ValueError, match="both feasible and infeasible"):
        calibrate_lcb(probabilities[:, :2], np.ones(2, dtype=np.float32))


def test_unified_dataset_schema(tmp_path):
    path = tmp_path / "train.npz"
    np.savez(
        path,
        obs4=np.zeros((3, 4), dtype=np.float32),
        dynamics=np.ones((3, 5), dtype=np.float32),
        targets=np.arange(3, dtype=np.float32),
    )
    features, targets, sources = load_datasets([str(path)])
    assert features.shape == (3, 9)
    assert targets.shape == (3,)
    assert sources == [str(path.resolve())]


def test_exported_critic_rejects_wrong_input_dimension(tmp_path):
    weights = tmp_path / "weights.npz"
    meta = tmp_path / "meta.json"
    np.savez(
        weights,
        layer_0_weight=np.zeros((9, 1), dtype=np.float32),
        layer_0_bias=np.zeros((1,), dtype=np.float32),
    )
    meta.write_text(json.dumps({"num_layers": 1, "input_order": list(range(9))}), encoding="utf-8")
    critic = ExportedTorchCritic(str(weights), str(meta))
    with pytest.raises(ValueError, match="expected input dimension 9"):
        critic(torch.zeros(2, 4))


def test_unified_dataset_rejects_held_out_leakage():
    metadata = [{
        "data_source": ROLLOUT_SOURCE,
        "vehicle_blueprint": "vehicle.audi.tt",
    }]
    with pytest.raises(ValueError, match="leaked"):
        validate_dataset_provenance(
            metadata,
            allow_distilled_data=False,
            held_out_blueprints=["vehicle.audi.tt"],
        )


def _write_constant_critic(directory, name: str, bias: float):
    from research.offline_critic_pretrain.offline_dataset import CRITIC_INPUT_ORDER_V3
    weights = directory / f"{name}.npz"
    meta = directory / f"{name}.json"
    np.savez(
        weights,
        layer_0_weight=np.zeros((12, 1), dtype=np.float32),
        layer_0_bias=np.asarray([bias], dtype=np.float32),
    )
    meta.write_text(
        json.dumps({
            "num_layers": 1,
            "activation": "tanh",
            "input_order": list(CRITIC_INPUT_ORDER_V3),
        }),
        encoding="utf-8",
    )
    return weights, meta


def _write_ensemble_manifest(tmp_path, biases, *, threshold=0.5, coefficient=1.0, horizon=4):
    members = []
    for index, bias in enumerate(biases):
        weights, meta = _write_constant_critic(tmp_path, f"member{index}", bias)
        members.append({"weights": weights.name, "meta": meta.name, "seed": index + 1})
    from research.offline_critic_pretrain.offline_dataset import CRITIC_INPUT_ORDER_V3
    manifest = tmp_path / "ensemble.json"
    manifest.write_text(
        json.dumps({
            "schema_version": 1,
            "input_order": list(CRITIC_INPUT_ORDER_V3),
            "horizon": horizon,
            "dt": 0.025,
            "uncertainty_coefficient": coefficient,
            "feasibility_threshold": threshold,
            "members": members,
        }),
        encoding="utf-8",
    )
    return manifest


@pytest.mark.skip(reason="binary ensemble runtime was removed in favor of shared PPO value Critic")
def test_ensemble_returns_mean_population_std_and_lcb(tmp_path):
    biases = [-2.0, -1.0, 0.0, 1.0, 2.0]
    manifest = _write_ensemble_manifest(tmp_path, biases, coefficient=0.5)
    ensemble = ExportedFeasibilityEnsemble(str(manifest), torch.device("cpu"))
    mean, std, lcb = ensemble(
        torch.zeros((1, 1, 1, 4, 12), dtype=torch.float32),
        torch.ones((1, 1, 1, 4), dtype=torch.bool),
    )
    member_probabilities = torch.sigmoid(torch.tensor(biases))
    expected_std = member_probabilities.std(unbiased=False)
    assert mean.item() == pytest.approx(0.5)
    assert std.item() == pytest.approx(expected_std.item())
    assert lcb.item() == pytest.approx(0.5 - 0.5 * expected_std.item())


@pytest.mark.skip(reason="binary ensemble runtime was removed in favor of shared PPO value Critic")
def test_ensemble_all_rejected_always_falls_back_to_center_candidate(tmp_path):
    manifest = _write_ensemble_manifest(tmp_path, [-10.0] * 5, threshold=0.99)
    config = MAPPOConfig(
        offline_critic_mode="unified_ensemble",
        unified_critic_ensemble_manifest=str(manifest),
        route_invalid_ref_center_fallback=False,
        num_candidates=3,
        candidate_horizon=4,
    )
    router = RouteAwareDynamicsRouter(config, torch.device("cpu"))
    result = router.evaluate(
        torch.zeros((1, 2, 3, 4, 4), dtype=torch.float32),
        torch.ones((1, 2, 3, 4), dtype=torch.bool),
        sample=False,
        candidate_waypoints=torch.zeros((1, 2, 3, 4, 3), dtype=torch.float32),
        candidate_target_speeds=torch.zeros((1, 2, 3), dtype=torch.float32),
    )
    assert result.all_blocked.all()
    assert result.center_fallback.all()
    assert result.selected_candidate_idx.tolist() == [[1, 1]]


def test_legacy_nine_dimensional_unified_critic_remains_compatible(tmp_path):
    weights = tmp_path / "legacy9.npz"
    meta = tmp_path / "legacy9.json"
    np.savez(
        weights,
        layer_0_weight=np.zeros((9, 1), dtype=np.float32),
        layer_0_bias=np.zeros((1,), dtype=np.float32),
    )
    meta.write_text(
        json.dumps({"num_layers": 1, "input_order": [f"x{i}" for i in range(9)]}),
        encoding="utf-8",
    )
    config = MAPPOConfig(
        offline_critic_mode="unified",
        unified_critic_weights=str(weights),
        unified_critic_meta=str(meta),
        num_candidates=3,
        candidate_horizon=4,
    )
    router = RouteAwareDynamicsRouter(config, torch.device("cpu"))
    result = router.evaluate(
        torch.zeros((1, 2, 3, 4, 4), dtype=torch.float32),
        torch.ones((1, 2, 3, 4), dtype=torch.bool),
        sample=False,
    )
    assert result.route_scores.shape == (1, 2, 3)
    assert torch.allclose(result.route_scores, torch.zeros_like(result.route_scores))


@pytest.mark.skip(reason="binary schema-v3 runtime was removed in favor of shared PPO value Critic")
def test_single_schema_v3_critic_is_a_gate_not_a_selection_score(tmp_path):
    weights, meta = _write_constant_critic(tmp_path, "single_v3", -10.0)
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    metadata.update({"feasibility_threshold": 0.99, "horizon": 4, "dt": 0.025})
    meta.write_text(json.dumps(metadata), encoding="utf-8")
    config = MAPPOConfig(
        offline_critic_mode="unified",
        unified_critic_weights=str(weights),
        unified_critic_meta=str(meta),
        route_invalid_ref_center_fallback=False,
        num_candidates=3,
        candidate_horizon=4,
    )
    router = RouteAwareDynamicsRouter(config, torch.device("cpu"))
    result = router.evaluate(
        torch.zeros((1, 2, 3, 4, 4), dtype=torch.float32),
        torch.ones((1, 2, 3, 4), dtype=torch.bool),
        sample=False,
        candidate_waypoints=torch.zeros((1, 2, 3, 4, 3), dtype=torch.float32),
        candidate_target_speeds=torch.zeros((1, 2, 3), dtype=torch.float32),
    )
    assert result.all_blocked.all()
    assert result.selected_candidate_idx.tolist() == [[1, 1]]
    assert torch.all(result.route_scores < 0.01)
