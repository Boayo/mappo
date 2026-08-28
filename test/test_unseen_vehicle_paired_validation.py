from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from research.offline_critic_pretrain.behavior_route_only_validation import (
    QUALITY_GROSS_FAILURE,
    QUALITY_RELIABLE,
)
from research.offline_critic_pretrain.unseen_vehicle_paired_validation import (
    DualCriticForwardAdapter,
    FORMAL_UNSEEN_CATEGORIES,
    analyze_rows,
    frozen_unseen_blueprints,
    validate_manifest_pair,
)


def _formal_split():
    return {
        "training": ["vehicle.train.a", "vehicle.train.b"],
        "validation": ["vehicle.validation.a", "vehicle.validation.b"],
        "test_interpolation": [
            "vehicle.volkswagen.t2",
            "vehicle.citroen.c3",
        ],
        "test_extreme": [
            "vehicle.micro.microlino",
            "vehicle.nissan.patrol",
        ],
    }


def test_frozen_unseen_split_is_exact_and_disjoint():
    blueprints, categories = frozen_unseen_blueprints(_formal_split())
    assert blueprints == [
        "vehicle.volkswagen.t2",
        "vehicle.citroen.c3",
        "vehicle.micro.microlino",
        "vehicle.nissan.patrol",
    ]
    assert categories == FORMAL_UNSEEN_CATEGORIES
    invalid = _formal_split()
    invalid["training"] = ["vehicle.volkswagen.t2"]
    with pytest.raises(ValueError, match="overlap"):
        frozen_unseen_blueprints(invalid)


class _RecordingValue(nn.Module):
    def __init__(self, scale):
        super(_RecordingValue, self).__init__()
        self.scale = float(scale)
        self.feature_calls = []

    def forward(self, features):
        self.feature_calls.append(features.detach().clone())
        return (features[..., :1] + features[..., -6:].sum(dim=-1, keepdim=True)) * self.scale


def test_dual_forward_uses_one_batch_and_zeros_only_last_six_features():
    conditioned = _RecordingValue(1.0)
    no_dynamics = _RecordingValue(2.0)
    blueprints = list(FORMAL_UNSEEN_CATEGORIES)
    dynamics = dict(
        (blueprint, torch.full((6,), float(index + 1) / 10.0))
        for index, blueprint in enumerate(blueprints)
    )
    adapter = DualCriticForwardAdapter(conditioned, no_dynamics, dynamics)
    features = torch.arange(1 * 1 * 5 * 90, dtype=torch.float32).view(1, 1, 5, 90)
    features[..., -6:] = dynamics[blueprints[0]].view(1, 1, 1, 6)
    output = adapter(features)
    assert output.shape == (1, 1, 5, 1)
    assert adapter.forward_calls == 1
    assert adapter.conditioned_model_forward_passes == 4
    assert adapter.no_dynamics_model_forward_passes == 1
    assert len(conditioned.feature_calls) == 4
    assert len(no_dynamics.feature_calls) == 1
    assert torch.equal(conditioned.feature_calls[0], features)
    assert torch.equal(no_dynamics.feature_calls[0][..., :84], features[..., :84])
    assert torch.count_nonzero(no_dynamics.feature_calls[0][..., -6:]).item() == 0
    observed_wrong_vectors = {
        tuple(call[0, 0, 0, -6:].tolist()) for call in conditioned.feature_calls[1:]
    }
    expected_wrong_vectors = {
        tuple(dynamics[blueprint].tolist()) for blueprint in blueprints[1:]
    }
    assert observed_wrong_vectors == expected_wrong_vectors
    assert all(torch.equal(call[..., :84], features[..., :84]) for call in conditioned.feature_calls)
    records = adapter.consume(range(5))
    assert set(records) == set(range(5))
    assert all(record["no_dynamics_last6_zero"] == 1 for record in records.values())
    for record in records.values():
        assert record["true_dynamics_blueprint"] == blueprints[0]
        assert record["mismatched_count"] == 3
        mismatch_values = json.loads(record["mismatched_values_json"])
        assert set(mismatch_values) == set(blueprints[1:])
    with pytest.raises(RuntimeError, match="without a dual-Critic"):
        adapter.consume(range(5))


def _write_pair_manifest(directory, conditioned, changed_seed=False):
    directory.mkdir()
    weights = directory / "shared_ppo_step_2000000.pt"
    weights.write_bytes(b"frozen-test-checkpoint")
    payload = {
        "dynamics_conditioned": bool(conditioned),
        "critic_weights": weights.name,
        "seed": 2 if changed_seed else 1,
        "input_dim": 90,
        "candidate_sample_indices": list(range(3, 80, 4)),
        "training_vehicle_blueprints": ["vehicle.train.a"],
        "validation_vehicle_blueprints": ["vehicle.validation.a"],
        "held_out_vehicle_blueprints": list(FORMAL_UNSEEN_CATEGORIES),
        "route_bank_sha256": "route",
        "vehicle_split_manifest_sha256": "split",
        "dynamics_manifest_sha256": "dynamics",
    }
    manifest = directory / "shared_ppo_manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest


def test_manifest_pair_requires_opposite_ablation_flags_and_matching_protocol(tmp_path):
    conditioned = _write_pair_manifest(tmp_path / "conditioned", True)
    no_dynamics = _write_pair_manifest(tmp_path / "no_dynamics", False)
    pair = validate_manifest_pair(conditioned, no_dynamics)
    assert pair["conditioned_weights"].name == "shared_ppo_step_2000000.pt"
    assert pair["no_dynamics_weights"].name == "shared_ppo_step_2000000.pt"
    mismatched = _write_pair_manifest(
        tmp_path / "mismatched_no_dynamics", False, changed_seed=True
    )
    with pytest.raises(ValueError, match="seed"):
        validate_manifest_pair(conditioned, mismatched)


def _synthetic_group(
    episode_id,
    blueprint,
    conditioned_order,
    no_dynamics_order,
    mismatched_order,
):
    rows = []
    mismatch_sources = sorted(set(FORMAL_UNSEEN_CATEGORIES) - {blueprint})
    for candidate_id in range(5):
        mismatch_values = dict(
            (source, float(mismatched_order[candidate_id]))
            for source in mismatch_sources
        )
        if candidate_id < 3:
            tracking_errors = [4.0] * 10 + [1.0] * 70
        else:
            tracking_errors = [1.0] * 80
        rows.append(
            {
                "episode_id": episode_id,
                "candidate_id": candidate_id,
                "blueprint": blueprint,
                "vehicle_test_category": FORMAL_UNSEEN_CATEGORIES[blueprint],
                "value_conditioned": float(conditioned_order[candidate_id]),
                "value_no_dynamics": float(no_dynamics_order[candidate_id]),
                "value_mismatched_mean": float(mismatched_order[candidate_id]),
                "true_dynamics_blueprint": blueprint,
                "mismatched_values_json": json.dumps(mismatch_values),
                "behavior_score": float(4 - candidate_id),
                "feasible": int(candidate_id >= 3),
                "realized_return_2s": float(candidate_id),
                "candidate_quality_class": (
                    QUALITY_RELIABLE if candidate_id >= 3 else QUALITY_GROSS_FAILURE
                ),
                "catastrophic_failure": int(candidate_id == 0),
                "static_collision": int(candidate_id == 0),
                "rollover": 0,
                "stuck": 0,
                "progress_ratio": float(candidate_id) / 4.0,
                "mean_tracking_error_m": float(4 - candidate_id) / 4.0,
                "max_lateral_error_m": float(4 - candidate_id) / 2.0,
                "max_heading_error_rad": float(4 - candidate_id) / 10.0,
                "max_tracking_error_m": max(tracking_errors),
                "tracking_errors_m_json": json.dumps(tracking_errors),
                "tracking_error_dt_s": 0.025,
                "speed_bin": "primary_intersection_1_4",
            }
        )
    return rows


def test_analysis_recovers_known_paired_auc_and_bootstrap_delta():
    rows = []
    for index, blueprint in enumerate(FORMAL_UNSEEN_CATEGORIES):
        rows.extend(
            _synthetic_group(
                "episode-{0}".format(index),
                blueprint,
                [0, 1, 2, 3, 4],
                [4, 3, 2, 1, 0],
                [4, 3, 2, 1, 0],
            )
        )
    report = analyze_rows(rows, bootstrap_samples=200, bootstrap_seed=7)
    overall = report["overall"]
    assert overall["conditioned"]["within_group_pairwise_auc"] == pytest.approx(1.0)
    assert overall["no_dynamics"]["within_group_pairwise_auc"] == pytest.approx(0.0)
    assert overall["mismatched_mean"]["within_group_pairwise_auc"] == pytest.approx(0.0)
    delta = overall["paired_auc_delta_conditioned_minus_no_dynamics"]
    assert delta["mean"] == pytest.approx(1.0)
    assert delta["ci95_low"] == pytest.approx(1.0)
    assert delta["ci95_high"] == pytest.approx(1.0)
    mismatch_delta = overall[
        "paired_auc_delta_conditioned_minus_mismatched_mean"
    ]
    assert mismatch_delta["mean"] == pytest.approx(1.0)
    assert mismatch_delta["ci95_low"] == pytest.approx(1.0)
    assert mismatch_delta["ci95_high"] == pytest.approx(1.0)
    assert overall["conditioned"]["global_value_return_spearman"] == pytest.approx(1.0)
    assert overall["no_dynamics"]["global_value_return_spearman"] == pytest.approx(-1.0)
    selection = overall["selection_baselines"]["methods"]
    assert selection["conditioned_critic_top1"]["metrics"][
        "mean_realized_return_2s"
    ] == pytest.approx(4.0)
    assert selection["conditioned_critic_top1"]["metrics"][
        "score_ranking_auc"
    ] == pytest.approx(1.0)
    assert selection["conditioned_critic_top1"]["metrics"][
        "score_std_3m_0p25s_auroc"
    ] == pytest.approx(1.0)
    assert selection["conditioned_critic_top1"]["metrics"][
        "mean_normalized_return_2s"
    ] == pytest.approx(1.0)
    assert selection["conditioned_critic_top1"]["metrics"][
        "selected_tracking_divergence_duration_ratio_3m"
    ] == pytest.approx(0.0)
    assert selection["conditioned_critic_top1"]["metrics"][
        "selected_sustained_divergence_3m_0p25s_rate"
    ] == pytest.approx(0.0)
    assert selection["conditioned_critic_top1"]["metrics"][
        "selected_feasible_rate"
    ] == pytest.approx(1.0)
    assert selection["random_uniform"]["metrics"][
        "mean_realized_return_2s"
    ] == pytest.approx(2.0)
    assert selection["random_uniform"]["metrics"][
        "score_ranking_auc"
    ] == pytest.approx(0.5)
    assert selection["random_uniform"]["metrics"][
        "score_std_3m_0p25s_auroc"
    ] == pytest.approx(0.5)
    assert selection["random_uniform"]["metrics"][
        "mean_normalized_return_2s"
    ] == pytest.approx(0.5)
    assert selection["random_uniform"]["metrics"][
        "selected_tracking_divergence_duration_ratio_3m"
    ] == pytest.approx(0.075)
    assert selection["random_uniform"]["metrics"][
        "selected_sustained_divergence_3m_0p25s_rate"
    ] == pytest.approx(0.6)
    assert selection["center_candidate"]["metrics"][
        "mean_realized_return_2s"
    ] == pytest.approx(2.0)
    assert selection["center_candidate"]["metrics"][
        "mean_normalized_return_2s"
    ] == pytest.approx(0.5)
    assert selection["behavior_score_top1"]["metrics"][
        "mean_realized_return_2s"
    ] == pytest.approx(0.0)
    assert selection["behavior_score_top1"]["metrics"][
        "score_ranking_auc"
    ] == pytest.approx(0.0)
    assert selection["behavior_score_top1"]["metrics"][
        "score_std_3m_0p25s_auroc"
    ] == pytest.approx(0.0)
    assert selection["behavior_score_top1"]["metrics"][
        "mean_normalized_return_2s"
    ] == pytest.approx(0.0)
    assert selection["behavior_score_top1"]["metrics"][
        "selected_tracking_divergence_duration_ratio_3m"
    ] == pytest.approx(0.125)
    assert selection["behavior_score_top1"]["metrics"][
        "selected_sustained_divergence_3m_0p25s_rate"
    ] == pytest.approx(1.0)
    assert selection["no_dynamics_critic_top1"]["metrics"][
        "mean_realized_return_2s"
    ] == pytest.approx(0.0)
    assert selection["no_dynamics_critic_top1"]["metrics"][
        "score_ranking_auc"
    ] == pytest.approx(0.0)
    assert selection["no_dynamics_critic_top1"]["metrics"][
        "score_std_3m_0p25s_auroc"
    ] == pytest.approx(0.0)
    assert selection["no_dynamics_critic_top1"]["metrics"][
        "mean_normalized_return_2s"
    ] == pytest.approx(0.0)
    assert selection["mismatched_mean_critic_top1"]["metrics"][
        "mean_realized_return_2s"
    ] == pytest.approx(0.0)
    assert selection["oracle_return_top1"]["metrics"][
        "mean_oracle_return_regret"
    ] == pytest.approx(0.0)
    assert selection["oracle_return_top1"]["metrics"][
        "score_ranking_auc"
    ] == pytest.approx(1.0)
    assert selection["oracle_return_top1"]["metrics"][
        "mean_normalized_return_2s"
    ] == pytest.approx(1.0)
    paired = overall["selection_baselines"][
        "paired_comparisons_to_conditioned"
    ]["conditioned_critic_top1_minus_behavior_score_top1"]
    assert paired["mean_realized_return_2s"]["mean"] == pytest.approx(4.0)
    assert paired["selected_feasible_rate"]["mean"] == pytest.approx(1.0)
