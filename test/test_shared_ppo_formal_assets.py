from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.offline_critic_pretrain.behavior_route_only_validation import (
    BatchedValidationCsvWriter,
    BEHAVIOR_VALIDATION_EXECUTION_MODE,
    CENTER_POSITIVE_CANDIDATE_ID,
    CENTER_PREFLIGHT_MAX_INITIAL_SPEED_REL_ERROR,
    CRITIC_SPEED_PROFILE_SOURCE,
    FORMAL_EXECUTOR_CONFIG,
    GROSS_FAILURE_TRACKING_ERROR_M,
    INITIAL_DRIVETRAIN_PRIME_TICKS,
    INITIAL_VELOCITY_MAX_ATTEMPTS,
    NUM_CANDIDATES,
    PPO_REWARD_GAMMA,
    QUALITY_BORDERLINE,
    QUALITY_GROSS_FAILURE,
    QUALITY_RELIABLE,
    RELIABLE_TRACKING_ERROR_M,
    REPLAY_TICKS,
    VALIDATION_COLUMNS,
    _critic_evaluation_polyline,
    _make_executor_config,
    _speed_bin,
    classify_candidate_execution,
    compute_realized_tracking_return,
    expected_validation_row_count,
    validate_validation_rows,
)
from research.offline_critic_pretrain.build_town03_route_bank import (
    RouteCandidate,
    _candidate_rank,
    _family_match,
    _route_metrics,
    _semantic_turn_direction,
    _write_visual_index,
    build_anchor_payload,
    build_bank_payload,
    validate_route_records,
)
from research.offline_critic_pretrain.feasibility_scenarios import (
    TRAJECTORY_FAMILIES,
    build_reference_trajectory,
    load_scenario_bank,
    parse_scenario,
)
from research.offline_critic_pretrain.formal_asset_protocol import (
    FORMAL_ASSET_VERSION,
    FORMAL_CARLA_VERSION,
    FORMAL_VEHICLE_POOL,
    validate_formal_dynamics_manifest,
)
from research.offline_critic_pretrain.calibrate_shared_ppo_critic import (
    _average_precision,
    _binary_auroc,
    _group_diagnostics,
)
from research.offline_critic_pretrain.freeze_vehicle_split import propose_split
from cleanrl_mappo.utils.vehicle_dynamics_calibration import summarize_steer_rate_repeats


def _stop_scenario():
    return parse_scenario(
        {
            "route_template_id": "stop_route",
            "family": "straight_accel_stop",
            "split": "train",
            "difficulty": "nominal",
            "town": "Town03",
            "waypoints": [[0, 0, 0], [5, 0, 0], [10, 0, 0]],
            "speed_profile": [
                {"progress": 0.0, "speed_mps": 1.0},
                {"progress": 0.5, "speed_mps": 6.0},
                {"progress": 1.0, "speed_mps": 0.0},
            ],
            "terminal_hold_s": 1.0,
        }
    )


def test_terminal_zero_speed_reaches_endpoint_and_holds():
    reference = build_reference_trajectory(_stop_scenario(), physics_dt=0.025)
    assert np.allclose(reference[-1, :2], [10.0, 0.0])
    assert np.allclose(reference[-40:, :2], reference[-1, :2])
    assert np.allclose(reference[-40:, 3], 0.0)
    assert len(reference) < 8000


def test_zero_speed_before_terminal_is_rejected():
    payload = {
        "route_template_id": "invalid_stop",
        "family": "straight_accel_stop",
        "split": "train",
        "difficulty": "nominal",
        "waypoints": [[0, 0, 0], [5, 0, 0], [10, 0, 0]],
        "speed_profile": [
            {"progress": 0.0, "speed_mps": 1.0},
            {"progress": 0.5, "speed_mps": 0.0},
            {"progress": 1.0, "speed_mps": 0.0},
        ],
    }
    with pytest.raises(ValueError, match="only supported at the terminal"):
        parse_scenario(payload)


def _points_for_family(family: str, offset: float) -> np.ndarray:
    if family == "straight_accel_stop":
        x = np.linspace(0.0, 80.0, 101)
        y = np.zeros_like(x)
    elif family == "s_curve":
        x = np.linspace(0.0, 80.0, 161)
        y = 8.0 * np.sin(4.0 * math.pi * x / 80.0)
    else:
        if family == "left_turn":
            angle = np.linspace(0.0, -math.pi / 2.0, 101)
            radius = 24.0
        elif family == "right_turn":
            angle = np.linspace(0.0, math.pi / 2.0, 101)
            radius = 24.0
        elif family == "sharp_merge":
            angle = np.linspace(0.0, math.radians(35.0), 81)
            radius = 60.0
        elif family == "roundabout_entry_circulate_exit":
            angle = np.linspace(0.0, math.pi, 181)
            radius = 25.0
        elif family == "turn_then_emergency_brake":
            angle = np.linspace(0.0, math.pi / 2.0, 121)
            radius = 32.0
        else:
            angle = np.linspace(0.0, math.pi / 2.0, 101)
            radius = 24.0
        x = radius * np.sin(angle)
        y = radius * (1.0 - np.cos(angle))
    x = x + offset
    delta = np.diff(np.column_stack([x, y]), axis=0)
    yaw = np.arctan2(delta[:, 1], delta[:, 0])
    yaw = np.concatenate([yaw, yaw[-1:]])
    return np.column_stack([x, y, np.zeros_like(x), yaw])


def _candidate(family: str, index: int) -> RouteCandidate:
    points = _points_for_family(family, float(index) * 200.0)
    metrics = _route_metrics(points)
    option = "LEFT" if family == "left_turn" else "RIGHT" if family == "right_turn" else "LANEFOLLOW"
    return RouteCandidate(
        start_index=index,
        end_index=index + 100,
        waypoints=tuple(tuple(float(value) for value in row) for row in points),
        topology_signature=f"{family}-{index}",
        road_options=(option,),
        length_m=float(metrics["length_m"]),
        net_turn_deg=float(metrics["net_turn_deg"]),
        total_turn_deg=float(metrics["total_turn_deg"]),
        max_curvature=float(metrics["max_curvature"]),
        curvature_sign_changes=int(metrics["curvature_sign_changes"]),
        start_heading_error_deg=0.0,
    )


def test_route_bank_has_42_geometries_126_records_and_no_split_leakage(tmp_path):
    selected = {
        family: [_candidate(family, index) for index in range(6)]
        for family in TRAJECTORY_FAMILIES
    }
    records, report = build_bank_payload(selected)
    validate_route_records(records, report)
    anchors = build_anchor_payload(records, report)
    path = tmp_path / "route_bank.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    scenarios = load_scenario_bank(path, require_complete_bank=True)
    assert len(scenarios) == 126
    assert len({item.route_template_id for item in scenarios}) == 42
    assert report["geometry_count"] == 42
    assert anchors["geometry_count"] == 42
    assert len({item["topology_signature"] for item in anchors["anchors"]}) == 42
    for family in TRAJECTORY_FAMILIES:
        ids = {item.route_template_id for item in scenarios if item.family == family}
        assert len(ids) == 6


def test_carla_left_handed_turn_sign_and_grp_option_consistency():
    left = _candidate("left_turn", 0)
    right = _candidate("right_turn", 1)
    assert left.net_turn_deg < 0.0
    assert right.net_turn_deg > 0.0
    assert _semantic_turn_direction(left.net_turn_deg) == "left"
    assert _semantic_turn_direction(right.net_turn_deg) == "right"
    assert _family_match(left, "left_turn")
    assert not _family_match(left, "right_turn")
    assert _family_match(right, "right_turn")
    assert not _family_match(right, "left_turn")

    contradictory_left = RouteCandidate(
        **{**left.__dict__, "road_options": ("RIGHT",)}
    )
    contradictory_right = RouteCandidate(
        **{**right.__dict__, "road_options": ("LEFT",)}
    )
    assert not _family_match(contradictory_left, "left_turn")
    assert not _family_match(contradictory_right, "right_turn")


def test_turn_candidate_rank_targets_correct_carla_sign():
    left = _candidate("left_turn", 0)
    wrong_for_left = RouteCandidate(**{**left.__dict__, "net_turn_deg": 90.0})
    right = _candidate("right_turn", 1)
    wrong_for_right = RouteCandidate(**{**right.__dict__, "net_turn_deg": -90.0})
    assert _candidate_rank(left, "left_turn") < _candidate_rank(wrong_for_left, "left_turn")
    assert _candidate_rank(right, "right_turn") < _candidate_rank(wrong_for_right, "right_turn")


def test_visual_audit_index_contains_every_route(tmp_path):
    from PIL import Image

    entries = []
    for index in range(3):
        filename = f"{index:02d}_route.png"
        Image.new("RGB", (64, 64), (20 * index, 80, 120)).save(tmp_path / filename)
        entries.append(
            {
                "filename": filename,
                "route_template_id": f"route_{index}",
                "family": "left_turn",
                "split": "train",
            }
        )
    _write_visual_index(entries, tmp_path)
    assert (tmp_path / "route_contact_sheet.png").is_file()
    index_text = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert all(f"route_{index}" in index_text for index in range(3))


def _formal_manifest_payload():
    vehicles = {}
    for index, item in enumerate(FORMAL_VEHICLE_POOL):
        scale = 1.0 + 0.08 * index
        blueprint = item["blueprint"]
        vehicles[blueprint] = {
            "vehicle_type": item["label"],
            "reference_vehicle_type": item["reference_type"],
            "physical": {
                "wheelbase": 2.0 * scale,
                "delta_max": 0.45 * scale,
                "delta_dot_max": 0.8 * scale,
                "a_max": 2.5 * scale,
                "brake_max": 5.0 * scale,
                "speed_max_operating": 8.0 + 0.5 * index,
            },
            "control_heuristics": {
                "speed_gain": 1.0,
                "target_gain": 1.0,
                "lookahead_base": 4.0,
                "lookahead_gain": 1.0,
            },
            "control_heuristics_provenance": {
                "source": "inherited_reference_template",
                "critic_input": False,
            },
            "critic_parameter_sources": {
                "wheelbase": "physics_snapshot",
                "delta_max": "physics_snapshot",
                "delta_dot_max": "measured_wheel_angle_step_response",
                "a_max": "measured_repeat_median",
                "brake_max": "measured_repeat_median",
                "speed_max": "measured_with_explicit_operating_cap",
            },
            "critic_repeat_cv": {"a_max": 0.01, "brake_max": 0.02, "delta_dot_max": 0.03},
        }
    return {
        "schema_version": 3,
        "asset_version": FORMAL_ASSET_VERSION,
        "carla_version": FORMAL_CARLA_VERSION,
        "vehicles": vehicles,
    }


def test_formal_vehicle_split_is_deterministic_and_8_2_4(tmp_path):
    payload = _formal_manifest_payload()
    validate_formal_dynamics_manifest(payload)
    path = tmp_path / "dynamics.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    names = [item["blueprint"] for item in FORMAL_VEHICLE_POOL]
    first = propose_split(str(path), names)
    second = propose_split(str(path), reversed(names))
    assert first == second
    assert len(first["training"]) == 8
    assert len(first["validation"]) == 2
    assert len(first["test_interpolation"]) == 2
    assert len(first["test_extreme"]) == 2
    assert "vehicle.tesla.model3" in first["training"]
    assert "vehicle.carlamotors.carlacola" in first["training"]
    assert len(set(sum(first.values(), []))) == 14


def test_behavior_label_is_physics_only_and_catastrophes_fail():
    base = dict(
        max_tracking_error_m=0.2,
        static_collision=False,
        rollover=False,
        stuck=False,
    )
    assert classify_candidate_execution(**base) == (
        QUALITY_RELIABLE,
        "reliable",
    )
    for key, reason in (
        ("static_collision", "static_collision"),
        ("rollover", "rollover"),
        ("stuck", "stuck"),
    ):
        modified = dict(base)
        modified[key] = True
        assert classify_candidate_execution(**modified) == (
            QUALITY_GROSS_FAILURE,
            reason,
        )
    borderline = dict(base)
    borderline["max_tracking_error_m"] = 2.0
    assert classify_candidate_execution(**borderline) == (
        QUALITY_BORDERLINE,
        "borderline_tracking",
    )
    gross = dict(base)
    gross["max_tracking_error_m"] = (
        GROSS_FAILURE_TRACKING_ERROR_M + 0.01
    )
    assert classify_candidate_execution(**gross) == (
        QUALITY_GROSS_FAILURE,
        "gross_tracking_divergence",
    )
    # There is deliberately no offroad/lane/signal input to this label function.
    assert "offroad" not in base


def test_realized_tracking_return_matches_shared_ppo_reward():
    errors = [0.5] * 20
    realized_return, mean_reward = compute_realized_tracking_return(
        errors,
        catastrophic_failure=False,
    )
    expected = sum(PPO_REWARD_GAMMA**step for step in range(20))
    assert mean_reward == pytest.approx(1.0)
    assert realized_return == pytest.approx(expected)
    catastrophic_return, catastrophic_mean = (
        compute_realized_tracking_return(
            errors,
            catastrophic_failure=True,
        )
    )
    assert catastrophic_return < realized_return
    assert catastrophic_mean < mean_reward


def test_speed_bins_separate_primary_calibration_from_stress():
    assert _speed_bin(0.5) == ("low_or_stop", False)
    assert _speed_bin(3.0) == (
        "primary_intersection_1_4",
        True,
    )
    assert _speed_bin(5.0) == ("extended_4_6", False)
    assert _speed_bin(7.0) == ("stress_gt_6", False)


def test_behavior_replay_evaluates_only_the_shared_ppo_prefix():
    from cleanrl_mappo.core.shared_waypoint_ppo import CANDIDATE_SOURCE_POINTS

    candidate = np.arange(96 * 3, dtype=np.float32).reshape(96, 3)
    evaluated = _critic_evaluation_polyline(candidate)

    assert REPLAY_TICKS == CANDIDATE_SOURCE_POINTS == 80
    assert evaluated.shape == (80, 3)
    assert np.array_equal(evaluated, candidate[:80])
    assert not np.shares_memory(evaluated, candidate)


def test_formal_executor_configuration_matches_online_route_only_defaults():
    spec = SimpleNamespace(
        vehicle_type="validation",
        blueprint="vehicle.validation",
        wheelbase=3.0,
        delta_max=0.6,
        a_max=4.0,
        brake_max=8.0,
        speed_max=15.0,
        speed_gain=0.5,
        target_gain=0.9,
        launch_throttle_min=0.18,
        lookahead_base=4.0,
        lookahead_gain=1.0,
    )
    config = _make_executor_config(spec)
    assert config.route_control_mode == "target_speed_route"
    assert config.route_follower_execution_mode == "route_only"
    assert config.route_follower_speed_kp == pytest.approx(0.35)
    assert config.route_follower_max_throttle == pytest.approx(0.45)
    assert config.route_follower_max_brake == pytest.approx(0.35)
    assert FORMAL_EXECUTOR_CONFIG["candidate_horizon"] == 96
    assert CRITIC_SPEED_PROFILE_SOURCE == "candidate_states[...,3]"
    assert "formal_selected_controls_v6" in BEHAVIOR_VALIDATION_EXECUTION_MODE
    assert "return_aligned_validation_v1" in BEHAVIOR_VALIDATION_EXECUTION_MODE
    assert "registered_drivetrain_state_v1" in BEHAVIOR_VALIDATION_EXECUTION_MODE
    assert FORMAL_EXECUTOR_CONFIG["initial_drivetrain_prime_ticks"] == 20


def test_behavior_validation_reuses_online_selected_controls():
    from research.offline_critic_pretrain.behavior_route_only_validation import (
        BehaviorRouteOnlyCollector,
    )

    source = inspect.getsource(BehaviorRouteOnlyCollector.collect)
    assert "select_routeaware_controls(" in source
    assert "build_shared_ppo_candidate_features(" in source
    assert "FrozenCandidateTracker(" not in source
    assert "candidate_batch.candidate_states" in source
    assert "candidate_batch.candidate_target_speeds" in source


def test_behavior_validation_registers_physics_before_initial_velocity():
    from research.offline_critic_pretrain.behavior_route_only_validation import (
        BehaviorRouteOnlyCollector,
    )

    spawn_source = inspect.getsource(BehaviorRouteOnlyCollector._spawn)
    planner_source = inspect.getsource(
        BehaviorRouteOnlyCollector._behavior_agent
    )
    collect_source = inspect.getsource(BehaviorRouteOnlyCollector.collect)

    assert "set_simulate_physics(False)" not in spawn_source
    assert spawn_source.index("self.world.tick()") < spawn_source.index(
        "self._activate("
    )
    activate_source = inspect.getsource(BehaviorRouteOnlyCollector._activate)
    assert INITIAL_VELOCITY_MAX_ATTEMPTS == 3
    assert "range(INITIAL_VELOCITY_MAX_ATTEMPTS)" in activate_source
    assert INITIAL_DRIVETRAIN_PRIME_TICKS == 20
    assert "range(INITIAL_DRIVETRAIN_PRIME_TICKS)" in activate_source
    assert "drivetrain_prime_throttle" in activate_source
    assert activate_source.count("actor.set_transform(transform)") == 1
    assert activate_source.index("actor.set_transform(transform)") < (
        activate_source.index("actor.set_target_velocity(")
    )
    first_tick = activate_source.index("self.world.tick()")
    velocity_command = activate_source.index("actor.set_target_velocity(")
    velocity_tick = activate_source.rindex("self.world.tick()")
    assert first_tick < velocity_command < velocity_tick
    assert "agent._local_planner.run_step(debug=False)" in planner_source
    assert "_assert_declared_planar_state" in collect_source
    assert "self._activate(actor, desired)" not in collect_source
    assert 'baseline_snapshot["x"]' in collect_source
    assert 'baseline_snapshot["y"]' in collect_source
    assert "np.argmin(" in collect_source
    assert '"first_tick_speed_mps"' in collect_source
    assert '"minimum_actual_speed_mps"' in collect_source


def test_behavior_validation_uses_anchor_local_road_height():
    from research.offline_critic_pretrain.behavior_route_only_validation import (
        BehaviorRouteOnlyCollector,
    )

    source = inspect.getsource(BehaviorRouteOnlyCollector._initial_state)
    assert "self.world.get_map().get_waypoint(" in source
    assert "road_waypoint.transform.location.z" in source
    assert 'scenario.waypoints[0][2]' not in source


def test_declared_planar_state_guard_rejects_lost_initial_speed():
    from research.offline_critic_pretrain.behavior_route_only_validation import (
        BehaviorRouteOnlyCollector,
    )

    desired = {
        "x": 10.0,
        "y": -2.0,
        "yaw": 0.5,
        "speed": 4.0,
        "steer": 0.1,
    }
    observed = {
        # One velocity-activation tick legitimately advances position.  It is
        # accepted and becomes the canonical paired snapshot.
        "x": desired["x"] + desired["speed"] * math.cos(desired["yaw"]) * 0.025,
        "y": desired["y"] + desired["speed"] * math.sin(desired["yaw"]) * 0.025,
        "yaw": desired["yaw"],
        "vx": desired["speed"] * math.cos(desired["yaw"]),
        "vy": desired["speed"] * math.sin(desired["yaw"]),
        "steer": desired["steer"],
    }
    BehaviorRouteOnlyCollector._assert_declared_planar_state(
        desired,
        observed,
    )

    lost_speed = dict(observed)
    lost_speed["vx"] = 0.0
    lost_speed["vy"] = 0.0
    with pytest.raises(RuntimeError, match="declared replay motion"):
        BehaviorRouteOnlyCollector._assert_declared_planar_state(
            desired,
            lost_speed,
        )


def test_paired_snapshot_ignores_suspension_but_not_planar_state():
    from research.offline_critic_pretrain.behavior_route_only_validation import (
        BehaviorRouteOnlyCollector,
    )

    reference = {
        "x": 1.0,
        "y": 2.0,
        "z": 0.335,
        "yaw": 0.5,
        "pitch": 0.0,
        "roll": 0.0,
        "vx": 3.0,
        "vy": 0.2,
        "vz": -0.24,
        "angular_vx": 0.0,
        "angular_vy": 0.0,
        "angular_vz": 0.0,
        "throttle": 0.0,
        "brake": 0.0,
        "steer": 0.1,
        "gear": 1.0,
    }
    suspension_variant = dict(reference)
    suspension_variant.update(
        {
            "z": 0.346,
            "pitch": 0.01,
            "roll": -0.01,
            "vz": 0.0,
            "angular_vz": 0.005,
        }
    )
    BehaviorRouteOnlyCollector._assert_same_snapshot(
        reference,
        suspension_variant,
    )

    planar_variant = dict(suspension_variant)
    planar_variant["x"] += 0.02
    with pytest.raises(RuntimeError, match="planar control snapshot"):
        BehaviorRouteOnlyCollector._assert_same_snapshot(
            reference,
            planar_variant,
        )


def test_train_evaluate_and_validation_share_one_control_entrypoint():
    from cleanrl_mappo.cli import (
        calibrate_route_score_thresholds,
        evaluate_routeaware,
        train_routeaware,
    )
    from cleanrl_mappo.core.route_control import select_routeaware_controls

    assert (
        train_routeaware.select_routeaware_controls
        is select_routeaware_controls
    )
    assert (
        evaluate_routeaware.select_routeaware_controls
        is select_routeaware_controls
    )
    assert (
        calibrate_route_score_thresholds.select_routeaware_controls
        is select_routeaware_controls
    )


def test_behavior_validation_center_preflight_is_integrity_only():
    from research.offline_critic_pretrain.behavior_route_only_validation import (
        BehaviorRouteOnlyCollector,
        main,
    )

    source = inspect.getsource(BehaviorRouteOnlyCollector.collect)
    main_source = inspect.getsource(main)
    assert CENTER_POSITIVE_CANDIDATE_ID == 2
    assert CENTER_PREFLIGHT_MAX_INITIAL_SPEED_REL_ERROR == pytest.approx(
        0.10
    )
    assert 'str(scenario.difficulty) != "nominal"' in source
    assert 'int(perturbation["seed"]) != 0' in source
    assert "center_positive_only" in source
    assert "feasible_rate <" not in main_source
    assert '"integrity_status": "passed"' in main_source


def test_behavior_validation_cleanup_timeout_does_not_mask_results(capsys):
    from research.offline_critic_pretrain.behavior_route_only_validation import (
        BehaviorRouteOnlyCollector,
    )

    collector = object.__new__(BehaviorRouteOnlyCollector)
    collector.client = SimpleNamespace(
        set_timeout=lambda _seconds: None,
        get_server_version=lambda: (_ for _ in ()).throw(
            RuntimeError("simulator unavailable")
        ),
    )
    collector.close()
    output = capsys.readouterr().out
    assert "cleanup_warning" in output
    assert "persisted_validation_data_unchanged" in output


def test_behavior_validation_schema_enforces_2520_rows_and_five_way_pairing():
    blueprints = ["validation_a", "validation_b"]
    rows = []
    for blueprint in blueprints:
        for scenario_index in range(21):
            for anchor in range(4):
                for perturbation in range(3):
                    route_id = f"route-{scenario_index // 3}"
                    difficulty = ("nominal", "challenging", "boundary")[scenario_index % 3]
                    anchor_progress = (0.05, 0.30, 0.55, 0.80)[anchor]
                    episode = f"{blueprint}|{route_id}|{difficulty}|{anchor}|{perturbation}"
                    for candidate_id in range(NUM_CANDIDATES):
                        rows.append(
                            {
                                "episode_id": episode,
                                "candidate_id": candidate_id,
                                "blueprint": blueprint,
                                "initial_state_sha256": f"snapshot-{episode}",
                                "route_template_id": route_id,
                                "difficulty": difficulty,
                                "anchor_progress": anchor_progress,
                                "perturbation_seed": perturbation,
                                "value": float(candidate_id),
                                "realized_return_2s": float(candidate_id),
                                "mean_tracking_reward": 0.5,
                                "mean_tracking_error_m": 1.0,
                                "p95_tracking_error_m": 1.1,
                                "max_tracking_error_m": 1.2,
                                "speed_retention_ratio": 0.8,
                                "executor_target_speed_mps": 3.0,
                                "candidate_quality_class": (
                                    QUALITY_RELIABLE
                                ),
                                "feasible": 1,
                                "critic_rank_in_group": (
                                    NUM_CANDIDATES - candidate_id
                                ),
                                "return_rank_in_group": (
                                    NUM_CANDIDATES - candidate_id
                                ),
                                "speed_bin": (
                                    "primary_intersection_1_4"
                                ),
                                "calibration_eligible": 1,
                                "tracking_sample_count": 20,
                                "execution_mode": (
                                    BEHAVIOR_VALIDATION_EXECUTION_MODE
                                ),
                                "executor_config_sha256": "executor",
                                "checkpoint_sha256": "checkpoint",
                                "route_bank_sha256": "route-bank",
                                "dynamics_manifest_sha256": "dynamics",
                            }
                        )
    assert len(rows) == expected_validation_row_count()
    validate_validation_rows(rows, expected_blueprints=blueprints)


def test_behavior_validation_schema_uses_return_aligned_v6_labels():
    schema_path = (
        Path(__file__).resolve().parents[1]
        / "research"
        / "offline_critic_pretrain"
        / "assets"
        / "shared_ppo_v1"
        / "behavior_validation_schema_v1.json"
    )
    payload = json.loads(schema_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 5
    assert "formal_selected_controls_v6" in payload["execution_mode"]
    assert payload["preflight_gate"] == "data_integrity_only"
    assert payload["columns"] == list(VALIDATION_COLUMNS)
    for column in (
        "realized_return_2s",
        "candidate_quality_class",
        "mean_tracking_error_m",
        "speed_bin",
        "critic_rank_in_group",
        "return_rank_in_group",
    ):
        assert column in payload["columns"]
    assert "progress_ratio" in payload["label_excludes"]


def _resume_group(episode_id: str) -> list[dict[str, object]]:
    rows = []
    for candidate_id in range(NUM_CANDIDATES):
        row = {column: "0" for column in VALIDATION_COLUMNS}
        row.update(
            {
                "episode_id": episode_id,
                "candidate_id": candidate_id,
                "blueprint": "validation_a",
                "initial_state_sha256": f"snapshot-{episode_id}",
                "value": float(candidate_id),
                "realized_return_2s": float(candidate_id),
                "mean_tracking_reward": 0.5,
                "mean_tracking_error_m": 1.0,
                "p95_tracking_error_m": 1.1,
                "max_tracking_error_m": 1.2,
                "speed_retention_ratio": 0.8,
                "executor_target_speed_mps": 3.0,
                "candidate_quality_class": QUALITY_RELIABLE,
                "feasible": 1,
                "critic_rank_in_group": (
                    NUM_CANDIDATES - candidate_id
                ),
                "return_rank_in_group": (
                    NUM_CANDIDATES - candidate_id
                ),
                "speed_bin": "primary_intersection_1_4",
                "calibration_eligible": 1,
                "tracking_sample_count": 20,
                "execution_mode": BEHAVIOR_VALIDATION_EXECUTION_MODE,
                "executor_config_sha256": "executor",
                "checkpoint_sha256": "checkpoint",
                "route_bank_sha256": "route-bank",
                "dynamics_manifest_sha256": "dynamics",
            }
        )
        rows.append(row)
    return rows


def test_validation_csv_batches_complete_groups_and_resumes(tmp_path):
    output = tmp_path / "validation.csv"
    writer = BatchedValidationCsvWriter(
        output,
        flush_every_groups=2,
        expected_blueprints=["validation_a"],
        restart=False,
    )
    writer.add_group(_resume_group("episode-1"))
    assert not output.exists()
    writer.add_group(_resume_group("episode-2"))
    assert output.exists()
    assert len(writer.persisted_rows) == 10

    resumed = BatchedValidationCsvWriter(
        output,
        flush_every_groups=2,
        expected_blueprints=["validation_a"],
        restart=False,
    )
    assert resumed.completed_episode_ids == {
        "episode-1",
        "episode-2",
    }
    resumed.add_group(_resume_group("episode-3"))
    resumed.flush()
    assert len(resumed.persisted_rows) == 15


def test_formal_calibration_reports_global_and_within_group_ranking():
    rows = []
    values = []
    returns = []
    quality = []
    for episode in ("a", "b"):
        for candidate_id in range(5):
            label = candidate_id >= 3
            rows.append(
                {
                    "episode_id": episode,
                    "candidate_id": candidate_id,
                    "behavior_score": float(candidate_id),
                }
            )
            values.append(float(candidate_id))
            returns.append(float(candidate_id))
            quality.append(
                QUALITY_RELIABLE if label else QUALITY_GROSS_FAILURE
            )
    values_array = np.asarray(values, dtype=np.float64)
    returns_array = np.asarray(returns, dtype=np.float64)
    quality_array = np.asarray(quality, dtype=object)
    feasible_array = quality_array == QUALITY_RELIABLE
    diagnostics = _group_diagnostics(
        rows,
        values_array,
        returns_array,
        quality_array,
    )
    assert _binary_auroc(values_array, feasible_array) == pytest.approx(1.0)
    assert _average_precision(values_array, feasible_array) == pytest.approx(1.0)
    assert diagnostics["within_group_pairwise_auc"] == pytest.approx(1.0)
    assert diagnostics["bottom1_reliable_coverage"] == pytest.approx(1.0)
    assert (
        diagnostics["bottom1_gross_failure_rejection_rate"]
        > diagnostics["random_bottom1_expected_rejection_rate"]
    )


def test_steering_rate_uses_repeat_median_and_reports_dispersion():
    traces = [
        [0.0, 0.1, 0.2, 0.3],
        [0.0, 0.11, 0.22, 0.33],
        [0.0, 0.09, 0.18, 0.27],
    ]
    summary = summarize_steer_rate_repeats(traces, 0.1)
    assert summary["valid"]
    assert summary["valid_repeat_count"] == 3
    assert summary["delta_dot_max_radps"] == pytest.approx(1.0)
    assert summary["coefficient_of_variation"] < 0.20
