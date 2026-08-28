from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cleanrl_mappo.core.config import MAPPOConfig
from cleanrl_mappo.integrations.macad.adapter import MACADAdapter
from cleanrl_mappo.utils.signal_experiment_metrics import (
    bootstrap_mean_ci,
    classify_collision_geometry,
    collision_grid_coverage,
    constant_velocity_ttc,
    shannon_entropy,
)
from cleanrl_mappo.utils.scenario_curriculum import sample_curriculum_instance


def _load_script_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_signal_observation_is_exactly_six_dims_and_hides_remaining_time():
    adapter = MACADAdapter.__new__(MACADAdapter)
    adapter.config = MAPPOConfig(signal_observation_enabled=True)
    adapter.controlled_agents = ["car2", "car3"]
    adapter.critic_obs_dim = None
    measurement = {
        "traffic_light_state": "red",
        "traffic_light_remaining_s": 15.0,
        "stopline_info_valid": 1.0,
        "stopline_distance_m": 10.0,
        "crossed_stopline": 0.0,
    }

    actor_signal = adapter._signal_actor_obs_features(measurement, 1.0)
    critic_signal = adapter._signal_critic_obs_features(measurement, 1.0)
    assert actor_signal.shape == (6,)
    assert np.allclose(actor_signal, [1.0, 0.0, 0.0, 0.0, 0.2, 0.0])
    assert critic_signal.shape == (0,)
    invalid = adapter._signal_actor_obs_features({"stopline_info_valid": 0.0}, 1.0)
    assert np.allclose(invalid, [0.0, 0.0, 0.0, 1.0, 1.0, 0.0])

    actor_obs = {"car2": np.ones(3, dtype=np.float32), "car3": np.ones(3, dtype=np.float32)}
    states = {
        "car2": np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "car3": np.asarray([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }
    measurements = {"car2": measurement, "car3": measurement}
    critic_obs = adapter._build_critic_obs_dict(
        actor_obs,
        states,
        {"car2": 1.0, "car3": 1.0},
        measurements=measurements,
    )
    assert critic_obs["car2"].shape == (8,)


def test_legacy_defaults_do_not_enable_signal_or_curriculum_extensions():
    config = MAPPOConfig()
    assert config.env_id == "Town03I4C2_measure_continuous-v0"
    assert config.signal_observation_enabled is False
    assert config.signal_event_detection_enabled is False
    assert config.signal_rule_reward_enabled is False
    assert config.signal_red_crossing_penalty == pytest.approx(10.0)
    assert config.scenario_curriculum_level == 0
    assert config.scenario_position_jitter_m == pytest.approx(0.0)
    assert config.scenario_speed_jitter_mps == pytest.approx(0.0)
    assert config.scenario_signal_phase_jitter_s == pytest.approx(0.0)


def test_frozen_experiment_commands_use_legacy_critics_and_equal_budget():
    module = _load_script_module("signal_runner", "scripts/run_signal_curriculum_experiment.py")
    e2 = module.build_commands("E2")
    e3 = module.build_commands("E3")
    assert len(e2) == 1
    assert [command[command.index("--total-timesteps") + 1] for command in e3] == [
        "200000",
        "350000",
        "600000",
    ]
    assert e2[0][e2[0].index("--total-timesteps") + 1] == "600000"
    joined = " ".join(part for command in e3 for part in command).lower()
    assert "legacy_per_vehicle" in joined
    assert "--no-dynamics-conditioning-enabled" in joined
    assert "sprinter" not in joined and "audi" not in joined and "firetruck" not in joined
    assert "--signal-event-detection-enabled" in joined
    assert "--signal-rule-reward-enabled" in joined
    assert all(command[command.index("--scenario-signal-phase-jitter-s") + 1] == "0.0" for command in e3)
    assert e3[0][e3[0].index("--scenario-position-jitter-m") + 1] == "0.0"
    assert e3[1][e3[1].index("--scenario-speed-jitter-mps") + 1] == "0.0"
    for flag in (
        "--team-collision-to-ego-bonus",
        "--team-ego-offroad-bonus",
        "--team-ego-otherlane-bonus",
        "--team-internal-collision-penalty",
    ):
        for command in e3:
            assert command[command.index(flag) + 1] == "0.0"


def test_signal_experiment_metric_helpers_are_deterministic():
    assert shannon_entropy(["side", "side", "rear_end", "rear_end"]) == pytest.approx(math.log(2.0))
    assert bootstrap_mean_ci([0.0, 1.0, 1.0], seed=7) == bootstrap_mean_ci([0.0, 1.0, 1.0], seed=7)
    occupied, total, rate = collision_grid_coverage(
        [(0.1, 0.1), (1.1, 0.1), (1.2, 0.2)],
        cell_size_m=1.0,
        x_min=0.0,
        x_max=2.0,
        y_min=0.0,
        y_max=2.0,
    )
    assert (occupied, total, rate) == (2, 4, 0.5)
    assert classify_collision_geometry(
        {"x": 0.0, "y": 0.0, "yaw": 90.0},
        {"x": 0.0, "y": 0.0, "yaw": 0.0},
    ) == "side"
    ttc = constant_velocity_ttc(
        {"x": 0.0, "y": 0.0, "yaw": 0.0, "forward_speed": 10.0},
        {"x": 20.0, "y": 0.0, "yaw": 0.0, "forward_speed": 5.0},
    )
    assert ttc == pytest.approx(4.0)


def test_curriculum_sampling_is_reproducible_and_only_contains_controlled_npcs():
    kwargs = dict(
        level=2,
        seed=1,
        episode_index=17,
        controlled_actor_ids=["car2", "car3"],
        base_speeds_mps={"car2": 2.0, "car3": 3.0, "ego": 5.0},
        position_jitter_m=2.0,
        speed_jitter_mps=0.5,
        signal_phase_jitter_s=2.0,
    )
    first = sample_curriculum_instance(**kwargs)
    second = sample_curriculum_instance(**kwargs)
    assert first == second
    assert set(first["position_offsets_m"]) == {"car2", "car3"}
    assert set(first["speed_offsets_mps"]) == {"car2", "car3"}
    assert all(abs(value) <= 2.0 for value in first["position_offsets_m"].values())
    assert all(abs(value) <= 0.5 for value in first["speed_offsets_mps"].values())
    assert first["signal_phase_offset_s"] == pytest.approx(0.0)
    assert first["signal_initial_pattern_shift"] == 0


def test_red_crossing_is_once_per_episode_and_invalid_collision_is_cancelled():
    adapter = MACADAdapter.__new__(MACADAdapter)
    adapter.config = MAPPOConfig(
        signal_event_detection_enabled=True,
        signal_rule_reward_enabled=True,
        signal_red_crossing_penalty=10.0,
    )
    adapter.controlled_agents = ["car2"]
    adapter._episode_step = 4
    adapter._reset_signal_episode_state()
    info = {
        "stopline_info_valid": 1.0,
        "stopline_crossing_event": 1.0,
        "crossed_stopline": 1.0,
        "stopline_distance_m": -0.2,
        "traffic_light_state": "red",
        "forward_speed": 1.0,
        "collision_to_ego": 1.0,
        "reward_component_collision_to_ego": 100.0,
    }
    adapter._update_signal_events("car2", info)
    rewards = {"car2": 100.0}
    adapter._apply_signal_rule_reward(rewards, {"car2": info})
    assert info["red_crossing_event"] == 1.0
    assert info["invalid_red_collision_event"] == 1.0
    assert rewards["car2"] == pytest.approx(-10.0)
    second = dict(info, stopline_crossing_event=1.0, collision_to_ego=1.0)
    adapter._update_signal_events("car2", second)
    assert second["red_crossing_event"] == 0.0
    assert second["raw_collision_event"] == 0.0
