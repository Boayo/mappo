"""Single-vehicle CARLA environment for shared waypoint PPO pretraining.

It intentionally ignores lanes, offroad state and traffic rules.  The only
task is following an explicit space-time reference with vehicle controls.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from cleanrl_mappo.core.shared_waypoint_ppo import build_shared_ppo_features
from .feasibility_scenarios import (
    FeasibilityScenario,
    TRAJECTORY_FAMILIES,
    build_reference_trajectory,
    load_scenario_bank,
)
from .offline_dataset import load_manifest_critic_dynamics
from .formal_asset_protocol import (
    FORMAL_CARLA_VERSION,
    sha256_file,
    validate_formal_dynamics_manifest,
)


DIFFICULTY_ORDER = ("nominal", "challenging", "boundary")


def curriculum_difficulty_weights(
    global_step: int, schedule_total_steps: int = 2_000_000
) -> Dict[str, float]:
    """Smooth three-stage curriculum used by the formal shared-PPO run.

    L0 (0-20%): nominal only.  L1 (20-60%) linearly introduces medium and
    boundary tasks.  L2 (60-100%) retains earlier tasks while increasing the
    boundary share, avoiding a discontinuous target-distribution switch.
    """
    total = max(int(schedule_total_steps), 1)
    progress = float(np.clip(float(global_step) / float(total), 0.0, 1.0))
    l0 = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    l1 = np.asarray([0.30, 0.50, 0.20], dtype=np.float64)
    l2 = np.asarray([0.20, 0.40, 0.40], dtype=np.float64)
    if progress <= 0.20:
        weights = l0
    elif progress <= 0.60:
        alpha = (progress - 0.20) / 0.40
        weights = (1.0 - alpha) * l0 + alpha * l1
    else:
        alpha = (progress - 0.60) / 0.40
        weights = (1.0 - alpha) * l1 + alpha * l2
    weights /= weights.sum()
    return {name: float(weights[index]) for index, name in enumerate(DIFFICULTY_ORDER)}


def curriculum_stage(global_step: int, schedule_total_steps: int = 2_000_000) -> str:
    progress = float(global_step) / float(max(int(schedule_total_steps), 1))
    if progress <= 0.20:
        return "L0"
    if progress <= 0.60:
        return "L1"
    return "L2"


def classify_training_step(
    *,
    distance_m: float,
    collision: bool,
    rollover: bool,
    stuck: bool,
    reference_finished: bool,
    truncated: bool,
) -> Dict[str, Any]:
    """Apply the physics-only terminal reward and completion semantics."""
    tracking_failure = float(distance_m) > 1.5
    catastrophe = bool(collision or rollover)
    terminal_failure = bool(catastrophe or tracking_failure or stuck)
    route_complete = bool(reference_finished and not terminal_failure)
    if collision:
        reason = "static_collision"
    elif rollover:
        reason = "rollover"
    elif tracking_failure:
        reason = "tracking_error"
    elif stuck:
        reason = "stuck"
    elif route_complete:
        reason = "route_complete"
    elif truncated:
        reason = "max_episode_steps"
    else:
        reason = "running"
    return {
        "reward": -1.5 if terminal_failure else 1.5 - float(distance_m),
        "done": bool(terminal_failure or reference_finished or truncated),
        "route_complete": route_complete,
        "tracking_failure": tracking_failure,
        "termination_reason": reason,
    }


def curriculum_cumulative_difficulty_steps(
    global_step: int, schedule_total_steps: int = 2_000_000
) -> Dict[str, float]:
    """Integrate the curriculum weights into target transition counts.

    Sampling episodes with the instantaneous weights severely under-exposes
    difficult tasks because their episodes terminate quickly.  These targets
    let the environment choose the largest transition deficit at every reset.
    """
    total = max(int(schedule_total_steps), 1)
    progress = float(np.clip(float(global_step) / float(total), 0.0, 1.0))
    l0 = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    l1 = np.asarray([0.30, 0.50, 0.20], dtype=np.float64)
    l2 = np.asarray([0.20, 0.40, 0.40], dtype=np.float64)
    cumulative = np.zeros(3, dtype=np.float64)
    if progress <= 0.20:
        cumulative = progress * l0
    else:
        cumulative = 0.20 * l0
        l1_progress = min(progress - 0.20, 0.40)
        if l1_progress > 0.0:
            alpha = l1_progress / 0.40
            current = (1.0 - alpha) * l0 + alpha * l1
            cumulative += l1_progress * (l0 + current) * 0.5
        if progress > 0.60:
            l2_progress = progress - 0.60
            alpha = l2_progress / 0.40
            current = (1.0 - alpha) * l1 + alpha * l2
            cumulative += l2_progress * (l1 + current) * 0.5
    targets = cumulative * float(total)
    return {
        name: float(targets[index]) for index, name in enumerate(DIFFICULTY_ORDER)
    }


class SharedWaypointCarlaEnv:
    physics_dt = 0.025
    action_repeat = 4

    def __init__(self, config: Dict[str, Any]) -> None:
        try:
            import carla
        except ImportError as exc:
            raise RuntimeError("CARLA PythonAPI is required for shared PPO training") from exc
        import json

        self.carla = carla
        self.rng = random.Random(int(config.get("seed", 1)))
        split_name = str(config.get("split", "train"))
        scenario_bank_path = Path(config["scenario_bank"]).expanduser().resolve()
        dynamics_manifest_path = Path(config["vehicle_dynamics_manifest"]).expanduser().resolve()
        split_manifest_path = Path(config["vehicle_split_manifest"]).expanduser().resolve()
        all_scenarios = load_scenario_bank(scenario_bank_path, require_complete_bank=True)
        self.scenarios_by_split = {
            name: [item for item in all_scenarios if item.split == name]
            for name in ("train", "validation", "test")
        }
        split_payload = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        if split_payload.get("route_bank_sha256") != sha256_file(scenario_bank_path):
            raise ValueError("shared-PPO split manifest route-bank hash mismatch")
        if split_payload.get("dynamics_manifest_sha256") != sha256_file(dynamics_manifest_path):
            raise ValueError("shared-PPO split manifest dynamics hash mismatch")
        dynamics_payload = json.loads(dynamics_manifest_path.read_text(encoding="utf-8"))
        validate_formal_dynamics_manifest(dynamics_payload)
        self.blueprints_by_split = {
            "train": list(split_payload.get("training", [])),
            "validation": list(split_payload.get("validation", [])),
            "test": list(split_payload.get("test_interpolation", []))
            + list(split_payload.get("test_extreme", [])),
        }
        expected_vehicle_counts = {"train": 8, "validation": 2, "test": 4}
        observed_vehicle_counts = {
            name: len(set(values)) for name, values in self.blueprints_by_split.items()
        }
        if observed_vehicle_counts != expected_vehicle_counts:
            raise ValueError(
                f"formal shared-PPO split must be 8/2/4, got {observed_vehicle_counts}"
            )
        self.active_split = "train"
        self.scenarios = []
        self.blueprints = []
        self.set_split(split_name)
        self.curriculum_global_step = 0
        self.curriculum_total_steps = int(config.get("curriculum_total_steps", 2_000_000))
        self.vehicle_decision_steps = {
            blueprint: 0 for blueprint in self.blueprints_by_split["train"]
        }
        self.difficulty_decision_steps = {
            difficulty: 0 for difficulty in DIFFICULTY_ORDER
        }
        self.family_difficulty_decision_steps = {
            (difficulty, family): 0
            for difficulty in DIFFICULTY_ORDER
            for family in TRAJECTORY_FAMILIES
        }
        self.vehicle_bucket_decision_steps = {
            (blueprint, difficulty, family): 0
            for blueprint in self.blueprints_by_split["train"]
            for difficulty in DIFFICULTY_ORDER
            for family in TRAJECTORY_FAMILIES
        }
        self.active_blueprint = ""
        self.active_scenario = None
        self.dynamics_manifest = str(dynamics_manifest_path)
        self.client = carla.Client(str(config.get("host", "localhost")), int(config.get("port", 2000)))
        self.client.set_timeout(60.0)
        server_version = str(self.client.get_server_version())
        if not server_version.startswith(FORMAL_CARLA_VERSION):
            raise RuntimeError(
                f"formal shared-PPO training requires CARLA {FORMAL_CARLA_VERSION}, got {server_version}"
            )
        self.world = self.client.get_world()
        if "Town03" not in str(self.world.get_map().name):
            self.world = self.client.load_world("Town03")
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.physics_dt
        settings.no_rendering_mode = bool(config.get("no_rendering", False))
        self.world.apply_settings(settings)
        self.world.tick()
        self.vehicle = None
        self.collision_sensor = None
        self.collisions: List[str] = []
        self.reference = np.zeros((0, 4), dtype=np.float32)
        self.reference_index = 0
        self.current_dynamics = np.zeros(6, dtype=np.float32)
        self.episode_steps = 0
        self.stuck_ticks = 0
        self.max_episode_steps = int(config.get("max_episode_steps", 1000))
        self._traffic_lights = []
        for light in self.world.get_actors().filter("traffic.traffic_light*"):
            self._traffic_lights.append((light, light.get_state()))
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)

    def set_split(self, split: str) -> None:
        split = str(split)
        if split not in self.scenarios_by_split or not self.scenarios_by_split[split]:
            raise ValueError("unknown or empty shared-PPO scenario split: {0}".format(split))
        if not self.blueprints_by_split.get(split):
            raise ValueError("shared-PPO vehicle split is empty: {0}".format(split))
        self.active_split = split
        self.scenarios = self.scenarios_by_split[split]
        self.blueprints = self.blueprints_by_split[split]

    def set_training_progress(self, global_step: int, schedule_total_steps: int) -> None:
        self.curriculum_global_step = max(int(global_step), 0)
        self.curriculum_total_steps = max(int(schedule_total_steps), 1)

    def _choose_blueprint(self, scenario: FeasibilityScenario | None = None) -> str:
        if self.active_split != "train":
            return self.rng.choice(self.blueprints)
        if scenario is not None and hasattr(self, "vehicle_bucket_decision_steps"):
            bucket_steps = {
                item: self.vehicle_bucket_decision_steps.get(
                    (item, scenario.difficulty, scenario.family), 0
                )
                for item in self.blueprints
            }
            minimum_bucket = min(bucket_steps.values())
            least_seen = [
                item for item in self.blueprints if bucket_steps[item] == minimum_bucket
            ]
            minimum_total = min(
                self.vehicle_decision_steps.get(item, 0) for item in least_seen
            )
            least_seen = [
                item for item in least_seen
                if self.vehicle_decision_steps.get(item, 0) == minimum_total
            ]
            return self.rng.choice(least_seen)
        # Balance decision steps, not only episode counts. Long or difficult
        # episodes therefore cannot dominate the shared PPO update stream.
        minimum = min(self.vehicle_decision_steps.get(item, 0) for item in self.blueprints)
        least_seen = [
            item for item in self.blueprints
            if self.vehicle_decision_steps.get(item, 0) == minimum
        ]
        return self.rng.choice(least_seen)

    def _choose_scenario(self) -> FeasibilityScenario:
        if self.active_split != "train":
            return self.rng.choice(self.scenarios)
        targets = curriculum_cumulative_difficulty_steps(
            self.curriculum_global_step, self.curriculum_total_steps
        )
        deficits = {
            name: targets[name] - float(self.difficulty_decision_steps.get(name, 0))
            for name in DIFFICULTY_ORDER
        }
        largest_deficit = max(deficits.values())
        if largest_deficit > 0.5:
            choices = [
                name for name in DIFFICULTY_ORDER
                if abs(deficits[name] - largest_deficit) <= 1e-9
            ]
            difficulty = self.rng.choice(choices)
        else:
            weights = curriculum_difficulty_weights(
                self.curriculum_global_step, self.curriculum_total_steps
            )
            difficulty = self.rng.choices(
                list(DIFFICULTY_ORDER),
                weights=[weights[name] for name in DIFFICULTY_ORDER],
                k=1,
            )[0]
        families = sorted({
            item.family for item in self.scenarios if item.difficulty == difficulty
        })
        if not families:
            raise ValueError("training scenario bank has no {0} routes".format(difficulty))
        minimum_family_steps = min(
            self.family_difficulty_decision_steps.get((difficulty, family), 0)
            for family in families
        )
        least_seen_families = [
            family for family in families
            if self.family_difficulty_decision_steps.get((difficulty, family), 0)
            == minimum_family_steps
        ]
        family = self.rng.choice(least_seen_families)
        pool = [
            item for item in self.scenarios
            if item.difficulty == difficulty and item.family == family
        ]
        if not pool:
            raise ValueError(
                "training scenario bank has no {0}/{1} routes".format(difficulty, family)
            )
        return self.rng.choice(pool)

    def _build_reference(self, scenario: FeasibilityScenario) -> np.ndarray:
        return build_reference_trajectory(scenario, physics_dt=self.physics_dt)

    def _destroy_episode(self) -> None:
        if self.collision_sensor is not None:
            self.collision_sensor.stop()
            self.collision_sensor.destroy()
            self.collision_sensor = None
        if self.vehicle is not None:
            self.vehicle.destroy()
            self.vehicle = None
        self.collisions = []

    def reset(self) -> np.ndarray:
        self._destroy_episode()
        scenario = self._choose_scenario()
        blueprint_name = self._choose_blueprint(scenario)
        self.active_scenario = scenario
        self.active_blueprint = blueprint_name
        self.reference = self._build_reference(scenario)
        _, physical = load_manifest_critic_dynamics(self.dynamics_manifest, blueprint_name)
        self.current_dynamics = np.asarray(
            [
                physical["wheelbase"],
                physical["delta_max"],
                physical["delta_dot_max"],
                physical["a_max"],
                physical["brake_max"],
                physical["speed_max"],
            ],
            dtype=np.float32,
        )
        start = self.reference[0]
        location_z = float(scenario.waypoints[0][2]) + 0.35
        transform = self.carla.Transform(
            self.carla.Location(x=float(start[0]), y=float(start[1]), z=location_z),
            self.carla.Rotation(yaw=math.degrees(float(start[2]))),
        )
        blueprint = self.world.get_blueprint_library().find(blueprint_name)
        self.vehicle = self.world.try_spawn_actor(blueprint, transform)
        if self.vehicle is None:
            raise RuntimeError("declared shared-PPO route spawn failed; template was not replaced")
        collision_bp = self.world.get_blueprint_library().find("sensor.other.collision")
        self.collision_sensor = self.world.spawn_actor(
            collision_bp,
            self.carla.Transform(self.carla.Location(z=1.0)),
            attach_to=self.vehicle,
        )
        self.collision_sensor.listen(lambda event: self.collisions.append(str(event.other_actor.type_id)))
        self.vehicle.apply_control(self.carla.VehicleControl(steer=0.0, throttle=0.0, brake=0.0))
        self.world.tick()
        self.reference_index = 0
        self.episode_steps = 0
        self.stuck_ticks = 0
        return self._observation()

    def _observation(self) -> np.ndarray:
        transform = self.vehicle.get_transform()
        velocity = self.vehicle.get_velocity()
        forward = transform.get_forward_vector()
        right = transform.get_right_vector()
        control = self.vehicle.get_control()
        pose = torch.tensor(
            [[[transform.location.x, transform.location.y, math.radians(transform.rotation.yaw), 0.0]]],
            dtype=torch.float32,
        )
        motion = torch.tensor(
            [[[
                velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z,
                velocity.x * right.x + velocity.y * right.y + velocity.z * right.z,
                float(control.gear),
                float(control.steer),
            ]]],
            dtype=torch.float32,
        )
        indices = np.minimum(
            np.arange(self.reference_index + 1, self.reference_index + 81),
            len(self.reference) - 1,
        )
        future = self.reference[indices]
        waypoints = torch.from_numpy(future[:, :3]).view(1, 1, 1, 80, 3)
        speeds = torch.from_numpy(future[:, 3]).view(1, 1, 1, 80)
        dynamics = torch.from_numpy(self.current_dynamics).view(1, 6)
        features = build_shared_ppo_features(pose, motion, waypoints, speeds, dynamics)
        return features[0, 0, 0].numpy()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).reshape(2)
        steer = float(np.clip(action[0], -1.0, 1.0))
        longitudinal = float(np.clip(action[1], -1.0, 1.0))
        control = self.carla.VehicleControl(
            steer=steer,
            throttle=max(longitudinal, 0.0),
            brake=max(-longitudinal, 0.0),
        )
        for _ in range(self.action_repeat):
            self.vehicle.apply_control(control)
            self.world.tick()
        self.reference_index = min(self.reference_index + self.action_repeat, len(self.reference) - 1)
        self.episode_steps += 1
        if self.active_split == "train" and self.active_blueprint:
            self.vehicle_decision_steps[self.active_blueprint] = (
                self.vehicle_decision_steps.get(self.active_blueprint, 0) + 1
            )
            difficulty = self.active_scenario.difficulty
            family = self.active_scenario.family
            self.difficulty_decision_steps[difficulty] = (
                self.difficulty_decision_steps.get(difficulty, 0) + 1
            )
            family_key = (difficulty, family)
            self.family_difficulty_decision_steps[family_key] = (
                self.family_difficulty_decision_steps.get(family_key, 0) + 1
            )
            vehicle_key = (self.active_blueprint, difficulty, family)
            self.vehicle_bucket_decision_steps[vehicle_key] = (
                self.vehicle_bucket_decision_steps.get(vehicle_key, 0) + 1
            )
        transform = self.vehicle.get_transform()
        reference = self.reference[self.reference_index]
        distance = math.hypot(transform.location.x - float(reference[0]), transform.location.y - float(reference[1]))
        velocity = self.vehicle.get_velocity()
        speed = math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
        if float(reference[3]) > 1.0 and speed < 0.1:
            self.stuck_ticks += self.action_repeat
        else:
            self.stuck_ticks = 0
        stuck = self.stuck_ticks >= int(round(0.5 / self.physics_dt))
        rollover = abs(float(transform.rotation.roll)) > 60.0 or abs(float(transform.rotation.pitch)) > 60.0
        reference_finished = self.reference_index >= len(self.reference) - 1
        truncated = self.episode_steps >= self.max_episode_steps
        outcome = classify_training_step(
            distance_m=distance,
            collision=bool(self.collisions),
            rollover=rollover,
            stuck=stuck,
            reference_finished=reference_finished,
            truncated=truncated,
        )
        info = {
            "tracking_error_m": distance,
            "static_collision": bool(self.collisions),
            "rollover": rollover,
            "stuck": stuck,
            "route_complete": bool(outcome["route_complete"]),
            "truncated": truncated,
            "termination_reason": str(outcome["termination_reason"]),
            "blueprint": self.active_blueprint,
            "route_template_id": self.active_scenario.route_template_id,
            "family": self.active_scenario.family,
            "difficulty": self.active_scenario.difficulty,
            "curriculum_stage": curriculum_stage(
                self.curriculum_global_step, self.curriculum_total_steps
            ),
            "curriculum_weights": curriculum_difficulty_weights(
                self.curriculum_global_step, self.curriculum_total_steps
            ),
            "curriculum_target_decision_steps": curriculum_cumulative_difficulty_steps(
                self.curriculum_global_step, self.curriculum_total_steps
            ),
            "difficulty_decision_steps": dict(self.difficulty_decision_steps),
        }
        return self._observation(), float(outcome["reward"]), bool(outcome["done"]), info

    def close(self) -> None:
        self._destroy_episode()
        for light, state in self._traffic_lights:
            if light.is_alive:
                light.set_state(state)
                light.freeze(False)
        self.world.apply_settings(self.original_settings)


def create_env(config: Dict[str, Any]) -> SharedWaypointCarlaEnv:
    return SharedWaypointCarlaEnv(config)
