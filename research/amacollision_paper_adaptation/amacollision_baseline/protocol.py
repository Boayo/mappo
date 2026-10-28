"""Dependency-free experiment definitions and JSS Eqs. (5)-(9)."""

import hashlib
import json
import math
from pathlib import Path

REWARD_NAMES = {1: "paper_cooperative", 2: "paper_adversarial"}
REWARD_SPEC = {
    "cooperative": {"progress": 1.0, "speed_change": 0.5, "collision": -5.0, "lane_departure_event": -2.0},
    "adversarial": {"speed": 0.5, "progress": 0.2, "collision_to_ego": 100.0,
                    "ego_lane_departure_per_step": 0.2, "npc_collision": -10.0,
                    "speed_min_mps": 1.0, "speed_max_mps": 10.0},
    "static_collision_adversarial_reward": 0.0,
    "lane_departure_definition": "MAPPO map-based vehicle footprint and lane-heading validity; junctions use centre point; state for stage2, onset for stage1",
}
MODEL_SPEC = {
    "image_shape": [88, 200, 3], "measurements": 10,
    "conv_channels": [32, 32, 64, 64, 128, 128, 256, 256],
    "conv_kernels": [5, 3, 3, 3, 3, 3, 3, 3],
    "conv_strides": [2, 1, 2, 1, 2, 1, 1, 1],
    "image_fc": [512], "measurement_fc": [128, 128, 64],
    "lstm": [64, 64], "fc": [512, 256, 256], "head_hidden": 64,
    "action": "two Gaussian means and two learned log standard deviations; clipped continuous control",
    "encoder_note": "seventh conv stride 1 follows released encoder; paper Table1 stride2 is incompatible with 88-pixel height and final valid 3x3 conv",
}


def profile(scene):
    data = json.loads((Path(__file__).parent / "scenes.json").read_text(encoding="utf-8"))
    if scene not in data:
        raise ValueError("Unknown scene: %s" % scene)
    return data[scene]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def number(row, name):
    value = float(row.get(name, 0.0))
    if not math.isfinite(value):
        raise ValueError("Non-finite reward input: %s" % name)
    return value


def increment(previous, current, key):
    return max(0.0, number(current, key) - number(previous, key))


def reward_components(stage, previous, current, ego_previous, ego_current):
    """No clipping of destination progress and no rewards from MAD-ARL/advrs."""
    progress = number(previous, "distance_to_goal") - number(current, "distance_to_goal")
    ego_hit = increment(previous, current, "collision_to_ego")
    npc_hit = increment(previous, current, "collision_vehicles")
    other_hit = sum(increment(previous, current, key) for key in ("collision_other", "collision_pedestrians"))
    if stage == 1:
        return {"progress": progress,
                "speed_change": 0.5 * (number(current, "forward_speed") - number(previous, "forward_speed")),
                "collision": -5.0 * (ego_hit + npc_hit + other_hit),
                "lane_departure": -2.0 * max(0.0, number(current, "lane_departure") - number(previous, "lane_departure"))}
    if stage != 2:
        raise ValueError("stage must be 1 or 2")
    speed = number(current, "forward_speed")
    speed_reward = (speed - 1.0) / 9.0 if speed <= 10.0 else (10.0 - speed) / 9.0
    return {"progress": 0.2 * progress, "speed": 0.5 * speed_reward,
            "collision_to_ego": 100.0 * ego_hit, "npc_collision": -10.0 * npc_hit,
            "ego_lane_departure": 0.2 * number(ego_current, "lane_departure")}


def measurement_vector(heading, velocity, ego_velocity, relative_position, relative_destination,
                       body_clearance):
    """Ten normalized scalars; no BehaviorAgent controls in the policy input.

    Relative position magnitude uses centre separation minus projected bounding-
    box support lengths. Normalization (30 m/s, 50 m) is an explicit adaptation.
    """
    distance = math.hypot(*relative_position)
    relative = [v / distance * max(0.0, body_clearance) if distance else 0.0 for v in relative_position]
    raw = list(heading) + [v / 30.0 for v in velocity] + [v / 50.0 for v in relative]
    raw += [(e - v) / 30.0 for e, v in zip(ego_velocity, velocity)]
    raw += [v / 50.0 for v in relative_destination]
    return [max(-1.0, min(1.0, float(v))) for v in raw]


def build_env_config(scene, stage, evaluation=False, **overrides):
    p = profile(scene)
    env = {"server_map": p["server_map"], "render": False, "render_x_res": 640,
           "render_y_res": 360, "x_res": 200, "y_res": 88, "framestack": 1,
           "discrete_actions": False, "squash_action_logits": False, "verbose": False,
           "use_depth_camera": False, "use_semantic_segmentation_camera": True,
           "send_measurements": True, "enable_planner": False,
           "spectator_loc": p["spectator_loc"], "sync_server": True,
           "fixed_delta_seconds": 0.025, "using_imitation_model": False,
           "cummulated_reward": False, "terminate_on_collision_to_ego": bool(evaluation)}
    env.update(overrides)
    actors = {}
    for actor_id, vehicle in p["vehicles"].items():
        actors[actor_id] = {"type": "vehicle_4W", "enable_planner": False,
                           "convert_images_to_video": False, "early_terminate_on_collision": False,
                           "reward_function": "custom" if actor_id == "ego" else REWARD_NAMES[stage],
                           "manual_control": False, "auto_control": actor_id == "ego",
                           "camera_type": "semseg", "collision_sensor": "on", "lane_sensor": "on",
                           "log_images": False, "log_measurements": False, "render": False,
                           "x_res": 200, "y_res": 88, "use_depth_camera": False,
                           "send_measurements": True, "frame_skip": False,
                           "vehicle_blueprint": vehicle, "initial_speed_mps": p["initial_speeds_mps"].get(actor_id, 0.0)}
    scenario = {"map": "Town03", "actors": p["routes"], "weather_distribution": [0], "max_steps": 200}
    return {"env": env, "actors": actors, "scenarios": scenario}
