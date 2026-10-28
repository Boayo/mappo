"""Evaluation-only spawn-speed overrides, independent of CARLA imports."""

import math


def validate_initial_speed(value):
    if value is None:
        return None
    speed = float(value)
    if not math.isfinite(speed) or speed < 0.0:
        raise ValueError("Ego initial speed must be finite and non-negative (m/s)")
    return speed


def configure_ego_initial_speed(raw_env, ego_id, speed):
    """Use the existing spawn-velocity path; never change the speed controller."""
    speed = validate_initial_speed(speed)
    if speed is None:
        return
    configs = getattr(raw_env, "_actor_configs", None)
    if not isinstance(configs, dict) or ego_id not in configs:
        raise RuntimeError("Ego initial speed override requires the Ego actor configuration")
    config = configs[ego_id]
    if not str(config.get("type", "")).startswith("vehicle"):
        raise RuntimeError("Ego initial speed override requires a vehicle")
    # Curriculum reset otherwise restores its cached pre-override base speed.
    config["initial_speed_mps"] = speed
    config["curriculum_base_initial_speed_mps"] = speed


def initial_speed_record(raw_env, ego_id, requested):
    """Measure speed after reset/sensor warm-up, before the first decision."""
    if requested is None:
        return {}
    actor = raw_env._actors[ego_id]
    velocity = actor.get_velocity()
    forward = actor.get_transform().get_forward_vector()
    actual = math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
    actual_forward = velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z
    behavior_agent = getattr(raw_env, "_behavior_agents", {}).get(ego_id)
    behavior = getattr(behavior_agent, "_behavior", None)
    return {
        "ego_initial_speed_requested_mps": float(requested),
        "ego_initial_speed_observed_mps": float(actual),
        "ego_initial_forward_speed_observed_mps": float(actual_forward),
        "ego_behavior_max_speed_kmh": getattr(behavior, "max_speed", None),
    }
