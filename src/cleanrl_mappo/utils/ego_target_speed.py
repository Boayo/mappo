"""Evaluation-only BehaviorAgent speed cap, matching AMACollision evaluation."""

import math


def validate_target_speed(value):
    if value is None:
        return None
    speed = float(value)
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError('Ego target speed must be finite and positive (m/s)')
    return speed


def configure_ego_target_speed(raw_env, ego_id, speed):
    """Apply after every reset; do not change spawn velocity or NPC controls."""
    speed = validate_target_speed(speed)
    if speed is None:
        return {}
    agent = getattr(raw_env, '_behavior_agents', {}).get(ego_id)
    behavior = getattr(agent, '_behavior', None)
    if behavior is None or not hasattr(behavior, 'max_speed'):
        raise RuntimeError('Ego target-speed override requires its BehaviorAgent')
    behavior.max_speed = speed * 3.6
    return {
        'ego_target_speed_requested_mps': speed,
        'ego_behavior_max_speed_kmh': float(behavior.max_speed),
    }
