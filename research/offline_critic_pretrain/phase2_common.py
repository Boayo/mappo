#!/usr/bin/env python3
"""Shared helpers for Phase 2 trajectory scoring and resampling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_NORMALIZATION = {
    "dx": 50.0,
    "dy": 50.0,
    "yaw": math.pi,
    "speed": 30.0,
}

AEB_ACTION = {
    "steer": 0.0,
    "brake": 1.0,
}

DEFAULT_ALL_BLOCK_PENALTY = -500.0

DEFAULT_VEHICLE_DYNAMICS: Dict[str, Dict[str, float]] = {
    "tesla": {
        "wheelbase": 2.88,
        "delta_max": 0.61,
        "delta_dot_max": 0.80,
        "a_max": 3.50,
        "brake_max": 8.00,
        "speed_max": 30.0,
        "target_gain": 0.90,
        "speed_gain": 0.90,
        "lookahead_base": 4.0,
        "lookahead_gain": 0.35,
    },
    "carlacola": {
        "wheelbase": 3.70,
        "delta_max": 0.48,
        "delta_dot_max": 0.55,
        "a_max": 2.20,
        "brake_max": 6.50,
        "speed_max": 20.0,
        "target_gain": 0.85,
        "speed_gain": 0.75,
        "lookahead_base": 5.0,
        "lookahead_gain": 0.45,
    },
    "firetruck": {
        "wheelbase": 4.50,
        "delta_max": 0.42,
        "delta_dot_max": 0.45,
        "a_max": 1.80,
        "brake_max": 5.50,
        "speed_max": 18.0,
        "target_gain": 0.80,
        "speed_gain": 0.65,
        "lookahead_base": 6.0,
        "lookahead_gain": 0.50,
    },
}


@dataclass
class VehicleState:
    x: float
    y: float
    yaw: float
    speed: float


@dataclass
class WaypointState:
    x: float
    y: float
    yaw: Optional[float] = None


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def heading_between(x0: float, y0: float, x1: float, y1: float, fallback: float) -> float:
    dx = x1 - x0
    dy = y1 - y0
    if abs(dx) < 1e-8 and abs(dy) < 1e-8:
        return fallback
    return math.atan2(dy, dx)


def project_world_to_ego_local(
    dx_world: float,
    dy_world: float,
    vehicle_yaw: float,
) -> np.ndarray:
    cos_y = math.cos(vehicle_yaw)
    sin_y = math.sin(vehicle_yaw)
    dx_local = dx_world * cos_y + dy_world * sin_y
    dy_local = -dx_world * sin_y + dy_world * cos_y
    return np.array([dx_local, dy_local], dtype=np.float32)


def normalize_local_observation(
    vehicle_state: VehicleState,
    target_state: VehicleState,
    normalization: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    norm = normalization or DEFAULT_NORMALIZATION
    dx_world = target_state.x - vehicle_state.x
    dy_world = target_state.y - vehicle_state.y
    dx_local, dy_local = project_world_to_ego_local(dx_world, dy_world, vehicle_state.yaw)
    yaw_error = wrap_angle(target_state.yaw - vehicle_state.yaw)
    nx = float(np.clip(dx_local / norm["dx"], -1.0, 1.0))
    ny = float(np.clip(dy_local / norm["dy"], -1.0, 1.0))
    nyaw = float(yaw_error / norm["yaw"])
    nspeed = float(np.clip(vehicle_state.speed / norm["speed"], 0.0, 1.0))
    return np.array([nx, ny, nyaw, nspeed], dtype=np.float32)


def _to_vehicle_state(raw: Dict[str, Any]) -> VehicleState:
    return VehicleState(
        x=float(raw["x"]),
        y=float(raw["y"]),
        yaw=float(raw["yaw"]),
        speed=float(raw.get("speed", 0.0)),
    )


def _to_waypoint_state(raw: Dict[str, Any]) -> WaypointState:
    yaw = raw.get("yaw")
    return WaypointState(
        x=float(raw["x"]),
        y=float(raw["y"]),
        yaw=None if yaw is None else float(yaw),
    )


def parse_candidate(candidate: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "vehicle_type": str(candidate["vehicle_type"]),
        "dt": float(candidate["dt"]),
        "initial_state": _to_vehicle_state(candidate["initial_state"]),
        "waypoints": [_to_waypoint_state(item) for item in candidate["waypoints"]],
        "label": candidate.get("label"),
    }


def get_vehicle_dynamics(vehicle_type: str, overrides: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    if vehicle_type not in DEFAULT_VEHICLE_DYNAMICS:
        raise ValueError(f"unsupported vehicle_type: {vehicle_type}")
    params = dict(DEFAULT_VEHICLE_DYNAMICS[vehicle_type])
    if overrides:
        params.update({key: float(value) for key, value in overrides.items()})
    return params


def _validate_target_horizon(waypoints: Sequence[WaypointState], target_len: Optional[int]) -> int:
    if not waypoints:
        raise ValueError("candidate waypoints cannot be empty")
    if target_len is None:
        return len(waypoints)
    if target_len <= 0:
        raise ValueError("target_len must be positive")
    return int(target_len)


def _choose_tracking_waypoint(
    state: VehicleState,
    waypoints: Sequence[WaypointState],
    last_index: int,
    lookahead_distance: float,
) -> Tuple[WaypointState, int]:
    best_index = last_index
    best_distance = float("inf")
    for idx in range(last_index, len(waypoints)):
        waypoint = waypoints[idx]
        distance = math.hypot(waypoint.x - state.x, waypoint.y - state.y)
        if distance < best_distance:
            best_distance = distance
            best_index = idx
        if distance >= lookahead_distance:
            best_index = idx
            break
    return waypoints[best_index], best_index


def _target_speed_for_waypoint(
    state: VehicleState,
    target_waypoint: WaypointState,
    next_waypoint: Optional[WaypointState],
    params: Dict[str, float],
) -> float:
    target_heading = heading_between(state.x, state.y, target_waypoint.x, target_waypoint.y, state.yaw)
    if next_waypoint is not None:
        next_heading = heading_between(
            target_waypoint.x,
            target_waypoint.y,
            next_waypoint.x,
            next_waypoint.y,
            target_heading,
        )
        curvature_hint = abs(wrap_angle(next_heading - target_heading))
    else:
        curvature_hint = abs(wrap_angle(target_heading - state.yaw))

    base_speed = params["speed_max"] * (1.0 - 0.65 * min(curvature_hint / math.pi, 1.0))
    return float(np.clip(base_speed, 0.0, params["speed_max"]))


def rollout_candidate_states(
    candidate: Dict[str, Any],
    target_len: Optional[int] = None,
    target_dt: Optional[float] = None,
    dynamics_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    parsed = parse_candidate(candidate)
    dt = float(target_dt if target_dt is not None else parsed["dt"])
    if dt <= 0.0:
        raise ValueError("dt must be positive")

    target_horizon = _validate_target_horizon(parsed["waypoints"], target_len)
    params = get_vehicle_dynamics(parsed["vehicle_type"], dynamics_overrides)
    current_state = parsed["initial_state"]
    current_delta = 0.0
    waypoint_index = 0

    rollout_states: List[VehicleState] = []
    target_states: List[VehicleState] = []
    observations: List[np.ndarray] = []

    for _ in range(target_horizon):
        lookahead_distance = params["lookahead_base"] + params["lookahead_gain"] * max(current_state.speed, 0.0)
        target_waypoint, waypoint_index = _choose_tracking_waypoint(
            current_state,
            parsed["waypoints"],
            last_index=waypoint_index,
            lookahead_distance=lookahead_distance,
        )
        next_waypoint = parsed["waypoints"][waypoint_index + 1] if waypoint_index + 1 < len(parsed["waypoints"]) else None

        dist_to_target = math.hypot(target_waypoint.x - current_state.x, target_waypoint.y - current_state.y)
        if waypoint_index == len(parsed["waypoints"]) - 1 and dist_to_target < 1.0:
            # Near the terminal waypoint, freeze the heading reference so the controller
            # does not spin around and "look backward" after a slight overshoot.
            target_heading = current_state.yaw
        else:
            target_heading = heading_between(
                current_state.x,
                current_state.y,
                target_waypoint.x,
                target_waypoint.y,
                current_state.yaw,
            )
        heading_error = wrap_angle(target_heading - current_state.yaw)
        desired_delta = float(np.clip(params["target_gain"] * heading_error, -params["delta_max"], params["delta_max"]))

        max_delta_step = params["delta_dot_max"] * dt
        delta_step = float(np.clip(desired_delta - current_delta, -max_delta_step, max_delta_step))
        current_delta = float(np.clip(current_delta + delta_step, -params["delta_max"], params["delta_max"]))

        target_speed = _target_speed_for_waypoint(current_state, target_waypoint, next_waypoint, params)
        speed_error = target_speed - current_state.speed
        if speed_error >= 0.0:
            accel = float(np.clip(params["speed_gain"] * speed_error, 0.0, params["a_max"]))
        else:
            accel = float(np.clip(params["speed_gain"] * speed_error, -params["brake_max"], 0.0))

        next_speed = float(np.clip(current_state.speed + accel * dt, 0.0, params["speed_max"]))
        yaw_rate = math.tan(current_delta) * current_state.speed / max(params["wheelbase"], 1e-6)
        next_yaw = wrap_angle(current_state.yaw + yaw_rate * dt)
        next_x = current_state.x + next_speed * math.cos(next_yaw) * dt
        next_y = current_state.y + next_speed * math.sin(next_yaw) * dt
        next_state = VehicleState(x=next_x, y=next_y, yaw=next_yaw, speed=next_speed)

        target_state = VehicleState(
            x=target_waypoint.x,
            y=target_waypoint.y,
            yaw=(
                float(target_waypoint.yaw)
                if target_waypoint.yaw is not None
                else (
                    heading_between(
                        target_waypoint.x,
                        target_waypoint.y,
                        next_waypoint.x,
                        next_waypoint.y,
                        target_heading,
                    )
                    if next_waypoint is not None
                    else target_heading
                )
            ),
            speed=target_speed,
        )

        observations.append(normalize_local_observation(current_state, target_state))
        rollout_states.append(next_state)
        target_states.append(target_state)
        current_state = next_state

    return {
        "vehicle_type": parsed["vehicle_type"],
        "dt": dt,
        "T_requested": target_horizon,
        "T_rollout": len(rollout_states),
        "observations": observations,
        "rollout_states": rollout_states,
        "target_states": target_states,
        "dynamics": params,
    }


class ExportedNumpyCritic:
    """Simple MLP runner for critics exported as NumPy arrays."""

    def __init__(self, weights_path: str, metadata_path: Optional[str] = None):
        payload = np.load(weights_path)
        if metadata_path is not None:
            self.metadata = load_json(metadata_path)
        else:
            self.metadata = {}
        self.activation = str(self.metadata.get("activation", "tanh")).lower()
        self.layers: List[Dict[str, np.ndarray]] = []
        layer_count = int(self.metadata.get("num_layers", 0))
        if layer_count <= 0:
            layer_count = len([key for key in payload.files if key.endswith("_weight")])
        for idx in range(layer_count):
            weight_key = f"layer_{idx}_weight"
            bias_key = f"layer_{idx}_bias"
            if weight_key not in payload or bias_key not in payload:
                raise KeyError(f"missing layer parameters for layer {idx}")
            self.layers.append(
                {
                    "weight": payload[weight_key].astype(np.float32),
                    "bias": payload[bias_key].astype(np.float32),
                }
            )

    def _apply_activation(self, value: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(value, 0.0)
        if self.activation == "tanh":
            return np.tanh(value)
        if self.activation == "elu":
            return np.where(value > 0.0, value, np.exp(value) - 1.0)
        raise ValueError(f"unsupported activation: {self.activation}")

    def score_observation(self, obs: np.ndarray) -> float:
        value = obs.astype(np.float32)
        for idx, layer in enumerate(self.layers):
            value = value @ layer["weight"] + layer["bias"]
            if idx + 1 < len(self.layers):
                value = self._apply_activation(value)
        return float(np.asarray(value).reshape(-1)[0])

    def score_batch(self, observations: Iterable[np.ndarray]) -> List[float]:
        return [self.score_observation(obs) for obs in observations]
