from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from .vehicle_dynamics import resolve_vehicle_role_override


TARGET_SPEED_MAX_ACCEL_MPS2 = 2.5


def _resolve_positive_accel_limit(
    a_max: torch.Tensor,
    positive_accel_cap_mps2: Optional[float],
) -> torch.Tensor:
    """Resolve the positive acceleration limit used by target-speed control."""
    if positive_accel_cap_mps2 is None:
        return a_max
    return torch.minimum(
        a_max,
        torch.full_like(a_max, float(positive_accel_cap_mps2)),
    )


def target_speed_acceleration_command(
    speed_error: torch.Tensor,
    speed_gain: torch.Tensor,
    a_max: torch.Tensor,
    brake_max: torch.Tensor,
    positive_accel_cap_mps2: Optional[float] = TARGET_SPEED_MAX_ACCEL_MPS2,
) -> torch.Tensor:
    """Map target-speed error to the acceleration used by prediction and execution."""
    raw_accel = speed_gain * speed_error
    positive_limit = _resolve_positive_accel_limit(
        a_max, positive_accel_cap_mps2
    )
    positive_accel = torch.minimum(torch.clamp(raw_accel, min=0.0), positive_limit)
    negative_accel = torch.maximum(torch.clamp(raw_accel, max=0.0), -brake_max)
    return torch.where(speed_error >= 0.0, positive_accel, negative_accel)


def normalized_forward_from_acceleration(
    acceleration: torch.Tensor,
    a_max: torch.Tensor,
    brake_max: torch.Tensor,
) -> torch.Tensor:
    """Convert signed acceleration to the environment's throttle/brake action."""
    safe_a_max = torch.clamp(a_max, min=1e-6)
    safe_brake_max = torch.clamp(brake_max, min=1e-6)
    forward = torch.where(
        acceleration >= 0.0,
        acceleration / safe_a_max,
        acceleration / safe_brake_max,
    )
    return torch.clamp(forward, min=-1.0, max=1.0)


def target_speed_normalized_forward(
    config: Any,
    current_speed: torch.Tensor,
    target_speed: torch.Tensor,
) -> torch.Tensor:
    """Use per-vehicle dynamics to produce target-speed route execution control."""
    return target_speed_control_diagnostics(
        config,
        current_speed,
        target_speed,
    )["final_forward"]


def target_speed_control_diagnostics(
    config: Any,
    current_speed: torch.Tensor,
    target_speed: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Return target-speed controller intermediates without changing its base law."""
    specs = list(config.agent_specs())
    if current_speed.shape[-1] != len(specs):
        raise ValueError(
            "target-speed control agent dimension does not match config.agent_specs(): "
            f"{current_speed.shape[-1]} != {len(specs)}"
        )

    tensor_kwargs = {
        "dtype": current_speed.dtype,
        "device": current_speed.device,
    }
    speed_gain = torch.tensor(
        [float(spec.speed_gain) for spec in specs],
        **tensor_kwargs,
    ).view(1, -1)
    a_max = torch.tensor(
        [float(spec.a_max) for spec in specs],
        **tensor_kwargs,
    ).view(1, -1)
    brake_max = torch.tensor(
        [float(spec.brake_max) for spec in specs],
        **tensor_kwargs,
    ).view(1, -1)
    positive_accel_cap_mps2 = getattr(
        config,
        "target_speed_max_accel_mps2",
        TARGET_SPEED_MAX_ACCEL_MPS2,
    )
    positive_limit = _resolve_positive_accel_limit(
        a_max, positive_accel_cap_mps2
    )
    acceleration = target_speed_acceleration_command(
        target_speed - current_speed,
        speed_gain,
        a_max,
        brake_max,
        positive_accel_cap_mps2=positive_accel_cap_mps2,
    )
    raw_forward = normalized_forward_from_acceleration(acceleration, a_max, brake_max)
    launch_throttle_min = torch.tensor(
        [float(spec.launch_throttle_min) for spec in specs],
        **tensor_kwargs,
    ).view(1, -1)
    launch_throttle_min = torch.clamp(launch_throttle_min, min=0.0, max=1.0)
    if bool(getattr(config, "target_speed_launch_compensation_enabled", False)):
        launch_active = (
            (current_speed < float(getattr(config, "low_speed_threshold", 0.0)))
            & (target_speed > current_speed)
        )
    else:
        launch_active = torch.zeros_like(current_speed, dtype=torch.bool)
    final_forward = torch.where(
        launch_active,
        torch.maximum(raw_forward, launch_throttle_min),
        raw_forward,
    )
    return {
        "current_speed_mps": current_speed,
        "target_speed_mps": target_speed,
        "target_speed_error_mps": target_speed - current_speed,
        "acceleration_command_mps2": acceleration,
        "speed_gain": speed_gain,
        "vehicle_a_max_mps2": a_max,
        "configured_positive_accel_cap_mps2": (
            torch.full_like(a_max, float(positive_accel_cap_mps2))
            if positive_accel_cap_mps2 is not None
            else torch.full_like(a_max, float("nan"))
        ),
        "effective_positive_accel_limit_mps2": positive_limit,
        "target_speed_acceleration_command_mps2": acceleration,
        "raw_forward": raw_forward,
        "launch_throttle_min": launch_throttle_min.expand_as(raw_forward),
        "launch_compensation_active": launch_active.to(dtype=raw_forward.dtype),
        "final_forward": final_forward,
    }


@dataclass
class RouteControlSelection:
    env_controls: torch.Tensor
    selected_candidate_controls: Optional[torch.Tensor]
    selected_backend_actions: torch.Tensor
    execution_debug: Optional[Dict[str, torch.Tensor]] = None


def _uses_route_follower_forward(config: Any) -> bool:
    return config.route_control_mode in {
        "follower",
        "steer_residual",
        "speed_steer_residual",
        "target_speed_route",
    }


def _uses_backend_route_follower(config: Any) -> bool:
    return config.route_control_mode in {
        "follower",
        "steer_residual",
        "speed_steer_residual",
        "target_speed_route",
        "policy_direct_route",
    }


def _uses_route_only_execution(config: Any) -> bool:
    return (
        _uses_backend_route_follower(config)
        and config.route_follower_execution_mode == "route_only"
    )


def _uses_route_only_stage1_residual(config: Any) -> bool:
    return (
        _uses_route_only_execution(config)
        and config.route_control_mode == "steer_residual"
        and config.route_candidate_in_loop
    )


def _target_speed_bounds(
    config: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_overrides = config.target_speed_max_overrides()
    specs = config.agent_specs()
    mins = [float(config.target_speed_min_mps) for _ in specs]
    maxes = [
        resolve_vehicle_role_override(max_overrides, spec, spec.speed_max)
        for spec in specs
    ]
    return (
        torch.tensor(mins, dtype=dtype, device=device).view(1, -1),
        torch.tensor(maxes, dtype=dtype, device=device).view(1, -1),
    )


def _target_speed_from_actions(
    config: Any,
    speed_actions: torch.Tensor,
) -> torch.Tensor:
    target_min, target_max = _target_speed_bounds(
        config,
        speed_actions.device,
        speed_actions.dtype,
    )
    target_min = target_min.expand_as(speed_actions)
    target_max = target_max.expand_as(speed_actions)
    bounded_action = torch.clamp(speed_actions, min=-1.0, max=1.0)
    return target_min + 0.5 * (bounded_action + 1.0) * (
        target_max - target_min
    )


def _apply_aeb_fallback(
    selected_controls: torch.Tensor,
    all_blocked: torch.Tensor,
) -> torch.Tensor:
    aeb = torch.zeros_like(selected_controls)
    aeb[..., 0] = -1.0
    return torch.where(all_blocked.unsqueeze(-1), aeb, selected_controls)


def gather_selected_candidate_backend_actions(
    candidate_batch: Any,
    selected_candidate_idx: torch.Tensor,
    fallback_actions: torch.Tensor,
) -> torch.Tensor:
    candidate_backend_actions = getattr(
        candidate_batch,
        "candidate_backend_actions",
        None,
    )
    if candidate_backend_actions is None:
        return fallback_actions
    gather_index = selected_candidate_idx.to(
        device=candidate_backend_actions.device,
        dtype=torch.long,
    ).unsqueeze(-1).unsqueeze(-1)
    gather_index = gather_index.expand(
        *selected_candidate_idx.shape,
        1,
        candidate_backend_actions.shape[-1],
    )
    return torch.gather(
        candidate_backend_actions,
        dim=2,
        index=gather_index,
    ).squeeze(2)


def gather_selected_candidate_scalar(
    candidate_values: Optional[torch.Tensor],
    selected_candidate_idx: torch.Tensor,
    fallback_values: torch.Tensor,
) -> torch.Tensor:
    if candidate_values is None:
        return fallback_values
    gather_index = selected_candidate_idx.to(
        device=candidate_values.device,
        dtype=torch.long,
    ).unsqueeze(-1)
    selected_values = torch.gather(
        candidate_values,
        dim=-1,
        index=gather_index,
    ).squeeze(-1)
    return selected_values.to(
        device=fallback_values.device,
        dtype=fallback_values.dtype,
    )


def compose_route_only_stage1_controls(
    config: Any,
    candidate_batch: Any,
    selected_candidate_idx: torch.Tensor,
    *,
    effective_actions: torch.Tensor,
    center_backend_actions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    selected_raw_actions = gather_selected_candidate_backend_actions(
        candidate_batch,
        selected_candidate_idx,
        center_backend_actions,
    )
    base_steer = getattr(candidate_batch, "route_base_steers", None)
    if base_steer is None:
        base_steer = getattr(candidate_batch, "anchor_steers", None)
    if base_steer is None:
        base_steer = torch.zeros_like(effective_actions[..., 1])
    base_forward = torch.clamp(
        effective_actions[..., 0],
        min=-1.0,
        max=1.0,
    )
    selected_residual_forward = torch.clamp(
        selected_raw_actions[..., 0],
        min=-1.0,
        max=1.0,
    )
    selected_residual_steer = torch.clamp(
        selected_raw_actions[..., 1],
        min=-1.0,
        max=1.0,
    )
    final_steer = torch.clamp(
        base_steer
        + selected_residual_steer * float(config.rl_steer_residual_span),
        min=-1.0,
        max=1.0,
    )
    final_forward = base_forward
    final_controls = torch.stack([final_forward, final_steer], dim=-1)
    execution_debug = {
        "base_steer": base_steer,
        "selected_residual_steer": selected_residual_steer,
        "final_steer": final_steer,
        "base_forward": base_forward,
        "selected_residual_forward": selected_residual_forward,
        "final_forward": final_forward,
        "abs_final_minus_base_steer": torch.abs(
            final_steer - base_steer
        ),
    }
    return final_controls, selected_raw_actions, execution_debug


def select_routeaware_controls(
    config: Any,
    generator: Any,
    state_tensor: torch.Tensor,
    candidate_batch: Any,
    routing: Any,
    *,
    effective_actions: torch.Tensor,
    center_backend_actions: torch.Tensor,
    planner_refs: Any = None,
) -> RouteControlSelection:
    """Canonical route-aware candidate execution used online and in validation."""
    if not getattr(config, 'candidate_generation_enabled', True):
        return RouteControlSelection(
            env_controls=candidate_batch.direct_controls,
            selected_candidate_controls=None,
            selected_backend_actions=center_backend_actions,
        )
    if _uses_route_only_stage1_residual(config):
        (
            env_controls,
            selected_backend_actions,
            execution_debug,
        ) = compose_route_only_stage1_controls(
            config,
            candidate_batch,
            routing.selected_candidate_idx,
            effective_actions=effective_actions,
            center_backend_actions=center_backend_actions,
        )
        return RouteControlSelection(
            env_controls=env_controls,
            selected_candidate_controls=None,
            selected_backend_actions=selected_backend_actions,
            execution_debug=execution_debug,
        )

    forward_override = None
    if config.route_control_mode == "target_speed_route":
        selected_backend_for_target = (
            gather_selected_candidate_backend_actions(
                candidate_batch,
                routing.selected_candidate_idx,
                center_backend_actions,
            )
            if config.route_candidate_in_loop
            else center_backend_actions
        )
        fallback_target_speed = _target_speed_from_actions(
            config,
            selected_backend_for_target[..., 0],
        )
        selected_target_speed = gather_selected_candidate_scalar(
            getattr(candidate_batch, "candidate_target_speeds", None),
            routing.selected_candidate_idx,
            fallback_target_speed,
        )
        current_speed = torch.clamp(state_tensor[..., 3], min=0.0)
        forward_override = target_speed_normalized_forward(
            config,
            current_speed,
            selected_target_speed,
        )
    elif (
        _uses_route_follower_forward(config)
        and not _uses_route_only_execution(config)
    ):
        forward_override = effective_actions[..., 0]

    selected_candidate_controls = generator.selected_controls(
        state_tensor,
        candidate_batch.candidate_waypoints,
        routing.selected_candidate_idx,
        getattr(candidate_batch, "candidate_steers", None),
        planner_refs=planner_refs,
        forward_override=forward_override,
    )
    env_controls = selected_candidate_controls
    selected_backend_actions = center_backend_actions
    if _uses_route_only_execution(config):
        if config.route_control_mode == "target_speed_route":
            selected_backend_actions = (
                gather_selected_candidate_backend_actions(
                    candidate_batch,
                    routing.selected_candidate_idx,
                    center_backend_actions,
                )
                if config.route_candidate_in_loop
                else center_backend_actions
            )
            env_controls = selected_candidate_controls
        else:
            selected_backend_actions = selected_candidate_controls
    elif _uses_backend_route_follower(config):
        if config.route_candidate_in_loop:
            selected_backend_actions = (
                gather_selected_candidate_backend_actions(
                    candidate_batch,
                    routing.selected_candidate_idx,
                    center_backend_actions,
                )
            )
            env_controls = selected_backend_actions
        else:
            env_controls = center_backend_actions
    else:
        fallback_mask = routing.all_blocked
        center_fallback = getattr(routing, "center_fallback", None)
        if center_fallback is not None:
            fallback_mask = fallback_mask & ~center_fallback.to(
                device=fallback_mask.device,
                dtype=torch.bool,
            )
        env_controls = _apply_aeb_fallback(
            selected_candidate_controls,
            fallback_mask,
        )
    return RouteControlSelection(
        env_controls=env_controls,
        selected_candidate_controls=selected_candidate_controls,
        selected_backend_actions=selected_backend_actions,
    )
