from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch

from .candidate_generator import CandidateBatch, VectorizedCandidateGenerator, wrap_angle_tensor
from .planner_refs import PlannerRefBatch, planner_ref_valid_mask
from .route_control import TARGET_SPEED_MAX_ACCEL_MPS2, target_speed_acceleration_command
from .vehicle_dynamics import resolve_vehicle_role_override

PLANNER_LOOKAHEAD_POINT_WEIGHT = 0.7
PLANNER_LOOKAHEAD_TANGENT_WEIGHT = 0.3


class RouteAwareCandidateGenerator(VectorizedCandidateGenerator):
    def __init__(
        self,
        agent_specs: Sequence,
        num_candidates: int,
        horizon: int,
        dt: float,
        steer_offset_span: float,
        speed_offset_span: float,
        base_target_speed: float,
        low_speed_threshold: float,
        min_lookahead_distance: float,
        max_lookahead_distance: float,
        mix_speed_start: float,
        mix_speed_full: float,
        mix_dist_start: float,
        mix_dist_full: float,
        los_guard_max: float,
        device: torch.device,
        *,
        planner_anchor_mix: float,
        planner_steer_mode: str = "blend",
        planner_residual_steer_span: float = 0.25,
        planner_launch_steer_limit: float = 1.0,
        planner_launch_steer_limit_speed: float = 2.0,
        base_target_speed_overrides: Optional[Mapping[str, float]] = None,
        selected_steer_feedforward_weight: float = 0.0,
        route_tracking_min_lookahead: float = 2.5,
        route_tracking_speed_lookahead_gain: float = 1.0,
        route_tracking_fallback_to_planner: bool = True,
        route_candidate_in_loop: bool = False,
        route_control_mode: str = "follower",
        speed_residual_span: float = 0.0,
        target_speed_min_mps: float = 0.0,
        target_speed_max_overrides: Optional[Mapping[str, float]] = None,
        target_speed_max_accel_mps2: Optional[float] = TARGET_SPEED_MAX_ACCEL_MPS2,
    ) -> None:
        super().__init__(
            agent_specs=agent_specs,
            num_candidates=num_candidates,
            horizon=horizon,
            dt=dt,
            steer_offset_span=steer_offset_span,
            speed_offset_span=speed_offset_span,
            base_target_speed=base_target_speed,
            low_speed_threshold=low_speed_threshold,
            min_lookahead_distance=min_lookahead_distance,
            max_lookahead_distance=max_lookahead_distance,
            mix_speed_start=mix_speed_start,
            mix_speed_full=mix_speed_full,
            mix_dist_start=mix_dist_start,
            mix_dist_full=mix_dist_full,
            los_guard_max=los_guard_max,
            device=device,
            base_target_speed_overrides=base_target_speed_overrides,
            selected_steer_feedforward_weight=selected_steer_feedforward_weight,
            route_tracking_min_lookahead=route_tracking_min_lookahead,
            route_tracking_speed_lookahead_gain=route_tracking_speed_lookahead_gain,
            route_tracking_fallback_to_planner=route_tracking_fallback_to_planner,
        )
        self.planner_anchor_mix = float(planner_anchor_mix)
        self.planner_steer_mode = str(planner_steer_mode).strip().lower()
        if self.planner_steer_mode not in {"blend", "residual"}:
            raise ValueError(
                f"planner_steer_mode must be one of ['blend', 'residual'], got {planner_steer_mode!r}"
            )
        if self.planner_steer_mode == "residual" and abs(self.planner_anchor_mix - 1.0) > 1e-6:
            raise ValueError(
                f"planner_anchor_mix must be 1.0 when planner_steer_mode='residual', got {self.planner_anchor_mix}"
            )
        self.planner_residual_steer_span = float(planner_residual_steer_span)
        if self.planner_residual_steer_span < 0.0:
            raise ValueError(
                f"planner_residual_steer_span must be non-negative, got {planner_residual_steer_span}"
            )
        self.planner_launch_steer_limit = float(planner_launch_steer_limit)
        if not 0.0 <= self.planner_launch_steer_limit <= 1.0:
            raise ValueError(
                f"planner_launch_steer_limit must be in [0, 1], got {planner_launch_steer_limit}"
            )
        self.planner_launch_steer_limit_speed = float(planner_launch_steer_limit_speed)
        if self.planner_launch_steer_limit_speed < 0.0:
            raise ValueError(
                f"planner_launch_steer_limit_speed must be non-negative, got {planner_launch_steer_limit_speed}"
            )
        self.route_candidate_in_loop = bool(route_candidate_in_loop)
        self.route_control_mode = str(route_control_mode).strip().lower()
        if self.route_control_mode not in {
            "follower",
            "steer_residual",
            "speed_steer_residual",
            "target_speed_route",
            "policy_direct_route",
            "full_policy",
        }:
            raise ValueError(f"Unsupported route_control_mode: {route_control_mode!r}")
        self.speed_residual_span = float(speed_residual_span)
        if self.speed_residual_span < 0.0:
            raise ValueError(f"speed_residual_span must be non-negative, got {speed_residual_span}")
        self.target_speed_min_mps = float(target_speed_min_mps)
        if self.target_speed_min_mps < 0.0:
            raise ValueError(f"target_speed_min_mps must be non-negative, got {target_speed_min_mps}")
        self.target_speed_max_accel_mps2 = (
            None
            if target_speed_max_accel_mps2 is None
            else float(target_speed_max_accel_mps2)
        )
        if self.target_speed_max_accel_mps2 is not None and self.target_speed_max_accel_mps2 <= 0.0:
            raise ValueError("target_speed_max_accel_mps2 must be positive when provided")
        target_speed_overrides = dict(target_speed_max_overrides or {})
        target_speed_maxes = []
        for spec in self.agent_specs:
            target_speed_max = resolve_vehicle_role_override(
                target_speed_overrides, spec, spec.speed_max
            )
            if target_speed_max <= self.target_speed_min_mps:
                raise ValueError(
                    f"target speed max for {spec.vehicle_type!r} must be > target_speed_min_mps, "
                    f"got {target_speed_max} <= {self.target_speed_min_mps}"
                )
            target_speed_maxes.append(target_speed_max)
        self.target_speed_mins = torch.full(
            (len(self.agent_specs),),
            self.target_speed_min_mps,
            dtype=torch.float32,
            device=device,
        )
        self.target_speed_maxes = torch.tensor(target_speed_maxes, dtype=torch.float32, device=device)
        self.last_anchor_debug: Optional[dict[str, object]] = None
        self._last_resolved_anchor_steer: Optional[torch.Tensor] = None
        self._last_anchor_valid_mask: Optional[torch.Tensor] = None

    def refresh_agent_specs(
        self,
        agent_specs: Sequence,
        base_target_speed_overrides: Optional[Mapping[str, float]] = None,
        target_speed_max_overrides: Optional[Mapping[str, float]] = None,
    ) -> None:
        super().refresh_agent_specs(agent_specs, base_target_speed_overrides)
        max_overrides = dict(target_speed_max_overrides or {})
        target_speed_maxes = [
            resolve_vehicle_role_override(max_overrides, spec, spec.speed_max)
            for spec in self.agent_specs
        ]
        if any(value <= self.target_speed_min_mps for value in target_speed_maxes):
            raise ValueError("all refreshed target speed maxima must exceed target_speed_min_mps")
        self.target_speed_mins = torch.full(
            (len(self.agent_specs),), self.target_speed_min_mps,
            dtype=torch.float32, device=self.device,
        )
        self.target_speed_maxes = torch.tensor(
            target_speed_maxes, dtype=torch.float32, device=self.device,
        )

    def reset_anchor_state(self, env_indices: Optional[Sequence[int]] = None) -> None:
        if self._last_resolved_anchor_steer is None or self._last_anchor_valid_mask is None:
            return
        if env_indices is None:
            self._last_resolved_anchor_steer.zero_()
            self._last_anchor_valid_mask.zero_()
            return
        if len(env_indices) == 0:
            return
        index = torch.as_tensor(list(env_indices), dtype=torch.long, device=self._last_resolved_anchor_steer.device)
        self._last_resolved_anchor_steer[index] = 0.0
        self._last_anchor_valid_mask[index] = False

    def _ensure_anchor_state(
        self,
        batch_size: int,
        num_agents: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        expected_shape = (batch_size, num_agents)
        if (
            self._last_resolved_anchor_steer is None
            or self._last_anchor_valid_mask is None
            or tuple(self._last_resolved_anchor_steer.shape) != expected_shape
            or self._last_resolved_anchor_steer.device != device
        ):
            self._last_resolved_anchor_steer = torch.zeros(expected_shape, dtype=dtype, device=device)
            self._last_anchor_valid_mask = torch.zeros(expected_shape, dtype=torch.bool, device=device)

    def _anchor_steer_limit(self, current_states: torch.Tensor) -> torch.Tensor:
        if self.planner_launch_steer_limit >= 1.0 or self.planner_launch_steer_limit_speed <= 0.0:
            return torch.ones(current_states.shape[:2], dtype=current_states.dtype, device=current_states.device)
        current_speed = torch.clamp(current_states[..., 3], min=0.0)
        launch_gate = torch.clamp(
            (self.planner_launch_steer_limit_speed - current_speed) / self.planner_launch_steer_limit_speed,
            min=0.0,
            max=1.0,
        )
        return 1.0 - launch_gate * (1.0 - self.planner_launch_steer_limit)

    def _bounded_target_speeds_from_actions(self, raw_forward: torch.Tensor) -> torch.Tensor:
        raw_forward = torch.clamp(raw_forward, min=-1.0, max=1.0)
        target_min = self.target_speed_mins.view(1, -1, 1).to(
            device=raw_forward.device,
            dtype=raw_forward.dtype,
        )
        target_max = self.target_speed_maxes.view(1, -1, 1).to(
            device=raw_forward.device,
            dtype=raw_forward.dtype,
        )
        if tuple(target_min.shape) != tuple(raw_forward.shape):
            target_min = target_min.expand_as(raw_forward)
            target_max = target_max.expand_as(raw_forward)
        return target_min + 0.5 * (raw_forward + 1.0) * (target_max - target_min)

    def _anchored_macro_steer(
        self,
        current_states: torch.Tensor,
        macro_steer: torch.Tensor,
        planner_refs: PlannerRefBatch | None,
    ) -> torch.Tensor:
        if planner_refs is None:
            self.last_anchor_debug = None
            return macro_steer
        valid_mask = planner_ref_valid_mask(planner_refs)
        macro_steer_squeezed = macro_steer.squeeze(-1)
        if valid_mask is None:
            valid_mask = torch.zeros_like(macro_steer_squeezed, dtype=torch.bool)

        current_xy = current_states[..., :2]
        current_yaw = current_states[..., 2]
        target_delta = planner_refs.target_xy - current_xy
        target_distance = torch.linalg.vector_norm(target_delta, dim=-1)
        lookahead_delta = planner_refs.lookahead_xy - current_xy
        lookahead_distance = torch.linalg.vector_norm(lookahead_delta, dim=-1)
        use_target_point = target_distance > 1e-3
        tracking_point_delta = torch.where(
            use_target_point.unsqueeze(-1),
            target_delta,
            lookahead_delta,
        )
        tracking_point_distance = torch.linalg.vector_norm(tracking_point_delta, dim=-1)
        tracking_point_yaw = torch.where(
            use_target_point,
            planner_refs.target_yaw,
            planner_refs.lookahead_yaw,
        )
        point_heading = torch.atan2(tracking_point_delta[..., 1], tracking_point_delta[..., 0])
        point_heading = torch.where(
            tracking_point_distance > 1e-3,
            point_heading,
            tracking_point_yaw,
        )
        point_error = wrap_angle_tensor(point_heading - current_yaw)
        yaw_error = wrap_angle_tensor(planner_refs.lookahead_yaw - current_yaw)
        # Track the local planner target before blending in the future tangent.
        # A far lookahead point can form a chord through roundabouts instead of
        # following the near route centerline that BehaviorAgent steers toward.
        heading_error = wrap_angle_tensor(
            PLANNER_LOOKAHEAD_POINT_WEIGHT * point_error
            + PLANNER_LOOKAHEAD_TANGENT_WEIGHT * yaw_error
        )

        delta_max = self.dynamics[:, 1].view(1, current_states.shape[1])
        target_gain = self.dynamics[:, 9].view(1, current_states.shape[1])
        desired_delta = torch.clamp(target_gain * heading_error, min=-delta_max, max=delta_max)
        planner_steer_norm = desired_delta / torch.clamp(delta_max, min=1e-6)
        anchor_steer_limit = self._anchor_steer_limit(current_states).to(dtype=planner_steer_norm.dtype)
        limited_planner_steer_norm = torch.clamp(
            planner_steer_norm,
            min=-anchor_steer_limit,
            max=anchor_steer_limit,
        )

        if self.planner_steer_mode == "residual":
            self._ensure_anchor_state(
                int(current_states.shape[0]),
                int(current_states.shape[1]),
                dtype=macro_steer_squeezed.dtype,
                device=macro_steer_squeezed.device,
            )
            assert self._last_resolved_anchor_steer is not None
            assert self._last_anchor_valid_mask is not None
            rl_residual_steer = macro_steer_squeezed * self.planner_residual_steer_span
            anchored_macro_steer = torch.clamp(
                limited_planner_steer_norm + rl_residual_steer,
                min=-1.0,
                max=1.0,
            )
            zero_fallback = torch.zeros_like(macro_steer_squeezed)
            fallback_steer = torch.where(
                self._last_anchor_valid_mask,
                self._last_resolved_anchor_steer,
                zero_fallback,
            )
            resolved = torch.where(valid_mask, anchored_macro_steer, fallback_steer)
            fallback_source = torch.where(
                valid_mask,
                torch.zeros_like(macro_steer_squeezed, dtype=torch.long),
                torch.where(
                    self._last_anchor_valid_mask,
                    torch.ones_like(macro_steer_squeezed, dtype=torch.long),
                    torch.full_like(macro_steer_squeezed, 2, dtype=torch.long),
                ),
            )
            self._last_resolved_anchor_steer = torch.where(
                valid_mask,
                resolved.detach(),
                self._last_resolved_anchor_steer,
            )
            self._last_anchor_valid_mask = self._last_anchor_valid_mask | valid_mask.detach()
        else:
            planner_base = self.planner_anchor_mix * limited_planner_steer_norm
            rl_residual_steer = (1.0 - self.planner_anchor_mix) * macro_steer_squeezed
            anchored_macro_steer = torch.clamp(
                planner_base + rl_residual_steer,
                min=-1.0,
                max=1.0,
            )
            resolved = torch.where(valid_mask, anchored_macro_steer, macro_steer_squeezed)
            fallback_source = torch.zeros_like(macro_steer_squeezed, dtype=torch.long)
        self.last_anchor_debug = {
            "planner_steer_mode": self.planner_steer_mode,
            "planner_point_heading": point_heading.detach(),
            "planner_point_error": point_error.detach(),
            "planner_yaw_error": yaw_error.detach(),
            "planner_heading_error": heading_error.detach(),
            "planner_target_distance": target_distance.detach(),
            "planner_lookahead_distance": lookahead_distance.detach(),
            "planner_tracking_point_distance": tracking_point_distance.detach(),
            "planner_tracking_point_source": use_target_point.to(dtype=torch.long).detach(),
            "planner_tracking_point_source_labels": "1=target,0=lookahead_fallback",
            "planner_heading_blend_weights": (
                f"point={PLANNER_LOOKAHEAD_POINT_WEIGHT:.2f},"
                f"tangent={PLANNER_LOOKAHEAD_TANGENT_WEIGHT:.2f}"
            ),
            "planner_steer_norm": planner_steer_norm.detach(),
            "limited_planner_steer_norm": limited_planner_steer_norm.detach(),
            "actor_macro_steer": macro_steer_squeezed.detach(),
            "rl_residual_steer": rl_residual_steer.detach(),
            "resolved_anchor_steer": resolved.detach(),
            "anchor_steer_limit": anchor_steer_limit.detach(),
            "planner_ref_valid_mask": valid_mask.detach(),
            "anchor_fallback_source": fallback_source.detach(),
            "anchor_fallback_source_labels": "0=planner,1=held_previous,2=zero_no_history",
        }
        return resolved.unsqueeze(-1)

    def generate(
        self,
        current_states: torch.Tensor,
        macro_actions: torch.Tensor,
        planner_refs: PlannerRefBatch | None = None,
        backend_actions: torch.Tensor | None = None,
    ) -> CandidateBatch:
        if planner_refs is None:
            if self.planner_steer_mode != "residual" and not self.route_candidate_in_loop:
                return super().generate(current_states, macro_actions)
            if self.planner_steer_mode == "residual":
                batch_size, num_agents, _ = current_states.shape
                planner_refs = PlannerRefBatch(
                    target_xy=torch.zeros((batch_size, num_agents, 2), dtype=current_states.dtype, device=current_states.device),
                    target_yaw=torch.zeros((batch_size, num_agents), dtype=current_states.dtype, device=current_states.device),
                    lookahead_xy=torch.zeros((batch_size, num_agents, 2), dtype=current_states.dtype, device=current_states.device),
                    lookahead_yaw=current_states[..., 2],
                    queue_len=torch.zeros((batch_size, num_agents), dtype=current_states.dtype, device=current_states.device),
                    road_option_id=torch.full((batch_size, num_agents), -1, dtype=torch.long, device=current_states.device),
                )

        batch_size, num_agents, _ = current_states.shape
        base = current_states.unsqueeze(2).expand(batch_size, num_agents, self.num_candidates, 4)
        wheelbase = self.dynamics[:, 0].view(1, num_agents, 1)
        delta_max = self.dynamics[:, 1].view(1, num_agents, 1)
        a_max = self.dynamics[:, 2].view(1, num_agents, 1)
        brake_max = self.dynamics[:, 3].view(1, num_agents, 1)
        speed_max = self.dynamics[:, 4].view(1, num_agents, 1)
        speed_gain = self.dynamics[:, 5].view(1, num_agents, 1)

        macro_forward = torch.clamp(macro_actions[..., 0], min=-1.0, max=1.0).unsqueeze(-1)
        macro_steer = torch.clamp(macro_actions[..., 1], min=-1.0, max=1.0).unsqueeze(-1)
        center_backend_actions = macro_actions if backend_actions is None else backend_actions
        center_backend_actions = torch.clamp(center_backend_actions, min=-1.0, max=1.0)
        center_raw_forward = center_backend_actions[..., 0].unsqueeze(-1)
        center_raw_steer = center_backend_actions[..., 1].unsqueeze(-1)
        route_residual_mode = self.route_control_mode in {
            "steer_residual",
            "speed_steer_residual",
            "target_speed_route",
            "policy_direct_route",
        }
        route_base_residual_mode = self.route_candidate_in_loop and self.route_control_mode in {
            "steer_residual",
            "speed_steer_residual",
            "target_speed_route",
        }
        anchor_input_steer = center_raw_steer if self.route_candidate_in_loop and route_residual_mode else macro_steer
        route_base_steers = None
        if route_base_residual_mode:
            route_base_steer = self._anchored_macro_steer(
                current_states,
                torch.zeros_like(anchor_input_steer),
                planner_refs,
            )
            anchored_center_steer = torch.clamp(
                route_base_steer + center_raw_steer * self.planner_residual_steer_span,
                min=-1.0,
                max=1.0,
            )
            route_base_steers = route_base_steer.squeeze(-1)
            anchor_steers = route_base_steers
        else:
            anchored_center_steer = self._anchored_macro_steer(current_states, anchor_input_steer, planner_refs)
            anchor_steers = anchored_center_steer.squeeze(-1)
        if self.planner_steer_mode == "residual":
            valid_mask = planner_ref_valid_mask(planner_refs)
            if valid_mask is None:
                valid_mask = torch.zeros((batch_size, num_agents), dtype=torch.bool, device=self.device)
        candidate_backend_actions = None
        candidate_target_speeds = None
        candidate_speed_residuals_mps = None
        if self.route_candidate_in_loop and route_residual_mode:
            raw_steer_offsets = self.steer_templates.view(1, 1, self.num_candidates)
            raw_candidate_steers = torch.clamp(center_raw_steer + raw_steer_offsets, min=-1.0, max=1.0)
            if route_base_residual_mode:
                steer_norm = torch.clamp(
                    route_base_steer + raw_candidate_steers * self.planner_residual_steer_span,
                    min=-1.0,
                    max=1.0,
                )
            else:
                raw_steer_delta = raw_candidate_steers - center_raw_steer
                steer_norm = torch.clamp(
                    anchored_center_steer + raw_steer_delta * self.planner_residual_steer_span,
                    min=-1.0,
                    max=1.0,
                )
            if self.route_control_mode in {"speed_steer_residual", "target_speed_route", "policy_direct_route"}:
                raw_forward_offsets = self.speed_templates.view(1, 1, self.num_candidates) * self.speed_offset_span
                raw_candidate_forwards = torch.clamp(center_raw_forward + raw_forward_offsets, min=-1.0, max=1.0)
                if self.route_control_mode == "policy_direct_route":
                    candidate_forward = raw_candidate_forwards
                else:
                    candidate_forward = raw_candidate_forwards
            else:
                raw_candidate_forwards = center_raw_forward.expand_as(raw_candidate_steers)
                candidate_forward = macro_forward.expand_as(raw_candidate_steers)
            candidate_backend_actions = torch.stack([raw_candidate_forwards, raw_candidate_steers], dim=-1)
            target_forward = candidate_forward
            apply_speed_templates = False
        else:
            steer_norm = torch.clamp(
                anchored_center_steer + self.steer_templates.view(1, 1, self.num_candidates),
                min=-1.0,
                max=1.0,
            )
            if self.route_control_mode in {"speed_steer_residual", "target_speed_route"}:
                raw_forward_offsets = self.speed_templates.view(1, 1, self.num_candidates) * self.speed_offset_span
                target_forward = torch.clamp(center_raw_forward + raw_forward_offsets, min=-1.0, max=1.0)
                apply_speed_templates = False
            else:
                target_forward = macro_forward
                apply_speed_templates = True

        current_x = base[..., 0]
        current_y = base[..., 1]
        current_yaw = base[..., 2]
        current_speed = base[..., 3]
        if self.route_control_mode == "policy_direct_route":
            target_speed = torch.maximum(
                torch.zeros_like(current_speed),
                torch.minimum(
                    current_speed + target_forward * speed_max * 0.25,
                    speed_max,
                ),
            )
            candidate_target_speeds = target_speed
        elif self.route_control_mode == "speed_steer_residual":
            route_base_target_speed = self.base_target_speeds.view(1, -1, 1).expand_as(current_speed)
            target_speed = torch.maximum(
                torch.zeros_like(current_speed),
                torch.minimum(
                    route_base_target_speed + target_forward * self.speed_residual_span,
                    speed_max,
                ),
            )
            candidate_target_speeds = target_speed
            candidate_speed_residuals_mps = target_speed - route_base_target_speed
        elif self.route_control_mode == "target_speed_route":
            target_speed = self._bounded_target_speeds_from_actions(target_forward)
            candidate_target_speeds = target_speed
            candidate_speed_residuals_mps = torch.zeros_like(target_speed)
        else:
            target_speed = self._candidate_target_speeds(
                current_speed,
                target_forward,
                speed_max,
                apply_speed_templates=apply_speed_templates,
            )
        desired_delta = steer_norm * delta_max

        waypoint_states = []
        state_seq = []
        for _ in range(self.horizon):
            speed_error = target_speed - current_speed
            if self.route_control_mode == "target_speed_route":
                accel = target_speed_acceleration_command(
                    speed_error,
                    speed_gain,
                    a_max,
                    brake_max,
                    positive_accel_cap_mps2=self.target_speed_max_accel_mps2,
                )
            else:
                positive_accel = torch.minimum(torch.clamp(speed_gain * speed_error, min=0.0), a_max)
                negative_accel = torch.maximum(torch.clamp(speed_gain * speed_error, max=0.0), -brake_max)
                accel = torch.where(speed_error >= 0.0, positive_accel, negative_accel)
            next_speed = torch.maximum(
                torch.zeros_like(current_speed),
                torch.minimum(current_speed + accel * self.dt, speed_max),
            )
            yaw_rate = torch.tan(desired_delta) * torch.clamp(current_speed, min=0.1) / torch.clamp(
                wheelbase,
                min=1e-6,
            )
            next_yaw = wrap_angle_tensor(current_yaw + yaw_rate * self.dt)
            next_x = current_x + next_speed * torch.cos(next_yaw) * self.dt
            next_y = current_y + next_speed * torch.sin(next_yaw) * self.dt
            waypoint_states.append(torch.stack([next_x, next_y, next_yaw], dim=-1))
            state_seq.append(torch.stack([next_x, next_y, next_yaw, next_speed], dim=-1))
            current_x, current_y, current_yaw, current_speed = next_x, next_y, next_yaw, next_speed

        candidate_waypoints = torch.stack(waypoint_states, dim=3)
        candidate_states = torch.stack(state_seq, dim=3)
        if candidate_target_speeds is None:
            candidate_target_speeds = target_speed
        candidate_obs4, target_indices = self._build_candidate_obs4(base, candidate_states, candidate_waypoints)
        valid_step_mask = torch.ones(candidate_obs4.shape[:-1], dtype=torch.bool, device=self.device)
        return CandidateBatch(
            candidate_states=candidate_states,
            candidate_waypoints=candidate_waypoints,
            candidate_obs4=candidate_obs4,
            valid_step_mask=valid_step_mask,
            target_indices=target_indices,
            candidate_steers=steer_norm,
            anchor_steers=anchor_steers,
            candidate_backend_actions=candidate_backend_actions,
            route_base_steers=route_base_steers,
            candidate_target_speeds=candidate_target_speeds,
            candidate_speed_residuals_mps=candidate_speed_residuals_mps,
        )
