from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import torch

from research.offline_critic_pretrain.phase2_common import DEFAULT_NORMALIZATION

from .planner_refs import PlannerRefBatch, planner_ref_valid_mask
from .vehicle_dynamics import resolve_vehicle_role_override


@dataclass
class CandidateBatch:
    candidate_states: torch.Tensor
    candidate_waypoints: torch.Tensor
    candidate_obs4: torch.Tensor
    valid_step_mask: torch.Tensor
    target_indices: Optional[torch.Tensor] = None
    candidate_steers: Optional[torch.Tensor] = None
    anchor_steers: Optional[torch.Tensor] = None
    candidate_backend_actions: Optional[torch.Tensor] = None
    route_base_steers: Optional[torch.Tensor] = None
    candidate_target_speeds: Optional[torch.Tensor] = None
    candidate_speed_residuals_mps: Optional[torch.Tensor] = None


def wrap_angle_tensor(angle: torch.Tensor) -> torch.Tensor:
    two_pi = 2.0 * torch.pi
    return torch.remainder(angle + torch.pi, two_pi) - torch.pi


def candidate_forward_distance(current_states: torch.Tensor, candidate_waypoints: torch.Tensor) -> torch.Tensor:
    current_x = current_states[..., 0].unsqueeze(-1)
    current_y = current_states[..., 1].unsqueeze(-1)
    current_yaw = current_states[..., 2].unsqueeze(-1)
    end_wp = candidate_waypoints[..., -1, :2]
    dx = end_wp[..., 0] - current_x
    dy = end_wp[..., 1] - current_y
    return dx * torch.cos(current_yaw) + dy * torch.sin(current_yaw)


class VectorizedCandidateGenerator:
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
        base_target_speed_overrides: Optional[Mapping[str, float]] = None,
        selected_steer_feedforward_weight: float = 0.0,
        route_tracking_min_lookahead: float = 2.5,
        route_tracking_speed_lookahead_gain: float = 1.0,
        route_tracking_fallback_to_planner: bool = True,
    ) -> None:
        self.agent_specs = list(agent_specs)
        self.num_candidates = int(num_candidates)
        self.horizon = int(horizon)
        self.dt = float(dt)
        self.base_target_speed = float(base_target_speed)
        self.low_speed_threshold = float(low_speed_threshold)
        self.min_lookahead_distance = float(min_lookahead_distance)
        self.max_lookahead_distance = float(max_lookahead_distance)
        self.mix_speed_start = float(mix_speed_start)
        self.mix_speed_full = float(mix_speed_full)
        self.mix_dist_start = float(mix_dist_start)
        self.mix_dist_full = float(mix_dist_full)
        self.los_guard_max = float(los_guard_max)
        self.speed_offset_span = float(speed_offset_span)
        self.selected_steer_feedforward_weight = float(selected_steer_feedforward_weight)
        if not 0.0 <= self.selected_steer_feedforward_weight <= 1.0:
            raise ValueError(
                f"selected_steer_feedforward_weight must be in [0, 1], got {selected_steer_feedforward_weight}"
            )
        self.route_tracking_min_lookahead = float(route_tracking_min_lookahead)
        self.route_tracking_speed_lookahead_gain = float(route_tracking_speed_lookahead_gain)
        self.route_tracking_fallback_to_planner = bool(route_tracking_fallback_to_planner)
        self.device = device
        self.last_selected_control_debug: Optional[dict[str, torch.Tensor]] = None
        base_speed_overrides = dict(base_target_speed_overrides or {})
        self.norm_dx = float(DEFAULT_NORMALIZATION['dx'])
        self.norm_dy = float(DEFAULT_NORMALIZATION['dy'])
        self.norm_yaw = float(DEFAULT_NORMALIZATION['yaw'])
        self.norm_speed = float(DEFAULT_NORMALIZATION['speed'])
        self.steer_templates = torch.linspace(-steer_offset_span, steer_offset_span, self.num_candidates, dtype=torch.float32, device=device)
        # Keep a normalized speed template basis so both low-speed and nominal-speed
        # branches can scale offsets consistently from the same candidate grid.
        self.speed_templates = torch.linspace(-1.0, 1.0, self.num_candidates, dtype=torch.float32, device=device)
        params = []
        per_agent_base_target_speeds = []
        for spec in self.agent_specs:
            params.append([
                float(spec.wheelbase),
                float(spec.delta_max),
                float(spec.a_max),
                float(spec.brake_max),
                float(spec.speed_max),
                float(spec.speed_gain),
                float(spec.launch_throttle_min),
                float(spec.lookahead_base),
                float(spec.lookahead_gain),
                float(spec.target_gain),
            ])
            per_agent_base_target_speeds.append(
                resolve_vehicle_role_override(
                    base_speed_overrides, spec, self.base_target_speed
                )
            )
        self.dynamics = torch.tensor(params, dtype=torch.float32, device=device)
        self.base_target_speeds = torch.tensor(per_agent_base_target_speeds, dtype=torch.float32, device=device)

    def refresh_agent_specs(
        self,
        agent_specs: Sequence,
        base_target_speed_overrides: Optional[Mapping[str, float]] = None,
    ) -> None:
        specs = list(agent_specs)
        if len(specs) != len(self.agent_specs):
            raise ValueError("cannot change the number of agent slots while refreshing dynamics")
        self.agent_specs = specs
        overrides = dict(base_target_speed_overrides or {})
        params = []
        base_speeds = []
        for spec in specs:
            params.append([
                float(spec.wheelbase), float(spec.delta_max), float(spec.a_max),
                float(spec.brake_max), float(spec.speed_max), float(spec.speed_gain),
                float(spec.launch_throttle_min), float(spec.lookahead_base),
                float(spec.lookahead_gain), float(spec.target_gain),
            ])
            base_speeds.append(
                resolve_vehicle_role_override(
                    overrides, spec, self.base_target_speed
                )
            )
        self.dynamics = torch.tensor(params, dtype=torch.float32, device=self.device)
        self.base_target_speeds = torch.tensor(base_speeds, dtype=torch.float32, device=self.device)

    def _gather_time(self, values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        trailing_dim = values.shape[-1]
        gather_index = indices.unsqueeze(-1).unsqueeze(-1).expand(*indices.shape, 1, trailing_dim)
        return torch.gather(values, 3, gather_index).squeeze(3)

    def _candidate_target_speeds(
        self,
        current_speed: torch.Tensor,
        macro_forward: torch.Tensor,
        speed_max: torch.Tensor,
        *,
        apply_speed_templates: bool = True,
    ) -> torch.Tensor:
        macro_forward = torch.clamp(macro_forward, min=-1.0, max=1.0)
        if tuple(macro_forward.shape) != tuple(current_speed.shape):
            macro_forward = macro_forward.expand_as(current_speed)
        if apply_speed_templates:
            template_offsets = self.speed_templates.view(1, 1, self.num_candidates) * self.speed_offset_span
        else:
            template_offsets = torch.zeros_like(current_speed)
        speed_offset = macro_forward + template_offsets
        target_speed_nominal = current_speed + speed_offset * speed_max * 0.25

        base_target_speed = self.base_target_speeds.view(1, -1, 1).expand_as(current_speed)
        launch_center_speed = torch.maximum(
            torch.zeros_like(current_speed),
            torch.minimum(base_target_speed + macro_forward * speed_max * 0.25, speed_max),
        )
        target_speed_low = launch_center_speed + template_offsets * speed_max

        low_speed_mask = current_speed < self.low_speed_threshold
        target_speed = torch.where(low_speed_mask, target_speed_low, target_speed_nominal)
        return torch.maximum(torch.zeros_like(current_speed), torch.minimum(target_speed, speed_max))

    def _build_candidate_obs4(self, initial_states: torch.Tensor, candidate_states: torch.Tensor, candidate_waypoints: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_agents, num_candidates, horizon, _ = candidate_states.shape
        lookahead_base = self.dynamics[:, 7].view(1, num_agents, 1)
        lookahead_gain = self.dynamics[:, 8].view(1, num_agents, 1)
        waypoint_positions = candidate_waypoints[..., :2]
        obs_states = torch.cat([initial_states.unsqueeze(3), candidate_states[:, :, :, :-1, :]], dim=3)
        indices = torch.arange(horizon, device=self.device, dtype=torch.long).view(1, 1, 1, horizon)
        last_index = torch.zeros((batch_size, num_agents, num_candidates), dtype=torch.long, device=self.device)
        obs_steps = []
        target_index_steps = []

        for step in range(horizon):
            current_state = obs_states[:, :, :, step, :]
            current_x = current_state[..., 0]
            current_y = current_state[..., 1]
            current_yaw = current_state[..., 2]
            current_speed = current_state[..., 3]

            lookahead_distance = lookahead_base + lookahead_gain * torch.clamp(current_speed, min=0.0)
            lookahead_distance = torch.clamp(
                lookahead_distance,
                min=self.min_lookahead_distance,
                max=self.max_lookahead_distance,
            )
            current_xy = current_state[..., :2].unsqueeze(3)
            distances = torch.linalg.vector_norm(waypoint_positions - current_xy, dim=-1)

            min_index = last_index
            valid_mask = indices >= min_index.unsqueeze(-1)
            inf = torch.full_like(distances, float('inf'))
            masked_distances = torch.where(valid_mask, distances, inf)
            nearest_idx = masked_distances.argmin(dim=-1)

            ge_mask = valid_mask & (distances >= lookahead_distance.unsqueeze(-1))
            default_indices = torch.full_like(indices.expand_as(distances), horizon)
            ge_indices = torch.where(ge_mask, indices.expand_as(distances), default_indices)
            first_ge_idx = ge_indices.min(dim=-1).values
            has_ge = first_ge_idx < horizon
            target_idx = torch.where(has_ge, first_ge_idx, nearest_idx)
            last_index = target_idx

            target_wp = self._gather_time(candidate_waypoints, target_idx)
            next_idx = torch.clamp(target_idx + 1, max=horizon - 1)
            next_wp = self._gather_time(candidate_waypoints, next_idx)

            dx_world = target_wp[..., 0] - current_x
            dy_world = target_wp[..., 1] - current_y
            cos_y = torch.cos(current_yaw)
            sin_y = torch.sin(current_yaw)
            dx_local = dx_world * cos_y + dy_world * sin_y
            dy_local = -dx_world * sin_y + dy_world * cos_y

            target_heading = torch.atan2(dy_world, dx_world)
            next_heading = torch.atan2(next_wp[..., 1] - target_wp[..., 1], next_wp[..., 0] - target_wp[..., 0])
            has_next = next_idx > target_idx
            fallback_target_yaw = torch.where(has_next, next_heading, target_heading)
            target_yaw = target_wp[..., 2]
            target_yaw = torch.where(torch.isfinite(target_yaw), target_yaw, fallback_target_yaw)
            yaw_error = wrap_angle_tensor(target_yaw - current_yaw)

            obs4_step = torch.stack([
                torch.clamp(dx_local / self.norm_dx, min=-1.0, max=1.0),
                torch.clamp(dy_local / self.norm_dy, min=-1.0, max=1.0),
                yaw_error / self.norm_yaw,
                torch.clamp(current_speed / self.norm_speed, min=0.0, max=1.0),
            ], dim=-1)
            obs_steps.append(obs4_step)
            target_index_steps.append(target_idx)

        return torch.stack(obs_steps, dim=3), torch.stack(target_index_steps, dim=3)

    def generate(self, current_states: torch.Tensor, macro_actions: torch.Tensor) -> CandidateBatch:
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
        steer_norm = torch.clamp(macro_steer + self.steer_templates.view(1, 1, self.num_candidates), min=-1.0, max=1.0)
        anchor_steers = macro_steer.squeeze(-1)
        desired_delta = steer_norm * delta_max

        current_x = base[..., 0]
        current_y = base[..., 1]
        current_yaw = base[..., 2]
        current_speed = base[..., 3]
        target_speed = self._candidate_target_speeds(current_speed, macro_forward, speed_max)

        waypoint_states = []
        state_seq = []
        for _ in range(self.horizon):
            speed_error = target_speed - current_speed
            positive_accel = torch.minimum(torch.clamp(speed_gain * speed_error, min=0.0), a_max)
            negative_accel = torch.maximum(torch.clamp(speed_gain * speed_error, max=0.0), -brake_max)
            accel = torch.where(speed_error >= 0.0, positive_accel, negative_accel)
            next_speed = torch.maximum(torch.zeros_like(current_speed), torch.minimum(current_speed + accel * self.dt, speed_max))
            yaw_rate = torch.tan(desired_delta) * torch.clamp(current_speed, min=0.1) / torch.clamp(wheelbase, min=1e-6)
            next_yaw = wrap_angle_tensor(current_yaw + yaw_rate * self.dt)
            next_x = current_x + next_speed * torch.cos(next_yaw) * self.dt
            next_y = current_y + next_speed * torch.sin(next_yaw) * self.dt
            waypoint_states.append(torch.stack([next_x, next_y, next_yaw], dim=-1))
            state_seq.append(torch.stack([next_x, next_y, next_yaw, next_speed], dim=-1))
            current_x, current_y, current_yaw, current_speed = next_x, next_y, next_yaw, next_speed

        candidate_waypoints = torch.stack(waypoint_states, dim=3)
        candidate_states = torch.stack(state_seq, dim=3)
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
            candidate_target_speeds=target_speed,
        )

    def selected_controls(
        self,
        current_states: torch.Tensor,
        candidate_waypoints: torch.Tensor,
        chosen_indices: torch.Tensor,
        candidate_steers: Optional[torch.Tensor] = None,
        *,
        planner_refs: Optional[PlannerRefBatch] = None,
        forward_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, num_agents, _, horizon, _ = candidate_waypoints.shape
        gather_index = chosen_indices.view(batch_size, num_agents, 1, 1, 1).expand(batch_size, num_agents, 1, horizon, 3)
        selected = torch.gather(candidate_waypoints, 2, gather_index).squeeze(2)
        current_x = current_states[..., 0]
        current_y = current_states[..., 1]
        current_yaw = current_states[..., 2]
        current_speed = current_states[..., 3]
        delta_max = self.dynamics[:, 1].view(1, num_agents)
        target_gain = self.dynamics[:, 9].view(1, num_agents)

        current_xy = current_states[..., :2].unsqueeze(2)
        segment_start_xy = torch.cat([current_xy, selected[:, :, :-1, :2]], dim=2)
        segment_lengths = torch.linalg.vector_norm(selected[..., :2] - segment_start_xy, dim=-1)
        cumulative_distances = torch.cumsum(segment_lengths, dim=-1)
        lookahead_distance = torch.maximum(
            torch.full_like(current_speed, self.route_tracking_min_lookahead),
            self.route_tracking_speed_lookahead_gain * torch.clamp(current_speed, min=0.0),
        )
        reached = cumulative_distances >= lookahead_distance.unsqueeze(-1)
        target_indices = reached.to(dtype=torch.float32).argmax(dim=-1)
        no_reach_mask = ~reached.any(dim=-1)
        last_index = torch.full_like(target_indices, horizon - 1)
        candidate_target_indices = torch.where(no_reach_mask, last_index, target_indices)
        target_gather = candidate_target_indices.unsqueeze(-1).unsqueeze(-1).expand(batch_size, num_agents, 1, 3)
        candidate_target_wp = torch.gather(selected, 2, target_gather).squeeze(2)
        planner_valid = None
        if self.route_tracking_fallback_to_planner and planner_refs is not None:
            planner_valid = planner_ref_valid_mask(planner_refs)
        if planner_valid is None:
            planner_valid = torch.zeros_like(no_reach_mask, dtype=torch.bool)
        use_planner_target = no_reach_mask & planner_valid
        planner_target_wp = candidate_target_wp
        if planner_refs is not None:
            planner_target_wp = torch.stack(
                [
                    planner_refs.lookahead_xy[..., 0],
                    planner_refs.lookahead_xy[..., 1],
                    planner_refs.lookahead_yaw,
                ],
                dim=-1,
            ).to(dtype=candidate_target_wp.dtype, device=candidate_target_wp.device)
        target_wp = torch.where(use_planner_target.unsqueeze(-1), planner_target_wp, candidate_target_wp)
        debug_target_indices = torch.where(
            use_planner_target,
            torch.full_like(candidate_target_indices, -1),
            candidate_target_indices,
        )
        next_indices = torch.clamp(candidate_target_indices + 1, max=horizon - 1)
        next_gather = next_indices.unsqueeze(-1).unsqueeze(-1).expand(batch_size, num_agents, 1, 3)
        next_wp = torch.gather(selected, 2, next_gather).squeeze(2)
        next_wp = torch.where(use_planner_target.unsqueeze(-1), target_wp, next_wp)

        dx_world = target_wp[..., 0] - current_x
        dy_world = target_wp[..., 1] - current_y
        distance_to_target = torch.linalg.vector_norm(target_wp[..., :2] - current_states[..., :2], dim=-1)
        los_heading = torch.atan2(dy_world, dx_world)
        los_error = wrap_angle_tensor(los_heading - current_yaw)

        segment_dx = next_wp[..., 0] - target_wp[..., 0]
        segment_dy = next_wp[..., 1] - target_wp[..., 1]
        segment_norm = torch.hypot(segment_dx, segment_dy)
        has_tangent = next_indices > target_indices
        tangent_is_stable = segment_norm > 1e-3
        tangent_heading = torch.atan2(segment_dy, segment_dx)
        fallback_target_yaw = torch.where(has_tangent & tangent_is_stable, tangent_heading, los_heading)
        target_yaw = target_wp[..., 2]
        target_yaw = torch.where(
            torch.isfinite(target_yaw) & tangent_is_stable,
            target_yaw,
            fallback_target_yaw,
        )
        yaw_error = wrap_angle_tensor(target_yaw - current_yaw)

        # Final actuation tracks the line-of-sight to the selected target point.
        # Future waypoint yaw is kept for diagnostics, but not used for steering;
        # tracking it directly can steer toward a curve before the vehicle reaches it.
        yaw_mix = torch.zeros_like(los_error)
        heading_error = los_error
        desired_delta = torch.maximum(-delta_max, torch.minimum(target_gain * heading_error, delta_max))
        los_feedback_steer = torch.clamp(desired_delta / torch.clamp(delta_max, min=1e-6), min=-1.0, max=1.0)
        selected_candidate_steer = torch.zeros_like(los_feedback_steer)
        feedforward_weight = 0.0
        if candidate_steers is not None:
            steer_gather = chosen_indices.unsqueeze(-1)
            selected_candidate_steer = torch.gather(candidate_steers, 2, steer_gather).squeeze(-1)
            feedforward_weight = self.selected_steer_feedforward_weight
        steer = torch.clamp(
            feedforward_weight * selected_candidate_steer
            + (1.0 - feedforward_weight) * los_feedback_steer,
            min=-1.0,
            max=1.0,
        )
        target_shift_distance = torch.zeros_like(distance_to_target)
        target_shift_angle = torch.zeros_like(los_error)
        if planner_refs is not None:
            planner_delta = planner_refs.lookahead_xy.to(device=current_states.device, dtype=current_states.dtype) - current_states[..., :2]
            planner_distance = torch.linalg.vector_norm(planner_delta, dim=-1)
            planner_heading = torch.atan2(planner_delta[..., 1], planner_delta[..., 0])
            target_shift_distance = torch.linalg.vector_norm(
                target_wp[..., :2] - planner_refs.lookahead_xy.to(device=current_states.device, dtype=current_states.dtype),
                dim=-1,
            )
            target_shift_angle = torch.where(
                planner_distance > 1e-3,
                wrap_angle_tensor(los_heading - planner_heading),
                torch.zeros_like(los_error),
            )
        self.last_selected_control_debug = {
            "target_idx": debug_target_indices.detach(),
            "lookahead_distance": lookahead_distance.detach(),
            "distance_to_target": distance_to_target.detach(),
            "los_error": los_error.detach(),
            "yaw_error": yaw_error.detach(),
            "yaw_mix": yaw_mix.detach(),
            "los_feedback_steer": los_feedback_steer.detach(),
            "selected_candidate_steer": selected_candidate_steer.detach(),
            "selected_steer_feedforward_weight": torch.full_like(
                los_feedback_steer,
                feedforward_weight,
            ).detach(),
            "selected_steer": steer.detach(),
            "target_shift_distance": target_shift_distance.detach(),
            "target_shift_angle": target_shift_angle.detach(),
            "tracking_used_planner_target": use_planner_target.detach(),
        }
        if forward_override is not None:
            forward = torch.clamp(forward_override.to(device=current_states.device, dtype=current_states.dtype), min=-1.0, max=1.0)
        else:
            speed_max = self.dynamics[:, 4].view(1, num_agents)
            speed_gain = self.dynamics[:, 5].view(1, num_agents)
            a_max = self.dynamics[:, 2].view(1, num_agents)
            brake_max = self.dynamics[:, 3].view(1, num_agents)
            launch_throttle_min = self.dynamics[:, 6].view(1, num_agents)
            if horizon > 1:
                wp_last = selected[:, :, -1, :]
                segment_speed = torch.linalg.vector_norm(selected[:, :, -1, :2] - selected[:, :, -2, :2], dim=-1) / max(self.dt, 1e-6)
                target_speed = torch.maximum(torch.zeros_like(current_speed), torch.minimum(segment_speed, speed_max))
            else:
                wp_last = selected[:, :, 0, :]
                target_speed = current_speed
            speed_error = target_speed - current_speed
            dx_last = wp_last[..., 0] - current_x
            dy_last = wp_last[..., 1] - current_y
            forward_progress_total = dx_last * torch.cos(current_yaw) + dy_last * torch.sin(current_yaw)
            throttle = torch.where(speed_error >= 0.0, torch.clamp((speed_gain * speed_error) / torch.clamp(a_max, min=1e-6), min=0.0, max=1.0), torch.zeros_like(speed_error))
            launch_mask = (current_speed < self.low_speed_threshold) & (forward_progress_total > 0.1)
            throttle = torch.where(launch_mask, torch.maximum(throttle, launch_throttle_min), throttle)
            brake = torch.where(speed_error < 0.0, torch.clamp((-speed_gain * speed_error) / torch.clamp(brake_max, min=1e-6), min=0.0, max=1.0), torch.zeros_like(speed_error))
            forward = throttle - brake
            is_struggling = current_speed < self.low_speed_threshold
            wants_to_go_forward = forward_progress_total > 0.1
            forward = torch.where(
                is_struggling & wants_to_go_forward,
                torch.maximum(forward, launch_throttle_min),
                forward,
            )
        self.last_selected_control_debug["selected_forward"] = forward.detach()
        return torch.stack([forward, steer], dim=-1)
