from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import torch
from torch.nn import functional as F

from .candidate_generator import wrap_angle_tensor
from .config import MAPPOConfig
from .dynamics_router import DynamicsRouter, masked_mean_over_time
from .exported_critic_torch import ExportedTorchCritic, resolve_asset_path
from .shared_waypoint_ppo import (
    CANDIDATE_SAMPLE_INDICES,
    CANDIDATE_SPEED_PROFILE_SOURCE,
    ExportedSharedWaypointValue,
    build_shared_ppo_candidate_features,
    physical_dynamics_for_specs,
)
from .planner_refs import PlannerRefBatch, planner_ref_valid_mask
from .route_score_thresholds import load_route_score_threshold_manifest
from research.offline_critic_pretrain.formal_asset_protocol import sha256_file


@dataclass
class RouteAwareDynamicsBatchResult:
    step_scores: torch.Tensor
    route_scores: torch.Tensor
    risk_route_scores: torch.Tensor
    shared_ppo_values: torch.Tensor
    normalized_shared_ppo_values: torch.Tensor
    # Deprecated logging aliases kept to avoid breaking historical metric
    # readers. shared_ppo never assigns probability semantics to these fields.
    feasibility_probability: torch.Tensor
    feasibility_uncertainty: torch.Tensor
    conservative_feasibility_probability: torch.Tensor
    augmented_route_scores: torch.Tensor
    goal_progress: torch.Tensor
    heading_alignment: torch.Tensor
    candidate_reaches_lookahead: torch.Tensor
    launch_gate: torch.Tensor
    turn_demand: torch.Tensor
    candidate_steer_deviation: torch.Tensor
    anchor_deviation_penalty: torch.Tensor
    route_feasible_mask: torch.Tensor
    planner_ref_valid: torch.Tensor
    lateral_error: torch.Tensor
    max_lateral_error: torch.Tensor
    endpoint_heading_error: torch.Tensor
    max_heading_error: torch.Tensor
    endpoint_progress: torch.Tensor
    center_deviation: torch.Tensor
    center_fallback: torch.Tensor
    safe_mask: torch.Tensor
    block_thresholds: torch.Tensor
    all_blocked: torch.Tensor
    safe_candidate_count: torch.Tensor
    best_candidate_idx: torch.Tensor
    selected_candidate_idx: torch.Tensor
    selected_route_score: torch.Tensor
    selected_risk_route_score: torch.Tensor
    selected_augmented_route_score: torch.Tensor
    selected_block_threshold: torch.Tensor
    selected_goal_progress: torch.Tensor
    selected_heading_alignment: torch.Tensor
    selection_probs: torch.Tensor
    selected_candidate_logprob: torch.Tensor | None = None
    selection_entropy: torch.Tensor | None = None
    selected_candidate_prob: torch.Tensor | None = None


def _select_routeaware_candidate_indices(
    risk_route_scores: torch.Tensor,
    route_scores: torch.Tensor,
    augmented_route_scores: torch.Tensor,
    selection_scores: torch.Tensor,
    safe_mask: torch.Tensor,
    all_blocked: torch.Tensor,
    center_fallback: torch.Tensor,
    fallback_candidate_idx: torch.Tensor,
    sample: bool,
    temperature: float,
    forced_candidate_idx: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    temperature = max(float(temperature), 1e-6)
    num_candidates = route_scores.shape[-1]
    if forced_candidate_idx is not None:
        # Do not score-sort or sample in the center ablation. All selected
        # diagnostics and likelihoods must describe the actually executed item.
        idx = forced_candidate_idx.to(device=route_scores.device, dtype=torch.long)
        def gather(values):
            return values.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
        probs = F.one_hot(idx, num_classes=num_candidates).to(route_scores.dtype)
        zeros = torch.zeros_like(gather(route_scores))
        return (idx, idx, gather(route_scores), gather(risk_route_scores),
                gather(augmented_route_scores), probs, zeros, zeros,
                torch.ones_like(zeros))
    best_raw_idx = selection_scores.argmax(dim=-1)
    mask_fill = torch.full_like(route_scores, -1e9)
    fallback_mask = all_blocked | center_fallback
    fallback_idx = torch.where(center_fallback, fallback_candidate_idx, best_raw_idx)

    safe_augmented_scores = torch.where(safe_mask, selection_scores, mask_fill)
    best_safe_idx = safe_augmented_scores.argmax(dim=-1)
    best_candidate_idx = torch.where(fallback_mask, fallback_idx, best_safe_idx)

    safe_logits = torch.where(safe_mask, selection_scores / temperature, mask_fill)
    safe_probs = torch.softmax(safe_logits, dim=-1)
    best_onehot = F.one_hot(best_candidate_idx, num_classes=num_candidates).to(route_scores.dtype)
    selection_probs = torch.where(fallback_mask.unsqueeze(-1), best_onehot, safe_probs)

    if sample:
        sampled_idx = torch.distributions.Categorical(probs=selection_probs).sample()
        selected_candidate_idx = torch.where(fallback_mask, best_candidate_idx, sampled_idx)
    else:
        selected_candidate_idx = best_candidate_idx

    selected_route_score = torch.gather(route_scores, -1, selected_candidate_idx.unsqueeze(-1)).squeeze(-1)
    selected_risk_route_score = torch.gather(
        risk_route_scores,
        -1,
        selected_candidate_idx.unsqueeze(-1),
    ).squeeze(-1)
    selected_augmented_score = torch.gather(
        augmented_route_scores,
        -1,
        selected_candidate_idx.unsqueeze(-1),
    ).squeeze(-1)
    selected_candidate_prob = torch.gather(
        selection_probs,
        -1,
        selected_candidate_idx.unsqueeze(-1),
    ).squeeze(-1).clamp_min(1e-8)
    selected_candidate_logprob = selected_candidate_prob.log()
    selection_probs_clamped = selection_probs.clamp_min(1e-8)
    selection_entropy = -(selection_probs * selection_probs_clamped.log()).sum(dim=-1)
    return (
        best_candidate_idx,
        selected_candidate_idx,
        selected_route_score,
        selected_risk_route_score,
        selected_augmented_score,
        selection_probs,
        selected_candidate_logprob,
        selection_entropy,
        selected_candidate_prob,
    )


def _tail_valid_mask(valid_step_mask: torch.Tensor, fraction: float) -> torch.Tensor:
    fraction = float(fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f'fraction must be in (0, 1], got {fraction}')
    valid_counts = valid_step_mask.to(torch.long).sum(dim=-1, keepdim=True)
    keep_count = torch.ceil(valid_counts.to(torch.float32) * fraction).to(torch.long).clamp_min(1)
    keep_from = valid_counts - keep_count + 1
    valid_order = torch.cumsum(valid_step_mask.to(torch.long), dim=-1)
    return valid_step_mask & (valid_counts > 0) & (valid_order >= keep_from)


def _masked_tail_min(step_scores: torch.Tensor, tail_mask: torch.Tensor) -> torch.Tensor:
    fill_value = torch.full_like(step_scores, float("inf"))
    masked = torch.where(tail_mask, step_scores, fill_value)
    tail_min = masked.min(dim=-1).values
    has_valid = tail_mask.any(dim=-1)
    return torch.where(has_valid, tail_min, torch.zeros_like(tail_min))


def compute_risk_route_scores(step_scores: torch.Tensor, valid_step_mask: torch.Tensor) -> torch.Tensor:
    mean_full = masked_mean_over_time(step_scores, valid_step_mask)
    mean_tail = masked_mean_over_time(step_scores, _tail_valid_mask(valid_step_mask, 0.50))
    worst_tail = _masked_tail_min(step_scores, _tail_valid_mask(valid_step_mask, 0.25))
    return 0.30 * mean_full + 0.40 * mean_tail + 0.30 * worst_tail


def compose_behavior_candidate_scores(
    augmented_route_scores: torch.Tensor,
    center_deviation: torch.Tensor,
    center_deviation_penalty_weight: float,
) -> torch.Tensor:
    """Return the value-independent ``B_i`` term used by the Router.

    Keeping this as a pure helper lets the paired Behavior route-only
    calibration collector produce exactly the same pre-value score without
    loading an already-calibrated shared critic.
    """
    if augmented_route_scores.shape != center_deviation.shape:
        raise ValueError("augmented_route_scores and center_deviation must have identical shapes")
    return augmented_route_scores - float(center_deviation_penalty_weight) * center_deviation


def compose_route_only_behavior_scores(
    current_states: torch.Tensor,
    candidate_waypoints: torch.Tensor,
    lookahead_yaw: torch.Tensor,
    center_deviation: torch.Tensor,
    *,
    goal_progress_weight: float = 4.0,
    heading_alignment_weight: float = 1.0,
    center_deviation_penalty_weight: float = 0.5,
) -> torch.Tensor:
    """Compute the formal shared-PPO calibration score ``B_i``.

    This is the value-independent part of the Router under the frozen
    route-only calibration settings (no launch-turn or anchor-steer penalty).
    Keeping the calculation here prevents the collector from maintaining a
    second, subtly different implementation of the route prior.
    """
    current_xy = current_states[..., :2].unsqueeze(2)
    endpoint_xy = candidate_waypoints[..., -1, :2]
    yaw = lookahead_yaw.to(
        device=candidate_waypoints.device,
        dtype=candidate_waypoints.dtype,
    ).unsqueeze(-1)
    tangent = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
    goal_progress = ((endpoint_xy - current_xy) * tangent).sum(dim=-1)
    endpoint_yaw = candidate_waypoints[..., -1, 2]
    heading_alignment = torch.cos(wrap_angle_tensor(endpoint_yaw - yaw))
    route_prior = (
        float(goal_progress_weight) * goal_progress
        + float(heading_alignment_weight) * heading_alignment
    )
    return compose_behavior_candidate_scores(
        route_prior,
        center_deviation,
        center_deviation_penalty_weight,
    )


class RouteAwareDynamicsRouter(DynamicsRouter):
    def __init__(self, config: MAPPOConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.agent_specs = list(config.agent_specs())
        self.vehicle_types = [spec.vehicle_type for spec in self.agent_specs]
        self.vehicle_blueprints = [spec.blueprint for spec in self.agent_specs]
        self.dynamics_vectors = torch.tensor(
            [list(spec.dynamics_vector) for spec in self.agent_specs],
            dtype=torch.float32,
            device=device,
        )
        self.critics: Dict[str, ExportedTorchCritic] = {}
        self.unified_critic = None
        self.shared_ppo_critic = None
        self.shared_ppo_dynamics = None
        if config.router_selection_mode == "center_candidate" or not config.candidate_generation_enabled:
            # No trajectory-value asset loading or inference in either ablation.
            self.route_score_thresholds = None
            self.refresh_agent_specs(self.agent_specs)
            return
        if config.offline_critic_mode == "legacy_per_vehicle":
            self.critics = {
                "tesla": ExportedTorchCritic(
                    resolve_asset_path(config.tesla_critic_weights),
                    resolve_asset_path(config.tesla_critic_meta),
                ).to(device),
                "carlacola": ExportedTorchCritic(
                    resolve_asset_path(config.carlacola_critic_weights),
                    resolve_asset_path(config.carlacola_critic_meta),
                ).to(device),
            }
            unsupported = sorted(set(self.vehicle_types) - set(self.critics))
            if unsupported:
                raise ValueError(
                    "legacy_per_vehicle critic mode has no critic for vehicle types: "
                    + ", ".join(unsupported)
                    + "; use offline_critic_mode='unified' or 'disabled'"
                )
        elif config.offline_critic_mode == "unified":
            self.unified_critic = ExportedTorchCritic(
                resolve_asset_path(str(config.unified_critic_weights)),
                resolve_asset_path(str(config.unified_critic_meta)),
            ).to(device)
            candidate_dim = 4 + config.dynamics_dim
            if self.unified_critic.input_dim != int(candidate_dim):
                raise ValueError(
                    f"legacy unified return critic must accept {int(candidate_dim)} inputs, "
                    f"got {self.unified_critic.input_dim}"
                )
        elif config.offline_critic_mode == "shared_ppo":
            self.shared_ppo_critic = ExportedSharedWaypointValue(
                str(config.shared_ppo_critic_manifest), device
            )
            calibration = self.shared_ppo_critic.manifest.get("calibration", {})
            if not bool(
                calibration.get(
                    "calibrated_with_formal_executor", False
                )
            ):
                raise ValueError(
                    "shared_ppo Router requires a manifest calibrated on validation vehicles "
                    "with the formal MAPPO selected-controls executor"
                )
            if (
                calibration.get("critic_speed_profile_source")
                != CANDIDATE_SPEED_PROFILE_SOURCE
            ):
                raise ValueError(
                    "shared_ppo calibration speed-profile source does not match "
                    "candidate_states[...,3]"
                )
            if tuple(
                int(value)
                for value in calibration.get(
                    "critic_speed_sample_indices",
                    [],
                )
            ) != tuple(CANDIDATE_SAMPLE_INDICES):
                raise ValueError(
                    "shared_ppo calibration speed sampling does not match "
                    "the online 3,7,...,79 indices"
                )
            formal_executor = calibration.get("formal_executor_config")
            if not isinstance(formal_executor, dict):
                raise ValueError(
                    "shared_ppo calibration manifest is missing "
                    "formal_executor_config"
                )
            expected_executor = {
                "route_control_mode": str(config.route_control_mode),
                "route_follower_execution_mode": str(
                    config.route_follower_execution_mode
                ),
                "route_candidate_in_loop": bool(
                    config.route_candidate_in_loop
                ),
                "route_follower_speed_kp": float(
                    config.route_follower_speed_kp
                ),
                "route_follower_max_throttle": float(
                    config.route_follower_max_throttle
                ),
                "route_follower_max_brake": float(
                    config.route_follower_max_brake
                ),
                "route_tracking_min_lookahead_m": float(
                    config.route_tracking_min_lookahead
                ),
                "route_tracking_speed_lookahead_gain_s": float(
                    config.route_tracking_speed_lookahead_gain
                ),
                "route_tracking_fallback_to_planner": bool(
                    config.route_tracking_fallback_to_planner
                ),
                "selected_steer_feedforward_weight": float(
                    config.selected_steer_feedforward_weight
                ),
                "candidate_horizon": int(config.candidate_horizon),
                "fixed_delta_seconds": float(
                    config.fixed_delta_seconds
                ),
            }
            mismatched_executor = {}
            for key, expected in expected_executor.items():
                observed = formal_executor.get(key)
                if isinstance(expected, float):
                    matches = (
                        observed is not None
                        and math.isclose(
                            float(observed),
                            expected,
                            rel_tol=0.0,
                            abs_tol=1e-9,
                        )
                    )
                else:
                    matches = observed == expected
                if not matches:
                    mismatched_executor[key] = {
                        "manifest": observed,
                        "online": expected,
                    }
            if mismatched_executor:
                raise ValueError(
                    "shared_ppo formal executor configuration does not match "
                    "online MAPPO: {0}".format(mismatched_executor)
                )
            # The calibrated behavior-score temperatures belong to the retired
            # B/T_B + V/T_V fusion rule.  Shared PPO now enters the original
            # route-aware Router as its Critic-score replacement, so the live
            # route-prior weights must remain those of train_mappo_routeaware.
            # Do not reject the old Router configuration on that obsolete
            # calibration-only comparison.
            critic_manifest = config.critic_dynamics_manifest or config.vehicle_dynamics_manifest
            expected_dynamics_hash = self.shared_ppo_critic.manifest.get(
                "dynamics_manifest_sha256"
            )
            if expected_dynamics_hash and (
                not critic_manifest
                or sha256_file(critic_manifest) != str(expected_dynamics_hash)
            ):
                raise ValueError(
                    "shared_ppo critic dynamics manifest does not match the calibrated training asset"
                )
            self.shared_ppo_dynamics = physical_dynamics_for_specs(
                self.agent_specs,
                manifest_path=critic_manifest,
                strict_manifest=True,
            ).to(device)
        for critic in [
            *self.critics.values(),
            self.unified_critic,
            self.shared_ppo_critic,
        ]:
            if critic is None:
                continue
            critic.eval()
        self.route_score_thresholds = None
        if config.route_score_threshold_manifest:
            self.route_score_thresholds = load_route_score_threshold_manifest(
                config.route_score_threshold_manifest
            )
        self.vehicle_block_thresholds = torch.tensor(
            [
                float(self.shared_ppo_critic.value_min)
                if self.shared_ppo_critic is not None
                else self._threshold_for_vehicle(vehicle_type)
                for index, vehicle_type in enumerate(self.vehicle_types)
            ],
            dtype=torch.float32,
            device=device,
        ).view(1, len(self.vehicle_types))
        self.lookahead_base = torch.tensor(
            [float(spec.lookahead_base) for spec in self.agent_specs],
            dtype=torch.float32,
            device=device,
        ).view(1, len(self.agent_specs))
        self.lookahead_gain = torch.tensor(
            [float(spec.lookahead_gain) for spec in self.agent_specs],
            dtype=torch.float32,
            device=device,
        ).view(1, len(self.agent_specs))
        self.vehicle_max_lateral_errors = torch.tensor(
            [
                self._max_lateral_error_for_spec(spec)
                for spec in self.agent_specs
            ],
            dtype=torch.float32,
            device=device,
        ).view(1, len(self.vehicle_types))

    def refresh_agent_specs(self, agent_specs) -> None:
        specs = list(agent_specs)
        if len(specs) != len(self.agent_specs):
            raise ValueError("cannot change the number of agent slots while refreshing router dynamics")
        if self.config.offline_critic_mode == "legacy_per_vehicle":
            unsupported = sorted({spec.vehicle_type for spec in specs} - set(self.critics))
            if unsupported:
                raise ValueError(
                    "legacy critic mode cannot refresh to unsupported vehicle types: "
                    + ", ".join(unsupported)
                )
        self.agent_specs = specs
        self.vehicle_types = [spec.vehicle_type for spec in specs]
        self.vehicle_blueprints = [spec.blueprint for spec in specs]
        self.dynamics_vectors = torch.tensor(
            [list(spec.dynamics_vector) for spec in specs],
            dtype=torch.float32,
            device=self.device,
        )
        if self.config.offline_critic_mode == "shared_ppo" and self.shared_ppo_critic is not None:
            critic_manifest = (
                self.config.critic_dynamics_manifest
                or self.config.vehicle_dynamics_manifest
            )
            self.shared_ppo_dynamics = physical_dynamics_for_specs(
                specs,
                manifest_path=critic_manifest,
                strict_manifest=True,
            ).to(self.device)
        self.lookahead_base = torch.tensor(
            [float(spec.lookahead_base) for spec in specs], dtype=torch.float32, device=self.device,
        ).view(1, len(specs))
        self.lookahead_gain = torch.tensor(
            [float(spec.lookahead_gain) for spec in specs], dtype=torch.float32, device=self.device,
        ).view(1, len(specs))
        self.vehicle_block_thresholds = torch.tensor(
            [
                float(self.shared_ppo_critic.value_min)
                if self.shared_ppo_critic is not None
                else self._threshold_for_vehicle(spec.vehicle_type)
                for index, spec in enumerate(specs)
            ],
            dtype=torch.float32, device=self.device,
        ).view(1, len(specs))
        self.vehicle_max_lateral_errors = torch.tensor(
            [self._max_lateral_error_for_spec(spec) for spec in specs],
            dtype=torch.float32, device=self.device,
        ).view(1, len(specs))

    def _threshold_for_vehicle(self, vehicle_type: str) -> float:
        default = float(self.config.tau_block)
        if self.route_score_thresholds is None:
            return default
        return self.route_score_thresholds.threshold_for(vehicle_type, default)

    def _max_lateral_error_for_spec(self, spec) -> float:
        if self.config.offline_critic_mode == "legacy_per_vehicle":
            if spec.vehicle_type == "carlacola":
                return float(self.config.route_feasibility_max_lateral_error_carlacola)
            return float(self.config.route_feasibility_max_lateral_error_tesla)
        return float(self.config.route_feasibility_max_lateral_error)

    def _center_deviation(
        self,
        route_scores: torch.Tensor,
        candidate_backend_actions: torch.Tensor | None,
        center_backend_actions: torch.Tensor | None,
    ) -> torch.Tensor:
        if candidate_backend_actions is not None and center_backend_actions is not None:
            candidate_backend_actions = candidate_backend_actions.to(
                device=self.device,
                dtype=route_scores.dtype,
            )
            center_backend_actions = center_backend_actions.to(
                device=self.device,
                dtype=route_scores.dtype,
            )
            expected_candidate_prefix = tuple(route_scores.shape)
            expected_center_prefix = tuple(route_scores.shape[:-1])
            if tuple(candidate_backend_actions.shape[:3]) != expected_candidate_prefix:
                raise ValueError(
                    "candidate_backend_actions must have prefix shape "
                    f"{expected_candidate_prefix}, got {tuple(candidate_backend_actions.shape)}"
                )
            if tuple(center_backend_actions.shape[:2]) != expected_center_prefix:
                raise ValueError(
                    "center_backend_actions must have prefix shape "
                    f"{expected_center_prefix}, got {tuple(center_backend_actions.shape)}"
                )
            return torch.abs(
                candidate_backend_actions - center_backend_actions.unsqueeze(2)
            ).sum(dim=-1)

        num_candidates = route_scores.shape[-1]
        candidate_positions = torch.arange(
            num_candidates,
            dtype=route_scores.dtype,
            device=self.device,
        )
        center_position = 0.5 * float(num_candidates - 1)
        normalizer = max(center_position, 1.0)
        deviation = torch.abs(candidate_positions - center_position) / normalizer
        return deviation.view(1, 1, num_candidates).expand_as(route_scores)

    def evaluate(
        self,
        candidate_obs4: torch.Tensor,
        valid_step_mask: torch.Tensor,
        sample: bool | None = None,
        temperature: float | None = None,
        *,
        planner_refs: PlannerRefBatch | None = None,
        current_states: torch.Tensor | None = None,
        current_motion: torch.Tensor | None = None,
        candidate_states: torch.Tensor | None = None,
        candidate_waypoints: torch.Tensor | None = None,
        candidate_steers: torch.Tensor | None = None,
        anchor_steers: torch.Tensor | None = None,
        candidate_backend_actions: torch.Tensor | None = None,
        center_backend_actions: torch.Tensor | None = None,
        candidate_target_speeds: torch.Tensor | None = None,
    ) -> RouteAwareDynamicsBatchResult:
        if self.config.router_selection_mode == "center_candidate" or not self.config.candidate_generation_enabled:
            from .module_ablation import unscored_routing
            return unscored_routing(candidate_obs4, valid_step_mask)
        batch_size, num_agents, num_candidates, horizon, _ = candidate_obs4.shape
        valid_step_mask = valid_step_mask.to(device=self.device, dtype=torch.bool)
        step_scores = torch.zeros(
            (batch_size, num_agents, num_candidates, horizon),
            dtype=torch.float32,
            device=self.device,
        )
        feasibility_probability = torch.zeros(
            (batch_size, num_agents, num_candidates),
            dtype=torch.float32,
            device=self.device,
        )
        feasibility_uncertainty = torch.zeros_like(feasibility_probability)
        conservative_feasibility_probability = torch.zeros_like(feasibility_probability)
        shared_ppo_values = torch.zeros_like(feasibility_probability)
        normalized_shared_ppo_values = torch.zeros_like(feasibility_probability)
        with torch.no_grad():
            if self.config.offline_critic_mode == "unified":
                dynamics = self.dynamics_vectors.view(1, num_agents, 1, 1, -1).expand(
                    batch_size,
                    num_agents,
                    num_candidates,
                    horizon,
                    -1,
                )
                critic_input = torch.cat([candidate_obs4, dynamics], dim=-1)
                step_scores.copy_(self.unified_critic(critic_input))
            elif self.config.offline_critic_mode == "shared_ppo":
                if (
                    current_states is None
                    or current_motion is None
                    or candidate_states is None
                    or candidate_waypoints is None
                ):
                    raise ValueError(
                        "shared_ppo requires current pose/motion, candidate states, and candidate waypoints"
                    )
                if abs(float(self.config.fixed_delta_seconds) - 0.025) > 1e-9:
                    raise ValueError("shared_ppo candidate sampling requires fixed_delta_seconds=0.025")
                critic_input = build_shared_ppo_candidate_features(
                    current_states,
                    current_motion,
                    candidate_states,
                    candidate_waypoints,
                    self.shared_ppo_dynamics,
                )
                shared_ppo_values, normalized_shared_ppo_values = (
                    self.shared_ppo_critic.normalized_value(critic_input)
                )
            elif self.config.offline_critic_mode == "legacy_per_vehicle":
                for agent_index, vehicle_type in enumerate(self.vehicle_types):
                    critic = self.critics[vehicle_type]
                    scores = critic(candidate_obs4[:, agent_index])
                    step_scores[:, agent_index].copy_(scores)

        shared_ppo_mode = self.config.offline_critic_mode == "shared_ppo"
        if shared_ppo_mode:
            # The shared PPO return is model-specific, so use its calibrated
            # normalized value as the direct replacement for the legacy
            # per-vehicle route score.  From this point onward shared PPO uses
            # the exact legacy Router path: critic score + route prior -
            # center-deviation penalty, followed by the legacy sampling rule.
            route_scores = normalized_shared_ppo_values
            risk_route_scores = normalized_shared_ppo_values
            selection_base_scores = route_scores
        else:
            route_scores = masked_mean_over_time(step_scores, valid_step_mask)
            risk_route_scores = compute_risk_route_scores(step_scores, valid_step_mask)
            selection_base_scores = route_scores
        block_thresholds = self.vehicle_block_thresholds.expand(batch_size, -1)
        use_sampling = self.config.router_resample if sample is None else bool(sample)
        use_temperature = self.config.router_temperature if temperature is None else float(temperature)
        goal_progress = torch.zeros_like(route_scores)
        heading_alignment = torch.zeros_like(route_scores)
        candidate_reaches_lookahead = torch.ones_like(route_scores, dtype=torch.bool)
        launch_gate = torch.zeros_like(route_scores)
        turn_demand = torch.zeros_like(route_scores)
        candidate_steer_deviation = torch.zeros_like(route_scores)
        anchor_deviation_penalty = torch.zeros_like(route_scores)
        route_feasible_mask = torch.ones_like(route_scores, dtype=torch.bool)
        planner_ref_valid = torch.zeros(
            (batch_size, num_agents),
            dtype=torch.bool,
            device=self.device,
        )
        lateral_error = torch.zeros(
            (batch_size, num_agents, num_candidates, horizon),
            dtype=torch.float32,
            device=self.device,
        )
        max_lateral_error = torch.zeros_like(route_scores)
        endpoint_heading_error = torch.zeros_like(route_scores)
        max_heading_error = torch.zeros_like(route_scores)
        endpoint_progress = torch.zeros_like(route_scores)
        center_deviation = self._center_deviation(
            route_scores,
            candidate_backend_actions,
            center_backend_actions,
        )
        augmented_route_scores = selection_base_scores
        valid_refs = None
        if planner_refs is not None and current_states is not None and candidate_waypoints is not None:
            valid_refs = planner_ref_valid_mask(planner_refs)
            if valid_refs is not None and torch.any(valid_refs):
                planner_ref_valid = valid_refs.to(device=self.device, dtype=torch.bool)
                current_xy_raw = current_states[..., :2]
                current_xy = current_xy_raw.unsqueeze(2)
                current_speed = current_states[..., 3]
                current_yaw = current_states[..., 2].unsqueeze(-1)
                candidate_end_xy = candidate_waypoints[..., -1, :2]
                lookahead_yaw_raw = planner_refs.lookahead_yaw.to(device=self.device, dtype=route_scores.dtype)
                lookahead_yaw = lookahead_yaw_raw.unsqueeze(-1)
                planner_tangent = torch.stack(
                    [
                        torch.cos(lookahead_yaw),
                        torch.sin(lookahead_yaw),
                    ],
                    dim=-1,
                )
                planner_normal = torch.stack(
                    [
                        -torch.sin(lookahead_yaw),
                        torch.cos(lookahead_yaw),
                    ],
                    dim=-1,
                )
                # Score progress along the planner path tangent instead of straight-line
                # distance to the lookahead point. This avoids rewarding chord-cutting on
                # curved roads while still providing a scene-agnostic local route prior.
                goal_progress = ((candidate_end_xy - current_xy) * planner_tangent).sum(dim=-1)

                candidate_end_yaw = candidate_waypoints[..., -1, 2]
                heading_alignment = torch.cos(wrap_angle_tensor(candidate_end_yaw - lookahead_yaw))

                route_deltas = candidate_waypoints[..., :2] - current_xy_raw.unsqueeze(2).unsqueeze(3)
                route_progress = (
                    route_deltas * planner_tangent.unsqueeze(2)
                ).sum(dim=-1)
                endpoint_progress = route_progress[..., -1]
                lateral_error = torch.abs(
                    (route_deltas * planner_normal.unsqueeze(2)).sum(dim=-1)
                )
                valid_lateral_error = torch.where(
                    valid_step_mask,
                    lateral_error,
                    torch.zeros_like(lateral_error),
                )
                max_lateral_error = valid_lateral_error.max(dim=-1).values
                heading_error = torch.abs(
                    wrap_angle_tensor(
                        candidate_waypoints[..., 2] - lookahead_yaw_raw.unsqueeze(-1).unsqueeze(-1)
                    )
                )
                valid_heading_error = torch.where(
                    valid_step_mask,
                    heading_error,
                    torch.zeros_like(heading_error),
                )
                max_heading_error = valid_heading_error.max(dim=-1).values
                endpoint_heading_error = heading_error[..., -1]

                max_lateral_allowed = self.vehicle_max_lateral_errors.expand(batch_size, -1).unsqueeze(-1)
                computed_route_feasible = (
                    (max_lateral_error <= max_lateral_allowed)
                    & (
                        endpoint_heading_error
                        <= float(self.config.route_feasibility_endpoint_heading_error)
                    )
                    & (
                        max_heading_error
                        <= float(self.config.route_feasibility_max_heading_error)
                    )
                    & (
                        endpoint_progress
                        >= float(self.config.route_feasibility_min_progress)
                    )
                )

                valid_refs_expanded = valid_refs.unsqueeze(-1)
                lateral_error = torch.where(
                    valid_refs_expanded.unsqueeze(-1),
                    lateral_error,
                    torch.zeros_like(lateral_error),
                )
                max_lateral_error = torch.where(
                    valid_refs_expanded,
                    max_lateral_error,
                    torch.zeros_like(max_lateral_error),
                )
                endpoint_heading_error = torch.where(
                    valid_refs_expanded,
                    endpoint_heading_error,
                    torch.zeros_like(endpoint_heading_error),
                )
                max_heading_error = torch.where(
                    valid_refs_expanded,
                    max_heading_error,
                    torch.zeros_like(max_heading_error),
                )
                endpoint_progress = torch.where(
                    valid_refs_expanded,
                    endpoint_progress,
                    torch.zeros_like(endpoint_progress),
                )
                if bool(self.config.route_feasibility_filter_enabled):
                    route_feasible_mask = torch.where(
                        valid_refs_expanded,
                        computed_route_feasible,
                        torch.ones_like(route_feasible_mask),
                    )
                route_prior_terms = (
                    float(self.config.router_goal_progress_weight) * goal_progress
                    + float(self.config.router_heading_alignment_weight) * heading_alignment
                )

                lookahead_distance = self.lookahead_base + self.lookahead_gain * torch.clamp(current_speed, min=0.0)
                lookahead_distance = torch.clamp(
                    lookahead_distance,
                    min=float(self.config.min_lookahead_distance),
                    max=float(self.config.max_lookahead_distance),
                )
                candidate_distances = torch.linalg.vector_norm(
                    candidate_waypoints[..., :2] - current_xy_raw.unsqueeze(2).unsqueeze(3),
                    dim=-1,
                )
                candidate_reaches_lookahead = torch.any(
                    candidate_distances >= lookahead_distance.unsqueeze(-1).unsqueeze(-1),
                    dim=-1,
                )
                no_reach_gate = (~candidate_reaches_lookahead).to(route_scores.dtype)
                low_speed_threshold = float(self.config.low_speed_threshold)
                if low_speed_threshold > 0.0:
                    low_speed_gate = torch.clamp(
                        (low_speed_threshold - torch.clamp(current_speed, min=0.0)) / low_speed_threshold,
                        min=0.0,
                        max=1.0,
                    ).unsqueeze(-1)
                else:
                    low_speed_gate = torch.zeros_like(route_scores[..., :1])
                launch_gate = torch.maximum(low_speed_gate.expand_as(route_scores), no_reach_gate)

                end_heading = torch.atan2(
                    candidate_end_xy[..., 1] - current_xy_raw[..., 1].unsqueeze(-1),
                    candidate_end_xy[..., 0] - current_xy_raw[..., 0].unsqueeze(-1),
                )
                turn_demand = torch.abs(wrap_angle_tensor(end_heading - current_yaw))

                candidate_reaches_lookahead = torch.where(
                    valid_refs_expanded,
                    candidate_reaches_lookahead,
                    torch.ones_like(candidate_reaches_lookahead),
                )
                launch_gate = torch.where(valid_refs_expanded, launch_gate, torch.zeros_like(launch_gate))
                turn_demand = torch.where(valid_refs_expanded, turn_demand, torch.zeros_like(turn_demand))

                launch_turn_weight = float(self.config.router_launch_turn_penalty_weight)
                if launch_turn_weight > 0.0:
                    launch_adjusted_terms = (
                        (1.0 - launch_gate) * route_prior_terms
                        - launch_gate * launch_turn_weight * turn_demand
                    )
                else:
                    launch_adjusted_terms = route_prior_terms
                augmented_route_scores = torch.where(
                    valid_refs_expanded,
                    selection_base_scores + launch_adjusted_terms,
                    selection_base_scores,
                )
                anchor_deviation_weight = float(self.config.router_anchor_deviation_penalty_weight)
                if anchor_deviation_weight > 0.0 and candidate_steers is not None and anchor_steers is not None:
                    candidate_steers = candidate_steers.to(device=self.device, dtype=route_scores.dtype)
                    anchor_steers = anchor_steers.to(device=self.device, dtype=route_scores.dtype)
                    if tuple(candidate_steers.shape) != tuple(route_scores.shape):
                        raise ValueError(
                            f"candidate_steers must have shape {tuple(route_scores.shape)}, got {tuple(candidate_steers.shape)}"
                        )
                    if tuple(anchor_steers.shape) != tuple(route_scores.shape[:-1]):
                        raise ValueError(
                            f"anchor_steers must have shape {tuple(route_scores.shape[:-1])}, got {tuple(anchor_steers.shape)}"
                        )
                    candidate_steer_deviation = torch.abs(candidate_steers - anchor_steers.unsqueeze(-1))
                    anchor_deviation_penalty = (
                        anchor_deviation_weight
                        * candidate_steer_deviation
                        * (
                            1.0
                            + launch_gate
                            * float(self.config.router_anchor_deviation_launch_multiplier)
                        )
                    )
                    anchor_deviation_penalty = torch.where(
                        valid_refs_expanded,
                        anchor_deviation_penalty,
                        torch.zeros_like(anchor_deviation_penalty),
                    )
                    candidate_steer_deviation = torch.where(
                        valid_refs_expanded,
                        candidate_steer_deviation,
                        torch.zeros_like(candidate_steer_deviation),
                    )
                    augmented_route_scores = augmented_route_scores - anchor_deviation_penalty

        if shared_ppo_mode and bool(
            self.config.route_score_gate_enabled
        ):
            score_gate_mask = (
                normalized_shared_ppo_values >= block_thresholds.unsqueeze(-1)
            )
        elif bool(self.config.route_score_gate_enabled):
            score_gate_mask = risk_route_scores >= block_thresholds.unsqueeze(-1)
        else:
            score_gate_mask = torch.ones_like(route_scores, dtype=torch.bool)
        # Preserve the old route-aware feasibility mask for every Critic mode.
        # With route_score_gate_enabled=False (the old training configuration),
        # score_gate_mask is all true and V_min has no selection effect.
        safe_mask = route_feasible_mask & score_gate_mask
        all_blocked = ~safe_mask.any(dim=-1)
        safe_candidate_count = safe_mask.sum(dim=-1)
        center_fallback = torch.zeros_like(all_blocked)
        if bool(self.config.route_invalid_ref_center_fallback):
            center_fallback = (~planner_ref_valid) | all_blocked
        fallback_candidate_idx = center_deviation.argmin(dim=-1)
        behavior_scores = compose_behavior_candidate_scores(
            augmented_route_scores,
            center_deviation,
            float(self.config.route_center_deviation_penalty_weight),
        )
        selection_scores = behavior_scores

        (
            best_candidate_idx,
            selected_candidate_idx,
            selected_route_score,
            selected_risk_route_score,
            selected_augmented_route_score,
            selection_probs,
            selected_candidate_logprob,
            selection_entropy,
            selected_candidate_prob,
        ) = _select_routeaware_candidate_indices(
            risk_route_scores=risk_route_scores,
            route_scores=route_scores,
            augmented_route_scores=augmented_route_scores,
            selection_scores=selection_scores,
            safe_mask=safe_mask,
            all_blocked=all_blocked,
            center_fallback=center_fallback,
            fallback_candidate_idx=fallback_candidate_idx,
            sample=use_sampling,
            temperature=use_temperature,
            forced_candidate_idx=(
                torch.full_like(fallback_candidate_idx, num_candidates // 2)
                if self.config.router_selection_mode == "center_candidate"
                else None
            ),
        )
        selected_goal_progress = torch.gather(
            goal_progress,
            -1,
            selected_candidate_idx.unsqueeze(-1),
        ).squeeze(-1)
        selected_heading_alignment = torch.gather(
            heading_alignment,
            -1,
            selected_candidate_idx.unsqueeze(-1),
        ).squeeze(-1)
        if valid_refs is not None:
            selected_goal_progress = torch.where(valid_refs, selected_goal_progress, torch.zeros_like(selected_goal_progress))
            selected_heading_alignment = torch.where(
                valid_refs,
                selected_heading_alignment,
                torch.zeros_like(selected_heading_alignment),
            )

        return RouteAwareDynamicsBatchResult(
            step_scores=step_scores,
            route_scores=route_scores,
            risk_route_scores=risk_route_scores,
            shared_ppo_values=shared_ppo_values,
            normalized_shared_ppo_values=normalized_shared_ppo_values,
            feasibility_probability=feasibility_probability,
            feasibility_uncertainty=feasibility_uncertainty,
            conservative_feasibility_probability=conservative_feasibility_probability,
            augmented_route_scores=augmented_route_scores,
            goal_progress=goal_progress,
            heading_alignment=heading_alignment,
            candidate_reaches_lookahead=candidate_reaches_lookahead,
            launch_gate=launch_gate,
            turn_demand=turn_demand,
            candidate_steer_deviation=candidate_steer_deviation,
            anchor_deviation_penalty=anchor_deviation_penalty,
            route_feasible_mask=route_feasible_mask,
            planner_ref_valid=planner_ref_valid,
            lateral_error=lateral_error,
            max_lateral_error=max_lateral_error,
            endpoint_heading_error=endpoint_heading_error,
            max_heading_error=max_heading_error,
            endpoint_progress=endpoint_progress,
            center_deviation=center_deviation,
            center_fallback=center_fallback,
            safe_mask=safe_mask,
            block_thresholds=block_thresholds,
            all_blocked=all_blocked,
            safe_candidate_count=safe_candidate_count,
            best_candidate_idx=best_candidate_idx,
            selected_candidate_idx=selected_candidate_idx,
            selected_route_score=selected_route_score,
            selected_risk_route_score=selected_risk_route_score,
            selected_augmented_route_score=selected_augmented_route_score,
            selected_block_threshold=block_thresholds,
            selected_goal_progress=selected_goal_progress,
            selected_heading_alignment=selected_heading_alignment,
            selection_probs=selection_probs,
            selected_candidate_logprob=selected_candidate_logprob,
            selection_entropy=selection_entropy,
            selected_candidate_prob=selected_candidate_prob,
        )
