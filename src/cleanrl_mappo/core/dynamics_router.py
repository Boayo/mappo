from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch.nn import functional as F

from .config import MAPPOConfig
from .exported_critic_torch import ExportedTorchCritic, resolve_asset_path


@dataclass
class DynamicsBatchResult:
    step_scores: torch.Tensor
    route_scores: torch.Tensor
    safe_mask: torch.Tensor
    all_blocked: torch.Tensor
    safe_candidate_count: torch.Tensor
    best_candidate_idx: torch.Tensor
    selected_candidate_idx: torch.Tensor
    selected_route_score: torch.Tensor
    selection_probs: torch.Tensor


def masked_mean_over_time(step_scores: torch.Tensor, valid_step_mask: torch.Tensor) -> torch.Tensor:
    weights = valid_step_mask.to(step_scores.dtype)
    denom = weights.sum(dim=-1).clamp_min(1.0)
    return (step_scores * weights).sum(dim=-1) / denom


def select_candidate_indices(
    route_scores: torch.Tensor,
    safe_mask: torch.Tensor,
    all_blocked: torch.Tensor,
    sample: bool,
    temperature: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    temperature = max(float(temperature), 1e-6)
    num_candidates = route_scores.shape[-1]
    best_raw_idx = route_scores.argmax(dim=-1)
    mask_fill = torch.full_like(route_scores, -1e9)
    safe_route_scores = torch.where(safe_mask, route_scores, mask_fill)
    best_safe_idx = safe_route_scores.argmax(dim=-1)
    best_candidate_idx = torch.where(all_blocked, best_raw_idx, best_safe_idx)

    safe_logits = torch.where(safe_mask, route_scores / temperature, mask_fill)
    safe_probs = torch.softmax(safe_logits, dim=-1)
    best_onehot = F.one_hot(best_candidate_idx, num_classes=num_candidates).to(route_scores.dtype)
    selection_probs = torch.where(all_blocked.unsqueeze(-1), best_onehot, safe_probs)

    if sample:
        sampled_idx = torch.distributions.Categorical(probs=selection_probs).sample()
        selected_candidate_idx = torch.where(all_blocked, best_candidate_idx, sampled_idx)
    else:
        selected_candidate_idx = best_candidate_idx

    selected_route_score = torch.gather(route_scores, -1, selected_candidate_idx.unsqueeze(-1)).squeeze(-1)
    return best_candidate_idx, selected_candidate_idx, selected_route_score, selection_probs


class DynamicsRouter:
    def __init__(self, config: MAPPOConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.agent_specs = list(config.agent_specs())
        self.vehicle_types = [spec.vehicle_type for spec in self.agent_specs]
        self.critics: Dict[str, ExportedTorchCritic] = {
            'tesla': ExportedTorchCritic(resolve_asset_path(config.tesla_critic_weights), resolve_asset_path(config.tesla_critic_meta)).to(device),
            'carlacola': ExportedTorchCritic(resolve_asset_path(config.carlacola_critic_weights), resolve_asset_path(config.carlacola_critic_meta)).to(device),
        }
        for critic in self.critics.values():
            critic.eval()

    def evaluate(
        self,
        candidate_obs4: torch.Tensor,
        valid_step_mask: torch.Tensor,
        sample: bool | None = None,
        temperature: float | None = None,
    ) -> DynamicsBatchResult:
        batch_size, num_agents, num_candidates, horizon, _ = candidate_obs4.shape
        valid_step_mask = valid_step_mask.to(device=self.device, dtype=torch.bool)
        step_scores = torch.zeros((batch_size, num_agents, num_candidates, horizon), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            for agent_index, vehicle_type in enumerate(self.vehicle_types):
                critic = self.critics[vehicle_type]
                scores = critic(candidate_obs4[:, agent_index])
                step_scores[:, agent_index].copy_(scores)
        route_scores = masked_mean_over_time(step_scores, valid_step_mask)
        safe_mask = route_scores >= float(self.config.tau_block)
        all_blocked = ~safe_mask.any(dim=-1)
        safe_candidate_count = safe_mask.sum(dim=-1)
        use_sampling = self.config.router_resample if sample is None else bool(sample)
        use_temperature = self.config.router_temperature if temperature is None else float(temperature)
        best_candidate_idx, selected_candidate_idx, selected_route_score, selection_probs = select_candidate_indices(
            route_scores=route_scores,
            safe_mask=safe_mask,
            all_blocked=all_blocked,
            sample=use_sampling,
            temperature=use_temperature,
        )
        return DynamicsBatchResult(
            step_scores=step_scores,
            route_scores=route_scores,
            safe_mask=safe_mask,
            all_blocked=all_blocked,
            safe_candidate_count=safe_candidate_count,
            best_candidate_idx=best_candidate_idx,
            selected_candidate_idx=selected_candidate_idx,
            selected_route_score=selected_route_score,
            selection_probs=selection_probs,
        )
