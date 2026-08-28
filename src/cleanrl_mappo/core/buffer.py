from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


def _ensure_same_shape(loss: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if loss.ndim > 1 and loss.shape[-1] == 1:
        loss = loss.squeeze(-1)
    if mask.ndim > 1 and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    if loss.shape != mask.shape:
        raise ValueError(f"loss and mask must have the same shape, got {loss.shape} and {mask.shape}")
    return loss, mask


def masked_mean(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss, mask = _ensure_same_shape(loss, mask)
    weighted = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return weighted.sum() / denom


def masked_normalize(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    values, mask = _ensure_same_shape(values, mask)
    mean = masked_mean(values, mask)
    var = masked_mean((values - mean) ** 2, mask)
    normalized = (values - mean) / torch.sqrt(var + eps)
    return normalized * mask


@dataclass
class RolloutBatch:
    actor_obs: torch.Tensor
    critic_obs: torch.Tensor
    actor_images: Optional[torch.Tensor]
    critic_images: Optional[torch.Tensor]
    visual_features: Optional[torch.Tensor]
    actions: torch.Tensor
    logprobs: torch.Tensor
    center_logprobs: torch.Tensor
    selected_candidate_logprobs: torch.Tensor
    selected_candidate_indices: torch.Tensor
    selected_backend_actions: torch.Tensor
    rewards: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    alive_mask: torch.Tensor
    next_alive_mask: torch.Tensor
    selected_route_score: torch.Tensor
    all_blocked: torch.Tensor
    safe_candidate_count: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


class MAPPOBuffer:
    def __init__(
        self,
        rollout_length: int,
        num_envs: int,
        num_agents: int,
        action_dim: int,
        actor_obs_dim: int,
        critic_obs_dim: int,
        device: torch.device,
        image_shape: Optional[Tuple[int, int, int]] = None,
        share_image_storage: bool = False,
        visual_feature_shape: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.rollout_length = rollout_length
        self.num_envs = num_envs
        self.num_agents = num_agents
        self.device = device
        self.image_shape = image_shape
        self.share_image_storage = bool(share_image_storage and image_shape is not None)
        self.visual_feature_shape = visual_feature_shape
        self.step = 0
        shape = (rollout_length, num_envs, num_agents)
        self.actor_obs = torch.zeros((rollout_length, num_envs, num_agents, actor_obs_dim), device=device)
        self.critic_obs = torch.zeros((rollout_length, num_envs, num_agents, critic_obs_dim), device=device)
        self.actor_images = None
        self.critic_images = None
        if image_shape is not None:
            self.actor_images = torch.zeros((rollout_length, num_envs, num_agents) + image_shape, device=device)
            if self.share_image_storage:
                self.critic_images = self.actor_images
            else:
                self.critic_images = torch.zeros((rollout_length, num_envs, num_agents) + image_shape, device=device)
        self.visual_features = None
        if visual_feature_shape is not None:
            if image_shape is not None:
                raise ValueError("image_shape and visual_feature_shape are mutually exclusive")
            self.visual_features = torch.zeros(
                (rollout_length, num_envs, num_agents) + visual_feature_shape,
                device=device,
            )
        self.actions = torch.zeros((rollout_length, num_envs, num_agents, action_dim), device=device)
        self.logprobs = torch.zeros(shape, device=device)
        self.center_logprobs = torch.zeros(shape, device=device)
        self.selected_candidate_logprobs = torch.zeros(shape, device=device)
        self.selected_candidate_indices = torch.zeros(shape, dtype=torch.long, device=device)
        self.selected_backend_actions = torch.zeros((rollout_length, num_envs, num_agents, action_dim), device=device)
        self.rewards = torch.zeros(shape, device=device)
        self.values = torch.zeros(shape, device=device)
        self.next_values = torch.zeros(shape, device=device)
        self.terminated = torch.zeros(shape, device=device)
        self.truncated = torch.zeros(shape, device=device)
        self.alive_mask = torch.zeros(shape, device=device)
        self.next_alive_mask = torch.zeros(shape, device=device)
        self.selected_route_score = torch.zeros(shape, device=device)
        self.all_blocked = torch.zeros(shape, device=device)
        self.safe_candidate_count = torch.zeros(shape, device=device)
        self.advantages = torch.zeros(shape, device=device)
        self.returns = torch.zeros(shape, device=device)

    def add(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actor_images: Optional[torch.Tensor],
        critic_images: Optional[torch.Tensor],
        actions: torch.Tensor,
        logprobs: torch.Tensor,
        rewards: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        alive_mask: torch.Tensor,
        next_alive_mask: torch.Tensor,
        selected_route_score: torch.Tensor,
        all_blocked: torch.Tensor,
        safe_candidate_count: torch.Tensor,
        center_logprobs: Optional[torch.Tensor] = None,
        selected_candidate_logprobs: Optional[torch.Tensor] = None,
        selected_candidate_indices: Optional[torch.Tensor] = None,
        selected_backend_actions: Optional[torch.Tensor] = None,
        visual_features: Optional[torch.Tensor] = None,
    ) -> None:
        if self.step >= self.rollout_length:
            raise IndexError('buffer is full')
        index = self.step
        self.actor_obs[index].copy_(actor_obs)
        self.critic_obs[index].copy_(critic_obs)
        if self.actor_images is not None and actor_images is not None:
            self.actor_images[index].copy_(actor_images)
            if self.share_image_storage:
                if critic_images is not None and critic_images is not actor_images:
                    raise ValueError(
                        'share_image_storage=True requires actor_images and critic_images to reference the same tensor'
                    )
            elif critic_images is not None:
                self.critic_images[index].copy_(critic_images)
        if self.visual_features is not None:
            if visual_features is None:
                raise ValueError("visual_features are required by this rollout buffer")
            self.visual_features[index].copy_(visual_features)
        self.actions[index].copy_(actions)
        self.logprobs[index].copy_(logprobs)
        self.center_logprobs[index].copy_(logprobs if center_logprobs is None else center_logprobs)
        if selected_candidate_logprobs is None:
            self.selected_candidate_logprobs[index].zero_()
        else:
            self.selected_candidate_logprobs[index].copy_(selected_candidate_logprobs)
        if selected_candidate_indices is None:
            self.selected_candidate_indices[index].zero_()
        else:
            self.selected_candidate_indices[index].copy_(
                selected_candidate_indices.to(dtype=torch.long, device=self.selected_candidate_indices.device)
            )
        self.selected_backend_actions[index].copy_(
            actions if selected_backend_actions is None else selected_backend_actions
        )
        self.rewards[index].copy_(rewards)
        self.values[index].copy_(values)
        self.next_values[index].copy_(next_values)
        self.terminated[index].copy_(terminated)
        self.truncated[index].copy_(truncated)
        self.alive_mask[index].copy_(alive_mask)
        self.next_alive_mask[index].copy_(next_alive_mask)
        self.selected_route_score[index].copy_(selected_route_score)
        self.all_blocked[index].copy_(all_blocked)
        self.safe_candidate_count[index].copy_(safe_candidate_count)
        self.step += 1

    def compute_returns_and_advantages(self, gamma: float, gae_lambda: float) -> None:
        last_advantage = torch.zeros((self.num_envs, self.num_agents), device=self.device)
        for t in reversed(range(self.step)):
            value_t = self.values[t].detach()
            next_value_t = self.next_values[t].detach()
            alive_t = self.alive_mask[t]
            next_alive_t = self.next_alive_mask[t]
            bootstrap_mask = 1.0 - self.terminated[t]
            delta = (
                self.rewards[t]
                + gamma * next_value_t * bootstrap_mask * next_alive_t
                - value_t
            ) * alive_t
            last_advantage = (
                delta + gamma * gae_lambda * bootstrap_mask * next_alive_t * last_advantage
            ) * alive_t
            self.advantages[t] = last_advantage.detach()
            self.returns[t] = (self.advantages[t] + value_t).detach() * alive_t

    def get_training_batch(self) -> RolloutBatch:
        actor_images = None if self.actor_images is None else self.actor_images[: self.step]
        if self.critic_images is None:
            critic_images = None
        elif self.share_image_storage:
            critic_images = actor_images
        else:
            critic_images = self.critic_images[: self.step]
        return RolloutBatch(
            actor_obs=self.actor_obs[: self.step],
            critic_obs=self.critic_obs[: self.step],
            actor_images=actor_images,
            critic_images=critic_images,
            visual_features=(
                None if self.visual_features is None else self.visual_features[: self.step]
            ),
            actions=self.actions[: self.step],
            logprobs=self.logprobs[: self.step],
            center_logprobs=self.center_logprobs[: self.step],
            selected_candidate_logprobs=self.selected_candidate_logprobs[: self.step],
            selected_candidate_indices=self.selected_candidate_indices[: self.step],
            selected_backend_actions=self.selected_backend_actions[: self.step],
            rewards=self.rewards[: self.step],
            values=self.values[: self.step],
            next_values=self.next_values[: self.step],
            terminated=self.terminated[: self.step],
            truncated=self.truncated[: self.step],
            alive_mask=self.alive_mask[: self.step],
            next_alive_mask=self.next_alive_mask[: self.step],
            selected_route_score=self.selected_route_score[: self.step],
            all_blocked=self.all_blocked[: self.step],
            safe_candidate_count=self.safe_candidate_count[: self.step],
            advantages=self.advantages[: self.step],
            returns=self.returns[: self.step],
        )

    def reset(self) -> None:
        self.step = 0
