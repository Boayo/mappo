from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import numpy as np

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
    actor_hidden: Optional[torch.Tensor]
    actor_cell: Optional[torch.Tensor]
    critic_hidden: Optional[torch.Tensor]
    critic_cell: Optional[torch.Tensor]
    actor_reset_mask: Optional[torch.Tensor]
    critic_reset_mask: Optional[torch.Tensor]
    time_mask: Optional[torch.Tensor] = None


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
        recurrent_hidden_dim: int = 0,
    ) -> None:
        self.rollout_length = rollout_length
        self.num_envs = num_envs
        self.num_agents = num_agents
        self.device = device
        self.image_shape = image_shape
        self.share_image_storage = bool(share_image_storage and image_shape is not None)
        self.visual_feature_shape = visual_feature_shape
        self.recurrent_hidden_dim = int(recurrent_hidden_dim)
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
        self.actor_hidden = None
        self.actor_cell = None
        self.critic_hidden = None
        self.critic_cell = None
        self.actor_reset_mask = None
        self.critic_reset_mask = None
        if self.recurrent_hidden_dim > 0:
            recurrent_actor_shape = shape + (self.recurrent_hidden_dim,)
            recurrent_critic_shape = (rollout_length, num_envs, self.recurrent_hidden_dim)
            self.actor_hidden = torch.zeros(recurrent_actor_shape, device=device)
            self.actor_cell = torch.zeros(recurrent_actor_shape, device=device)
            self.critic_hidden = torch.zeros(recurrent_critic_shape, device=device)
            self.critic_cell = torch.zeros(recurrent_critic_shape, device=device)
            self.actor_reset_mask = torch.zeros(shape, device=device)
            self.critic_reset_mask = torch.zeros((rollout_length, num_envs), device=device)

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
        actor_hidden: Optional[torch.Tensor] = None,
        actor_cell: Optional[torch.Tensor] = None,
        critic_hidden: Optional[torch.Tensor] = None,
        critic_cell: Optional[torch.Tensor] = None,
        actor_reset_mask: Optional[torch.Tensor] = None,
        critic_reset_mask: Optional[torch.Tensor] = None,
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
        recurrent_values = {
            "actor_hidden": actor_hidden,
            "actor_cell": actor_cell,
            "critic_hidden": critic_hidden,
            "critic_cell": critic_cell,
            "actor_reset_mask": actor_reset_mask,
            "critic_reset_mask": critic_reset_mask,
        }
        if self.recurrent_hidden_dim > 0:
            missing = [name for name, value in recurrent_values.items() if value is None]
            if missing:
                raise ValueError(f"Missing recurrent rollout values: {missing}")
            for name, value in recurrent_values.items():
                target = getattr(self, name)[index]
                target.copy_(value.detach().to(device=target.device, dtype=target.dtype))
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
            actor_hidden=None if self.actor_hidden is None else self.actor_hidden[: self.step],
            actor_cell=None if self.actor_cell is None else self.actor_cell[: self.step],
            critic_hidden=None if self.critic_hidden is None else self.critic_hidden[: self.step],
            critic_cell=None if self.critic_cell is None else self.critic_cell[: self.step],
            actor_reset_mask=(
                None if self.actor_reset_mask is None else self.actor_reset_mask[: self.step]
            ),
            critic_reset_mask=(
                None if self.critic_reset_mask is None else self.critic_reset_mask[: self.step]
            ),
        )

    @staticmethod
    def _padded_piece(
        source: torch.Tensor,
        start: int,
        stop: int,
        env_index: int,
        sequence_length: int,
    ) -> torch.Tensor:
        piece = torch.zeros(
            (sequence_length,) + tuple(source.shape[2:]),
            dtype=source.dtype,
            device=source.device,
        )
        piece[: stop - start].copy_(source[start:stop, env_index])
        return piece

    def iter_recurrent_minibatches(
        self,
        *,
        sequence_length: int,
        minibatch_size: int,
        shuffle: bool = True,
    ) -> Iterator[RolloutBatch]:
        if self.recurrent_hidden_dim <= 0:
            raise RuntimeError("recurrent storage was not enabled for this buffer")
        sequence_length = int(sequence_length)
        minibatch_size = int(minibatch_size)
        if sequence_length <= 0 or minibatch_size % sequence_length != 0:
            raise ValueError("minibatch_size must be divisible by sequence_length")
        chunks = [
            (env_index, start, min(start + sequence_length, self.step))
            for env_index in range(self.num_envs)
            for start in range(0, self.step, sequence_length)
        ]
        order = np.arange(len(chunks))
        if shuffle:
            np.random.shuffle(order)
        chunks_per_batch = max(1, minibatch_size // sequence_length)
        normalized_advantages = masked_normalize(
            self.advantages[: self.step], self.alive_mask[: self.step]
        )
        for batch_start in range(0, len(order), chunks_per_batch):
            selected = [chunks[int(index)] for index in order[batch_start : batch_start + chunks_per_batch]]

            def stack(source: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
                if source is None:
                    return None
                return torch.stack(
                    [
                        self._padded_piece(source, start, stop, env_index, sequence_length)
                        for env_index, start, stop in selected
                    ],
                    dim=1,
                )

            time_mask = torch.zeros(
                (sequence_length, len(selected)), dtype=torch.float32, device=self.device
            )
            for chunk_index, (_, start, stop) in enumerate(selected):
                time_mask[: stop - start, chunk_index] = 1.0
            initial_actor_hidden = torch.stack(
                [self.actor_hidden[start, env_index] for env_index, start, _ in selected], dim=0
            )
            initial_actor_cell = torch.stack(
                [self.actor_cell[start, env_index] for env_index, start, _ in selected], dim=0
            )
            initial_critic_hidden = torch.stack(
                [self.critic_hidden[start, env_index] for env_index, start, _ in selected], dim=0
            )
            initial_critic_cell = torch.stack(
                [self.critic_cell[start, env_index] for env_index, start, _ in selected], dim=0
            )
            actor_images = stack(self.actor_images)
            critic_images = actor_images if self.share_image_storage else stack(self.critic_images)
            yield RolloutBatch(
                actor_obs=stack(self.actor_obs),
                critic_obs=stack(self.critic_obs),
                actor_images=actor_images,
                critic_images=critic_images,
                visual_features=stack(self.visual_features),
                actions=stack(self.actions),
                logprobs=stack(self.logprobs),
                center_logprobs=stack(self.center_logprobs),
                selected_candidate_logprobs=stack(self.selected_candidate_logprobs),
                selected_candidate_indices=stack(self.selected_candidate_indices),
                selected_backend_actions=stack(self.selected_backend_actions),
                rewards=stack(self.rewards),
                values=stack(self.values),
                next_values=stack(self.next_values),
                terminated=stack(self.terminated),
                truncated=stack(self.truncated),
                alive_mask=stack(self.alive_mask),
                next_alive_mask=stack(self.next_alive_mask),
                selected_route_score=stack(self.selected_route_score),
                all_blocked=stack(self.all_blocked),
                safe_candidate_count=stack(self.safe_candidate_count),
                advantages=stack(normalized_advantages),
                returns=stack(self.returns),
                actor_hidden=initial_actor_hidden,
                actor_cell=initial_actor_cell,
                critic_hidden=initial_critic_hidden,
                critic_cell=initial_critic_cell,
                actor_reset_mask=stack(self.actor_reset_mask),
                critic_reset_mask=stack(self.critic_reset_mask),
                time_mask=time_mask,
            )

    def reset(self) -> None:
        self.step = 0
