from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class RecurrentMiniBatch:
    actor_obs: torch.Tensor
    critic_obs: torch.Tensor
    visual_features: torch.Tensor
    actions: torch.Tensor
    old_logprobs: torch.Tensor
    old_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    alive_mask: torch.Tensor
    actor_reset_mask: torch.Tensor
    critic_reset_mask: torch.Tensor
    time_mask: torch.Tensor
    initial_actor_hidden: torch.Tensor
    initial_critic_hidden: torch.Tensor

    @property
    def loss_mask(self) -> torch.Tensor:
        return self.alive_mask * self.time_mask.unsqueeze(-1)


class RecurrentRolloutBuffer:
    """Time-major CPU rollout storage with contiguous recurrent minibatches."""

    def __init__(
        self,
        *,
        rollout_length: int,
        num_envs: int,
        num_agents: int,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        frame_stack: int,
        visual_feature_dim: int,
        recurrent_hidden_dim: int,
        device: torch.device,
    ) -> None:
        self.rollout_length = int(rollout_length)
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        self.recurrent_hidden_dim = int(recurrent_hidden_dim)
        self.device = device
        self.step = 0
        prefix = (self.rollout_length, self.num_envs, self.num_agents)
        self.actor_obs = torch.zeros(prefix + (int(actor_obs_dim),), device=device)
        self.critic_obs = torch.zeros(prefix + (int(critic_obs_dim),), device=device)
        self.visual_features = torch.zeros(
            prefix + (int(frame_stack), int(visual_feature_dim)), device=device
        )
        self.actions = torch.zeros(prefix + (int(action_dim),), device=device)
        self.logprobs = torch.zeros(prefix, device=device)
        self.rewards = torch.zeros(prefix, device=device)
        self.values = torch.zeros(prefix, device=device)
        self.next_values = torch.zeros(prefix, device=device)
        self.terminated = torch.zeros(prefix, device=device)
        self.truncated = torch.zeros(prefix, device=device)
        self.alive_mask = torch.zeros(prefix, device=device)
        self.next_alive_mask = torch.zeros(prefix, device=device)
        self.actor_reset_mask = torch.zeros(prefix, device=device)
        self.critic_reset_mask = torch.zeros(
            (self.rollout_length, self.num_envs), device=device
        )
        self.actor_hidden = torch.zeros(
            prefix + (self.recurrent_hidden_dim,), device=device
        )
        self.critic_hidden = torch.zeros(
            (self.rollout_length, self.num_envs, self.recurrent_hidden_dim),
            device=device,
        )
        self.advantages = torch.zeros(prefix, device=device)
        self.returns = torch.zeros(prefix, device=device)

    def reset(self) -> None:
        self.step = 0

    def add(
        self,
        *,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        visual_features: torch.Tensor,
        actions: torch.Tensor,
        logprobs: torch.Tensor,
        rewards: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        alive_mask: torch.Tensor,
        next_alive_mask: torch.Tensor,
        actor_reset_mask: torch.Tensor,
        critic_reset_mask: torch.Tensor,
        actor_hidden: torch.Tensor,
        critic_hidden: torch.Tensor,
    ) -> None:
        if self.step >= self.rollout_length:
            raise IndexError("recurrent rollout buffer is full")
        index = self.step
        values_by_name = {
            "actor_obs": actor_obs,
            "critic_obs": critic_obs,
            "visual_features": visual_features,
            "actions": actions,
            "logprobs": logprobs,
            "rewards": rewards,
            "values": values,
            "next_values": next_values,
            "terminated": terminated,
            "truncated": truncated,
            "alive_mask": alive_mask,
            "next_alive_mask": next_alive_mask,
            "actor_reset_mask": actor_reset_mask,
            "critic_reset_mask": critic_reset_mask,
            "actor_hidden": actor_hidden,
            "critic_hidden": critic_hidden,
        }
        for name, value in values_by_name.items():
            target = getattr(self, name)[index]
            target.copy_(value.detach().to(device=self.device, dtype=target.dtype))
        self.step += 1

    def compute_returns_and_advantages(self, gamma: float, gae_lambda: float) -> None:
        last_advantage = torch.zeros(
            (self.num_envs, self.num_agents), device=self.device
        )
        for index in reversed(range(self.step)):
            alive = self.alive_mask[index]
            next_alive = self.next_alive_mask[index]
            bootstrap_mask = 1.0 - self.terminated[index]
            trace_mask = 1.0 - torch.clamp(
                self.terminated[index] + self.truncated[index], 0.0, 1.0
            )
            delta = (
                self.rewards[index]
                + float(gamma)
                * self.next_values[index].detach()
                * bootstrap_mask
                * next_alive
                - self.values[index].detach()
            ) * alive
            last_advantage = (
                delta
                + float(gamma)
                * float(gae_lambda)
                * trace_mask
                * next_alive
                * last_advantage
            ) * alive
            self.advantages[index].copy_(last_advantage)
            self.returns[index].copy_(
                (last_advantage + self.values[index].detach()) * alive
            )

    def normalized_advantages(self, eps: float = 1e-8) -> torch.Tensor:
        values = self.advantages[: self.step]
        mask = self.alive_mask[: self.step]
        denom = mask.sum().clamp_min(1.0)
        mean = (values * mask).sum() / denom
        variance = ((values - mean).square() * mask).sum() / denom
        return ((values - mean) / torch.sqrt(variance + float(eps))) * mask

    @staticmethod
    def _padded_piece(
        source: torch.Tensor,
        *,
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
        length = stop - start
        piece[:length].copy_(source[start:stop, env_index])
        return piece

    def _collate_chunks(
        self,
        chunks: Sequence[Tuple[int, int, int]],
        sequence_length: int,
        normalized_advantages: torch.Tensor,
    ) -> RecurrentMiniBatch:
        def stack(source: torch.Tensor) -> torch.Tensor:
            pieces = [
                self._padded_piece(
                    source,
                    start=start,
                    stop=stop,
                    env_index=env_index,
                    sequence_length=sequence_length,
                )
                for env_index, start, stop in chunks
            ]
            return torch.stack(pieces, dim=1)

        time_mask = torch.zeros(
            (sequence_length, len(chunks)), dtype=torch.float32, device=self.device
        )
        for chunk_index, (_, start, stop) in enumerate(chunks):
            time_mask[: stop - start, chunk_index] = 1.0
        initial_actor_hidden = torch.stack(
            [self.actor_hidden[start, env_index] for env_index, start, _ in chunks],
            dim=0,
        )
        initial_critic_hidden = torch.stack(
            [self.critic_hidden[start, env_index] for env_index, start, _ in chunks],
            dim=0,
        )
        return RecurrentMiniBatch(
            actor_obs=stack(self.actor_obs),
            critic_obs=stack(self.critic_obs),
            visual_features=stack(self.visual_features),
            actions=stack(self.actions),
            old_logprobs=stack(self.logprobs),
            old_values=stack(self.values),
            advantages=stack(normalized_advantages),
            returns=stack(self.returns),
            alive_mask=stack(self.alive_mask),
            actor_reset_mask=stack(self.actor_reset_mask),
            critic_reset_mask=stack(self.critic_reset_mask),
            time_mask=time_mask,
            initial_actor_hidden=initial_actor_hidden,
            initial_critic_hidden=initial_critic_hidden,
        )

    def iter_minibatches(
        self,
        *,
        sequence_length: int,
        minibatch_size: int,
        rng: Optional[np.random.RandomState] = None,
        shuffle: bool = True,
    ) -> Iterator[RecurrentMiniBatch]:
        sequence_length = int(sequence_length)
        minibatch_size = int(minibatch_size)
        if sequence_length <= 0 or minibatch_size % sequence_length != 0:
            raise ValueError("minibatch_size must be divisible by sequence_length")
        if self.step <= 0:
            raise RuntimeError("cannot sample an empty rollout")
        chunks: List[Tuple[int, int, int]] = []
        for env_index in range(self.num_envs):
            for start in range(0, self.step, sequence_length):
                chunks.append((env_index, start, min(start + sequence_length, self.step)))
        order = np.arange(len(chunks))
        if shuffle:
            (rng if rng is not None else np.random).shuffle(order)
        chunks_per_batch = max(1, minibatch_size // sequence_length)
        normalized = self.normalized_advantages()
        for start in range(0, len(order), chunks_per_batch):
            selected = [chunks[int(index)] for index in order[start : start + chunks_per_batch]]
            yield self._collate_chunks(selected, sequence_length, normalized)

    def flattened_returns_and_mask(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.returns[: self.step], self.alive_mask[: self.step]
