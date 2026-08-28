from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from cleanrl_mappo.core.popart import PopArtValueHead
from cleanrl_mappo.core.pretrained_feature_extractor import (
    FrozenResNet18Backbone,
    PrecomputedResNetAgentFeatureExtractor,
    _checkpoint_payload,
)


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
TANH_EPS = 1e-6


class RPSMAPPOPolicy(nn.Module):
    """Parameter-shared recurrent actor with a recurrent centralized critic."""

    def __init__(
        self,
        *,
        actor_obs_dim: int,
        critic_obs_dim: int,
        num_agents: int = 2,
        action_dim: int = 2,
        frame_stack: int = 3,
        agent_feature_dim: int = 128,
        vector_hidden_dim: int = 256,
        visual_projection_dim: int = 256,
        recurrent_hidden_dim: int = 256,
        actor_init_logstd: float = -1.5,
        popart_enabled: bool = True,
        popart_beta: float = 0.999,
        popart_eps: float = 1e-5,
        resnet_pretrained_checkpoint: Optional[str] = None,
        shared_image_backbone: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.action_dim = int(action_dim)
        self.frame_stack = int(frame_stack)
        self.agent_feature_dim = int(agent_feature_dim)
        self.recurrent_hidden_dim = int(recurrent_hidden_dim)
        if self.num_agents <= 0 or self.action_dim != 2 or self.frame_stack <= 0:
            raise ValueError("RPSMAPPOPolicy requires agents>0, action_dim=2, and frame_stack>0")

        self.shared_image_backbone = (
            FrozenResNet18Backbone()
            if shared_image_backbone is None
            else shared_image_backbone
        )
        feature_dim = int(getattr(self.shared_image_backbone, "feature_dim", 512))
        for parameter in self.shared_image_backbone.parameters():
            parameter.requires_grad = False
        self.shared_image_backbone.eval()

        encoder_kwargs = dict(
            output_dim=self.agent_feature_dim,
            frame_stack=self.frame_stack,
            pretrained_image_feature_dim=int(visual_projection_dim),
            vector_hidden_dim=int(vector_hidden_dim),
            backbone_feature_dim=feature_dim,
        )
        self.actor_encoder = PrecomputedResNetAgentFeatureExtractor(
            vector_input_dim=int(actor_obs_dim), **encoder_kwargs
        )
        self.critic_encoder = PrecomputedResNetAgentFeatureExtractor(
            vector_input_dim=int(critic_obs_dim), **encoder_kwargs
        )
        self.actor_gru = nn.GRU(self.agent_feature_dim, self.recurrent_hidden_dim, num_layers=1)
        self.critic_gru = nn.GRU(
            self.num_agents * self.agent_feature_dim,
            self.recurrent_hidden_dim,
            num_layers=1,
        )
        self.actor_mean_head = nn.Sequential(
            nn.Linear(self.recurrent_hidden_dim, int(vector_hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(vector_hidden_dim), self.action_dim),
        )
        self.actor_logstd = nn.Parameter(
            torch.full((1, 1, 1, self.action_dim), float(actor_init_logstd))
        )
        self.critic_body = nn.Sequential(
            nn.Linear(self.recurrent_hidden_dim, int(vector_hidden_dim)),
            nn.ReLU(),
        )
        self.value_head = PopArtValueHead(
            int(vector_hidden_dim),
            self.num_agents,
            enabled=bool(popart_enabled),
            beta=float(popart_beta),
            eps=float(popart_eps),
        )
        self.popart_enabled = bool(popart_enabled)
        self._initialize_recurrent_parameters()
        if resnet_pretrained_checkpoint:
            self.load_resnet_pretrained_checkpoint(resnet_pretrained_checkpoint)

    def _initialize_recurrent_parameters(self) -> None:
        for gru in (self.actor_gru, self.critic_gru):
            for name, parameter in gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(parameter)
                elif "bias" in name:
                    nn.init.zeros_(parameter)

    def train(self, mode: bool = True):
        super().train(mode)
        self.shared_image_backbone.eval()
        for parameter in self.shared_image_backbone.parameters():
            parameter.requires_grad = False
        return self

    @staticmethod
    def squash_action(raw_action: torch.Tensor) -> torch.Tensor:
        return torch.tanh(raw_action)

    @staticmethod
    def unsquash_action(action: torch.Tensor) -> torch.Tensor:
        clipped = action.clamp(min=-1.0 + TANH_EPS, max=1.0 - TANH_EPS)
        return 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))

    @staticmethod
    def _tanh_log_det_jacobian(raw_action: torch.Tensor) -> torch.Tensor:
        return 2.0 * (math.log(2.0) - raw_action - F.softplus(-2.0 * raw_action))

    @classmethod
    def _squashed_logprob(
        cls, dist: Normal, raw_action: torch.Tensor
    ) -> torch.Tensor:
        return (dist.log_prob(raw_action) - cls._tanh_log_det_jacobian(raw_action)).sum(-1)

    def load_resnet_pretrained_checkpoint(self, checkpoint_path: str) -> None:
        checkpoint = Path(checkpoint_path).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError("Offline ResNet checkpoint does not exist: {}".format(checkpoint))
        payload: Any = _checkpoint_payload(str(checkpoint))
        loader = getattr(self.shared_image_backbone, "load_pretrained_payload", None)
        if not callable(loader):
            raise TypeError("shared_image_backbone does not support checkpoint loading")
        loader(payload)
        actor_loaded = self.actor_encoder.load_projection_payload(payload)
        critic_loaded = self.critic_encoder.load_projection_payload(payload)
        if not actor_loaded or not critic_loaded:
            raise RuntimeError(
                "Offline ResNet checkpoint must contain the trained temporal projection"
            )

    def initial_actor_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(
            int(batch_size), self.num_agents, self.recurrent_hidden_dim, device=device
        )

    def initial_critic_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(int(batch_size), self.recurrent_hidden_dim, device=device)

    def encode_visual_features(self, image_obs: torch.Tensor) -> torch.Tensor:
        if image_obs.ndim != 5:
            raise ValueError("Expected images [B, agents, channels, H, W]")
        expected_channels = self.frame_stack * 3
        if int(image_obs.shape[2]) != expected_channels:
            raise ValueError(
                "Expected {} stacked image channels, got {}".format(
                    expected_channels, image_obs.shape[2]
                )
            )
        batch, agents, _, height, width = image_obs.shape
        frames = image_obs.reshape(batch, agents, self.frame_stack, 3, height, width)
        flat = frames.reshape(batch * agents * self.frame_stack, 3, height, width)
        features = self.shared_image_backbone(flat).detach()
        return features.reshape(batch, agents, self.frame_stack, -1)

    def encode_new_visual_frame(self, image_obs: torch.Tensor) -> torch.Tensor:
        if image_obs.ndim != 5:
            raise ValueError("Expected images [B, agents, channels, H, W]")
        newest = image_obs[:, :, -3:, :, :]
        batch, agents, _, height, width = newest.shape
        features = self.shared_image_backbone(
            newest.reshape(batch * agents, 3, height, width)
        ).detach()
        return features.reshape(batch, agents, -1)

    @staticmethod
    def _encode_agents(
        vector_obs: torch.Tensor,
        visual_features: torch.Tensor,
        encoder: nn.Module,
    ) -> torch.Tensor:
        if vector_obs.shape[:-1] != visual_features.shape[:-2]:
            raise ValueError(
                "vector/visual prefixes differ: {} vs {}".format(
                    tuple(vector_obs.shape[:-1]), tuple(visual_features.shape[:-2])
                )
            )
        prefix = vector_obs.shape[:-1]
        encoded = encoder(
            vector_obs.reshape(-1, vector_obs.shape[-1]),
            visual_features.reshape(-1, visual_features.shape[-2], visual_features.shape[-1]),
        )
        return encoded.reshape(*prefix, -1)

    def _actor_recurrent(
        self,
        features: torch.Tensor,
        hidden: torch.Tensor,
        reset_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 4:
            raise ValueError("Actor features must be [T, B, agents, feature_dim]")
        time_steps, batch_size, num_agents, _ = features.shape
        if num_agents != self.num_agents:
            raise ValueError("Unexpected actor agent count")
        if hidden.shape != (batch_size, num_agents, self.recurrent_hidden_dim):
            raise ValueError("Unexpected actor hidden shape: {}".format(tuple(hidden.shape)))
        state = hidden.reshape(1, batch_size * num_agents, self.recurrent_hidden_dim)
        outputs = []
        for index in range(time_steps):
            carry = reset_mask[index].reshape(1, batch_size * num_agents, 1).to(state.dtype)
            state = state * carry
            output, state = self.actor_gru(
                features[index].reshape(1, batch_size * num_agents, -1), state
            )
            outputs.append(output.reshape(batch_size, num_agents, self.recurrent_hidden_dim))
        stacked = torch.stack(outputs, dim=0)
        return stacked, state.reshape(batch_size, num_agents, self.recurrent_hidden_dim)

    def _critic_recurrent(
        self,
        features: torch.Tensor,
        hidden: torch.Tensor,
        reset_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 4:
            raise ValueError("Critic features must be [T, B, agents, feature_dim]")
        time_steps, batch_size, num_agents, feature_dim = features.shape
        if num_agents != self.num_agents:
            raise ValueError("Unexpected critic agent count")
        if hidden.shape != (batch_size, self.recurrent_hidden_dim):
            raise ValueError("Unexpected critic hidden shape: {}".format(tuple(hidden.shape)))
        state = hidden.unsqueeze(0)
        outputs = []
        joint = features.reshape(time_steps, batch_size, num_agents * feature_dim)
        for index in range(time_steps):
            state = state * reset_mask[index].reshape(1, batch_size, 1).to(state.dtype)
            output, state = self.critic_gru(joint[index : index + 1], state)
            outputs.append(output.squeeze(0))
        return torch.stack(outputs, dim=0), state.squeeze(0)

    def get_action_and_value_sequence(
        self,
        actor_vector_obs: torch.Tensor,
        critic_vector_obs: torch.Tensor,
        visual_features: torch.Tensor,
        actor_hidden: torch.Tensor,
        critic_hidden: torch.Tensor,
        actor_reset_mask: torch.Tensor,
        critic_reset_mask: torch.Tensor,
        *,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        actor_features = self._encode_agents(
            actor_vector_obs, visual_features, self.actor_encoder
        )
        critic_features = self._encode_agents(
            critic_vector_obs, visual_features, self.critic_encoder
        )
        actor_output, next_actor_hidden = self._actor_recurrent(
            actor_features, actor_hidden, actor_reset_mask
        )
        critic_output, next_critic_hidden = self._critic_recurrent(
            critic_features, critic_hidden, critic_reset_mask
        )
        mean = self.actor_mean_head(actor_output)
        log_std = self.actor_logstd.expand(*mean.shape).clamp(LOG_STD_MIN, LOG_STD_MAX)
        dist = Normal(mean, log_std.exp())
        if action is None:
            raw_action = mean if deterministic else dist.rsample()
            selected_action = self.squash_action(raw_action)
        else:
            selected_action = action.clamp(-1.0 + TANH_EPS, 1.0 - TANH_EPS)
            raw_action = self.unsquash_action(selected_action)
        logprob = self._squashed_logprob(dist, raw_action)
        entropy = dist.entropy().sum(-1)
        values = self.value_head(self.critic_body(critic_output))
        return (
            selected_action,
            logprob,
            entropy,
            values,
            mean,
            log_std,
            next_actor_hidden,
            next_critic_hidden,
        )

    def get_action_and_value_step(
        self,
        actor_vector_obs: torch.Tensor,
        critic_vector_obs: torch.Tensor,
        visual_features: torch.Tensor,
        actor_hidden: torch.Tensor,
        critic_hidden: torch.Tensor,
        actor_reset_mask: torch.Tensor,
        critic_reset_mask: torch.Tensor,
        *,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ):
        outputs = self.get_action_and_value_sequence(
            actor_vector_obs.unsqueeze(0),
            critic_vector_obs.unsqueeze(0),
            visual_features.unsqueeze(0),
            actor_hidden,
            critic_hidden,
            actor_reset_mask.unsqueeze(0),
            critic_reset_mask.unsqueeze(0),
            action=None if action is None else action.unsqueeze(0),
            deterministic=deterministic,
        )
        return tuple(item.squeeze(0) if index < 6 else item for index, item in enumerate(outputs))

    def critic_values_step(
        self,
        critic_vector_obs: torch.Tensor,
        visual_features: torch.Tensor,
        critic_hidden: torch.Tensor,
        critic_reset_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        critic_features = self._encode_agents(
            critic_vector_obs.unsqueeze(0),
            visual_features.unsqueeze(0),
            self.critic_encoder,
        )
        output, next_hidden = self._critic_recurrent(
            critic_features,
            critic_hidden,
            critic_reset_mask.unsqueeze(0),
        )
        values = self.value_head(self.critic_body(output.squeeze(0)))
        return values, next_hidden

    def normalize_value_targets(self, values: torch.Tensor) -> torch.Tensor:
        return self.value_head.normalize(values)

    def update_value_normalizer(self, values: torch.Tensor, alive_mask: torch.Tensor) -> None:
        flat_values = values.reshape(-1, self.num_agents)
        flat_mask = alive_mask.reshape(-1, self.num_agents)
        self.value_head.update(flat_values, flat_mask)
