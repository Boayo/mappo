from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .feature_extractor import AgentFeatureExtractor
from .popart import PopArtValueHead
from .pretrained_feature_extractor import (
    FrozenResNet18Backbone,
    PrecomputedResNetAgentFeatureExtractor,
    PretrainedAgentFeatureExtractor,
    _checkpoint_payload,
)


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
TANH_EPS = 1e-6


class MAPPOPolicyValueNet(nn.Module):
    """Continuous macro-action actor with centralized critic over fixed agent slots."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        num_agents: int,
        action_dim: int,
        agent_feature_dim: int = 128,
        actor_hidden_dim: int = 256,
        critic_hidden_dim: int = 256,
        image_channels: int = 0,
        image_height: int = 0,
        image_width: int = 0,
        share_feature_extractor: bool = False,
        image_encoder_variant: str = "scratch_cnn",
        pretrained_image_feature_dim: int = 256,
        freeze_image_backbone: bool = True,
        resnet_pretrained_checkpoint: Optional[str] = None,
        popart_enabled: bool = False,
        popart_beta: float = 0.999,
        popart_eps: float = 1e-5,
        actor_init_logstd: float = 0.0,
        share_frozen_resnet_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.num_agents = num_agents
        self.action_dim = action_dim
        self.agent_feature_dim = agent_feature_dim
        self.image_encoder_variant = image_encoder_variant
        self.share_frozen_resnet_backbone = bool(share_frozen_resnet_backbone)
        self.frame_stack = int(image_channels // 3) if image_channels > 0 else 0
        self.popart_enabled = bool(popart_enabled)
        if self.share_frozen_resnet_backbone:
            if image_encoder_variant != "resnet18_frozen":
                raise ValueError(
                    "share_frozen_resnet_backbone requires image_encoder_variant='resnet18_frozen'"
                )
            if not freeze_image_backbone:
                raise ValueError("share_frozen_resnet_backbone requires a frozen image backbone")
            if share_feature_extractor:
                raise ValueError(
                    "share_frozen_resnet_backbone keeps actor/critic branches independent; "
                    "share_feature_extractor must be disabled"
                )
            if self.frame_stack < 1 or image_channels % 3 != 0:
                raise ValueError(
                    "share_frozen_resnet_backbone requires image_channels to be a positive multiple of 3"
                )
        self.shared_image_backbone = (
            FrozenResNet18Backbone() if self.share_frozen_resnet_backbone else None
        )
        self.actor_encoder = self._build_encoder(
            encoder_variant=image_encoder_variant,
            vector_input_dim=actor_obs_dim,
            output_dim=agent_feature_dim,
            image_channels=image_channels,
            image_height=image_height,
            image_width=image_width,
            vector_hidden_dim=actor_hidden_dim,
            pretrained_image_feature_dim=pretrained_image_feature_dim,
            freeze_image_backbone=freeze_image_backbone,
            precomputed_resnet_features=self.share_frozen_resnet_backbone,
        )
        self.critic_encoder = (
            self.actor_encoder
            if share_feature_extractor
            else self._build_encoder(
                encoder_variant=image_encoder_variant,
                vector_input_dim=critic_obs_dim,
                output_dim=agent_feature_dim,
                image_channels=image_channels,
                image_height=image_height,
                image_width=image_width,
                vector_hidden_dim=critic_hidden_dim,
                pretrained_image_feature_dim=pretrained_image_feature_dim,
                freeze_image_backbone=freeze_image_backbone,
                precomputed_resnet_features=self.share_frozen_resnet_backbone,
            )
        )
        self._load_resnet_pretrained_checkpoint(resnet_pretrained_checkpoint)
        self.actor_mean_head = nn.Sequential(
            nn.Linear(agent_feature_dim, actor_hidden_dim),
            nn.ReLU(),
            nn.Linear(actor_hidden_dim, action_dim),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, 1, action_dim), float(actor_init_logstd)))
        self.global_input_dim = num_agents * agent_feature_dim
        self.critic_head = nn.Sequential(
            nn.Linear(self.global_input_dim, critic_hidden_dim),
            nn.ReLU(),
            nn.Linear(critic_hidden_dim, critic_hidden_dim),
            nn.ReLU(),
            PopArtValueHead(
                critic_hidden_dim,
                num_agents,
                enabled=popart_enabled,
                beta=popart_beta,
                eps=popart_eps,
            ),
        )

    @staticmethod
    def _build_encoder(
        *,
        encoder_variant: str,
        vector_input_dim: int,
        output_dim: int,
        image_channels: int,
        image_height: int,
        image_width: int,
        vector_hidden_dim: int,
        pretrained_image_feature_dim: int,
        freeze_image_backbone: bool,
        precomputed_resnet_features: bool = False,
    ) -> nn.Module:
        if encoder_variant == "scratch_cnn":
            return AgentFeatureExtractor(
                vector_input_dim=vector_input_dim,
                output_dim=output_dim,
                image_channels=image_channels,
                image_height=image_height,
                image_width=image_width,
                vector_hidden_dim=vector_hidden_dim,
            )
        if encoder_variant == "resnet18_frozen":
            if precomputed_resnet_features:
                return PrecomputedResNetAgentFeatureExtractor(
                    vector_input_dim=vector_input_dim,
                    output_dim=output_dim,
                    frame_stack=image_channels // 3,
                    pretrained_image_feature_dim=pretrained_image_feature_dim,
                    vector_hidden_dim=vector_hidden_dim,
                )
            return PretrainedAgentFeatureExtractor(
                vector_input_dim=vector_input_dim,
                output_dim=output_dim,
                image_channels=image_channels,
                pretrained_image_feature_dim=pretrained_image_feature_dim,
                vector_hidden_dim=vector_hidden_dim,
                freeze_backbone=freeze_image_backbone,
            )
        raise ValueError(f"Unsupported image_encoder_variant: {encoder_variant!r}")

    @staticmethod
    def _image_encoder_from_agent_encoder(encoder: nn.Module):
        return getattr(encoder, "image_encoder", None)

    def _resnet_image_encoders(self) -> list[nn.Module]:
        encoders = []
        for agent_encoder in (self.actor_encoder, self.critic_encoder):
            image_encoder = self._image_encoder_from_agent_encoder(agent_encoder)
            if image_encoder is not None and image_encoder not in encoders:
                encoders.append(image_encoder)
        return encoders

    def _load_resnet_pretrained_checkpoint(self, checkpoint_path: Optional[str]) -> None:
        if not checkpoint_path:
            return
        if self.shared_image_backbone is not None:
            payload = _checkpoint_payload(checkpoint_path)
            self.shared_image_backbone.load_pretrained_payload(payload)
            for encoder in (self.actor_encoder, self.critic_encoder):
                loader = getattr(encoder, "load_projection_payload", None)
                if callable(loader):
                    loader(payload)
            return
        for image_encoder in self._resnet_image_encoders():
            loader = getattr(image_encoder, "load_pretrained_checkpoint", None)
            if not callable(loader):
                raise ValueError(
                    "resnet_pretrained_checkpoint can only be used with a pretrained ResNet image encoder"
                )
            loader(checkpoint_path)

    def configure_resnet_backbones(self, *, actor_scope: str = "frozen", critic_scope: str = "frozen") -> None:
        if self.shared_image_backbone is not None:
            if actor_scope not in {"none", "frozen"} or critic_scope not in {"none", "frozen"}:
                raise ValueError(
                    "A shared cached ResNet backbone is permanently frozen and cannot enable layer4 training"
                )
            self.shared_image_backbone.train(False)
            return
        actor_image_encoder = self._image_encoder_from_agent_encoder(self.actor_encoder)
        critic_image_encoder = self._image_encoder_from_agent_encoder(self.critic_encoder)
        if actor_image_encoder is not None:
            actor_image_encoder.set_trainable_scope(actor_scope)
        if critic_image_encoder is not None and critic_image_encoder is not actor_image_encoder:
            critic_image_encoder.set_trainable_scope(critic_scope)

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

    def _squashed_logprob(
        self,
        dist: Normal,
        raw_action: torch.Tensor,
        squashed_action: torch.Tensor,
    ) -> torch.Tensor:
        base_logprob = dist.log_prob(raw_action)
        correction = self._tanh_log_det_jacobian(raw_action)
        return (base_logprob - correction).sum(dim=-1)

    def encode_agents(
        self,
        vector_obs: torch.Tensor,
        image_obs: Optional[torch.Tensor],
        encoder: AgentFeatureExtractor,
        visual_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, num_agents, _ = vector_obs.shape
        flat_vector = vector_obs.reshape(batch_size * num_agents, -1)
        if self.shared_image_backbone is not None:
            if visual_features is None:
                if image_obs is None:
                    raise ValueError("raw images or precomputed visual_features are required")
                visual_features = self.encode_visual_features(image_obs)
            flat_features = visual_features.reshape(
                batch_size * num_agents,
                *visual_features.shape[-2:],
            )
            encoded = encoder(flat_vector, flat_features)
        else:
            flat_image = None
            if image_obs is not None:
                flat_image = image_obs.reshape(batch_size * num_agents, *image_obs.shape[2:])
            encoded = encoder(flat_vector, flat_image)
        return encoded.reshape(batch_size, num_agents, -1)

    def encode_visual_features(self, image_obs: torch.Tensor) -> torch.Tensor:
        """Encode all stacked RGB frames once with the shared frozen backbone."""
        if self.shared_image_backbone is None:
            raise RuntimeError("encode_visual_features requires share_frozen_resnet_backbone=True")
        if image_obs.ndim != 5:
            raise ValueError(f"Expected [B, agents, channels, H, W], got {tuple(image_obs.shape)}")
        if int(image_obs.shape[2]) != self.frame_stack * 3:
            raise ValueError(
                f"Expected {self.frame_stack * 3} image channels, got {image_obs.shape[2]}"
            )
        batch_size, num_agents, _, height, width = image_obs.shape
        frames = image_obs.reshape(
            batch_size,
            num_agents,
            self.frame_stack,
            3,
            height,
            width,
        )
        flat_frames = frames.reshape(batch_size * num_agents * self.frame_stack, 3, height, width)
        features = self.shared_image_backbone(flat_frames)
        return features.reshape(batch_size, num_agents, self.frame_stack, -1)

    def encode_new_visual_frame(self, image_obs: torch.Tensor) -> torch.Tensor:
        """Encode only the newest RGB frame from a stacked observation."""
        if self.shared_image_backbone is None:
            raise RuntimeError("encode_new_visual_frame requires share_frozen_resnet_backbone=True")
        if image_obs.ndim != 5:
            raise ValueError(f"Expected [B, agents, channels, H, W], got {tuple(image_obs.shape)}")
        newest = image_obs[:, :, -3:, :, :]
        batch_size, num_agents, _, height, width = newest.shape
        features = self.shared_image_backbone(
            newest.reshape(batch_size * num_agents, 3, height, width)
        )
        return features.reshape(batch_size, num_agents, -1)

    def actor_params(
        self,
        actor_vector_obs: torch.Tensor,
        actor_image_obs: Optional[torch.Tensor] = None,
        visual_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encode_agents(
            actor_vector_obs,
            actor_image_obs,
            self.actor_encoder,
            visual_features=visual_features,
        )
        mean = self.actor_mean_head(encoded.reshape(-1, encoded.shape[-1]))
        mean = mean.reshape(actor_vector_obs.shape[0], self.num_agents, self.action_dim)
        log_std = self.actor_logstd.expand(actor_vector_obs.shape[0], self.num_agents, self.action_dim)
        log_std = log_std.clamp(min=LOG_STD_MIN, max=LOG_STD_MAX)
        return mean, log_std

    def critic_values(
        self,
        critic_vector_obs: torch.Tensor,
        critic_image_obs: Optional[torch.Tensor] = None,
        visual_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        encoded = self.encode_agents(
            critic_vector_obs,
            critic_image_obs,
            self.critic_encoder,
            visual_features=visual_features,
        )
        flattened = encoded.reshape(encoded.shape[0], -1)
        values = self.critic_head(flattened)
        return values.reshape(critic_vector_obs.shape[0], self.num_agents)

    def normalize_value_targets(self, values: torch.Tensor) -> torch.Tensor:
        return self.critic_head[-1].normalize(values)

    def update_value_normalizer(self, values: torch.Tensor, alive_mask: torch.Tensor) -> None:
        self.critic_head[-1].update(values, alive_mask)

    def _migrate_legacy_shared_resnet_state(
        self,
        state_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if self.shared_image_backbone is None or "shared_image_backbone.mean" in state_dict:
            return dict(state_dict)
        migrated = dict(state_dict)
        actor_backbone_prefix = "actor_encoder.image_encoder.backbone."
        critic_backbone_prefix = "critic_encoder.image_encoder.backbone."
        actor_backbone = {
            key[len(actor_backbone_prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(actor_backbone_prefix)
        }
        critic_backbone = {
            key[len(critic_backbone_prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(critic_backbone_prefix)
        }
        if not actor_backbone:
            return migrated
        if set(actor_backbone) != set(critic_backbone):
            raise RuntimeError("Legacy actor/critic ResNet backbone keys differ and cannot be merged")
        unequal = [
            key
            for key in actor_backbone
            if not torch.equal(actor_backbone[key], critic_backbone[key])
        ]
        if unequal:
            raise RuntimeError(
                "Legacy actor/critic ResNet backbones differ and cannot be merged safely; "
                f"first unequal keys={unequal[:5]}"
            )
        for key in list(migrated):
            if key.startswith(actor_backbone_prefix) or key.startswith(critic_backbone_prefix):
                migrated.pop(key)
        for key, value in actor_backbone.items():
            migrated[f"shared_image_backbone.backbone.{key}"] = value
        for buffer_name in ("mean", "std"):
            actor_key = f"actor_encoder.image_encoder.{buffer_name}"
            critic_key = f"critic_encoder.image_encoder.{buffer_name}"
            if actor_key in migrated:
                migrated[f"shared_image_backbone.{buffer_name}"] = migrated.pop(actor_key)
            migrated.pop(critic_key, None)
        projection_mappings = {
            "actor_encoder.image_encoder.proj.": "actor_encoder.visual_projection.",
            "critic_encoder.image_encoder.proj.": "critic_encoder.visual_projection.",
        }
        for old_prefix, new_prefix in projection_mappings.items():
            for key in list(migrated):
                if key.startswith(old_prefix):
                    migrated[new_prefix + key[len(old_prefix) :]] = migrated.pop(key)
        return migrated

    def load_state_dict_compat(self, state_dict: dict[str, torch.Tensor]) -> None:
        state_dict = self._migrate_legacy_shared_resnet_state(state_dict)
        incompatible = super().load_state_dict(state_dict, strict=False)
        allowed_missing = self.critic_head[-1].allowed_missing_state_keys("critic_head.4")
        if self.shared_image_backbone is not None:
            allowed_missing.update(
                {"shared_image_backbone.mean", "shared_image_backbone.std"}
            )
        missing = sorted(set(incompatible.missing_keys) - allowed_missing)
        unexpected = sorted(set(incompatible.unexpected_keys))
        if missing or unexpected:
            problems = []
            if missing:
                problems.append(f"missing keys: {missing}")
            if unexpected:
                problems.append(f"unexpected keys: {unexpected}")
            raise RuntimeError("Incompatible MAPPOPolicyValueNet checkpoint state_dict: " + "; ".join(problems))

    def get_action_and_value(
        self,
        actor_vector_obs: torch.Tensor,
        critic_vector_obs: torch.Tensor,
        actor_image_obs: Optional[torch.Tensor] = None,
        critic_image_obs: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        visual_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.shared_image_backbone is not None and visual_features is None:
            source_images = actor_image_obs if actor_image_obs is not None else critic_image_obs
            if source_images is None:
                raise ValueError("raw images or precomputed visual_features are required")
            visual_features = self.encode_visual_features(source_images)
        mean, log_std = self.actor_params(
            actor_vector_obs,
            actor_image_obs,
            visual_features=visual_features,
        )
        std = log_std.exp()
        dist = Normal(mean, std)

        if action is None:
            raw_action = dist.rsample()
            action = self.squash_action(raw_action)
        else:
            action = action.clamp(min=-1.0 + TANH_EPS, max=1.0 - TANH_EPS)
            raw_action = self.unsquash_action(action)

        logprob = self._squashed_logprob(dist, raw_action, action)

        entropy_raw = dist.rsample()
        entropy_action = self.squash_action(entropy_raw)
        entropy = -self._squashed_logprob(dist, entropy_raw, entropy_action)

        value = self.critic_values(
            critic_vector_obs,
            critic_image_obs,
            visual_features=visual_features,
        )
        return action, logprob, entropy, value, mean, log_std
