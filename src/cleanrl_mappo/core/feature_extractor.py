from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class ImageFeatureExtractor(nn.Module):
    """Shared CNN used only when raw image observations are enabled."""

    def __init__(self, input_channels: int, output_dim: int, image_height: int = 0, image_width: int = 0) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.proj: Optional[nn.Linear] = None
        self.output_dim = output_dim
        if image_height > 0 and image_width > 0:
            self._materialize_proj(image_height, image_width)

    def _materialize_proj(self, image_height: int, image_width: int, device: Optional[torch.device] = None) -> None:
        sample = torch.zeros(1, self.input_channels, image_height, image_width, device=device)
        with torch.no_grad():
            features = self.conv(sample)
        self.proj = nn.Linear(features.shape[-1], self.output_dim).to(sample.device)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.conv(images)
        if self.proj is None:
            self.proj = nn.Linear(x.shape[-1], self.output_dim).to(x.device)
        return torch.relu(self.proj(x))


class AgentFeatureExtractor(nn.Module):
    """Encodes per-agent observations before actor/critic fusion."""

    def __init__(
        self,
        vector_input_dim: int,
        output_dim: int,
        image_channels: int = 0,
        image_height: int = 0,
        image_width: int = 0,
        vector_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.image_encoder = (
            ImageFeatureExtractor(image_channels, output_dim, image_height=image_height, image_width=image_width)
            if image_channels > 0
            else None
        )
        self.vector_encoder = nn.Sequential(
            nn.Linear(vector_input_dim, vector_hidden_dim),
            nn.ReLU(),
            nn.Linear(vector_hidden_dim, output_dim),
            nn.ReLU(),
        )
        fusion_input_dim = output_dim * (2 if self.image_encoder is not None else 1)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, output_dim),
            nn.ReLU(),
        )
        self.output_dim = output_dim

    def forward(
        self,
        vector_obs: torch.Tensor,
        image_obs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        vector_features = self.vector_encoder(vector_obs)
        if self.image_encoder is None:
            return vector_features
        if image_obs is None:
            raise ValueError("image_obs is required when the image encoder is enabled")
        image_features = self.image_encoder(image_obs)
        fused = torch.cat([vector_features, image_features], dim=-1)
        return self.fusion(fused)
