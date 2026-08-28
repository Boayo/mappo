from __future__ import annotations

from typing import Iterable, Optional

import torch


class FrozenVisualFeatureCache:
    """Rolling per-environment, per-agent cache of frozen frame features."""

    def __init__(self, model) -> None:
        if getattr(model, "shared_image_backbone", None) is None:
            raise ValueError("FrozenVisualFeatureCache requires a shared frozen image backbone")
        self.model = model
        self._features: Optional[torch.Tensor] = None
        self._image_signature = None

    @property
    def features(self) -> torch.Tensor:
        if self._features is None:
            raise RuntimeError("Visual feature cache has not been initialized")
        return self._features

    def clear(self) -> None:
        self._features = None
        self._image_signature = None

    def initialize(self, stacked_images: torch.Tensor) -> torch.Tensor:
        self._features = self.model.encode_visual_features(stacked_images).detach()
        self._image_signature = tuple(stacked_images.shape[2:])
        return self._features

    def advance(self, stacked_images: torch.Tensor) -> torch.Tensor:
        if self._features is None:
            return self.initialize(stacked_images)
        expected_prefix = tuple(stacked_images.shape[:2])
        if (
            tuple(self._features.shape[:2]) != expected_prefix
            or self._image_signature != tuple(stacked_images.shape[2:])
        ):
            return self.initialize(stacked_images)
        newest = self.model.encode_new_visual_frame(stacked_images).detach()
        self._features = torch.cat([self._features[:, :, 1:, :], newest.unsqueeze(2)], dim=2)
        return self._features

    def reset_envs(
        self,
        stacked_images: torch.Tensor,
        env_indices: Iterable[int],
    ) -> torch.Tensor:
        indices = sorted({int(index) for index in env_indices})
        if not indices:
            return self.features
        if self._features is None:
            return self.initialize(stacked_images)
        if self._image_signature != tuple(stacked_images.shape[2:]):
            return self.initialize(stacked_images)
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device=stacked_images.device)
        reset_images = stacked_images.index_select(0, index_tensor)
        reset_features = self.model.encode_visual_features(reset_images).detach()
        self._features.index_copy_(0, index_tensor, reset_features)
        return self._features

    def reset_agents(
        self,
        stacked_images: torch.Tensor,
        reset_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self._features is None:
            return self.initialize(stacked_images)
        if self._image_signature != tuple(stacked_images.shape[2:]):
            return self.initialize(stacked_images)
        mask = reset_mask.to(device=stacked_images.device, dtype=torch.bool)
        if tuple(mask.shape) != tuple(stacked_images.shape[:2]):
            raise ValueError(
                f"Agent reset mask must have shape {tuple(stacked_images.shape[:2])}, "
                f"got {tuple(mask.shape)}"
            )
        coordinates = mask.nonzero(as_tuple=False)
        if coordinates.numel() == 0:
            return self._features
        selected_images = stacked_images[coordinates[:, 0], coordinates[:, 1]].unsqueeze(1)
        selected_features = self.model.encode_visual_features(selected_images)[:, 0]
        self._features[coordinates[:, 0], coordinates[:, 1]] = selected_features
        return self._features
