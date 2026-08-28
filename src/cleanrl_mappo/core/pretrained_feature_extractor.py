from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import torch
from torch import nn
from torch.nn import functional as F


def _load_resnet18_backbone() -> nn.Module:
    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:  # pragma: no cover - depends on local optional dependency
        raise ImportError(
            "resnet18_frozen requires torchvision to be installed in the active Python environment."
        ) from exc
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    return nn.Sequential(*list(model.children())[:-1])


def _freeze_batchnorm(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()
            for param in child.parameters():
                param.requires_grad = False


class PretrainedImageFeatureExtractor(nn.Module):
    """Frozen pretrained RGB encoder backed by ImageNet ResNet-18.

    Supports arbitrary frame stacks as long as the channel count is a multiple
    of 3. Each RGB frame is encoded independently with the shared pretrained
    backbone, then the per-frame features are concatenated in temporal order
    before the final projection.
    """

    def __init__(
        self,
        input_channels: int,
        output_dim: int,
        *,
        freeze_backbone: bool = True,
        resize_height: int = 128,
        resize_width: int = 320,
        freeze_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        self.input_channels = int(input_channels)
        if self.input_channels <= 0 or self.input_channels % 3 != 0:
            raise ValueError(
                "resnet18_frozen requires image_channels to be a positive multiple of 3, got {}".format(
                    input_channels
                )
            )
        self.frame_stack = self.input_channels // 3
        self.output_dim = int(output_dim)
        self.freeze_backbone = bool(freeze_backbone)
        self.resize_size = (int(resize_height), int(resize_width))
        self.freeze_batchnorm = bool(freeze_batchnorm)
        self.backbone = _load_resnet18_backbone()
        self.proj = nn.Linear(512 * self.frame_stack, self.output_dim)
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )
        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()
        if self.freeze_batchnorm:
            _freeze_batchnorm(self.backbone)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        if self.freeze_batchnorm:
            _freeze_batchnorm(self.backbone)
        return self

    def set_backbone_frozen(self, frozen: bool) -> None:
        self.freeze_backbone = bool(frozen)
        for param in self.backbone.parameters():
            param.requires_grad = not self.freeze_backbone
        if self.freeze_backbone:
            self.backbone.eval()
        if self.freeze_batchnorm:
            _freeze_batchnorm(self.backbone)

    def set_trainable_scope(self, scope: str) -> None:
        normalized = str(scope).strip().lower()
        if normalized in {"none", "frozen"}:
            self.set_backbone_frozen(True)
            return
        if normalized != "layer4":
            raise ValueError(f"Unsupported ResNet trainable scope: {scope!r}")
        self.freeze_backbone = False
        for param in self.backbone.parameters():
            param.requires_grad = False
        layer4 = self.backbone[7]
        for param in layer4.parameters():
            param.requires_grad = True
        if self.freeze_batchnorm:
            _freeze_batchnorm(self.backbone)

    def load_pretrained_checkpoint(self, checkpoint_path: str) -> None:
        payload = torch.load(str(Path(checkpoint_path).expanduser()), map_location="cpu")
        if isinstance(payload, dict) and "image_encoder" in payload:
            state_dict = payload["image_encoder"]
            incompatible = self.load_state_dict(state_dict, strict=False)
            allowed_missing = {"mean", "std"}
            missing = sorted(set(incompatible.missing_keys) - allowed_missing)
            unexpected = sorted(incompatible.unexpected_keys)
            if missing or unexpected:
                raise RuntimeError(
                    f"Incompatible ResNet image encoder checkpoint {checkpoint_path}: "
                    f"missing={missing}, unexpected={unexpected}"
                )
            return
        if isinstance(payload, dict) and "backbone" in payload:
            self.backbone.load_state_dict(payload["backbone"])
            if "proj" in payload:
                self.proj.load_state_dict(payload["proj"])
            return
        if isinstance(payload, dict):
            self.backbone.load_state_dict(payload)
            return
        raise TypeError(f"Unsupported ResNet checkpoint payload type: {type(payload)!r}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(f"Expected image tensor with shape [B, C, H, W], got {tuple(images.shape)}")
        if int(images.shape[1]) != self.input_channels:
            raise ValueError(
                "resnet18_frozen expected image_channels == {} at runtime, got {}".format(
                    self.input_channels,
                    images.shape[1],
                )
            )
        batch_size = int(images.shape[0])
        x = images.reshape(batch_size * self.frame_stack, 3, images.shape[2], images.shape[3])
        x = F.interpolate(x, size=self.resize_size, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        grad_context = torch.no_grad() if self.freeze_backbone else nullcontext()
        with grad_context:
            features = self.backbone(x)
        flattened = torch.flatten(features, start_dim=1).reshape(batch_size, self.frame_stack * 512)
        return torch.relu(self.proj(flattened))


def _checkpoint_payload(checkpoint_path: str) -> Any:
    return torch.load(str(Path(checkpoint_path).expanduser()), map_location="cpu")


def _image_encoder_state(payload: Any) -> Optional[dict]:
    if not isinstance(payload, dict):
        return None
    state = payload.get("image_encoder")
    if isinstance(state, dict):
        return state
    return payload


def _backbone_state(payload: Any) -> dict:
    if isinstance(payload, dict) and isinstance(payload.get("backbone"), dict):
        return payload["backbone"]
    state = _image_encoder_state(payload)
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported ResNet checkpoint payload type: {type(payload)!r}")
    prefixed = {
        key[len("backbone.") :]: value
        for key, value in state.items()
        if key.startswith("backbone.")
    }
    return prefixed if prefixed else state


def _projection_state(payload: Any) -> Optional[dict]:
    if isinstance(payload, dict) and isinstance(payload.get("proj"), dict):
        return payload["proj"]
    state = _image_encoder_state(payload)
    if not isinstance(state, dict):
        return None
    prefixed = {
        key[len("proj.") :]: value
        for key, value in state.items()
        if key.startswith("proj.")
    }
    return prefixed or None


class FrozenResNet18Backbone(nn.Module):
    """One permanently frozen ResNet-18 shared by actor and critic.

    The module consumes individual RGB frames and returns detached 512-D
    features.  It intentionally owns no temporal projection so actor and critic
    can keep independent trainable projections and fusion layers.
    """

    feature_dim = 512

    def __init__(
        self,
        *,
        resize_height: int = 128,
        resize_width: int = 320,
    ) -> None:
        super().__init__()
        self.resize_size = (int(resize_height), int(resize_width))
        self.backbone = _load_resnet18_backbone()
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
        _freeze_batchnorm(self.backbone)

    def train(self, mode: bool = True):
        super().train(False)
        self.backbone.eval()
        _freeze_batchnorm(self.backbone)
        return self

    def load_pretrained_payload(self, payload: Any) -> None:
        incompatible = self.backbone.load_state_dict(_backbone_state(payload), strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "Incompatible shared ResNet backbone checkpoint: "
                f"missing={sorted(incompatible.missing_keys)}, "
                f"unexpected={sorted(incompatible.unexpected_keys)}"
            )

    def load_pretrained_checkpoint(self, checkpoint_path: str) -> None:
        self.load_pretrained_payload(_checkpoint_payload(checkpoint_path))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 4 or int(frames.shape[1]) != 3:
            raise ValueError(
                "FrozenResNet18Backbone expected [B, 3, H, W], "
                f"got {tuple(frames.shape)}"
            )
        x = F.interpolate(frames, size=self.resize_size, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            features = self.backbone(x)
        return torch.flatten(features, start_dim=1).detach()


class PrecomputedResNetAgentFeatureExtractor(nn.Module):
    """Independent actor/critic branch consuming shared frozen frame features."""

    def __init__(
        self,
        vector_input_dim: int,
        output_dim: int,
        *,
        frame_stack: int,
        pretrained_image_feature_dim: int = 256,
        vector_hidden_dim: int = 256,
        backbone_feature_dim: int = 512,
    ) -> None:
        super().__init__()
        self.frame_stack = int(frame_stack)
        self.backbone_feature_dim = int(backbone_feature_dim)
        self.visual_projection = nn.Linear(
            self.backbone_feature_dim * self.frame_stack,
            int(pretrained_image_feature_dim),
        )
        self.vector_encoder = nn.Sequential(
            nn.Linear(vector_input_dim, vector_hidden_dim),
            nn.ReLU(),
            nn.Linear(vector_hidden_dim, output_dim),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(output_dim + int(pretrained_image_feature_dim), output_dim),
            nn.ReLU(),
        )
        self.output_dim = int(output_dim)

    def load_projection_payload(self, payload: Any) -> bool:
        state = _projection_state(payload)
        if state is None:
            return False
        self.visual_projection.load_state_dict(state)
        return True

    def forward(self, vector_obs: torch.Tensor, visual_features: torch.Tensor) -> torch.Tensor:
        if visual_features.ndim != 3:
            raise ValueError(
                "PrecomputedResNetAgentFeatureExtractor expected [B, frame_stack, 512], "
                f"got {tuple(visual_features.shape)}"
            )
        expected = (self.frame_stack, self.backbone_feature_dim)
        if tuple(visual_features.shape[-2:]) != expected:
            raise ValueError(
                f"Expected visual feature tail {expected}, got {tuple(visual_features.shape[-2:])}"
            )
        vector_features = self.vector_encoder(vector_obs)
        flattened = visual_features.reshape(visual_features.shape[0], -1)
        image_features = torch.relu(self.visual_projection(flattened))
        return self.fusion(torch.cat([vector_features, image_features], dim=-1))


class PretrainedAgentFeatureExtractor(nn.Module):
    """Agent encoder that swaps the scratch CNN for a pretrained frozen RGB backbone."""

    def __init__(
        self,
        vector_input_dim: int,
        output_dim: int,
        *,
        image_channels: int = 0,
        pretrained_image_feature_dim: int = 256,
        vector_hidden_dim: int = 256,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.image_encoder = (
            PretrainedImageFeatureExtractor(
                image_channels,
                pretrained_image_feature_dim,
                freeze_backbone=freeze_backbone,
            )
            if image_channels > 0
            else None
        )
        self.vector_encoder = nn.Sequential(
            nn.Linear(vector_input_dim, vector_hidden_dim),
            nn.ReLU(),
            nn.Linear(vector_hidden_dim, output_dim),
            nn.ReLU(),
        )
        image_feature_dim = pretrained_image_feature_dim if self.image_encoder is not None else 0
        fusion_input_dim = output_dim + image_feature_dim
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
            raise ValueError("image_obs is required when the pretrained image encoder is enabled")
        image_features = self.image_encoder(image_obs)
        fused = torch.cat([vector_features, image_features], dim=-1)
        return self.fusion(fused)
