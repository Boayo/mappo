from __future__ import annotations

import math
from typing import Set

import torch
from torch import nn
from torch.nn import functional as F


class PopArtValueHead(nn.Module):
    """Linear value head with optional PopArt normalization."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        enabled: bool = False,
        beta: float = 0.999,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.enabled = bool(enabled)
        self.beta = float(beta)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.empty(self.output_dim, self.input_dim))
        self.bias = nn.Parameter(torch.empty(self.output_dim))
        self.register_buffer("running_mean", torch.zeros(self.output_dim))
        # Initialize the second moment to 1 so the initial std is exactly 1.
        self.register_buffer("running_mean_sq", torch.ones(self.output_dim))
        self.register_buffer("count", torch.zeros(self.output_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)

    @staticmethod
    def _std_from_stats(mean: torch.Tensor, mean_sq: torch.Tensor, eps: float) -> torch.Tensor:
        var = (mean_sq - mean.square()).clamp_min(eps)
        return torch.sqrt(var)

    def _broadcast_stats(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.running_mean.to(device=ref.device, dtype=ref.dtype)
        mean_sq = self.running_mean_sq.to(device=ref.device, dtype=ref.dtype)
        std = self._std_from_stats(mean, mean_sq, self.eps)
        return mean, std

    def forward_normalized(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(inputs, self.weight, self.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        normalized = self.forward_normalized(inputs)
        if not self.enabled:
            return normalized
        mean, std = self._broadcast_stats(normalized)
        return normalized * std + mean

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return values
        mean, std = self._broadcast_stats(values)
        return (values - mean) / std

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return values
        mean, std = self._broadcast_stats(values)
        return values * std + mean

    def update(self, targets: torch.Tensor, alive_mask: torch.Tensor) -> None:
        if not self.enabled:
            return
        if targets.shape != alive_mask.shape:
            raise ValueError(
                f"targets and alive_mask must have the same shape, got {targets.shape} and {alive_mask.shape}"
            )
        if targets.ndim != 2 or targets.shape[-1] != self.output_dim:
            raise ValueError(
                f"targets must have shape [batch, {self.output_dim}], got {targets.shape}"
            )
        with torch.no_grad():
            targets_t = targets.to(device=self.running_mean.device, dtype=self.running_mean.dtype)
            mask_t = alive_mask.to(device=self.running_mean.device, dtype=self.running_mean.dtype)
            valid_count = mask_t.sum(dim=0)
            valid = valid_count > 0.0
            if not torch.any(valid):
                return

            denom = valid_count.clamp_min(1.0)
            batch_mean = (targets_t * mask_t).sum(dim=0) / denom
            batch_mean_sq = ((targets_t.square()) * mask_t).sum(dim=0) / denom

            old_mean = self.running_mean.detach().clone()
            old_mean_sq = self.running_mean_sq.detach().clone()
            old_std = self._std_from_stats(old_mean, old_mean_sq, self.eps)
            old_bias = self.bias.detach().clone()

            new_mean = torch.where(valid, self.beta * old_mean + (1.0 - self.beta) * batch_mean, old_mean)
            new_mean_sq = torch.where(
                valid,
                self.beta * old_mean_sq + (1.0 - self.beta) * batch_mean_sq,
                old_mean_sq,
            )
            new_std = self._std_from_stats(new_mean, new_mean_sq, self.eps)

            scale = (old_std / new_std).unsqueeze(-1)
            self.weight.mul_(scale)
            new_bias = (old_std * old_bias + old_mean - new_mean) / new_std
            self.bias.copy_(torch.where(valid, new_bias, old_bias))
            self.running_mean.copy_(new_mean)
            self.running_mean_sq.copy_(new_mean_sq)
            self.count.add_(valid_count)

    @staticmethod
    def allowed_missing_state_keys(prefix: str) -> Set[str]:
        return {
            f"{prefix}.running_mean",
            f"{prefix}.running_mean_sq",
            f"{prefix}.count",
        }

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, output_dim={self.output_dim}, "
            f"enabled={self.enabled}, beta={self.beta}, eps={self.eps}"
        )
