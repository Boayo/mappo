from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn


class ExportedTorchCritic(nn.Module):
    def __init__(self, weights_path: str, metadata_path: Optional[str] = None) -> None:
        super().__init__()
        if metadata_path is not None:
            with open(metadata_path, 'r', encoding='utf-8') as handle:
                self.metadata = json.load(handle)
        else:
            self.metadata = {}
        self.activation = str(self.metadata.get('activation', 'tanh')).lower()
        layers: List[nn.Linear] = []
        with np.load(weights_path) as payload:
            layer_count = int(self.metadata.get('num_layers', 0))
            if layer_count <= 0:
                layer_count = len([key for key in payload.files if key.endswith('_weight')])
            for idx in range(layer_count):
                weight = torch.as_tensor(payload[f'layer_{idx}_weight'], dtype=torch.float32)
                bias = torch.as_tensor(payload[f'layer_{idx}_bias'], dtype=torch.float32)
                linear = nn.Linear(weight.shape[0], weight.shape[1])
                with torch.no_grad():
                    # Exported NPZ weights are stored as (in_features, out_features),
                    # so loading them into nn.Linear requires a transpose.
                    linear.weight.copy_(weight.t())
                    linear.bias.copy_(bias)
                layers.append(linear)
        self.layers = nn.ModuleList(layers)
        if not self.layers:
            raise ValueError(f"critic artifact {weights_path!r} contains no layers")
        self.input_dim = int(self.layers[0].in_features)
        metadata_input_order = self.metadata.get("input_order")
        if isinstance(metadata_input_order, list) and len(metadata_input_order) != self.input_dim:
            raise ValueError(
                "critic metadata input_order length does not match first layer: "
                f"{len(metadata_input_order)} != {self.input_dim}"
            )

    def _apply_activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == 'relu':
            return torch.relu(x)
        if self.activation == 'tanh':
            return torch.tanh(x)
        if self.activation == 'elu':
            return torch.elu(x) if hasattr(torch, 'elu') else torch.nn.functional.elu(x)
        raise ValueError(f'unsupported activation: {self.activation}')

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.to(dtype=torch.float32)
        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"critic expected input dimension {self.input_dim}, got {x.shape[-1]}"
            )
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx + 1 < len(self.layers):
                x = self._apply_activation(x)
        return x.squeeze(-1)


def resolve_asset_path(path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    repo_root = Path(__file__).resolve().parents[3]
    return str((repo_root / candidate).resolve())
