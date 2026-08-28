"""Train and export one dynamics-conditioned candidate critic.

Each input NPZ must contain ``obs4`` [N,4], ``dynamics`` [N,5], and
``targets`` [N].  Held-out vehicle data must not be passed to this command.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .offline_dataset import (
    DISTILLATION_SOURCE,
    ROLLOUT_SOURCE,
    read_metadata,
    unique_vehicle_blueprints,
    validate_arrays,
)


INPUT_ORDER = ["nx", "ny", "nyaw", "nspeed", "nwheelbase", "ndelta_max", "na_max", "nbrake_max", "nspeed_max"]


class UnifiedCritic(nn.Module):
    def __init__(self, input_dim: int = 9, hidden_dim: int = 128) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(input_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 1),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x).squeeze(-1)


def load_datasets_with_metadata(
    paths: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict]]:
    features = []
    targets = []
    sources = []
    metadata = []
    for raw_path in paths:
        path = Path(raw_path)
        with np.load(path) as payload:
            obs4 = np.asarray(payload["obs4"], dtype=np.float32)
            dynamics = np.asarray(payload["dynamics"], dtype=np.float32)
            target = np.asarray(payload["targets"], dtype=np.float32).reshape(-1)
            dataset_metadata = read_metadata(payload, path)
        try:
            obs4, dynamics, target = validate_arrays(obs4, dynamics, target)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if dataset_metadata:
            declared_vector = np.asarray(
                dataset_metadata.get("dynamics_vector", []), dtype=np.float32
            )
            if declared_vector.shape != (5,):
                raise ValueError(f"{path}: metadata must declare a five-value dynamics_vector")
            if not np.allclose(dynamics, declared_vector[None, :], rtol=1e-5, atol=1e-6):
                raise ValueError(
                    f"{path}: dynamics rows do not match the metadata dynamics_vector"
                )
            declared_samples = int(dataset_metadata.get("num_samples", -1))
            if declared_samples != obs4.shape[0]:
                raise ValueError(
                    f"{path}: metadata num_samples={declared_samples} does not match "
                    f"array length {obs4.shape[0]}"
                )
        features.append(np.concatenate([obs4, dynamics], axis=1))
        targets.append(target)
        sources.append(str(path.resolve()))
        metadata.append(dataset_metadata)
    return np.concatenate(features), np.concatenate(targets), sources, metadata


def load_datasets(paths: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Backward-compatible loader used by older tests and utilities."""
    features, targets, sources, _metadata = load_datasets_with_metadata(paths)
    return features, targets, sources


def validate_dataset_provenance(
    metadata: list[dict],
    *,
    allow_distilled_data: bool,
    held_out_blueprints: list[str],
) -> list[str]:
    if any(not item for item in metadata):
        raise ValueError(
            "every unified-critic dataset must contain metadata_json; regenerate "
            "legacy files with the current builder"
        )
    sources = [str(item.get("data_source", "")) for item in metadata]
    allowed_sources = {ROLLOUT_SOURCE}
    if allow_distilled_data:
        allowed_sources.add(DISTILLATION_SOURCE)
    unsupported = sorted(set(sources) - allowed_sources)
    if unsupported:
        raise ValueError(f"unsupported or disallowed dataset sources: {unsupported}")
    blueprints = unique_vehicle_blueprints(metadata)
    if len(blueprints) != len(metadata):
        raise ValueError(
            "each dataset must identify one unique vehicle_blueprint; do not pass "
            "duplicate files for the same training vehicle"
        )
    overlap = sorted(set(blueprints) & set(held_out_blueprints))
    if overlap:
        raise ValueError(f"held-out vehicle data leaked into critic training: {overlap}")
    return blueprints


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--held-out-blueprint", action="append", default=[])
    parser.add_argument(
        "--allow-distilled-data",
        action="store_true",
        help="Allow legacy vehicle-specific-critic labels (baseline only).",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    x_np, y_np, sources, dataset_metadata = load_datasets_with_metadata(args.dataset)
    training_blueprints = validate_dataset_provenance(
        dataset_metadata,
        allow_distilled_data=args.allow_distilled_data,
        held_out_blueprints=list(args.held_out_blueprint),
    )
    order = np.random.permutation(len(x_np))
    split = max(1, int(0.9 * len(order)))
    train_idx, val_idx = order[:split], order[split:]
    if len(val_idx) == 0:
        raise ValueError("at least two samples are required")
    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)
    model = UnifiedCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    for _ in range(args.epochs):
        shuffled = train_idx[np.random.permutation(len(train_idx))]
        for start in range(0, len(shuffled), args.batch_size):
            idx = torch.as_tensor(shuffled[start:start + args.batch_size], dtype=torch.long)
            loss = torch.mean((model(x[idx]) - y[idx]) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        val_tensor = torch.as_tensor(val_idx, dtype=torch.long)
        val_mse = float(torch.mean((model(x[val_tensor]) - y[val_tensor]) ** 2).item())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = {}
    for index, layer in enumerate(model.layers):
        weights[f"layer_{index}_weight"] = layer.weight.detach().cpu().numpy().T
        weights[f"layer_{index}_bias"] = layer.bias.detach().cpu().numpy()
    np.savez(output_dir / "critic_weights.npz", **weights)
    metadata = {
        "critic_kind": "dynamics_conditioned_unified",
        "input_order": INPUT_ORDER,
        "activation": "tanh",
        "num_layers": len(model.layers),
        "training_datasets": sources,
        "training_vehicle_blueprints": training_blueprints,
        "training_dataset_metadata": dataset_metadata,
        "seed": args.seed,
        "validation_mse": val_mse,
        "held_out_vehicle_data_allowed": False,
        "declared_held_out_blueprints": sorted(set(args.held_out_blueprint)),
        "contains_distilled_targets": any(
            item.get("data_source") == DISTILLATION_SOURCE for item in dataset_metadata
        ),
    }
    (output_dir / "critic_meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"samples": len(x_np), "validation_mse": val_mse, "output_dir": str(output_dir)}))


if __name__ == "__main__":
    main()
