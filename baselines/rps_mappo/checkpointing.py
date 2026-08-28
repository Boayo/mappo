from __future__ import annotations

import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .config import ALGORITHM_NAME, ARCHITECTURE_VERSION, RPSMAPPOConfig


COMPATIBILITY_KEYS = (
    "algorithm",
    "architecture_version",
    "env_id",
    "controlled_agents",
    "npc_reward_version",
    "route_control_mode",
    "frame_stack_override",
    "image_encoder_variant",
    "dynamics_conditioning_enabled",
    "recurrent_hidden_dim",
    "recurrent_num_layers",
    "recurrent_sequence_length",
)


def _torch_load(path: str, map_location: Any) -> Any:
    """Load full experiment state on both old and new PyTorch releases."""

    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch versions before the weights_only argument.
        return torch.load(path, map_location=map_location)


def infer_run_dir_from_checkpoint(checkpoint_path: str) -> Path:
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if checkpoint.parent.name != "checkpoints":
        raise ValueError(
            "Resume checkpoint must be located at "
            "<run_dir>/checkpoints/<checkpoint>.pt: {}".format(checkpoint)
        )
    return checkpoint.parent.parent


def configure_resume_run(config: RPSMAPPOConfig) -> Path:
    if config.resume:
        run_dir = infer_run_dir_from_checkpoint(str(config.resume))
        config.log_dir = str(run_dir.parent)
        config.run_name = run_dir.name
        return run_dir
    return Path(config.log_dir).expanduser().resolve() / config.run_name


def prepare_run_files(config: RPSMAPPOConfig) -> Tuple[Path, Path, Path, Path]:
    run_dir = configure_resume_run(config)
    checkpoint_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.csv"
    episode_metrics_path = run_dir / "episode_metrics.csv"
    if not config.resume:
        write_run_config(config, run_dir)
    return run_dir, checkpoint_dir, metrics_path, episode_metrics_path


def write_run_config(config: RPSMAPPOConfig, run_dir: Path) -> None:
    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(temporary))
    os.replace(str(temporary), str(path))


def save_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    update: int,
    config: RPSMAPPOConfig,
    checkpoint_dir: Path,
    model_metadata: Dict[str, Any],
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "algorithm": ALGORITHM_NAME,
        "architecture_version": ARCHITECTURE_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "global_step": int(global_step),
        "global_step_unit": "env_steps",
        "update": int(update),
        "config": asdict(config),
        "model_metadata": dict(model_metadata),
        "rng_state": capture_rng_state(),
    }
    path = checkpoint_dir / "rps_mappo_step_{}.pt".format(int(global_step))
    _atomic_torch_save(payload, path)
    _atomic_torch_save(payload, checkpoint_dir / "latest.pt")
    return path


def _validate_checkpoint(
    payload: Dict[str, Any],
    config: RPSMAPPOConfig,
    model_metadata: Dict[str, Any],
) -> None:
    if payload.get("algorithm") != ALGORITHM_NAME:
        raise RuntimeError("Checkpoint is not an RPS-MAPPO checkpoint")
    if payload.get("architecture_version") != ARCHITECTURE_VERSION:
        raise RuntimeError(
            "Unsupported RPS-MAPPO checkpoint architecture: {!r}".format(
                payload.get("architecture_version")
            )
        )
    saved_config = payload.get("config")
    if not isinstance(saved_config, dict):
        raise RuntimeError("Checkpoint is missing its serialized config")
    current_config = asdict(config)
    mismatches = {
        key: {"checkpoint": saved_config.get(key), "current": current_config.get(key)}
        for key in COMPATIBILITY_KEYS
        if saved_config.get(key) != current_config.get(key)
    }
    if mismatches:
        raise RuntimeError(
            "Resume config is incompatible: {}".format(
                json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
            )
        )
    saved_metadata = payload.get("model_metadata")
    if saved_metadata != model_metadata:
        raise RuntimeError(
            "Resume observation/model metadata is incompatible: checkpoint={} current={}".format(
                saved_metadata, model_metadata
            )
        )
    if payload.get("global_step_unit") != "env_steps":
        raise RuntimeError("RPS-MAPPO checkpoints must use env_steps global-step semantics")


def load_checkpoint(
    *,
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    config: RPSMAPPOConfig,
    model_metadata: Dict[str, Any],
    device: torch.device,
    restore_rng: bool = True,
) -> Dict[str, Any]:
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError("Checkpoint does not exist: {}".format(checkpoint))
    payload = _torch_load(str(checkpoint), map_location=device)
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint payload must be a dictionary")
    _validate_checkpoint(payload, config, model_metadata)
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if restore_rng:
        restore_rng_state(payload.get("rng_state"))
    return payload


def read_checkpoint_config(checkpoint_path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    payload = _torch_load(str(checkpoint), map_location="cpu")
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise RuntimeError("Checkpoint does not contain an RPS-MAPPO config")
    if payload.get("algorithm") != ALGORITHM_NAME:
        raise RuntimeError("Checkpoint algorithm is not {!r}".format(ALGORITHM_NAME))
    return dict(payload["config"]), dict(payload.get("model_metadata") or {})
