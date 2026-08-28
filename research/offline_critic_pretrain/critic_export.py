#!/usr/bin/env python3
"""Export a local-frame RLlib critic into lightweight artifacts."""

from __future__ import annotations

import argparse
import importlib
import os
from typing import Any, Dict, Tuple

import numpy as np
from gym import spaces

try:
    from .phase2_common import DEFAULT_NORMALIZATION, ExportedNumpyCritic, save_json
except ImportError:
    from phase2_common import DEFAULT_NORMALIZATION, ExportedNumpyCritic, save_json


def _require_dependency(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError(f"{name} is required for critic export but is not installed") from exc


class DummyLocalCriticEnv:
    """Checkpoint-restore-only env that matches the Phase 1 spaces without CARLA."""

    def __init__(self) -> None:
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self) -> np.ndarray:
        return np.zeros((4,), dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        return np.zeros((4,), dtype=np.float32), 0.0, True, {}


def _register_env(vehicle_type: str, scenario_file: str = None) -> Tuple[str, Dict[str, Any]]:
    ray_tune = _require_dependency("ray.tune")
    ppo = _require_dependency("ray.rllib.agents.ppo")
    if vehicle_type not in {"tesla", "carlacola", "firetruck"}:
        raise ValueError(f"unsupported vehicle_type: {vehicle_type}")
    env_name = f"CarlaWaypointFollowEnv-{vehicle_type}-dummy-export"

    ray_tune.register_env(env_name, lambda config: DummyLocalCriticEnv())
    config = ppo.DEFAULT_CONFIG.copy()
    config.update(
        {
            "env": env_name,
            "num_workers": 0,
            "num_gpus": 0,
            "log_level": "ERROR",
            "observation_filter": "NoFilter",
        }
    )
    return env_name, config


def _layer_weights_in_model_context(model: Any, layer: Any, policy: Any) -> list:
    if not hasattr(layer, "weights"):
        return []

    sess = getattr(policy, "get_session", lambda: None)()
    if sess is not None:
        if hasattr(model, "context"):
            with model.context():
                return sess.run(layer.weights)
        return sess.run(layer.weights)

    return [np.asarray(weight.numpy()) for weight in layer.weights]


def _extract_value_layers(policy: Any) -> Tuple[list, str]:
    model = getattr(policy, "model", None)
    if model is None:
        raise RuntimeError("unable to locate RLlib model on policy")

    activation = "unknown"
    model_config = getattr(model, "model_config", None)
    if isinstance(model_config, dict):
        activation = str(model_config.get("fcnet_activation", "unknown"))

    if hasattr(model, "base_model") and hasattr(model.base_model, "layers"):
        vf_share_layers = False
        if isinstance(model_config, dict):
            vf_share_layers = bool(model_config.get("vf_share_layers", False))

        dense_layers = []
        for layer in model.base_model.layers:
            weights_list = _layer_weights_in_model_context(model, layer, policy)
            if len(weights_list) != 2:
                continue

            layer_name = getattr(layer, "name", "")
            if layer_name == "value_out":
                dense_layers.append(layer)
                continue

            if vf_share_layers:
                if layer_name.startswith("fc_") and layer_name != "fc_out":
                    dense_layers.append(layer)
            else:
                if layer_name.startswith("fc_value_"):
                    dense_layers.append(layer)

        if not dense_layers or getattr(dense_layers[-1], "name", "") != "value_out":
            raise RuntimeError(
                "unable to reconstruct critic layers from RLlib base_model; "
                "value_out was not found on the expected value path"
            )

        weights = []
        for layer in dense_layers:
            layer_weights = _layer_weights_in_model_context(model, layer, policy)
            weights.extend(layer_weights)
    elif hasattr(model, "value_model") and hasattr(model.value_model, "get_weights"):
        weights = _layer_weights_in_model_context(model, model.value_model, policy)
    else:
        raise RuntimeError("unable to find a standalone or reconstructable value model for export")

    if len(weights) < 2 or len(weights) % 2 != 0:
        raise RuntimeError("unexpected value-model weight layout")
    return weights, activation


def _assert_no_observation_filter(trainer: Any, config: Dict[str, Any]) -> None:
    configured_filter = str(config.get("observation_filter", "NoFilter"))
    if configured_filter != "NoFilter":
        raise RuntimeError(f"critic export requires observation_filter=NoFilter, got {configured_filter}")

    local_worker = trainer.workers.local_worker()
    filters = getattr(local_worker, "filters", None)
    if isinstance(filters, dict):
        for name, filter_obj in filters.items():
            filter_name = filter_obj.__class__.__name__
            if filter_name != "NoFilter":
                raise RuntimeError(
                    f"critic export detected RLlib observation filter {filter_name} on '{name}'. "
                    "Phase 2 requires NoFilter because the environment already normalizes observations."
                )


DEFAULT_EXPORT_TARGETS = {
    "tesla": {
        "checkpoint": "/home/ubuntu22/AMACollision/tesla_critic_tf_local/checkpoint_250/checkpoint-250",
        "output_dir": "/home/ubuntu22/AMACollision/research/offline_critic_pretrain/exported_tesla_critic",
    },
    "carlacola": {
        "checkpoint": "/home/ubuntu22/AMACollision/carlacola_critic_tf_local_20260320_130126/checkpoint_375/checkpoint-375",
        "output_dir": "/home/ubuntu22/AMACollision/research/offline_critic_pretrain/exported_carlacola_critic",
    },
    "firetruck": {
        "checkpoint": "/home/ubuntu22/AMACollision/firetruck_critic_tf/checkpoint_250/checkpoint-250",
        "output_dir": "/home/ubuntu22/AMACollision/research/offline_critic_pretrain/exported_firetruck_critic",
    },
}


def _resolve_default_export_paths(vehicle_type: str) -> Tuple[str, str]:
    if vehicle_type not in DEFAULT_EXPORT_TARGETS:
        raise ValueError(f"unsupported vehicle_type: {vehicle_type}")
    target = DEFAULT_EXPORT_TARGETS[vehicle_type]
    return str(target["checkpoint"]), str(target["output_dir"])


def _run_consistency_check(
    policy: Any,
    weights_path: str,
    metadata_path: str,
    num_samples: int = 32,
    atol: float = 1e-4,
) -> Dict[str, Any]:
    if not hasattr(policy, "_value"):
        raise RuntimeError("RLlib policy does not expose _value(); cannot run critic consistency check")

    obs_low = np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float32)
    obs_high = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    rng = np.random.RandomState(0)
    observations = rng.uniform(low=obs_low, high=obs_high, size=(num_samples, obs_low.shape[0])).astype(np.float32)

    action_space = getattr(policy, "action_space", None)
    if action_space is None or not hasattr(action_space, "shape") or action_space.shape is None:
        raise RuntimeError("unable to determine policy action space for consistency check")
    prev_action = np.zeros(action_space.shape, dtype=np.float32)
    prev_reward = 0.0

    numpy_critic = ExportedNumpyCritic(weights_path, metadata_path)
    rllib_values = []
    numpy_values = []
    for obs in observations:
        rllib_value = float(policy._value(obs, prev_action, prev_reward))
        numpy_value = float(numpy_critic.score_observation(obs))
        rllib_values.append(rllib_value)
        numpy_values.append(numpy_value)

    rllib_values_arr = np.asarray(rllib_values, dtype=np.float32)
    numpy_values_arr = np.asarray(numpy_values, dtype=np.float32)
    max_abs_error = float(np.max(np.abs(rllib_values_arr - numpy_values_arr)))
    mean_abs_error = float(np.mean(np.abs(rllib_values_arr - numpy_values_arr)))

    if max_abs_error > atol:
        raise RuntimeError(
            "critic export consistency check failed: "
            f"max_abs_error={max_abs_error:.8f} exceeds atol={atol:.1e}; "
            f"rllib_values[:5]={rllib_values_arr[:5].tolist()}; "
            f"numpy_values[:5]={numpy_values_arr[:5].tolist()}"
        )

    return {
        "num_samples": int(num_samples),
        "atol": float(atol),
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
    }


def export_critic(checkpoint_path: str, vehicle_type: str, output_dir: str, scenario_file: str = None) -> Dict[str, Any]:
    ray = _require_dependency("ray")
    ppo = _require_dependency("ray.rllib.agents.ppo")

    env_name, config = _register_env(vehicle_type, scenario_file=scenario_file)

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    trainer = ppo.PPOTrainer(config=config, env=env_name)
    trainer.restore(checkpoint_path)
    _assert_no_observation_filter(trainer, config)
    policy = trainer.get_policy()
    weights, activation = _extract_value_layers(policy)

    os.makedirs(output_dir, exist_ok=True)
    weights_path = os.path.join(output_dir, "critic_weights.npz")
    metadata_path = os.path.join(output_dir, "critic_meta.json")

    npz_payload = {}
    for layer_idx in range(len(weights) // 2):
        npz_payload[f"layer_{layer_idx}_weight"] = np.asarray(weights[2 * layer_idx], dtype=np.float32)
        npz_payload[f"layer_{layer_idx}_bias"] = np.asarray(weights[2 * layer_idx + 1], dtype=np.float32)
    np.savez(weights_path, **npz_payload)

    metadata = {
        "frame": "ego_local",
        "input_order": ["nx", "ny", "nyaw", "nspeed"],
        "normalization": DEFAULT_NORMALIZATION,
        "vehicle_type": vehicle_type,
        "checkpoint_path": os.path.abspath(checkpoint_path),
        "training_scenarios": scenario_file,
        "activation": activation,
        "num_layers": len(weights) // 2,
        "observation_filter": "NoFilter",
    }
    save_json(metadata_path, metadata)

    metadata["consistency_check"] = _run_consistency_check(
        policy=policy,
        weights_path=weights_path,
        metadata_path=metadata_path,
    )
    save_json(metadata_path, metadata)

    trainer.stop()
    ray.shutdown()
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a local-frame RLlib critic into lightweight artifacts.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to RLlib checkpoint. Defaults to the built-in path for the selected vehicle type.",
    )
    parser.add_argument(
        "--vehicle-type",
        default="tesla",
        choices=["tesla", "carlacola", "firetruck"],
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for exported critic artifacts. Defaults to the built-in path for the selected vehicle type.",
    )
    parser.add_argument("--scenario-file", default=None, help="Optional scenario file for env reconstruction.")
    args = parser.parse_args()
    default_checkpoint, default_output_dir = _resolve_default_export_paths(args.vehicle_type)
    checkpoint_path = args.checkpoint or default_checkpoint
    output_dir = args.output_dir or default_output_dir
    print(f"[INFO] Export checkpoint: {checkpoint_path}")
    print(f"[INFO] Vehicle type: {args.vehicle_type}")
    print(f"[INFO] Output dir: {output_dir}")
    export_critic(
        checkpoint_path=checkpoint_path,
        vehicle_type=args.vehicle_type,
        output_dir=output_dir,
        scenario_file=args.scenario_file,
    )


if __name__ == "__main__":
    main()
