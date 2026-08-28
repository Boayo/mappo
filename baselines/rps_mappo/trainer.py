from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cleanrl_mappo.core.visual_feature_cache import FrozenVisualFeatureCache
from cleanrl_mappo.integrations.macad.adapter import TJunctionAdapter

from .checkpointing import (
    load_checkpoint,
    prepare_run_files,
    save_checkpoint,
    write_run_config,
)
from .config import RPSMAPPOConfig, default_intersection_config
from .networks import RPSMAPPOPolicy
from .recurrent_buffer import RecurrentRolloutBuffer


METRICS_HEADER = (
    "update",
    "global_step",
    "algorithm",
    "architecture_version",
    "npc_reward_version",
    "image_encoder_variant",
    "frame_stack",
    "learning_rate",
    "entropy_coef",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
    "explained_variance",
    "mean_shaped_reward",
    "mean_episode_return",
    "completed_episodes",
    "collision_rate",
    "mean_episode_length",
    "mean_forward_action",
    "mean_abs_steer",
    "mean_speed_mps",
    "env_steps_per_sec",
    "checkpoint_path",
)

EPISODE_HEADER = (
    "episode",
    "global_step",
    "episode_length",
    "episode_return",
    "car2_return",
    "car3_return",
    "collision_to_ego",
    "car2_collision_to_ego",
    "car3_collision_to_ego",
    "ttfc_steps",
    "ttfc_seconds",
    "invalid_collision_count",
    "ego_offroad",
    "ego_otherlane",
    "mean_speed_mps",
    "termination",
)


def reset_formal_intersection_env(
    env: TJunctionAdapter, max_episode_steps: int
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Reset while keeping this baseline's 512-step formal horizon isolated.

    The legacy Intersection scenario carries a 100-step ``max_steps`` value and
    the shared adapter intentionally clamps its config to that scene metadata.
    RPS-MAPPO specifies a 512-step horizon, so the baseline restores the limit
    after every reset without changing the shared scenario or adapter files.
    """

    observation, metadata = env.reset()
    limit = int(max_episode_steps)
    if limit <= 0:
        raise ValueError("max_episode_steps must be positive")
    raw_env = getattr(env, "env", None)
    scenario_map = getattr(raw_env, "_scenario_map", None)
    if not isinstance(scenario_map, dict):
        raise RuntimeError("Formal Intersection backend does not expose its scenario map")
    scenario_map["max_steps"] = limit
    env.config.max_episode_steps = limit
    env._max_env_steps = limit
    return observation, metadata


def signed_forward_to_throttle_brake(forward: float) -> Tuple[float, float]:
    """Mirror the existing CARLA full-policy signed longitudinal mapping."""

    clipped = float(np.clip(float(forward), -1.0, 1.0))
    return max(clipped, 0.0), max(-clipped, 0.0)


def set_seed(seed: int, use_cuda: bool) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if use_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(config: RPSMAPPOConfig) -> torch.device:
    return torch.device("cuda" if config.cuda and torch.cuda.is_available() else "cpu")


def _obs_dicts_to_tensor(
    observations: Sequence[Dict[str, np.ndarray]],
    controlled_agents: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    return torch.stack(
        [
            torch.stack(
                [
                    torch.as_tensor(
                        observation[agent_id], dtype=torch.float32, device=device
                    )
                    for agent_id in controlled_agents
                ],
                dim=0,
            )
            for observation in observations
        ],
        dim=0,
    )


def _image_dicts_to_tensor(
    images: Sequence[Optional[Dict[str, np.ndarray]]],
    controlled_agents: Sequence[str],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not images or images[0] is None:
        return None
    return torch.stack(
        [
            torch.stack(
                [
                    torch.as_tensor(image_dict[agent_id], dtype=torch.float32, device=device)
                    for agent_id in controlled_agents
                ],
                dim=0,
            )
            for image_dict in images
            if image_dict is not None
        ],
        dim=0,
    )


def _dict_values_tensor(
    dictionaries: Sequence[Dict[str, Any]],
    controlled_agents: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    return torch.tensor(
        [
            [float(dictionary.get(agent_id, 0.0) or 0.0) for agent_id in controlled_agents]
            for dictionary in dictionaries
        ],
        dtype=torch.float32,
        device=device,
    )


def _append_csv(path: Path, header: Sequence[str], row: Dict[str, Any]) -> None:
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header))
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in header})


def _last_logged_episode(path: Path) -> int:
    if not path.is_file() or path.stat().st_size <= 0:
        return 0
    last_episode = 0
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                last_episode = max(last_episode, int(row.get("episode", 0) or 0))
            except (TypeError, ValueError):
                continue
    return last_episode


def _truncate_csv_to_global_step(path: Path, max_global_step: int) -> None:
    """Drop rows newer than the checkpoint used for process-level recovery."""

    if not path.is_file() or path.stat().st_size <= 0:
        return
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if "global_step" not in fieldnames:
        raise RuntimeError("Cannot resume from CSV without a global_step column: {}".format(path))
    kept_rows = []
    for row in rows:
        try:
            step = int(row.get("global_step", 0) or 0)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Invalid global_step in {}: {!r}".format(path, row)) from exc
        if step <= int(max_global_step):
            kept_rows.append(row)
    if len(kept_rows) == len(rows):
        return
    temporary = path.with_suffix(path.suffix + ".resume_tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)
    temporary.replace(path)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.shape != mask.shape:
        raise ValueError("masked mean requires equal tensor shapes")
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def _explained_variance(
    returns: torch.Tensor, values: torch.Tensor, mask: torch.Tensor
) -> float:
    valid = mask > 0.0
    if int(valid.sum().item()) < 2:
        return 0.0
    target = returns[valid]
    prediction = values[valid]
    variance = torch.var(target, unbiased=False)
    if float(variance.item()) <= 1e-12:
        return 0.0
    return float((1.0 - torch.var(target - prediction, unbiased=False) / variance).item())


def _to_device_batch(batch, device: torch.device):
    for name in (
        "actor_obs",
        "critic_obs",
        "visual_features",
        "actions",
        "old_logprobs",
        "old_values",
        "advantages",
        "returns",
        "alive_mask",
        "actor_reset_mask",
        "critic_reset_mask",
        "time_mask",
        "initial_actor_hidden",
        "initial_critic_hidden",
    ):
        setattr(batch, name, getattr(batch, name).to(device=device))
    return batch


def ppo_update(
    *,
    model: RPSMAPPOPolicy,
    optimizer: torch.optim.Optimizer,
    buffer: RecurrentRolloutBuffer,
    config: RPSMAPPOConfig,
    device: torch.device,
    entropy_coef: float,
    rng: Any,
) -> Dict[str, float]:
    returns, alive_mask = buffer.flattened_returns_and_mask()
    if model.popart_enabled:
        model.update_value_normalizer(
            returns.to(device=device), alive_mask.to(device=device)
        )
    totals = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "clip_fraction": 0.0,
    }
    minibatch_count = 0
    model.train(True)
    for _ in range(int(config.update_epochs)):
        for minibatch in buffer.iter_minibatches(
            sequence_length=config.recurrent_sequence_length,
            minibatch_size=config.minibatch_size,
            rng=rng,
            shuffle=True,
        ):
            minibatch = _to_device_batch(minibatch, device)
            (
                _,
                new_logprobs,
                entropy,
                new_values,
                _,
                _,
                _,
                _,
            ) = model.get_action_and_value_sequence(
                minibatch.actor_obs,
                minibatch.critic_obs,
                minibatch.visual_features,
                minibatch.initial_actor_hidden,
                minibatch.initial_critic_hidden,
                minibatch.actor_reset_mask,
                minibatch.critic_reset_mask,
                action=minibatch.actions,
            )
            mask = minibatch.loss_mask
            logratio = new_logprobs - minibatch.old_logprobs
            ratio = logratio.exp()
            loss_unclipped = -minibatch.advantages * ratio
            loss_clipped = -minibatch.advantages * torch.clamp(
                ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef
            )
            policy_loss = _masked_mean(torch.maximum(loss_unclipped, loss_clipped), mask)
            if model.popart_enabled:
                value_prediction = model.normalize_value_targets(new_values)
                value_target = model.normalize_value_targets(minibatch.returns)
                value_loss = _masked_mean((value_prediction - value_target).square(), mask)
            elif config.clip_vloss:
                clipped_value = minibatch.old_values + torch.clamp(
                    new_values - minibatch.old_values,
                    -config.clip_coef,
                    config.clip_coef,
                )
                value_loss = _masked_mean(
                    torch.maximum(
                        (new_values - minibatch.returns).square(),
                        (clipped_value - minibatch.returns).square(),
                    ),
                    mask,
                )
            else:
                value_loss = _masked_mean((new_values - minibatch.returns).square(), mask)
            entropy_loss = _masked_mean(entropy, mask)
            approx_kl = _masked_mean((ratio - 1.0) - logratio, mask)
            clip_fraction = _masked_mean(
                (torch.abs(ratio - 1.0) > config.clip_coef).to(torch.float32), mask
            )
            loss = policy_loss + config.vf_coef * value_loss - float(entropy_coef) * entropy_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            totals["policy_loss"] += float(policy_loss.item())
            totals["value_loss"] += float(value_loss.item())
            totals["entropy"] += float(entropy_loss.item())
            totals["approx_kl"] += float(approx_kl.item())
            totals["clip_fraction"] += float(clip_fraction.item())
            minibatch_count += 1
    divisor = max(minibatch_count, 1)
    return {key: value / divisor for key, value in totals.items()}


def _new_episode_tracker(num_agents: int) -> Dict[str, Any]:
    return {
        "length": 0,
        "returns": [0.0] * num_agents,
        "collision": [0.0] * num_agents,
        "ttfc": None,
        "invalid": 0.0,
        "ego_offroad": 0.0,
        "ego_otherlane": 0.0,
        "speed_sum": 0.0,
        "speed_count": 0,
        "termination": "running",
    }


def _update_episode_tracker(
    tracker: Dict[str, Any],
    *,
    rewards: Dict[str, float],
    infos: Dict[str, Dict[str, Any]],
    terminated: Dict[str, bool],
    truncated: Dict[str, bool],
    controlled_agents: Sequence[str],
) -> None:
    tracker["length"] += 1
    for index, agent_id in enumerate(controlled_agents):
        tracker["returns"][index] += float(rewards.get(agent_id, 0.0) or 0.0)
        info = infos.get(agent_id, {})
        collision = float(info.get("collision_to_ego", 0.0) or 0.0)
        tracker["collision"][index] = max(tracker["collision"][index], collision)
        if collision > 0.0 and tracker["ttfc"] is None:
            tracker["ttfc"] = int(tracker["length"])
        tracker["invalid"] += float(
            info.get("reward_component_invalid_collision_count", 0.0)
            or info.get("invalid_collision_count", 0.0)
            or 0.0
        )
        speed = float(info.get("forward_speed", info.get("speed", 0.0)) or 0.0)
        tracker["speed_sum"] += speed
        tracker["speed_count"] += 1
    ego_info = infos.get("ego", {})
    tracker["ego_offroad"] = max(
        tracker["ego_offroad"], float(ego_info.get("intersection_offroad", 0.0) or 0.0)
    )
    tracker["ego_otherlane"] = max(
        tracker["ego_otherlane"],
        float(ego_info.get("intersection_otherlane", 0.0) or 0.0),
    )
    if any(bool(terminated.get(agent_id, False)) for agent_id in controlled_agents):
        tracker["termination"] = "terminated"
    elif any(bool(truncated.get(agent_id, False)) for agent_id in controlled_agents):
        tracker["termination"] = "truncated"


def _finalize_episode_row(
    tracker: Dict[str, Any],
    *,
    episode_index: int,
    global_step: int,
    fixed_delta_seconds: float,
) -> Dict[str, Any]:
    ttfc_steps = tracker["ttfc"]
    collision = 1.0 if any(value > 0.0 for value in tracker["collision"]) else 0.0
    return {
        "episode": int(episode_index),
        "global_step": int(global_step),
        "episode_length": int(tracker["length"]),
        "episode_return": float(sum(tracker["returns"])),
        "car2_return": float(tracker["returns"][0]),
        "car3_return": float(tracker["returns"][1]),
        "collision_to_ego": collision,
        "car2_collision_to_ego": 1.0 if tracker["collision"][0] > 0.0 else 0.0,
        "car3_collision_to_ego": 1.0 if tracker["collision"][1] > 0.0 else 0.0,
        "ttfc_steps": "" if ttfc_steps is None else int(ttfc_steps),
        "ttfc_seconds": ""
        if ttfc_steps is None
        else float(ttfc_steps) * float(fixed_delta_seconds),
        "invalid_collision_count": float(tracker["invalid"]),
        "ego_offroad": float(tracker["ego_offroad"]),
        "ego_otherlane": float(tracker["ego_otherlane"]),
        "mean_speed_mps": float(tracker["speed_sum"])
        / max(int(tracker["speed_count"]), 1),
        "termination": tracker["termination"],
    }


def _model_metadata(
    *, actor_obs_dim: int, critic_obs_dim: int, config: RPSMAPPOConfig
) -> Dict[str, Any]:
    return {
        "actor_obs_dim": int(actor_obs_dim),
        "critic_obs_dim": int(critic_obs_dim),
        "num_agents": len(config.controlled_agents),
        "action_dim": config.action_dim,
        "frame_stack": 3,
        "visual_feature_dim": 512,
        "recurrent_hidden_dim": config.recurrent_hidden_dim,
    }


def _validate_assets(config: RPSMAPPOConfig) -> None:
    required_assets = [
        ("vehicle dynamics manifest", config.vehicle_dynamics_manifest),
    ]
    # A full RPS-MAPPO checkpoint already owns the frozen backbone and both
    # projection branches.  Only a fresh run needs the offline ResNet artifact.
    if not config.resume:
        required_assets.append(
            ("offline ResNet checkpoint", config.resnet_pretrained_checkpoint)
        )
    for label, value in required_assets:
        if not value or not Path(str(value)).expanduser().is_file():
            raise FileNotFoundError("{} does not exist: {}".format(label, value))


def train(config: RPSMAPPOConfig) -> Path:
    _validate_assets(config)
    device = resolve_device(config)
    storage_device = torch.device("cpu")
    set_seed(config.seed, use_cuda=device.type == "cuda")
    print("Using device: {}".format(device), flush=True)
    print("Using rollout storage device: cpu", flush=True)
    envs: List[TJunctionAdapter] = []
    try:
        envs = [TJunctionAdapter(config=config) for _ in range(config.num_envs)]
        for env in envs:
            env.apply_route_control_mode_override()
        current_obs_dicts: List[Dict[str, np.ndarray]] = []
        current_critic_dicts: List[Dict[str, np.ndarray]] = []
        current_image_dicts: List[Optional[Dict[str, np.ndarray]]] = []
        for env in envs:
            observation, metadata = reset_formal_intersection_env(
                env, max_episode_steps=512
            )
            current_obs_dicts.append(observation)
            current_critic_dicts.append(metadata["critic_obs"])
            current_image_dicts.append(metadata.get("image_obs"))
        current_actor_obs = _obs_dicts_to_tensor(
            current_obs_dicts, config.controlled_agents, device
        )
        current_critic_obs = _obs_dicts_to_tensor(
            current_critic_dicts, config.controlled_agents, device
        )
        current_images = _image_dicts_to_tensor(
            current_image_dicts, config.controlled_agents, device
        )
        if current_images is None:
            raise RuntimeError("RPS-MAPPO formal baseline requires RGB observations")
        config.use_image_obs = True
        config.image_channels = int(current_images.shape[-3])
        config.image_height = int(current_images.shape[-2])
        config.image_width = int(current_images.shape[-1])
        if config.image_channels != 9:
            raise RuntimeError("frame_stack=3 must produce exactly 9 image channels")
        metadata = _model_metadata(
            actor_obs_dim=current_actor_obs.shape[-1],
            critic_obs_dim=current_critic_obs.shape[-1],
            config=config,
        )
        run_dir, checkpoint_dir, metrics_path, episode_metrics_path = prepare_run_files(config)
        model = RPSMAPPOPolicy(
            actor_obs_dim=current_actor_obs.shape[-1],
            critic_obs_dim=current_critic_obs.shape[-1],
            num_agents=len(config.controlled_agents),
            action_dim=config.action_dim,
            frame_stack=3,
            agent_feature_dim=config.agent_feature_dim,
            vector_hidden_dim=config.actor_hidden_dim,
            visual_projection_dim=config.pretrained_image_feature_dim,
            recurrent_hidden_dim=config.recurrent_hidden_dim,
            actor_init_logstd=config.actor_init_logstd,
            popart_enabled=config.popart_enabled,
            popart_beta=config.popart_beta,
            popart_eps=config.popart_eps,
            resnet_pretrained_checkpoint=(
                None if config.resume else config.resnet_pretrained_checkpoint
            ),
        ).to(device)
        visual_cache = FrozenVisualFeatureCache(model)
        current_visual_features = visual_cache.initialize(current_images)
        optimizer = torch.optim.Adam(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=config.learning_rate_at(0),
            eps=1e-5,
        )
        global_step = 0
        start_update = 0
        if config.resume:
            payload = load_checkpoint(
                checkpoint_path=str(config.resume),
                model=model,
                optimizer=optimizer,
                config=config,
                model_metadata=metadata,
                device=device,
                restore_rng=True,
            )
            global_step = int(payload.get("global_step", 0))
            start_update = int(payload.get("update", 0))
            _truncate_csv_to_global_step(metrics_path, global_step)
            _truncate_csv_to_global_step(episode_metrics_path, global_step)
            write_run_config(config, run_dir)
            print("Resumed {} at env step {}".format(config.resume, global_step), flush=True)
        else:
            print("Starting fresh RPS-MAPPO run: {}".format(run_dir), flush=True)
        if global_step >= config.total_timesteps:
            print("Checkpoint already reached the requested total timesteps.", flush=True)
            return run_dir
        buffer = RecurrentRolloutBuffer(
            rollout_length=config.rollout_length,
            num_envs=config.num_envs,
            num_agents=len(config.controlled_agents),
            actor_obs_dim=current_actor_obs.shape[-1],
            critic_obs_dim=current_critic_obs.shape[-1],
            action_dim=config.action_dim,
            frame_stack=3,
            visual_feature_dim=512,
            recurrent_hidden_dim=config.recurrent_hidden_dim,
            device=storage_device,
        )
        actor_hidden = model.initial_actor_hidden(config.num_envs, device)
        critic_hidden = model.initial_critic_hidden(config.num_envs, device)
        actor_reset_mask = torch.zeros(
            config.num_envs, len(config.controlled_agents), device=device
        )
        critic_reset_mask = torch.zeros(config.num_envs, device=device)
        episode_trackers = [
            _new_episode_tracker(len(config.controlled_agents))
            for _ in range(config.num_envs)
        ]
        episode_index = _last_logged_episode(episode_metrics_path)
        update = start_update
        # Use NumPy's global generator so its exact shuffle state is included
        # in checkpoint capture/restore instead of creating an untracked local RNG.
        rng = np.random
        while global_step < config.total_timesteps:
            update += 1
            update_start = time.perf_counter()
            update_start_step = global_step
            buffer.reset()
            completed_rows: List[Dict[str, Any]] = []
            reward_sum = 0.0
            reward_count = 0
            speed_sum = 0.0
            speed_count = 0
            for _rollout_step in range(config.rollout_length):
                if global_step >= config.total_timesteps:
                    break
                stored_actor_hidden = actor_hidden.detach().clone()
                stored_critic_hidden = critic_hidden.detach().clone()
                stored_actor_reset = actor_reset_mask.detach().clone()
                stored_critic_reset = critic_reset_mask.detach().clone()
                stored_visual_features = current_visual_features.detach().clone()
                with torch.no_grad():
                    (
                        actions,
                        logprobs,
                        _,
                        values,
                        _,
                        _,
                        next_actor_hidden,
                        next_critic_hidden,
                    ) = model.get_action_and_value_step(
                        current_actor_obs,
                        current_critic_obs,
                        current_visual_features,
                        actor_hidden,
                        critic_hidden,
                        actor_reset_mask,
                        critic_reset_mask,
                    )
                next_obs_dicts = []
                next_critic_dicts = []
                next_image_dicts = []
                rewards_dicts = []
                terminated_dicts = []
                truncated_dicts = []
                infos_by_env = []
                episode_done_flags = []
                for env_index, env in enumerate(envs):
                    action_dict = {
                        agent_id: actions[env_index, agent_index].detach().cpu().numpy()
                        for agent_index, agent_id in enumerate(config.controlled_agents)
                    }
                    (
                        next_observation,
                        rewards,
                        terminated,
                        truncated,
                        infos,
                        extras,
                    ) = env.step(action_dict)
                    next_obs_dicts.append(next_observation)
                    next_critic_dicts.append(extras.critic_obs)
                    next_image_dicts.append(extras.image_obs)
                    rewards_dicts.append(rewards)
                    terminated_dicts.append(terminated)
                    truncated_dicts.append(truncated)
                    infos_by_env.append(infos)
                    episode_done_flags.append(bool(extras.episode_done))
                    _update_episode_tracker(
                        episode_trackers[env_index],
                        rewards=rewards,
                        infos=infos,
                        terminated=terminated,
                        truncated=truncated,
                        controlled_agents=config.controlled_agents,
                    )
                    for agent_id in config.controlled_agents:
                        reward_sum += float(rewards.get(agent_id, 0.0) or 0.0)
                        reward_count += 1
                        info = infos.get(agent_id, {})
                        speed_sum += float(
                            info.get("forward_speed", info.get("speed", 0.0)) or 0.0
                        )
                        speed_count += 1
                bootstrap_actor_obs = _obs_dicts_to_tensor(
                    next_obs_dicts, config.controlled_agents, device
                )
                bootstrap_critic_obs = _obs_dicts_to_tensor(
                    next_critic_dicts, config.controlled_agents, device
                )
                bootstrap_images = _image_dicts_to_tensor(
                    next_image_dicts, config.controlled_agents, device
                )
                if bootstrap_images is None:
                    raise RuntimeError("RGB observations disappeared during rollout")
                bootstrap_visual_features = visual_cache.advance(bootstrap_images)
                with torch.no_grad():
                    next_values, _ = model.critic_values_step(
                        bootstrap_critic_obs,
                        bootstrap_visual_features,
                        next_critic_hidden,
                        torch.ones(config.num_envs, device=device),
                    )
                rewards_tensor = _dict_values_tensor(
                    rewards_dicts, config.controlled_agents, device
                )
                terminated_tensor = _dict_values_tensor(
                    terminated_dicts, config.controlled_agents, device
                )
                truncated_tensor = _dict_values_tensor(
                    truncated_dicts, config.controlled_agents, device
                )
                alive_mask = current_actor_obs[..., -1].clamp(0.0, 1.0)
                next_alive_mask = bootstrap_actor_obs[..., -1].clamp(0.0, 1.0)
                buffer.add(
                    actor_obs=current_actor_obs,
                    critic_obs=current_critic_obs,
                    visual_features=stored_visual_features,
                    actions=actions,
                    logprobs=logprobs,
                    rewards=rewards_tensor,
                    values=values,
                    next_values=next_values,
                    terminated=terminated_tensor,
                    truncated=truncated_tensor,
                    alive_mask=alive_mask,
                    next_alive_mask=next_alive_mask,
                    actor_reset_mask=stored_actor_reset,
                    critic_reset_mask=stored_critic_reset,
                    actor_hidden=stored_actor_hidden,
                    critic_hidden=stored_critic_hidden,
                )
                global_step += config.num_envs
                rollover_obs = list(next_obs_dicts)
                rollover_critic = list(next_critic_dicts)
                rollover_images = list(next_image_dicts)
                reset_env_indices = []
                for env_index, done in enumerate(episode_done_flags):
                    if not done:
                        continue
                    episode_index += 1
                    row = _finalize_episode_row(
                        episode_trackers[env_index],
                        episode_index=episode_index,
                        global_step=global_step,
                        fixed_delta_seconds=config.fixed_delta_seconds,
                    )
                    completed_rows.append(row)
                    _append_csv(episode_metrics_path, EPISODE_HEADER, row)
                    episode_trackers[env_index] = _new_episode_tracker(
                        len(config.controlled_agents)
                    )
                    reset_observation, reset_metadata = reset_formal_intersection_env(
                        envs[env_index], max_episode_steps=512
                    )
                    rollover_obs[env_index] = reset_observation
                    rollover_critic[env_index] = reset_metadata["critic_obs"]
                    rollover_images[env_index] = reset_metadata.get("image_obs")
                    reset_env_indices.append(env_index)
                rollover_actor_obs = _obs_dicts_to_tensor(
                    rollover_obs, config.controlled_agents, device
                )
                rollover_critic_obs = _obs_dicts_to_tensor(
                    rollover_critic, config.controlled_agents, device
                )
                rollover_image_tensor = _image_dicts_to_tensor(
                    rollover_images, config.controlled_agents, device
                )
                if rollover_image_tensor is None:
                    raise RuntimeError("RGB observations disappeared after reset")
                if reset_env_indices:
                    visual_cache.reset_envs(rollover_image_tensor, reset_env_indices)
                done_agents = (terminated_tensor + truncated_tensor) > 0.0
                # A single controlled agent can finish before the full environment.
                # Replace its whole three-frame history immediately so stale live
                # features cannot survive a death boundary.  Full environment resets
                # were already refreshed above and do not need a second encoding.
                agent_cache_reset = done_agents.clone()
                for env_index in reset_env_indices:
                    agent_cache_reset[env_index].zero_()
                if bool(agent_cache_reset.any().item()):
                    visual_cache.reset_agents(rollover_image_tensor, agent_cache_reset)
                rollover_visual_features = visual_cache.features
                next_actor_hidden = next_actor_hidden.masked_fill(
                    done_agents.unsqueeze(-1), 0.0
                )
                next_actor_reset = (1.0 - done_agents.to(torch.float32)) * next_alive_mask
                next_critic_reset = torch.ones(config.num_envs, device=device)
                for env_index in reset_env_indices:
                    next_actor_hidden[env_index].zero_()
                    next_critic_hidden[env_index].zero_()
                    next_actor_reset[env_index].zero_()
                    next_critic_reset[env_index] = 0.0
                current_actor_obs = rollover_actor_obs
                current_critic_obs = rollover_critic_obs
                current_images = rollover_image_tensor
                current_visual_features = rollover_visual_features
                actor_hidden = next_actor_hidden.detach()
                critic_hidden = next_critic_hidden.detach()
                actor_reset_mask = next_actor_reset.detach()
                critic_reset_mask = next_critic_reset.detach()
            buffer.compute_returns_and_advantages(config.gamma, config.gae_lambda)
            learning_rate = config.learning_rate_at(global_step)
            entropy_coef = config.entropy_coef_at(global_step)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            losses = ppo_update(
                model=model,
                optimizer=optimizer,
                buffer=buffer,
                config=config,
                device=device,
                entropy_coef=entropy_coef,
                rng=rng,
            )
            returns, mask = buffer.flattened_returns_and_mask()
            explained_variance = _explained_variance(
                returns, buffer.values[: buffer.step], mask
            )
            checkpoint_path = ""
            if update % config.checkpoint_interval_updates == 0 or global_step >= config.total_timesteps:
                checkpoint_path = str(
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        global_step=global_step,
                        update=update,
                        config=config,
                        checkpoint_dir=checkpoint_dir,
                        model_metadata=metadata,
                    )
                )
            completed = len(completed_rows)
            mean_episode_return = (
                float(np.mean([row["episode_return"] for row in completed_rows]))
                if completed
                else 0.0
            )
            collision_rate = (
                float(np.mean([row["collision_to_ego"] for row in completed_rows]))
                if completed
                else 0.0
            )
            mean_episode_length = (
                float(np.mean([row["episode_length"] for row in completed_rows]))
                if completed
                else 0.0
            )
            action_mask = buffer.alive_mask[: buffer.step].unsqueeze(-1)
            action_denom = action_mask.sum().clamp_min(1.0)
            mean_forward = float(
                (buffer.actions[: buffer.step, ..., 0:1] * action_mask).sum().item()
                / action_denom.item()
            )
            mean_abs_steer = float(
                (buffer.actions[: buffer.step, ..., 1:2].abs() * action_mask).sum().item()
                / action_denom.item()
            )
            duration = max(time.perf_counter() - update_start, 1e-8)
            steps_per_second = (global_step - update_start_step) / duration
            metrics_row = {
                "update": update,
                "global_step": global_step,
                "algorithm": config.algorithm,
                "architecture_version": config.architecture_version,
                "npc_reward_version": config.npc_reward_version,
                "image_encoder_variant": config.image_encoder_variant,
                "frame_stack": config.frame_stack,
                "learning_rate": learning_rate,
                "entropy_coef": entropy_coef,
                **losses,
                "explained_variance": explained_variance,
                "mean_shaped_reward": reward_sum / max(reward_count, 1),
                "mean_episode_return": mean_episode_return,
                "completed_episodes": completed,
                "collision_rate": collision_rate,
                "mean_episode_length": mean_episode_length,
                "mean_forward_action": mean_forward,
                "mean_abs_steer": mean_abs_steer,
                "mean_speed_mps": speed_sum / max(speed_count, 1),
                "env_steps_per_sec": steps_per_second,
                "checkpoint_path": checkpoint_path,
            }
            _append_csv(metrics_path, METRICS_HEADER, metrics_row)
            if update % config.log_interval == 0 or checkpoint_path:
                print(
                    "update={} step={}/{} reward={:.4f} collision_rate={:.3f} "
                    "policy_loss={:.4f} value_loss={:.4f} sps={:.2f}".format(
                        update,
                        global_step,
                        config.total_timesteps,
                        metrics_row["mean_shaped_reward"],
                        collision_rate,
                        losses["policy_loss"],
                        losses["value_loss"],
                        steps_per_second,
                    ),
                    flush=True,
                )
        return run_dir
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train isolated recurrent parameter-sharing MAPPO")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--total-timesteps", type=int, default=800_000)
    parser.add_argument("--resume", default="")
    parser.add_argument("--resnet-checkpoint", default=None)
    parser.add_argument("--dynamics-manifest", default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> RPSMAPPOConfig:
    config = default_intersection_config(
        _REPO_ROOT,
        run_name=args.run_name,
        total_timesteps=args.total_timesteps,
        resume=args.resume or None,
        resnet_checkpoint=args.resnet_checkpoint,
        dynamics_manifest=args.dynamics_manifest,
    )
    if args.log_dir:
        config.log_dir = str(Path(args.log_dir).expanduser().resolve())
    if args.cpu:
        config.cuda = False
    return config


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = build_config(args)
    if args.dry_run:
        _validate_assets(config)
        print(json.dumps(asdict(config), indent=2, ensure_ascii=False))
        return
    train(config)


if __name__ == "__main__":
    main()
