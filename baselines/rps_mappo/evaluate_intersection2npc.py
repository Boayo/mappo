"""Small checkpoint smoke evaluation for the isolated RPS-MAPPO baseline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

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

from baselines.rps_mappo.checkpointing import (
    infer_run_dir_from_checkpoint,
    load_checkpoint,
    read_checkpoint_config,
)
from baselines.rps_mappo.config import RPSMAPPOConfig
from baselines.rps_mappo.networks import RPSMAPPOPolicy
from baselines.rps_mappo.trainer import (
    EPISODE_HEADER,
    _finalize_episode_row,
    _image_dicts_to_tensor,
    _model_metadata,
    _new_episode_tracker,
    _obs_dicts_to_tensor,
    _update_episode_tracker,
    reset_formal_intersection_env,
    set_seed,
)


RIGHT_CLICK_CHECKPOINT = ""
RIGHT_CLICK_EPISODES = 20


def _configure_eval_environment(
    env: TJunctionAdapter,
    *,
    terminate_on_collision: bool,
    jitter_enabled: bool,
    jitter_longitudinal_m: float,
    jitter_lateral_m: float,
    jitter_yaw_deg: float,
    jitter_seed: int,
) -> Dict[str, Any]:
    raw_env = getattr(env, "env", None)
    for container_name in ("configs",):
        container = getattr(raw_env, container_name, None)
        if isinstance(container, dict) and isinstance(container.get("env"), dict):
            container["env"]["terminate_on_collision_to_ego"] = bool(
                terminate_on_collision
            )
    env_config = getattr(raw_env, "_env_config", None)
    if isinstance(env_config, dict):
        env_config["terminate_on_collision_to_ego"] = bool(terminate_on_collision)
    jitter = {
        "enabled": bool(jitter_enabled),
        "longitudinal_m": float(jitter_longitudinal_m),
        "lateral_m": float(jitter_lateral_m),
        "yaw_deg": float(jitter_yaw_deg),
        "seed": int(jitter_seed),
    }
    setter = getattr(raw_env, "configure_eval_start_jitter", None)
    if jitter_enabled and not callable(setter):
        raise RuntimeError("Intersection environment does not support eval start jitter")
    if callable(setter):
        setter(
            enabled=jitter["enabled"],
            longitudinal_m=jitter["longitudinal_m"],
            lateral_m=jitter["lateral_m"],
            yaw_deg=jitter["yaw_deg"],
            seed=jitter["seed"],
        )
    return jitter


def _write_episode_rows(path: Path, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EPISODE_HEADER))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in EPISODE_HEADER})


def evaluate(args: argparse.Namespace) -> Path:
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    saved_config, saved_metadata = read_checkpoint_config(str(checkpoint))
    config = RPSMAPPOConfig.from_dict(saved_config)
    config.resume = None
    config.num_envs = 1
    config.cuda = args.device == "cuda"
    device = torch.device(
        "cuda" if config.cuda and torch.cuda.is_available() else "cpu"
    )
    if args.device == "cuda" and device.type != "cuda":
        print("CUDA unavailable; smoke evaluation is falling back to CPU.", flush=True)
    set_seed(args.seed, use_cuda=device.type == "cuda")
    run_dir = infer_run_dir_from_checkpoint(str(checkpoint))
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else run_dir
        / "evaluation"
        / ("rps_mappo_smoke_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    env = TJunctionAdapter(config=config)
    env.apply_route_control_mode_override()
    jitter = _configure_eval_environment(
        env,
        terminate_on_collision=True,
        jitter_enabled=not args.no_jitter,
        jitter_longitudinal_m=args.jitter_longitudinal_m,
        jitter_lateral_m=args.jitter_lateral_m,
        jitter_yaw_deg=args.jitter_yaw_deg,
        jitter_seed=args.jitter_seed,
    )
    rows = []
    try:
        first_obs, first_meta = reset_formal_intersection_env(
            env, max_episode_steps=512
        )
        actor_obs = _obs_dicts_to_tensor([first_obs], config.controlled_agents, device)
        critic_obs = _obs_dicts_to_tensor(
            [first_meta["critic_obs"]], config.controlled_agents, device
        )
        images = _image_dicts_to_tensor(
            [first_meta.get("image_obs")], config.controlled_agents, device
        )
        if images is None:
            raise RuntimeError("RPS-MAPPO evaluation requires RGB observations")
        runtime_metadata = _model_metadata(
            actor_obs_dim=actor_obs.shape[-1],
            critic_obs_dim=critic_obs.shape[-1],
            config=config,
        )
        if runtime_metadata != saved_metadata:
            raise RuntimeError(
                "Evaluation observation metadata differs from checkpoint: saved={} runtime={}".format(
                    saved_metadata, runtime_metadata
                )
            )
        model = RPSMAPPOPolicy(
            actor_obs_dim=actor_obs.shape[-1],
            critic_obs_dim=critic_obs.shape[-1],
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
            resnet_pretrained_checkpoint=None,
        ).to(device)
        checkpoint_payload = load_checkpoint(
            checkpoint_path=str(checkpoint),
            model=model,
            optimizer=None,
            config=config,
            model_metadata=runtime_metadata,
            device=device,
            restore_rng=False,
        )
        checkpoint_global_step = int(checkpoint_payload.get("global_step", 0))
        model.eval()
        visual_cache = FrozenVisualFeatureCache(model)
        for episode_index in range(1, int(args.episodes) + 1):
            if episode_index == 1:
                observation, metadata = first_obs, first_meta
            else:
                observation, metadata = reset_formal_intersection_env(
                    env, max_episode_steps=512
                )
            actor_obs = _obs_dicts_to_tensor(
                [observation], config.controlled_agents, device
            )
            critic_obs = _obs_dicts_to_tensor(
                [metadata["critic_obs"]], config.controlled_agents, device
            )
            images = _image_dicts_to_tensor(
                [metadata.get("image_obs")], config.controlled_agents, device
            )
            if images is None:
                raise RuntimeError("RGB observations disappeared during evaluation")
            visual_cache.clear()
            visual_features = visual_cache.initialize(images)
            actor_hidden = model.initial_actor_hidden(1, device)
            critic_hidden = model.initial_critic_hidden(1, device)
            actor_reset = torch.zeros(1, len(config.controlled_agents), device=device)
            critic_reset = torch.zeros(1, device=device)
            tracker = _new_episode_tracker(len(config.controlled_agents))
            episode_done = False
            while not episode_done and tracker["length"] < config.max_episode_steps:
                with torch.no_grad():
                    (
                        actions,
                        _,
                        _,
                        _,
                        _,
                        _,
                        next_actor_hidden,
                        next_critic_hidden,
                    ) = model.get_action_and_value_step(
                        actor_obs,
                        critic_obs,
                        visual_features,
                        actor_hidden,
                        critic_hidden,
                        actor_reset,
                        critic_reset,
                        deterministic=args.deterministic,
                    )
                action_dict = {
                    agent_id: actions[0, agent_index].detach().cpu().numpy()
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
                _update_episode_tracker(
                    tracker,
                    rewards=rewards,
                    infos=infos,
                    terminated=terminated,
                    truncated=truncated,
                    controlled_agents=config.controlled_agents,
                )
                episode_done = bool(extras.episode_done)
                if episode_done:
                    break
                actor_obs = _obs_dicts_to_tensor(
                    [next_observation], config.controlled_agents, device
                )
                critic_obs = _obs_dicts_to_tensor(
                    [extras.critic_obs], config.controlled_agents, device
                )
                images = _image_dicts_to_tensor(
                    [extras.image_obs], config.controlled_agents, device
                )
                if images is None:
                    raise RuntimeError("RGB observations disappeared during evaluation")
                visual_features = visual_cache.advance(images)
                done_tensor = torch.tensor(
                    [
                        [
                            bool(terminated.get(agent_id, False))
                            or bool(truncated.get(agent_id, False))
                            for agent_id in config.controlled_agents
                        ]
                    ],
                    device=device,
                )
                actor_hidden = next_actor_hidden.masked_fill(
                    done_tensor.unsqueeze(-1), 0.0
                )
                critic_hidden = next_critic_hidden
                actor_reset = (1.0 - done_tensor.to(torch.float32)) * actor_obs[..., -1]
                critic_reset = torch.ones(1, device=device)
            row = _finalize_episode_row(
                tracker,
                episode_index=episode_index,
                global_step=checkpoint_global_step,
                fixed_delta_seconds=config.fixed_delta_seconds,
            )
            rows.append(row)
            print(
                "episode={}/{} collision={} return={:.3f} length={}".format(
                    episode_index,
                    args.episodes,
                    int(row["collision_to_ego"]),
                    row["episode_return"],
                    row["episode_length"],
                ),
                flush=True,
            )
    finally:
        env.close()
    _write_episode_rows(output_dir / "episode_metrics.csv", rows)
    summary = {
        "episodes": len(rows),
        "collision_rate": float(np.mean([row["collision_to_ego"] for row in rows])),
        "car2_collision_rate": float(
            np.mean([row["car2_collision_to_ego"] for row in rows])
        ),
        "car3_collision_rate": float(
            np.mean([row["car3_collision_to_ego"] for row in rows])
        ),
        "mean_episode_return": float(np.mean([row["episode_return"] for row in rows])),
        "mean_car2_return": float(np.mean([row["car2_return"] for row in rows])),
        "mean_car3_return": float(np.mean([row["car3_return"] for row in rows])),
        "mean_episode_length": float(np.mean([row["episode_length"] for row in rows])),
        "mean_ttfc_seconds": float(
            np.mean(
                [float(row["ttfc_seconds"]) for row in rows if row["ttfc_seconds"] != ""]
            )
        )
        if any(row["ttfc_seconds"] != "" for row in rows)
        else None,
        "mean_invalid_collision_count": float(
            np.mean([row["invalid_collision_count"] for row in rows])
        ),
        "ego_offroad_rate": float(np.mean([row["ego_offroad"] for row in rows])),
        "ego_otherlane_rate": float(np.mean([row["ego_otherlane"] for row in rows])),
        "mean_speed_mps": float(np.mean([row["mean_speed_mps"] for row in rows])),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    run_config = {
        "checkpoint": str(checkpoint),
        "device": str(device),
        "episodes": int(args.episodes),
        "mode": "deterministic" if args.deterministic else "stochastic",
        "terminate_on_collision_to_ego": True,
        "eval_start_jitter": jitter,
        "output_dir": str(output_dir),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("RPS-MAPPO smoke evaluation output:", output_dir, flush=True)
    return output_dir


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-evaluate an RPS-MAPPO checkpoint")
    parser.add_argument("--checkpoint", default=RIGHT_CLICK_CHECKPOINT)
    parser.add_argument("--episodes", type=int, default=RIGHT_CLICK_EPISODES)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--no-jitter", action="store_true")
    parser.add_argument("--jitter-longitudinal-m", type=float, default=5.0)
    parser.add_argument("--jitter-lateral-m", type=float, default=0.4)
    parser.add_argument("--jitter-yaw-deg", type=float, default=5.0)
    parser.add_argument("--jitter-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-dir", default="")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.checkpoint:
        raise ValueError(
            "Set RIGHT_CLICK_CHECKPOINT or pass --checkpoint /path/to/checkpoint.pt"
        )
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
