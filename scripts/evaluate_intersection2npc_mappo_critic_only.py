"""Right-click 500-episode evaluation of the uncapped Critic-only LSTM run.

Model, scoring, dynamics and control settings come from the checkpoint. Only
the existing formal evaluation episode protocol is specified here. The old
OS/RS entry remains unchanged; this entry invokes its explicit-CLI branch.
"""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
for _path in (str(_THIS_FILE.parent), str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

MANUAL_CHECKPOINT = (
    "/home/simplexity/zxr/mappo/mappo/logs/cleanrl_mappo/"
    "intersection2npc_sharedcritic_uncapped_accel_20261005_181527_624562/"
    "checkpoints/latest.pt"
)
EVALUATION_EPISODES = 500  # Set to 5 for the same protocol's short smoke run.
EVALUATION_DEVICE = "cuda"
EVALUATION_MAX_EPISODE_STEPS = 100  # Existing formal protocol; training uses 512.
MAX_AUTO_RESTARTS = 5
# Explicit for IDE/right-click runs, which may inherit an unset or stale value.
# This changes only this evaluation process and its children, not shell/conda
# configuration or another running project's environment.
MANUAL_CARLA_SERVER = "/home/simplexity/CARLA_0.9.13/CarlaUE4.sh"

SCORE_WEIGHT_KEYS = (
    "router_goal_progress_weight",
    "router_heading_alignment_weight",
    "router_launch_turn_penalty_weight",
    "router_anchor_deviation_penalty_weight",
    "route_center_deviation_penalty_weight",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=MANUAL_CHECKPOINT)
    parser.add_argument("--episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=EVALUATION_DEVICE)
    parser.add_argument("--max-auto-restarts", type=int, default=MAX_AUTO_RESTARTS)
    parser.add_argument("--carla-server", default=MANUAL_CARLA_SERVER)
    parser.add_argument("--dry-run", action="store_true", help="check checkpoint configuration and print the command without starting CARLA")
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    return args


def configure_carla_server(configured):
    server = Path(configured).expanduser()
    if not server.is_file():
        raise FileNotFoundError(
            "CARLA startup script not found: {}. Set MANUAL_CARLA_SERVER or "
            "--carla-server to the existing CarlaUE4.sh. Inherited CARLA_SERVER={!r}".format(
                server, os.environ.get("CARLA_SERVER")
            )
        )
    resolved = str(server.resolve())
    os.environ["CARLA_SERVER"] = resolved
    print("Evaluation CARLA_SERVER:", resolved, flush=True)
    return resolved


def validate_checkpoint_config(saved):
    """Fail before CARLA rather than silently evaluate a different experiment."""
    expected = {
        "env_id": "Town03I4C2_measure_continuous-v0",
        "offline_critic_mode": "shared_ppo",
        "use_lstm": True,
        "lstm_cell_size": 64,
        "recurrent_sequence_length": 32,
        "route_candidate_in_loop": True,
        "router_resample": True,
        "router_selection_mode": "sample_train_argmax_eval",
        "route_score_gate_enabled": False,
        "route_feasibility_filter_enabled": False,
        # Match train_intersection2npc_mappo_uncapped_accel.py and its formal
        # frozen-ResNet/shared-critic training chain. Missing None must fail:
        # otherwise the evaluator would restore its default 2.5 m/s^2 cap.
        "target_speed_max_accel_mps2": None,
        "npc_reward_version": "advrs_residual_collision",
        "image_encoder_variant": "resnet18_frozen",
        "frame_stack_override": 3,
        "resnet_online_mode": "frozen",
        "share_frozen_resnet_backbone": True,
        "frozen_resnet_feature_cache": True,
        "route_control_mode": "target_speed_route",
        "route_follower_execution_mode": "route_only",
        "route_follower_brake_guard_enabled": False,
        "route_actor_obs_enabled": True,
        "num_candidates": 5,
        "candidate_horizon": 96,
        "router_selection_temperature": 0.5,
        "tesla_target_speed_max_mps": 6.0,
        "carlacola_target_speed_max_mps": 5.0,
    }
    problems = []
    for key, value in expected.items():
        if key not in saved or saved[key] != value:
            problems.append("{}: expected {!r}, found {!r}".format(key, value, saved.get(key)))
    for key in SCORE_WEIGHT_KEYS:
        try:
            value = float(saved[key])
            if not math.isfinite(value) or abs(value) > 1e-12:
                raise ValueError()
        except (KeyError, TypeError, ValueError):
            problems.append("{} must be explicitly saved as zero; found {!r}".format(key, saved.get(key)))
    for key in ("shared_ppo_critic_manifest", "vehicle_dynamics_manifest", "critic_dynamics_manifest"):
        if not saved.get(key):
            problems.append("{} is missing".format(key))
    if problems:
        raise ValueError("Checkpoint does not match the uncapped Critic-only LSTM training configuration:\n" + "\n".join(problems))


def build_command(args, output_dir):
    # Explicit arguments bypass every SCRIPT_* override in the old entry.
    # No architecture, scoring, asset, vehicle or executor overrides are sent.
    return [
        sys.executable, str(_THIS_FILE.parent / "evaluate_mappo_routeaware.py"),
        str(args.checkpoint),
        "--evaluation-policy", "mappo",
        "--episodes", str(args.episodes),
        "--device", args.device,
        "--stochastic",
        "--evaluation-max-episode-steps", str(EVALUATION_MAX_EPISODE_STEPS),
        "--terminate-on-collision-to-ego",
        "--eval-start-jitter-enabled",
        "--eval-start-jitter-longitudinal-m", "5.0",
        "--eval-start-jitter-lateral-m", "0.4",
        "--eval-start-jitter-yaw-deg", "5.0",
        "--eval-start-jitter-seed", "1",
        "--output-dir", str(output_dir),
    ]


def main():
    args = parse_args()
    # Must precede environment imports and the supervisor's environment copy.
    carla_server = configure_carla_server(args.carla_server)
    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError("Checkpoint not found on this machine: {}".format(checkpoint))
    args.checkpoint = str(checkpoint.resolve())

    import torch
    from cleanrl_mappo.cli.evaluate_routeaware import (
        _load_checkpoint_payload, _load_config_from_checkpoint,
    )
    from evaluate_mappo_routeaware import _run_supervised

    payload = _load_checkpoint_payload(args.checkpoint, torch.device("cpu"))
    saved = dict(payload.get("config", {}) or {})
    validate_checkpoint_config(saved)
    config = _load_config_from_checkpoint(payload)
    training_step = payload.get("global_step")
    del payload  # Release model/optimizer tensors before the evaluation child.
    train_temperature = float(config.router_selection_temperature)
    eval_temperature = float(config.router_eval_temperature())
    output_dir = (
        checkpoint.parent.parent / "evaluation" / "intersection2npc"
        / (checkpoint.stem + "_critic_only_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    command = build_command(args, output_dir)
    audit = {
        "checkpoint": args.checkpoint,
        "carla_server": carla_server,
        "checkpoint_global_step": training_step,
        "checkpoint_config": saved,
        "model_settings_source": "checkpoint; no model/scoring/dynamics overrides",
        "evaluation_policy": "mappo",
        "episodes": args.episodes,
        "training_max_episode_steps": config.max_episode_steps,
        "evaluation_max_episode_steps": EVALUATION_MAX_EPISODE_STEPS,
        "evaluation_protocol": "existing formal protocol: stochastic actor/router; ego collision termination; start jitter 5m/0.4m/5deg, seed=1",
        "target_speed_max_accel_mps2": config.target_speed_max_accel_mps2,
        "training_router_temperature": train_temperature,
        "evaluation_router_temperature": eval_temperature,
        "router_sampling": True,
        "temperature_rule": "preserve existing evaluator router_eval_temperature()",
        "evaluation_command": command,
        "status": "checkpoint_config_checked; simulator/model execution pending",
    }
    print("Checkpoint config verified: uncapped acceleration, frozen ResNet, Critic-only, LSTM, five soft weights = 0", flush=True)
    print("Checkpoint:", args.checkpoint, flush=True)
    print("Training step:", training_step, flush=True)
    print("Shared Critic manifest:", config.shared_ppo_critic_manifest, flush=True)
    print("Vehicle dynamics manifest:", config.vehicle_dynamics_manifest, flush=True)
    print("Critic dynamics manifest:", config.critic_dynamics_manifest, flush=True)
    print("Acceleration limit: vehicle a_max only; target_speed_max_accel_mps2=None", flush=True)
    print("Episode horizon: training={}, evaluation={} (formal protocol)".format(config.max_episode_steps, EVALUATION_MAX_EPISODE_STEPS), flush=True)
    print("Router sampling: training=True, evaluation=True", flush=True)
    print("Router temperature: training={}, evaluation={} (existing formal protocol)".format(train_temperature, eval_temperature), flush=True)
    print("Output:", output_dir, flush=True)
    print("Resolved command:", " ".join(command), flush=True)
    if args.dry_run:
        return
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "critic_only_checkpoint_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _run_supervised(command, max(0, args.max_auto_restarts))


if __name__ == "__main__":
    main()
