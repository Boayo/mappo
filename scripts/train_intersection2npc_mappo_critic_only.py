"""Independent Critic-only candidate scoring run; keeps the original entry intact.

Run this file with the existing MAPPO Python environment. The shared trajectory
Critic stays frozen; MAPPO (including its own centralized critic) trains afresh.
Only soft candidate scoring changes relative to the established shared-Critic
launcher. Its candidate generator, hard-filter setting, sampling, temperature,
reward and executor are inherited. Evaluation reads these settings from the
checkpoint; use the existing stochastic MAPPO evaluation protocol.
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
if str(_THIS_FILE.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_FILE.parent))

# Independent right-click settings. No original launcher globals are modified.
RIGHT_CLICK_TOTAL_TIMESTEPS = 800_000
RIGHT_CLICK_USE_LSTM = True
RIGHT_CLICK_LSTM_CELL_SIZE = 64
RIGHT_CLICK_RECURRENT_SEQUENCE_LENGTH = 32
RIGHT_CLICK_MAX_AUTO_RESTARTS = 5

# Prefer the exact calibrated no-dynamics manifest used for the original run.
# Empty uses the established launcher's automatic calibrated-manifest lookup;
# the resolved absolute path is printed before training and saved in config.
RIGHT_CLICK_SHARED_PPO_CRITIC_MANIFEST = ""
RIGHT_CLICK_CRITIC_DYNAMICS_MANIFEST = str(
    _REPO_ROOT / "artifacts/shared_ppo_v1/dynamics/vehicle_dynamics_manifest_v3.json"
)
RIGHT_CLICK_PRETRAINED_CHECKPOINT = str(
    _REPO_ROOT / "artifacts/resnet_finetune/intersection2npc_resnet18_photoaug/best.pt"
)

CRITIC_ONLY_SCORE_WEIGHTS = {
    "router_goal_progress_weight": 0.0,
    "router_heading_alignment_weight": 0.0,
    "router_launch_turn_penalty_weight": 0.0,
    "router_anchor_deviation_penalty_weight": 0.0,
    "route_center_deviation_penalty_weight": 0.0,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps", type=int, default=RIGHT_CLICK_TOTAL_TIMESTEPS)
    parser.add_argument("--pretrained-checkpoint", default=RIGHT_CLICK_PRETRAINED_CHECKPOINT)
    parser.add_argument("--shared-ppo-critic-manifest", default=RIGHT_CLICK_SHARED_PPO_CRITIC_MANIFEST)
    parser.add_argument("--critic-dynamics-manifest", default=RIGHT_CLICK_CRITIC_DYNAMICS_MANIFEST)
    parser.add_argument("--max-auto-restarts", type=int, default=RIGHT_CLICK_MAX_AUTO_RESTARTS)
    parser.add_argument("--dry-run", action="store_true", help="resolve and print settings without starting CARLA or training")
    args = parser.parse_args(argv)
    if args.total_timesteps <= 0:
        parser.error("--total-timesteps must be positive")
    return args


def build_command(args):
    # Reuse the actual formal shared-Critic chain, including the frozen ResNet
    # and disabled geometric hard filter. Do not infer settings from generic
    # MAPPOConfig defaults or mutate the old launcher's configuration dicts.
    from train_intersection2npc_mappo_offline_resnet import (
        _enable_flag,
        _set_option,
        build_command as build_original_command,
    )

    original_args = argparse.Namespace(
        pretrained_checkpoint=args.pretrained_checkpoint,
        shared_ppo_critic_manifest=args.shared_ppo_critic_manifest,
        critic_dynamics_manifest=args.critic_dynamics_manifest,
        total_timesteps=args.total_timesteps,
        resume="",
    )
    command = list(build_original_command(original_args))
    for key, value in CRITIC_ONLY_SCORE_WEIGHTS.items():
        _set_option(command, "--" + key.replace("_", "-"), str(value))
    _set_option(command, "--offline-critic-mode", "shared_ppo")
    _enable_flag(command, "--no-route-score-gate-enabled", "--route-score-gate-enabled")
    if RIGHT_CLICK_USE_LSTM:
        _enable_flag(command, "--use-lstm", "--no-use-lstm")
    else:
        _enable_flag(command, "--no-use-lstm", "--use-lstm")
    _set_option(command, "--lstm-cell-size", str(RIGHT_CLICK_LSTM_CELL_SIZE))
    _set_option(command, "--recurrent-sequence-length", str(RIGHT_CLICK_RECURRENT_SEQUENCE_LENGTH))
    _set_option(command, "--total-timesteps", str(args.total_timesteps))
    _set_option(
        command,
        "--run-name",
        "intersection2npc_critic_only_lstm_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    return command


def main():
    args = parse_args()
    command = build_command(args)
    from train_intersection2npc_mappo_offline_resnet import (
        _option_value,
        _run_dir_from_command,
        _run_supervised,
    )

    print("New experiment: Critic-only scores; fresh MAPPO training", flush=True)
    print("Soft scoring weights:", CRITIC_ONLY_SCORE_WEIGHTS, flush=True)
    for flag in (
        "--total-timesteps", "--lstm-cell-size", "--recurrent-sequence-length",
        "--shared-ppo-critic-manifest", "--critic-dynamics-manifest",
        "--router-selection-mode", "--router-selection-temperature",
        "--router-temperature", "--router-temperature-final",
    ):
        print(flag.lstrip("-") + ":", _option_value(command, flag) or "inherited default", flush=True)
    print("Use LSTM:", "--use-lstm" in command, flush=True)
    print("Router sampling enabled:", "--router-resample" in command, flush=True)
    print("Geometric hard filter enabled:", "--route-feasibility-filter-enabled" in command, flush=True)
    print("Output directory:", _run_dir_from_command(command), flush=True)
    print("Resolved command:", " ".join(command), flush=True)
    if not args.dry_run:
        _run_supervised(command, max(0, int(args.max_auto_restarts)))


if __name__ == "__main__":
    main()
