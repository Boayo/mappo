"""Train swapped-route T-junction MAPPO with simplified joint candidate scores.

Reuse train_tjunction2npc_mappo_critic_only.py unchanged: 0-10 m/s targets
for both NPCs, no extra acceleration cap, 200-step episodes, fresh 800,000
step MAPPO training, frozen Intersection ResNet18, and LSTM. Vehicle a_max
still applies. Only candidate scores and the fresh run name change:
normalized Critic + 4 * route progress + 1 * heading alignment.
Launch-turn, anchor-deviation and center-deviation penalties remain zero.

Right-click runs training. --dry-run resolves assets and prints the command
without starting CARLA. The pretrained asset options and --total-timesteps
are inherited from the source launcher. The default CARLA wrapper expects
/mappo/tjunction_run/CARLA_0.9.13; override with --carla-server if needed.
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "scripts", ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_tjunction2npc_mappo_critic_only as reference_training


RIGHT_CLICK_CARLA_SERVER = os.environ.get(
    "CARLA_SERVER", str(ROOT / "tools/carla_headless_tjunction.sh")
)
RIGHT_CLICK_SHARED_PPO_CRITIC_MANIFEST = str(
    ROOT / "artifacts/shared_ppo_v1/calibration/shared_ppo_no_dynamics_manifest_formal_executor_v8_calibrated.json"
)
SIMPLIFIED_SCORE_WEIGHTS = {
    "router_goal_progress_weight": 4.0,
    "router_heading_alignment_weight": 1.0,
    "router_launch_turn_penalty_weight": 0.0,
    "router_anchor_deviation_penalty_weight": 0.0,
    "route_center_deviation_penalty_weight": 0.0,
}


def parse_args(argv=None):
    defaults = reference_training.parse_args([])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps", type=int, default=defaults.total_timesteps)
    parser.add_argument("--pretrained-checkpoint", default=defaults.pretrained_checkpoint)
    parser.add_argument("--shared-ppo-critic-manifest", default=RIGHT_CLICK_SHARED_PPO_CRITIC_MANIFEST)
    parser.add_argument("--critic-dynamics-manifest", default=defaults.critic_dynamics_manifest)
    parser.add_argument("--max-auto-restarts", type=int, default=defaults.max_auto_restarts)
    parser.add_argument("--carla-server", default=RIGHT_CLICK_CARLA_SERVER)
    parser.add_argument("--dry-run", action="store_true", help="resolve assets and print settings without starting CARLA")
    args = parser.parse_args(argv)
    if args.total_timesteps <= 0:
        parser.error("--total-timesteps must be positive")
    return args


def build_command(args):
    from train_intersection2npc_mappo_offline_resnet import _set_option

    command = list(reference_training.build_command(args))
    for key, value in SIMPLIFIED_SCORE_WEIGHTS.items():
        _set_option(command, "--" + key.replace("_", "-"), str(value))
    _set_option(
        command,
        "--run-name",
        "tjunction2npc_swaproutes_simplified_joint_lstm_speed10_uncapped_accel_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    return command


def main():
    args = parse_args()
    if not args.dry_run:
        reference_training.configure_carla_server(args.carla_server)
    command = build_command(args)
    from train_intersection2npc_mappo_offline_resnet import (
        _option_value, _run_dir_from_command, _run_supervised,
    )

    print("Configuration source:", Path(reference_training.__file__).resolve(), flush=True)
    print("Fresh swapped-route T-junction MAPPO: simplified joint scoring", flush=True)
    print("NPC routes exchanged; current Ego geometry preserved", flush=True)
    print("Scores: normalized Critic (coefficient 1) + 4 * progress + heading alignment", flush=True)
    print("Auxiliary weights:", SIMPLIFIED_SCORE_WEIGHTS, flush=True)
    print("Launch-turn gate disabled; progress and heading remain active at low speed", flush=True)
    print("NPC target speeds: 0-10 m/s; acceleration: vehicle a_max only (no extra cap)", flush=True)
    for flag in (
        "--env-id", "--seed", "--total-timesteps", "--max-episode-steps",
        "--target-speed-min-mps", "--tesla-target-speed-max-mps", "--carlacola-target-speed-max-mps",
        "--resnet-pretrained-checkpoint", "--resnet-online-mode",
        "--lstm-cell-size", "--recurrent-sequence-length",
        "--shared-ppo-critic-manifest", "--critic-dynamics-manifest",
        "--vehicle-dynamics-manifest", "--router-selection-mode",
        "--router-selection-temperature", "--lambda-router-follow",
    ):
        print(flag.lstrip("-") + ":", _option_value(command, flag) or "inherited default", flush=True)
    print("Output directory:", _run_dir_from_command(command), flush=True)
    print("Resolved command:", " ".join(command), flush=True)
    if not args.dry_run:
        _run_supervised(command, max(0, int(args.max_auto_restarts)))


if __name__ == "__main__":
    main()
