"""Right-click swapped-route T-junction training with 0-10 m/s targets.

Reuse the Intersection Critic-only experiment: offline-fine-tuned frozen
ResNet18, LSTM, shared trajectory Critic, zero auxiliary scoring weights,
and the established optimizer, Router and controller settings. The existing
T-junction Router-follow ablation is intentionally a separate experiment.
The ResNet weights are transferred from the Intersection photoaug pretrain.
Only NPC start/end positions are exchanged; current Ego geometry is preserved.
Positive acceleration uses each vehicle's a_max with no extra acceleration cap.
"""

import sys
import os
from datetime import datetime
from pathlib import Path


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
for _path in (str(_THIS_FILE.parent), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import train_intersection2npc_mappo_critic_only as established


RIGHT_CLICK_SCENE_KEY = "tjunction2npc_swaproutes"
RIGHT_CLICK_TARGET_SPEED_MIN_MPS = 0.0
RIGHT_CLICK_TARGET_SPEED_MAX_MPS = 10.0
RIGHT_CLICK_MAX_EPISODE_STEPS = 200
# Explicit startup path for IDE/right-click runs without a shell export.
RIGHT_CLICK_CARLA_SERVER = "/home/simplexity/CARLA_0.9.13/CarlaUE4.sh"


def parse_args(argv=None):
    # The established defaults start fresh, use 800,000 steps and LSTM 64/32,
    # and expose the pretrained checkpoint and shared-Critic asset arguments.
    return established.parse_args(argv)


def configure_carla_server(configured):
    """Set the launcher's environment before runtime imports/child creation."""
    server = Path(configured).expanduser()
    if not server.is_file():
        raise FileNotFoundError(
            "CARLA startup script not found: {}. Set RIGHT_CLICK_CARLA_SERVER "
            "to the existing CarlaUE4.sh path.".format(server)
        )
    resolved = str(server.resolve())
    os.environ["CARLA_SERVER"] = resolved
    print("Training CARLA_SERVER:", resolved, flush=True)
    return resolved


def build_command(args):
    from cleanrl_mappo.scene_presets import resolve_scene_preset
    from train_intersection2npc_mappo_offline_resnet import _set_option

    command = list(established.build_command(args))
    scene = resolve_scene_preset(RIGHT_CLICK_SCENE_KEY)
    _set_option(command, "--env-id", scene.env_id)
    _set_option(command, "--max-episode-steps", str(RIGHT_CLICK_MAX_EPISODE_STEPS))
    # Prediction and execution share these bounds and acceleration settings.
    _set_option(command, "--target-speed-min-mps", str(RIGHT_CLICK_TARGET_SPEED_MIN_MPS))
    for vehicle in ("tesla", "carlacola"):
        _set_option(command, "--" + vehicle + "-target-speed-max-mps", str(RIGHT_CLICK_TARGET_SPEED_MAX_MPS))
    while "--target-speed-max-accel-mps2" in command:
        index = command.index("--target-speed-max-accel-mps2")
        del command[index:index + 2]
    command = [value for value in command if value != "--target-speed-uncapped-accel"]
    command.append("--target-speed-uncapped-accel")
    _set_option(
        command, "--run-name",
        "tjunction2npc_swaproutes_critic_only_lstm_speed10_uncapped_accel_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    return command


def main():
    args = parse_args()
    if not args.dry_run:
        # The supervisor copies os.environ for its training child. Configure
        # before importing the CARLA runtime or starting that child process.
        configure_carla_server(RIGHT_CLICK_CARLA_SERVER)
    command = build_command(args)
    from train_intersection2npc_mappo_offline_resnet import (
        _option_value, _run_dir_from_command, _run_supervised,
    )

    print("Fresh swapped-route T-junction MAPPO: Critic-only, frozen fine-tuned ResNet18, LSTM", flush=True)
    print("NPC routes exchanged: car2/Carlacola on the original left route; car3/Tesla on the original right route; current Ego preserved", flush=True)
    print("Soft scoring weights:", established.CRITIC_ONLY_SCORE_WEIGHTS, flush=True)
    print("NPC target speed range: 0-10 m/s for Tesla and Carlacola", flush=True)
    print("Positive acceleration limit: vehicle a_max only (no extra cap)", flush=True)
    for flag in (
        "--env-id", "--total-timesteps", "--max-episode-steps",
        "--target-speed-min-mps", "--tesla-target-speed-max-mps", "--carlacola-target-speed-max-mps",
        "--resnet-pretrained-checkpoint", "--resnet-online-mode",
        "--lstm-cell-size", "--recurrent-sequence-length",
        "--shared-ppo-critic-manifest", "--critic-dynamics-manifest",
        "--vehicle-dynamics-manifest", "--router-selection-temperature",
        "--lambda-router-follow",
    ):
        print(flag.lstrip("-") + ":", _option_value(command, flag) or "inherited default", flush=True)
    print("Use LSTM:", "--use-lstm" in command, flush=True)
    print("ResNet: transferred Intersection photoaug weights; frozen during MAPPO training", flush=True)
    print("Output directory:", _run_dir_from_command(command), flush=True)
    print("Resolved command:", " ".join(command), flush=True)
    if not args.dry_run:
        _run_supervised(command, max(0, int(args.max_auto_restarts)))


if __name__ == "__main__":
    main()
