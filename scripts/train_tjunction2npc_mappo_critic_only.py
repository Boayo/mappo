"""Right-click fresh T-junction training with swapped NPC routes and a 2.5 cap.

Reuse the Intersection Critic-only experiment: offline-fine-tuned frozen
ResNet18, LSTM, shared trajectory Critic, zero auxiliary scoring weights,
and the established optimizer, Router and controller settings. The existing
T-junction Router-follow ablation is intentionally a separate experiment.
The ResNet weights are transferred from the Intersection photoaug pretrain.
Only NPC start/end positions are exchanged; current Ego geometry is preserved.
"""

import sys
from datetime import datetime
from pathlib import Path


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
for _path in (str(_THIS_FILE.parent), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import train_intersection2npc_mappo_critic_only as established


RIGHT_CLICK_SCENE_KEY = "tjunction2npc_swaproutes"
RIGHT_CLICK_TARGET_SPEED_MAX_ACCEL_MPS2 = 2.5
RIGHT_CLICK_MAX_EPISODE_STEPS = 200


def parse_args(argv=None):
    # The established defaults start fresh, use 800,000 steps and LSTM 64/32,
    # and expose the pretrained checkpoint and shared-Critic asset arguments.
    return established.parse_args(argv)


def build_command(args):
    from cleanrl_mappo.scene_presets import resolve_scene_preset
    from train_intersection2npc_mappo_offline_resnet import _set_option

    command = list(established.build_command(args))
    scene = resolve_scene_preset(RIGHT_CLICK_SCENE_KEY)
    _set_option(command, "--env-id", scene.env_id)
    _set_option(command, "--max-episode-steps", str(RIGHT_CLICK_MAX_EPISODE_STEPS))
    # Explicitly cap both generated candidate dynamics and executed controls;
    # do not depend on the generic default or an inherited uncapped flag.
    command = [value for value in command if value != "--target-speed-uncapped-accel"]
    _set_option(command, "--target-speed-max-accel-mps2", str(RIGHT_CLICK_TARGET_SPEED_MAX_ACCEL_MPS2))
    _set_option(
        command, "--run-name",
        "tjunction2npc_swaproutes_critic_only_lstm_capped_accel_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    return command


def main():
    args = parse_args()
    command = build_command(args)
    from train_intersection2npc_mappo_offline_resnet import (
        _option_value, _run_dir_from_command, _run_supervised,
    )

    print("Fresh swapped-route T-junction MAPPO: Critic-only, frozen fine-tuned ResNet18, LSTM", flush=True)
    print("NPC routes exchanged: car2/Carlacola on the original left route; car3/Tesla on the original right route; current Ego preserved", flush=True)
    print("Soft scoring weights:", established.CRITIC_ONLY_SCORE_WEIGHTS, flush=True)
    for flag in (
        "--env-id", "--total-timesteps", "--max-episode-steps", "--target-speed-max-accel-mps2",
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
