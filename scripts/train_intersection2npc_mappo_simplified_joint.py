"""Train Intersection2NPC with the swapped-route T-junction experiment settings.

Reuse train_tjunction2npc_mappo_simplified_joint as the configuration source.
Only the environment and fresh run name change. In particular, retain frozen
ResNet18, LSTM 64/32, normalized trajectory Critic + 4 * progress + heading,
0-10 m/s NPC target speeds, vehicle a_max only, and 200-step episodes.
The CARLA installation/wrapper is shared with the T-junction run; its name
does not select the road scene. MAPPO starts afresh, with five automatic
resume attempts after crashes when latest.pt is available.

--dry-run validates asset paths and prints the command without starting CARLA.
"""

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "scripts", ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_tjunction2npc_mappo_simplified_joint as reference_training


def parse_args(argv=None):
    return reference_training.parse_args(argv)


def build_command(args):
    from cleanrl_mappo.scene_presets import resolve_scene_preset
    from train_intersection2npc_mappo_offline_resnet import _set_option

    command = list(reference_training.build_command(args))
    _set_option(command, "--env-id", resolve_scene_preset("intersection2npc").env_id)
    _set_option(
        command, "--run-name",
        "intersection2npc_simplified_joint_lstm_speed10_uncapped_accel_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    return command


def main():
    args = parse_args()
    command = build_command(args)
    from train_intersection2npc_mappo_offline_resnet import (
        _option_value, _run_dir_from_command, _run_supervised,
    )

    print("Configuration source:", Path(reference_training.__file__).resolve(), flush=True)
    print("Fresh four-way intersection MAPPO; T-junction settings preserved", flush=True)
    print("Only environment geometry and output run name change", flush=True)
    print("Scores: normalized Critic + 4 * progress + heading alignment", flush=True)
    print("NPC target speeds: 0-10 m/s; acceleration: vehicle a_max only", flush=True)
    print("Frozen ResNet18; LSTM 64/32; 200-step episodes", flush=True)
    for flag in (
        "--env-id", "--seed", "--total-timesteps", "--max-episode-steps",
        "--resnet-pretrained-checkpoint", "--shared-ppo-critic-manifest",
        "--critic-dynamics-manifest", "--vehicle-dynamics-manifest",
        "--router-selection-temperature", "--lambda-router-follow",
    ):
        print(flag.lstrip("-") + ":", _option_value(command, flag) or "inherited default", flush=True)
    print("Output directory:", _run_dir_from_command(command), flush=True)
    print("Resolved command:", " ".join(command), flush=True)
    if not args.dry_run:
        reference_training.reference_training.configure_carla_server(args.carla_server)
        _run_supervised(command, max(0, int(args.max_auto_restarts)))


if __name__ == "__main__":
    main()
