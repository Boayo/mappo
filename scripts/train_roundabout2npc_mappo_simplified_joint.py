"""Fresh roundabout MAPPO using the established simplified joint settings.

Frozen ResNet18, LSTM, Critic + progress/heading scores, 0-10 m/s NPC
targets and vehicle a_max only are inherited. Episode horizon is explicit
(200 by default, approximately 5 seconds at a 0.025-second timestep). --dry-run
validates assets and prints the command without starting CARLA.
Roundabout actor IDs: car1=Tesla, car2=Carlacola.
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / 'scripts', ROOT, ROOT / 'src'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_tjunction2npc_mappo_simplified_joint as reference_training


def parse_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--max-episode-steps', type=int, default=200)
    own, remaining = parser.parse_known_args(argv)
    if own.max_episode_steps < 1:
        parser.error('--max-episode-steps must be positive')
    args = reference_training.parse_args(remaining)
    args.max_episode_steps = own.max_episode_steps
    return args


def build_command(args):
    from cleanrl_mappo.scene_presets import resolve_scene_preset
    from train_intersection2npc_mappo_offline_resnet import _set_option

    command = list(reference_training.build_command(args))
    _set_option(command, '--env-id', resolve_scene_preset('roundabout2npc').env_id)
    _set_option(command, '--max-episode-steps', str(args.max_episode_steps))
    _set_option(command, '--run-name',
                'roundabout2npc_simplified_joint_lstm_speed10_uncapped_accel_'
                + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    return command


def main():
    args = parse_args()
    command = build_command(args)
    from train_intersection2npc_mappo_offline_resnet import (
        _option_value, _run_dir_from_command, _run_supervised,
    )
    print('Fresh roundabout MAPPO; car1=Tesla, car2=Carlacola', flush=True)
    print('Scores: normalized Critic + 4 * progress + heading alignment', flush=True)
    print('Frozen ResNet18; LSTM 64/32; NPC targets 0-10 m/s; vehicle a_max only', flush=True)
    for flag in ('--env-id', '--total-timesteps', '--max-episode-steps',
                 '--router-selection-temperature', '--lambda-router-follow'):
        print(flag.lstrip('-') + ':', _option_value(command, flag), flush=True)
    print('Output directory:', _run_dir_from_command(command), flush=True)
    print('Resolved command:', ' '.join(command), flush=True)
    if not args.dry_run:
        reference_training.reference_training.configure_carla_server(args.carla_server)
        _run_supervised(command, max(0, int(args.max_auto_restarts)))


if __name__ == '__main__':
    main()
