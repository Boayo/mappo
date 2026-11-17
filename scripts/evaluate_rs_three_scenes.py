"""Run RS in three scenes sequentially using the OS five-speed protocol.

Right-click to run all 1,500 episodes. Use --dry-run to inspect commands,
--episodes-per-speed 1 for a smoke run, or --resume to recover this batch.
Each scene retains the existing OS/RS output layout and its own summaries.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cleanrl_mappo.scene_presets import resolve_scene_preset
from cleanrl_mappo.utils.evaluation_versions import RANDOM_STRATEGY_IMPLEMENTATION_VERSION

SCENE_CONFIGS = (
    ('intersection2npc', 'intersection_os_rs.json'),
    ('tjunction2npc_swaproutes', 'tjunction_os_rs.json'),
    ('roundabout2npc', 'roundabout_os_rs.json'),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes-per-speed', type=int, default=100)
    parser.add_argument('--speeds', nargs='+', type=float, default=[4., 5., 6., 7., 8.])
    parser.add_argument('--evaluation-max-episode-steps', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'logs/baseline_evaluation')
    parser.add_argument('--carla-server', default=os.environ.get('CARLA_SERVER'))
    parser.add_argument('--max-auto-restarts', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.episodes_per_speed < 1 or args.evaluation_max_episode_steps < 1:
        parser.error('Episode count and step horizon must be positive')
    if any(not math.isfinite(s) or s <= 0 for s in args.speeds) or len(set(args.speeds)) != len(args.speeds):
        parser.error('Speed caps must be unique finite positive values')
    if args.max_auto_restarts < 0 or not 0 <= args.seed < 2**32:
        parser.error('Restarts must be nonnegative; seed must be in [0, 2^32)')
    return args


def build_jobs(args):
    jobs = []
    for scene_key, filename in SCENE_CONFIGS:
        config_path = ROOT / 'configs/evaluation' / filename
        config_bytes = config_path.read_bytes()
        saved = json.loads(config_bytes.decode('utf-8-sig'))
        if saved.get('env_id') != resolve_scene_preset(scene_key).env_id:
            raise ValueError('Baseline config scene mismatch: {}'.format(config_path))
        output = (args.output_root.expanduser().resolve() / scene_key / 'random_strategy'
                  / RANDOM_STRATEGY_IMPLEMENTATION_VERSION / 'ego_target_speed_sweep')
        commands = []
        for index, speed in enumerate(args.speeds):
            folder = output / '{:02d}_ego_target_{:g}mps'.format(index, speed)
            command = [
                sys.executable, str(ROOT / 'scripts/evaluate_mappo_routeaware.py'),
                '--baseline-config', str(config_path), '--evaluation-policy', 'random_strategy',
                '--episodes', str(args.episodes_per_speed), '--device', args.device,
                '--output-dir', str(folder), '--ego-target-speed-mps', str(speed),
                '--evaluation-max-episode-steps', str(args.evaluation_max_episode_steps),
                '--random-strategy-seed', str(args.seed), '--stochastic',
                '--terminate-on-collision-to-ego', '--eval-start-jitter-enabled',
                '--eval-start-jitter-longitudinal-m', '5.0',
                '--eval-start-jitter-lateral-m', '0.4', '--eval-start-jitter-yaw-deg', '5.0',
                '--eval-start-jitter-seed', str(args.seed),
                '--scenario-curriculum-seed', str(args.seed), '--bootstrap-seed', str(args.seed),
            ]
            if args.resume:
                command.append('--resume-evaluation')
            commands.append((speed, folder, command))
        protocol = {
            'version': 1, 'scene': scene_key, 'evaluation_policy': 'random_strategy',
            'implementation_version': RANDOM_STRATEGY_IMPLEMENTATION_VERSION,
            'baseline_config_sha256': hashlib.sha256(config_bytes).hexdigest(),
            'speeds_mps': args.speeds, 'episodes_per_speed': args.episodes_per_speed,
            'evaluation_max_episode_steps': args.evaluation_max_episode_steps,
            'seed': args.seed, 'start_jitter': [5., .4, 5.],
            'terminate_on_collision_to_ego': True, 'ego_initial_speed': 'unchanged',
        }
        jobs.append((scene_key, output, commands, protocol))
    return jobs


def validate_output(output, protocol, resume):
    marker = output / 'rs_batch_protocol.json'
    if marker.is_file():
        if not resume:
            raise FileExistsError('Results already exist; use --resume or another --output-root: {}'.format(output))
        if json.loads(marker.read_text(encoding='utf-8')) != protocol:
            raise ValueError('Resume protocol/config differs: {}'.format(output))
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError('Existing results have no matching RS batch protocol: {}'.format(output))


def run_jobs(jobs, args, runner, aggregate):
    # Check all three destinations before starting any simulator or writing files.
    for _, output, _, protocol in jobs:
        validate_output(output, protocol, args.resume)
    for scene, output, commands, protocol in jobs:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'rs_batch_protocol.json').write_text(
            json.dumps(protocol, indent=2) + '\n', encoding='utf-8')
        print('Starting RS scene: {}'.format(scene), flush=True)
        for speed, _, command in commands:
            print('Ego target speed: {} m/s'.format(speed), flush=True)
            # The evaluator validates its own recovery signature, including completed groups.
            runner(command, args.max_auto_restarts)
        result = aggregate(output, commands, args.episodes_per_speed, speed_mode='target')
        print('{} complete: {}'.format(scene, json.dumps(result)), flush=True)


def main():
    args = parse_args()
    jobs = build_jobs(args)
    for scene, output, commands, _ in jobs:
        print('{} -> {}'.format(scene, output), flush=True)
        if args.dry_run:
            for _, _, command in commands:
                print(' '.join(command), flush=True)
    if args.dry_run:
        return
    if args.carla_server:
        server = Path(args.carla_server).expanduser().resolve()
        if not server.is_file():
            raise FileNotFoundError(server)
        os.environ['CARLA_SERVER'] = str(server)
    from evaluate_mappo_routeaware import _run_supervised
    from evaluate_ego_initial_speed_sweep import aggregate_results
    run_jobs(jobs, args, _run_supervised, aggregate_results)


if __name__ == '__main__':
    main()
