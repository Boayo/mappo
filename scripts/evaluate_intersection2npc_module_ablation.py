"""Serial formal evaluation of four independently trained TrajMAS checkpoints."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    sys.path.insert(0, str(path))

from cleanrl_mappo.utils.module_ablation import (
    VARIANTS, provenance, serial_carla_lock, sha256, validate_variant,
)
from cleanrl_mappo.utils.trajectory_ablation import atomic_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for variant in VARIANTS:
        p.add_argument('--' + variant.replace('_', '-') + '-checkpoint', required=True)
    p.add_argument('--episodes', type=int, default=500)
    p.add_argument('--base-seed', type=int, default=1)
    p.add_argument('--max-episode-steps', type=int, default=100)
    p.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cuda')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--carla-server', default=os.environ.get('CARLA_SERVER', ''))
    p.add_argument('--max-auto-restarts', type=int, default=5)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    if args.episodes <= 0 or args.max_episode_steps <= 0 or args.base_seed < 0:
        p.error('episodes/steps must be positive and base-seed nonnegative')
    return args


def check_payloads(payloads):
    reference = payloads['full']['config']
    step = payloads['full'].get('global_step')
    if not isinstance(step, int) or step <= 0:
        raise ValueError('Checkpoints must declare a positive global_step')
    for variant, payload in payloads.items():
        validate_variant(reference, payload['config'], variant)
        if payload.get('global_step') != step:
            raise ValueError(f'{variant}: checkpoint budget does not match the full model')
    # Reject checkpoints selected at an early, unmatched training stage.
    budget = int(reference['total_timesteps'])
    rollout = int(reference['rollout_length']) * int(reference['num_envs'])
    if not budget - rollout < step <= budget + rollout:
        raise ValueError('Use final-budget latest checkpoints, not hand-selected early checkpoints')
    return reference


def command(args, checkpoint, output):
    return [sys.executable, str(Path(__file__).resolve()), '--evaluation-child', str(args.base_seed),
            str(checkpoint), '--evaluation-policy', 'mappo', '--episodes', str(args.episodes),
            '--device', args.device, '--stochastic', '--evaluation-max-episode-steps', str(args.max_episode_steps),
            '--terminate-on-collision-to-ego', '--eval-start-jitter-enabled',
            '--eval-start-jitter-longitudinal-m', '5.0', '--eval-start-jitter-lateral-m', '0.4',
            '--eval-start-jitter-yaw-deg', '5.0', '--eval-start-jitter-seed', str(args.base_seed),
            '--output-dir', str(output)]


def evaluation_child(seed, argv):
    import random
    import numpy as np
    import torch
    from cleanrl_mappo.cli import evaluate_routeaware as cli
    output = Path(argv[argv.index('--output-dir') + 1])
    state = {'case': -1, 'step': 0}
    reset, step = cli.TJunctionAdapter.reset, cli.TJunctionAdapter.step
    router_evaluate = cli.RouteAwareDynamicsRouter.evaluate

    def seed_all(value):
        random.seed(value)
        np.random.seed(value % (2**32))
        torch.manual_seed(value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(value)

    def reset_hook(adapter, *args, **kwargs):
        if state['case'] < 0:
            path = output / 'eval_run_config.json'
            previous = json.loads(path.read_text()) if path.exists() else {}
            state['case'] = int(previous.get('episodes_completed', 0))
        else:
            state['case'] += 1
        state['step'] = 0
        value = (seed + state['case'] * 1000003) % (2**31 - 1)
        seed_all(value)
        result = reset(adapter, *args, **kwargs)
        seed_all(value)
        return result

    def step_hook(adapter, actions):
        result = step(adapter, actions)
        state['step'] += 1
        return result

    def router_hook(router, *args, **kwargs):
        # Candidate sampling cannot advance the policy's random stream.
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed((seed + state['case'] * 1000003 + state['step'] * 7919 + 104729) % (2**31 - 1))
            return router_evaluate(router, *args, **kwargs)

    cli.TJunctionAdapter.reset, cli.TJunctionAdapter.step = reset_hook, step_hook
    cli.RouteAwareDynamicsRouter.evaluate = router_hook
    old_argv = sys.argv
    try:
        sys.argv = [str(Path(__file__).resolve())] + argv
        cli.main()
    finally:
        sys.argv = old_argv
        cli.TJunctionAdapter.reset, cli.TJunctionAdapter.step = reset, step
        cli.RouteAwareDynamicsRouter.evaluate = router_evaluate


def summarize(output, episodes, variant=None):
    with (output / 'paper_metrics.csv').open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != episodes:
        raise ValueError(f'{output}: expected {episodes} complete episodes, got {len(rows)}')
    stats = {}
    for key in rows[0]:
        values = []
        for row in rows:
            try:
                value = float(row[key])
                if math.isfinite(value):
                    values.append(value)
            except (TypeError, ValueError):
                pass
        if values:
            stats[key] = {'mean': statistics.mean(values), 'std_population': statistics.pstdev(values),
                          'valid_episodes': len(values)}
    with (output / 'paper_metrics_summary.csv').open(newline='', encoding='utf-8-sig') as stream:
        official = list(csv.DictReader(stream))
    # The standard evaluator computes frame-aligned P95-TTE for every group
    # with selected trajectories. Missing output indicates an outdated child.
    tte_path = output / 'p95_tte_summary.json'
    tte = json.loads(tte_path.read_text(encoding='utf-8'))
    applicable = variant != 'no_candidates'
    if tte.get('applicable') != applicable:
        raise ValueError(f'{output}: P95-TTE applicability does not match the module variant')
    if not applicable:
        tte['reason'] = 'no selected candidate trajectory in direct execution'
    return {'official_paper_summary': official, 'episode_column_statistics': stats,
            'p95_tte': tte,
            'statistics_note': 'Descriptive column statistics only; paper metric definitions and hit-only TTFC remain in the official summary.'}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--evaluation-child':
        evaluation_child(int(sys.argv[2]), sys.argv[3:])
        return
    args = parse_args()
    import torch
    checkpoints = {v: Path(getattr(args, v + '_checkpoint')).resolve() for v in VARIANTS}
    payloads = {v: torch.load(p, map_location='cpu', weights_only=False) for v, p in checkpoints.items()}
    check_payloads(payloads)
    output = Path(args.output_dir).resolve()
    commands = {v: command(args, p, output / v) for v, p in checkpoints.items()}
    protocol = {'episodes': args.episodes, 'evaluation_seed': args.base_seed,
                'max_episode_steps': args.max_episode_steps, 'commands': commands,
                'order': list(VARIANTS), **provenance(ROOT),
                'models': {v: {'checkpoint': str(checkpoints[v]), 'checkpoint_sha256': sha256(checkpoints[v]),
                               'config': payloads[v]['config'], 'global_step': payloads[v]['global_step'],
                               'training_seed': payloads[v]['config']['seed'],
                               'tte_applicable': v != 'no_candidates',
                               'score_diagnostics_applicable': v not in {'no_candidates', 'no_evaluation'}}
                           for v in VARIANTS},
                'metrics': 'Unmodified evaluate_routeaware paper metrics; no legacy tracking instrumentation',
                'randomness': 'per-episode Python/NumPy/Torch seeds; independent Router Torch stream'}
    print(json.dumps(protocol, indent=2))
    del payloads
    if args.dry_run:
        return
    if output.exists():
        raise FileExistsError(f'Use a fresh output directory: {output}')
    if args.carla_server:
        os.environ['CARLA_SERVER'] = args.carla_server
    from evaluate_mappo_routeaware import _run_supervised
    with serial_carla_lock(ROOT):
        atomic_json(output / 'module_ablation_protocol.json', protocol)
        results = {}
        for variant in VARIANTS:
            _run_supervised(commands[variant], max(0, args.max_auto_restarts))
            results[variant] = {**protocol['models'][variant], **summarize(output / variant, args.episodes, variant)}
            atomic_json(output / variant / 'module_ablation_summary.json', results[variant])
            atomic_json(output / 'module_ablation_summary.json', results)


if __name__ == '__main__':
    main()
