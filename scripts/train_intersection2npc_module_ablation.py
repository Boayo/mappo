"""Train exactly one fresh module ablation from a saved formal configuration."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    sys.path.insert(0, str(path))

from cleanrl_mappo.utils.module_ablation import (
    VARIANTS, config_from_saved, derive, provenance, relocate_active_assets,
    serial_carla_lock, sha256, validate_variant,
)
from cleanrl_mappo.utils.trajectory_ablation import atomic_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=VARIANTS[1:], required=True)
    p.add_argument('--reference-config', required=True, help='Saved config from the actual complete model')
    p.add_argument('--run-name', required=True)
    p.add_argument('--log-dir', default='logs/trajmas_ablation')
    p.add_argument('--resume', help='Only a checkpoint from this same ablation run')
    p.add_argument('--carla-server', default=os.environ.get('CARLA_SERVER', ''))
    p.add_argument('--max-auto-restarts', type=int, default=5)
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args(argv)


def resolve(args):
    reference = json.loads(Path(args.reference_config).read_text(encoding='utf-8-sig'))
    saved = derive(reference, args.variant)
    saved.update(run_name=args.run_name, log_dir=str(Path(args.log_dir).resolve()),
                 checkpoint_dir=str(Path(args.log_dir).resolve() / args.run_name / 'checkpoints'),
                 resume=str(Path(args.resume).resolve()) if args.resume else None)
    if Path(args.run_name).name != args.run_name or args.run_name in {'.', '..'}:
        raise ValueError('run-name must be a single directory name')
    validate_variant(reference, saved, args.variant)
    # Validate every field, including training settings without CLI equivalents.
    config_from_saved(saved)
    return reference, saved


def child(argv):
    p = argparse.ArgumentParser()
    p.add_argument('config_path')
    p.add_argument('--log-dir')
    p.add_argument('--run-name')
    p.add_argument('--resume')
    args = p.parse_args(argv)
    from cleanrl_mappo.cli.train_routeaware import train
    saved = json.loads(Path(args.config_path).read_text(encoding='utf-8'))
    if args.resume:
        saved['resume'] = args.resume
    train(config_from_saved(saved))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--training-child':
        child(sys.argv[2:])
        return
    args = parse_args()
    reference, saved = resolve(args)
    output = Path(saved['log_dir']) / saved['run_name']
    protocol = {'variant': args.variant, 'reference_config': reference, 'training_config': saved,
                'reference_config_sha256': sha256(args.reference_config), **provenance(ROOT),
                'fresh_mappo': not bool(args.resume),
                'checkpoint_rule': 'latest.pt at the same global_step for all four groups'}
    print(json.dumps(protocol, indent=2))
    if args.dry_run:
        return
    if args.resume:
        import torch
        payload = torch.load(args.resume, map_location='cpu', weights_only=False)
        validate_variant(reference, payload['config'], args.variant)
        if payload['config'].get('run_name') != args.run_name:
            raise ValueError('Resume must belong to this run, never the full model')
        if Path(args.resume).resolve().parent != (output / 'checkpoints').resolve():
            raise ValueError('Resume checkpoint must be inside this run directory')
    elif output.exists():
        raise FileExistsError(f'Fresh training cannot overwrite {output}')
    runtime = relocate_active_assets(saved)
    # Materializing the config must not silently change any experimental setting.
    config = config_from_saved(runtime)
    protocol['active_asset_sha256'] = {
        key: sha256(value) for key, value in runtime.items()
        if isinstance(value, str) and value and Path(value).is_file()
        and (key.endswith('_manifest') or key == 'resnet_pretrained_checkpoint')
    }
    if args.carla_server:
        os.environ['CARLA_SERVER'] = args.carla_server
    with serial_carla_lock(ROOT):
        name = ('resume_protocol_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json'
                if args.resume else 'module_ablation_protocol.json')
        atomic_json(output / name, protocol)
        atomic_json(output / 'resolved_training_config.json', {**asdict(config), 'resume': config.resume})
        from train_intersection2npc_mappo_offline_resnet import _run_supervised
        command = [sys.executable, str(Path(__file__).resolve()), '--training-child',
                   str(output / 'resolved_training_config.json')]
        # Existing supervisor discovers run identity and appends --resume after
        # a crash. Child parsing below accepts the standard supervisor flags.
        command += ['--log-dir', saved['log_dir'], '--run-name', saved['run_name']]
        if args.resume:
            command += ['--resume', saved['resume']]
        _run_supervised(command, max(0, args.max_auto_restarts))


if __name__ == '__main__':
    main()
