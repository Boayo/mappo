"""Strict, simulator-independent protocol for the three TrajMAS module studies."""
from contextlib import contextmanager
from dataclasses import asdict, fields
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess

from cleanrl_mappo.core.config import MAPPOConfig

VARIANTS = ('full', 'no_evaluation', 'no_candidates', 'imagenet')
CHANGES = {
    'full': {},
    'no_evaluation': {'router_selection_mode': 'center_candidate'},
    # Candidate imitation has no target after removing candidate selection.
    'no_candidates': {'candidate_generation_enabled': False, 'lambda_router_follow': 0.0},
    'imagenet': {'resnet_backbone_source': 'imagenet'},
}
IDENTITY = {'run_name', 'log_dir', 'checkpoint_dir', 'resume'}
DEFAULTS = {'candidate_generation_enabled': True, 'resnet_backbone_source': 'offline'}


def normalized(saved):
    return {**DEFAULTS, **saved}


def validate_reference(saved):
    saved = normalized(saved)
    expected = {
        'env_id': 'Town03I4C2_measure_continuous-v0', 'num_envs': 1,
        'num_candidates': 5, 'offline_critic_mode': 'shared_ppo',
        'route_candidate_in_loop': True, 'candidate_generation_enabled': True,
        'route_control_mode': 'target_speed_route', 'route_follower_execution_mode': 'route_only',
        'resnet_backbone_source': 'offline', 'image_encoder_variant': 'resnet18_frozen',
        'freeze_image_backbone': True, 'resnet_online_mode': 'frozen',
    }
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f'Formal reference {key}: expected {value!r}, got {saved.get(key)!r}')
    if saved.get('router_selection_mode') == 'center_candidate':
        raise ValueError('Formal reference must use joint scoring')
    if not saved.get('resnet_pretrained_checkpoint'):
        raise ValueError('Formal reference requires the offline ResNet asset')
    for key in ('router_goal_progress_weight', 'router_heading_alignment_weight'):
        if not float(saved.get(key, 0)) > 0:
            raise ValueError(f'Joint scoring reference requires positive {key}; critic_only is not accepted')
    for key in ('seed', 'total_timesteps', 'agent_specs_data', 'fixed_delta_seconds'):
        if key not in saved:
            raise ValueError(f'Missing saved reference setting: {key}')
    return saved


def derive(reference, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    result = dict(validate_reference(reference))
    result.update(CHANGES[variant])
    result['resume'] = None
    return result


def validate_variant(reference, saved, variant):
    expected, observed = derive(reference, variant), normalized(saved)
    differences = {key: {'expected': expected.get(key), 'observed': observed.get(key)}
                   for key in set(expected) | set(observed)
                   if key not in IDENTITY and comparable(key, expected.get(key)) != comparable(key, observed.get(key))}
    if differences:
        raise ValueError(f'{variant} differs beyond its intended module: {differences}')


def comparable(key, value):
    # Relocating an existing asset across machines does not change the model.
    # Require the exact project-relative suffix; do not compare basenames only.
    if isinstance(value, str) and value and (key.endswith(('_manifest', '_weights', '_meta'))
                                           or key == 'resnet_pretrained_checkpoint'):
        parts = PurePosixPath(value.replace('\\', '/')).parts
        for i, part in enumerate(parts):
            if part in {'artifacts', 'research', 'logs', 'configs'}:
                return '/'.join(parts[i:])
    return value


def config_from_saved(saved):
    names = {f.name for f in fields(MAPPOConfig)}
    unknown = set(saved) - names - {'resume'}
    if unknown:
        raise ValueError(f'Unknown saved configuration fields: {sorted(unknown)}')
    config = MAPPOConfig(**{k: v for k, v in saved.items() if k in names})
    config.resume = saved.get('resume')
    return config


def relocate_active_assets(saved):
    from .portable_asset_paths import resolve_project_resource
    result = dict(saved)
    keys = ['resnet_pretrained_checkpoint', 'vehicle_dynamics_manifest']
    if result.get('candidate_generation_enabled', True) and result.get('router_selection_mode') != 'center_candidate':
        keys += ['shared_ppo_critic_manifest', 'critic_dynamics_manifest', 'route_score_threshold_manifest']
    for key in keys:
        if result.get(key):
            result[key] = resolve_project_resource(result[key])
    return result


def provenance(repo):
    def git(*args):
        return subprocess.check_output(['git', '-c', f'safe.directory={repo.as_posix()}', *args],
                                       cwd=repo, text=True).strip()
    return {'git_commit': git('rev-parse', 'HEAD'), 'git_dirty': bool(git('status', '--porcelain'))}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def serial_carla_lock(repo):
    """A single lock shared by this study's training and evaluation launchers."""
    path = repo / '.trajmas_carla.lock'
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f'A study owns {path}; after a crash verify no process remains before removing it') from exc
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump({'pid': os.getpid()}, stream)
        yield
    finally:
        path.unlink()
