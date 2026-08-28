from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch


def infer_run_dir_from_resume_path(resume_path: str) -> Optional[Path]:
    checkpoint_path = Path(resume_path).expanduser()
    try:
        checkpoint_path = checkpoint_path.resolve()
    except OSError:
        checkpoint_path = checkpoint_path.absolute()
    if checkpoint_path.parent.name != 'checkpoints':
        return None
    return checkpoint_path.parent.parent


def prepare_run_dirs(config: Any) -> Tuple[str, str, str]:
    run_dir = os.path.join(config.log_dir, config.run_name)
    checkpoint_dir = os.path.join(run_dir, 'checkpoints')
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, 'metrics.csv')
    config_path = os.path.join(run_dir, 'config.json')
    with open(config_path, 'w', encoding='utf-8') as handle:
        json.dump(config.__dict__, handle, indent=2, ensure_ascii=False)
    return run_dir, checkpoint_dir, metrics_path


def _rewrite_csv_file(csv_path: str, header: Tuple[str, ...]) -> None:
    existing_rows = []
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        with open(csv_path, 'r', newline='', encoding='utf-8') as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                existing_rows.append(dict(row))
    with open(csv_path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header))
        writer.writeheader()
        for row in existing_rows:
            writer.writerow({key: row.get(key, '') for key in header})


def append_csv_row(csv_path: str, header: Tuple[str, ...], row: Dict[str, Any]) -> None:
    rewrite_required = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    if not rewrite_required:
        with open(csv_path, 'r', newline='', encoding='utf-8') as handle:
            reader = csv.reader(handle)
            existing_header = tuple(next(reader, []))
        rewrite_required = existing_header != tuple(header)
    if rewrite_required:
        _rewrite_csv_file(csv_path, header)
    with open(csv_path, 'a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header))
        writer.writerow(row)


def append_metrics_row(metrics_path: str, header: Tuple[str, ...], row: Dict[str, Any]) -> None:
    append_csv_row(metrics_path, header, row)


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, global_step: int, config: Any, checkpoint_dir: str, prefix: str = 'mappo') -> str:
    path = os.path.join(checkpoint_dir, f'{prefix}_step_{global_step}.pt')
    payload = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'global_step': global_step,
        'global_step_unit': getattr(config, 'global_step_unit', 'env_steps'),
        'critic_obs_schema': getattr(config, 'critic_obs_schema', 'relative_v1'),
        'visual_architecture_version': getattr(config, 'visual_architecture_version', 'legacy_v1'),
        'config': dict(config.__dict__),
    }
    torch.save(payload, path)
    torch.save(payload, os.path.join(checkpoint_dir, 'latest.pt'))
    return path
