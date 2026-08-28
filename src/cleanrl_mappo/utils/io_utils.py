from __future__ import annotations

from pathlib import Path
from typing import Optional
import warnings

import torch


def default_logs_root(package_name: str) -> Path:
    return Path(__file__).resolve().parents[2] / 'logs' / package_name


def resolve_latest_nonempty_checkpoint(package_name: str) -> str:
    logs_root = default_logs_root(package_name)
    scored = []
    for candidate in logs_root.glob('*/checkpoints/latest.pt'):
        try:
            stat = candidate.stat()
        except OSError:
            continue
        if stat.st_size <= 0:
            continue
        scored.append((stat.st_mtime, candidate))
    if not scored:
        raise FileNotFoundError(f'No valid latest.pt found under {logs_root}')
    scored.sort(key=lambda item: item[0], reverse=True)
    return str(scored[0][1])


def select_device(device_arg: str) -> torch.device:
    if device_arg == 'cpu':
        return torch.device('cpu')
    if device_arg == 'cuda':
        if not torch.cuda.is_available():
            warnings.warn('CUDA requested but no CUDA device is available; falling back to CPU.', RuntimeWarning)
            return torch.device('cpu')
        return torch.device('cuda')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
