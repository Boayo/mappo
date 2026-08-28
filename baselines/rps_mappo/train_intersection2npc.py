"""Right-click launcher for the formal Intersection RPS-MAPPO baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from baselines.rps_mappo.checkpointing import infer_run_dir_from_checkpoint
from baselines.rps_mappo.config import default_intersection_config
from baselines.rps_mappo.supervisor import run_supervised


RIGHT_CLICK_TOTAL_TIMESTEPS = 800_000
RIGHT_CLICK_RESUME_CHECKPOINT = ""
RIGHT_CLICK_MAX_AUTO_RESTARTS = 5
RIGHT_CLICK_RESNET_CHECKPOINT = str(
    _REPO_ROOT
    / "artifacts"
    / "resnet_finetune"
    / "intersection2npc_resnet18_photoaug"
    / "best.pt"
)
RIGHT_CLICK_DYNAMICS_MANIFEST = str(
    _REPO_ROOT
    / "logs"
    / "vehicle_dynamics"
    / "town03_default_calibration"
    / "calibrated_vehicle_dynamics.json"
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch formal Intersection RPS-MAPPO training")
    parser.add_argument("--total-timesteps", type=int, default=RIGHT_CLICK_TOTAL_TIMESTEPS)
    parser.add_argument("--resume", default=RIGHT_CLICK_RESUME_CHECKPOINT)
    parser.add_argument("--max-auto-restarts", type=int, default=RIGHT_CLICK_MAX_AUTO_RESTARTS)
    parser.add_argument("--resnet-checkpoint", default=RIGHT_CLICK_RESNET_CHECKPOINT)
    parser.add_argument("--dynamics-manifest", default=RIGHT_CLICK_DYNAMICS_MANIFEST)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def build_worker_command(args: argparse.Namespace) -> tuple[List[str], Path]:
    if args.resume:
        run_dir = infer_run_dir_from_checkpoint(args.resume)
        run_name = run_dir.name
        log_dir = run_dir.parent
    else:
        config = default_intersection_config(
            _REPO_ROOT,
            total_timesteps=args.total_timesteps,
            resnet_checkpoint=args.resnet_checkpoint,
            dynamics_manifest=args.dynamics_manifest,
        )
        run_name = config.run_name
        log_dir = Path(config.log_dir)
        run_dir = log_dir / run_name
    command = [
        sys.executable,
        "-m",
        "baselines.rps_mappo.trainer",
        "--run-name",
        str(run_name),
        "--log-dir",
        str(log_dir),
        "--total-timesteps",
        str(int(args.total_timesteps)),
        "--resnet-checkpoint",
        str(args.resnet_checkpoint),
        "--dynamics-manifest",
        str(args.dynamics_manifest),
    ]
    if args.resume:
        command.extend(["--resume", str(args.resume)])
    if args.cpu:
        command.append("--cpu")
    if args.dry_run:
        command.append("--dry-run")
    return command, run_dir.resolve()


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    command, run_dir = build_worker_command(args)
    print("Resolved RPS-MAPPO command:", " ".join(command), flush=True)
    print("Resolved RPS-MAPPO output:", run_dir, flush=True)
    if args.dry_run:
        import subprocess

        subprocess.check_call(command, cwd=str(_REPO_ROOT))
        return
    run_supervised(
        command=command,
        repo_root=_REPO_ROOT,
        run_dir=run_dir,
        max_auto_restarts=max(0, int(args.max_auto_restarts)),
    )


if __name__ == "__main__":
    main()
