"""Evaluate E0--E4 with a frozen 200-episode protocol."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_NAMES = {
    "E1": "intersec2npc_signal_E1_fixed_seed1",
    "E2": "intersec2npc_signal_E2_direct_L2_seed1",
    "E3": "intersec2npc_signal_E3_curriculum_seed1",
    "E4": "intersec2npc_signal_E4_curriculum_no_red_penalty_seed1",
}
SCRIPT_EXPERIMENT = "E3"


def default_checkpoint(experiment: str) -> Path:
    if experiment == "E0":
        raise ValueError("E0 is an existing baseline and requires --checkpoint")
    return REPO_ROOT / "logs" / "cleanrl_mappo" / RUN_NAMES[experiment] / "checkpoints" / "latest.pt"


def build_command(experiment: str, checkpoint: Path | None, output_dir: Path | None) -> list[str]:
    experiment = experiment.upper()
    checkpoint = checkpoint or default_checkpoint(experiment)
    output_dir = output_dir or REPO_ROOT / "artifacts" / "signal_curriculum" / experiment
    evaluation_level = 0 if experiment == "E0" else 2
    position_jitter = 0.0 if experiment == "E0" else 2.0
    speed_jitter = 0.0 if experiment == "E0" else 0.5
    phase_jitter = 0.0
    command = [
        sys.executable,
        "-m",
        "cleanrl_mappo.cli.evaluate_routeaware",
        str(checkpoint),
        "--episodes",
        "200",
        "--output-dir",
        str(output_dir),
        "--scenario-curriculum-level",
        str(evaluation_level),
        "--scenario-curriculum-seed",
        "1",
        "--scenario-position-jitter-m",
        str(position_jitter),
        "--scenario-speed-jitter-mps",
        str(speed_jitter),
        "--scenario-signal-phase-jitter-s",
        str(phase_jitter),
        "--bootstrap-seed",
        "1",
        "--bootstrap-resamples",
        "2000",
        "--greedy",
    ]
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a frozen signal-curriculum experiment")
    parser.add_argument("--experiment", choices=("E0", "E1", "E2", "E3", "E4"), default=SCRIPT_EXPERIMENT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = build_command(args.experiment, args.checkpoint, args.output_dir)
    print(subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        return
    env = dict(os.environ)
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src if not env.get("PYTHONPATH") else src + os.pathsep + env["PYTHONPATH"]
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
