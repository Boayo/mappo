"""Run the old route-aware MAPPO configuration with the shared Critic.

The source of truth for every training, candidate, Router, reward, and executor
setting is scripts/train_mappo_routeaware.py.  This wrapper replaces the
offline Critic and explicitly disables the hard route-feasibility filter for
shared-Critic runs.  The legacy launcher remains unchanged for clean ablations.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _path in (str(REPO_ROOT), str(SCRIPTS_DIR), str(REPO_ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# This is intentionally imported instead of duplicating its configuration.
from train_mappo_routeaware import build_script_argv  # noqa: E402
from cleanrl_mappo.cli.train_routeaware import main as train_routeaware_main  # noqa: E402
from cleanrl_mappo.utils.checkpointing import infer_run_dir_from_resume_path  # noqa: E402


SCRIPT_SHARED_PPO_MANIFEST = ""
SCRIPT_CRITIC_DYNAMICS_MANIFEST = str(
    REPO_ROOT / "artifacts" / "shared_ppo_v1" / "dynamics" / "vehicle_dynamics_manifest_v3.json"
)
SCRIPT_TOTAL_TIMESTEPS = None
SCRIPT_DRY_RUN = False


def _remove_option(argv: List[str], flag: str, takes_value: bool = True) -> None:
    while flag in argv:
        index = argv.index(flag)
        del argv[index : index + (2 if takes_value else 1)]


def _set_option(argv: List[str], flag: str, value: str) -> None:
    _remove_option(argv, flag)
    argv.extend([flag, value])


def _resolve_shared_manifest(configured: str) -> str:
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError("shared PPO Critic manifest does not exist: {0}".format(candidate))
        return str(candidate)

    calibration_dir = REPO_ROOT / "artifacts" / "shared_ppo_v1" / "calibration"
    candidates = []
    for candidate in calibration_dir.glob("shared_ppo_no_dynamics_manifest_formal_executor*_calibrated.json"):
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            calibration = payload.get("calibration", {})
            weights = Path(str(payload.get("critic_weights") or payload.get("weights") or ""))
            if not weights.is_absolute():
                weights = candidate.parent / weights
            if (
                not bool(payload.get("dynamics_conditioned", True))
                and bool(calibration.get("calibrated_with_formal_executor", False))
                and weights.is_file()
            ):
                candidates.append(candidate.resolve())
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    if not candidates:
        raise FileNotFoundError(
            "No calibrated no-dynamics shared-PPO Critic manifest was found under {0}".format(calibration_dir)
        )
    return str(max(candidates, key=lambda candidate: candidate.stat().st_mtime))


def _resolve_dynamics_manifest(configured: str) -> str:
    candidate = Path(configured).expanduser().resolve()
    if not candidate.is_file():
        raise FileNotFoundError("critic dynamics manifest does not exist: {0}".format(candidate))
    return str(candidate)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use train_mappo_routeaware settings, replacing only legacy Critic with shared PPO Critic"
    )
    parser.add_argument("--shared-ppo-critic-manifest", default=SCRIPT_SHARED_PPO_MANIFEST)
    parser.add_argument("--critic-dynamics-manifest", default=SCRIPT_CRITIC_DYNAMICS_MANIFEST)
    parser.add_argument("--total-timesteps", type=int, default=SCRIPT_TOTAL_TIMESTEPS)
    parser.add_argument(
        "--resume",
        default="",
        help="optional MAPPO checkpoint; omitted means start a fresh downstream run",
    )
    parser.add_argument("--dry-run", action="store_true", default=SCRIPT_DRY_RUN)
    return parser.parse_args()


def build_command(args: argparse.Namespace) -> List[str]:
    # The old right-click entry point generates the complete original argv,
    # including resume, Router sampling, and all route-control settings.
    source_argv = list(build_script_argv([sys.executable]))
    command = [sys.executable, "-m", "cleanrl_mappo.cli.train_routeaware"] + source_argv[1:]

    shared_manifest = _resolve_shared_manifest(args.shared_ppo_critic_manifest)
    critic_dynamics_manifest = _resolve_dynamics_manifest(args.critic_dynamics_manifest)

    _set_option(command, "--offline-critic-mode", "shared_ppo")
    _set_option(command, "--shared-ppo-critic-manifest", shared_manifest)
    _set_option(command, "--critic-dynamics-manifest", critic_dynamics_manifest)
    # The legacy hard filter compares a complete turning trajectory against a
    # single lookahead tangent and shared_ppo also collapses the per-vehicle
    # lateral limits to one generic threshold.  Keep every dynamics-generated
    # candidate available to the shared Critic and the existing soft route
    # priors instead of hard-masking most Tesla candidates.
    _remove_option(command, "--route-feasibility-filter-enabled", takes_value=False)
    _remove_option(command, "--no-route-feasibility-filter-enabled", takes_value=False)
    command.append("--no-route-feasibility-filter-enabled")
    if args.total_timesteps is not None:
        _set_option(command, "--total-timesteps", str(args.total_timesteps))
    # The old entry point contains a machine-specific historical checkpoint.
    # Keep resume under this wrapper's explicit control.
    _remove_option(command, "--resume")
    if args.resume:
        _set_option(command, "--resume", str(args.resume))

    _remove_option(command, "--run-name")
    if args.resume:
        # Continue metrics and checkpoints in the exact run directory that
        # owns the resume checkpoint.  Setting both values is necessary when
        # the checkpoint lives under an absolute or non-default log root.
        resume_run_dir = infer_run_dir_from_resume_path(str(args.resume))
        if resume_run_dir is None:
            raise ValueError(
                "Resume checkpoint must be located at "
                "<run_dir>/checkpoints/<checkpoint>.pt so its original run "
                "directory can be recovered: {0}".format(args.resume)
            )
        _set_option(command, "--log-dir", str(resume_run_dir.parent))
        _set_option(command, "--run-name", resume_run_dir.name)
    else:
        # Fresh runs receive their own directory and never overwrite a prior
        # experiment.
        _set_option(
            command,
            "--run-name",
            "sharedcritic_" + datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
    return command


def main() -> None:
    args = parse_args()
    command = build_command(args)
    print("Resolved argv:", " ".join(command), flush=True)
    if args.dry_run:
        return
    # Match scripts/train_mappo_routeaware.py: enter the training CLI directly
    # in this Python process instead of creating a second Python process.
    # ``command`` is printed in shell form for transparency.  Directly calling
    # main() needs only argv[0] plus the CLI options, not ``-m module``.
    sys.argv[:] = [command[0]] + command[3:]
    train_routeaware_main()


if __name__ == "__main__":
    main()
