from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    _THIS_FILE = Path(__file__).resolve()
    _SRC_ROOT = _THIS_FILE.parents[2]
    _REPO_ROOT = _THIS_FILE.parents[3]
    for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    from cleanrl_mappo.cli.check_3090_env import inspect_checkpoint
else:
    from .check_3090_env import inspect_checkpoint


DEFAULT_ENV_ID = "Town03I3C2_measure_continuous-v0"
DEFAULT_NPC_REWARD_VERSION = "advrs_hybrid"
DEFAULT_IMAGE_ENCODER_VARIANT = "resnet18_frozen"
DEFAULT_FRAME_STACK = 3
DEFAULT_RUN_GLOB = "tjunction2npc_advrs_hybrid_resnet18_frozen_fs3_mappo_*"


@dataclass
class CheckRecord:
    label: str
    status: str
    detail: str


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the latest fresh server run for the ResNet + advrs_hybrid migration path."
    )
    parser.add_argument("--repo-root", type=str, default=None, help="Repo root. Defaults to the current working directory when it contains src/cleanrl_mappo.")
    parser.add_argument("--logs-dir", type=str, default="logs/cleanrl_mappo")
    parser.add_argument("--run-glob", type=str, default=DEFAULT_RUN_GLOB)
    parser.add_argument("--run-dir", type=str, default=None, help="Explicit run directory to validate.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint to validate. Defaults to run_dir/checkpoints/latest.pt.")
    parser.add_argument("--env-id", type=str, default=DEFAULT_ENV_ID)
    parser.add_argument("--npc-reward-version", type=str, default=DEFAULT_NPC_REWARD_VERSION)
    parser.add_argument("--image-encoder-variant", type=str, default=DEFAULT_IMAGE_ENCODER_VARIANT)
    parser.add_argument("--frame-stack", type=int, default=DEFAULT_FRAME_STACK)
    return parser.parse_args(argv)


def _format_record(record: CheckRecord) -> str:
    return "[{status}] {label}: {detail}".format(
        status=record.status,
        label=record.label,
        detail=record.detail,
    )


def resolve_repo_root(repo_root_arg: Optional[str]) -> Path:
    if repo_root_arg:
        return Path(repo_root_arg).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "src" / "cleanrl_mappo").exists():
        return cwd
    return Path(__file__).resolve().parents[3]


def _resolve_path(repo_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (repo_root / path).resolve()


def resolve_run_dir(
    repo_root: Path,
    *,
    logs_dir_arg: str,
    run_glob: str,
    run_dir_arg: Optional[str],
    checkpoint_arg: Optional[str],
) -> Path:
    if run_dir_arg:
        return _resolve_path(repo_root, run_dir_arg)
    if checkpoint_arg:
        checkpoint_path = _resolve_path(repo_root, checkpoint_arg)
        if checkpoint_path.parent.name != "checkpoints":
            raise ValueError(
                "checkpoint path must point to a file inside a checkpoints/ directory, got {!r}".format(
                    str(checkpoint_path)
                )
            )
        return checkpoint_path.parent.parent
    logs_dir = _resolve_path(repo_root, logs_dir_arg)
    candidates = sorted(path for path in logs_dir.glob(run_glob) if path.is_dir())
    if not candidates:
        raise FileNotFoundError(
            "No run directories matched {!r} under {}".format(run_glob, logs_dir)
        )
    return candidates[-1]


def _load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _record_expected_config(
    config: Dict[str, Any],
    *,
    expected_env_id: str,
    expected_reward_version: str,
    expected_image_encoder_variant: str,
    expected_frame_stack: int,
) -> CheckRecord:
    detail = "env_id={0}, npc_reward_version={1}, image_encoder_variant={2}, frame_stack={3}".format(
        config.get("env_id"),
        config.get("npc_reward_version"),
        config.get("image_encoder_variant"),
        config.get("frame_stack"),
    )
    matches = (
        config.get("env_id") == expected_env_id
        and config.get("npc_reward_version") == expected_reward_version
        and config.get("image_encoder_variant") == expected_image_encoder_variant
        and int(config.get("frame_stack", 0) or 0) == int(expected_frame_stack)
    )
    return CheckRecord("run_config", "PASS" if matches else "FAIL", detail)


def _record_expected_checkpoint(
    checkpoint_path: Path,
    *,
    expected_env_id: str,
    expected_reward_version: str,
    expected_image_encoder_variant: str,
    expected_frame_stack: int,
) -> CheckRecord:
    summary = inspect_checkpoint(checkpoint_path)
    if not summary.get("exists"):
        return CheckRecord("checkpoint_summary", "FAIL", str(checkpoint_path))
    if summary.get("error"):
        return CheckRecord("checkpoint_summary", "FAIL", str(summary["error"]))
    detail = "global_step={0}, unit={1}, env_id={2}, npc_reward_version={3}, image_encoder_variant={4}, frame_stack={5}".format(
        summary.get("global_step"),
        summary.get("global_step_unit"),
        summary.get("env_id"),
        summary.get("npc_reward_version"),
        summary.get("image_encoder_variant"),
        summary.get("frame_stack"),
    )
    matches = (
        summary.get("env_id") == expected_env_id
        and summary.get("npc_reward_version") == expected_reward_version
        and summary.get("image_encoder_variant") == expected_image_encoder_variant
        and int(summary.get("frame_stack", 0) or 0) == int(expected_frame_stack)
    )
    return CheckRecord("checkpoint_summary", "PASS" if matches else "FAIL", detail)


def run_validation(args: argparse.Namespace) -> int:
    repo_root = resolve_repo_root(args.repo_root)
    run_dir = resolve_run_dir(
        repo_root,
        logs_dir_arg=args.logs_dir,
        run_glob=args.run_glob,
        run_dir_arg=args.run_dir,
        checkpoint_arg=args.checkpoint,
    )
    checkpoint_path = _resolve_path(repo_root, args.checkpoint) if args.checkpoint else (run_dir / "checkpoints" / "latest.pt")
    config_path = run_dir / "config.json"

    records = [
        CheckRecord("repo_root", "PASS" if repo_root.exists() else "FAIL", str(repo_root)),
        CheckRecord("run_dir", "PASS" if run_dir.exists() else "FAIL", str(run_dir)),
        CheckRecord("config_file", "PASS" if config_path.exists() else "FAIL", str(config_path)),
        CheckRecord("checkpoint_file", "PASS" if checkpoint_path.exists() else "FAIL", str(checkpoint_path)),
    ]

    if config_path.exists():
        config = _load_config(config_path)
        records.append(
            _record_expected_config(
                config,
                expected_env_id=args.env_id,
                expected_reward_version=args.npc_reward_version,
                expected_image_encoder_variant=args.image_encoder_variant,
                expected_frame_stack=args.frame_stack,
            )
        )
    if checkpoint_path.exists():
        records.append(
            _record_expected_checkpoint(
                checkpoint_path,
                expected_env_id=args.env_id,
                expected_reward_version=args.npc_reward_version,
                expected_image_encoder_variant=args.image_encoder_variant,
                expected_frame_stack=args.frame_stack,
            )
        )

    for record in records:
        print(_format_record(record))

    failed = any(record.status == "FAIL" for record in records)
    return 1 if failed else 0


def main(argv: Optional[List[str]] = None) -> None:
    raise SystemExit(run_validation(parse_args(argv)))


if __name__ == "__main__":
    main()
