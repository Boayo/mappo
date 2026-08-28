from __future__ import annotations

import argparse
import importlib
import os
import shlex
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import torch
except ImportError:  # pragma: no cover - exercised on target machines without torch
    torch = None  # type: ignore[assignment]


DEFAULT_ENV_ID = "Town03I3C2_measure_continuous-v0"
DEFAULT_NPC_REWARD_VERSION = "advrs_hybrid"
DEFAULT_RUN_NAME = "tjunction2npc_advrs_hybrid_mappo_20260405_231153"
DEFAULT_CHECKPOINT = (
    Path("logs")
    / "cleanrl_mappo"
    / DEFAULT_RUN_NAME
    / "checkpoints"
    / "latest.pt"
)
DEFAULT_EXPECTED_DEVICE_SUBSTRING = "RTX 3090"
DEFAULT_EXPECTED_ARCH = "sm_86"
CRITICAL_RELATIVE_PATHS = (
    Path("src") / "cleanrl_mappo",
    Path("src") / "cleanrl_mappo" / "runtime",
    Path("research") / "offline_critic_pretrain" / "exported_tesla_critic" / "critic_weights.npz",
    Path("research") / "offline_critic_pretrain" / "exported_tesla_critic" / "critic_meta.json",
    Path("research") / "offline_critic_pretrain" / "exported_carlacola_critic" / "critic_weights.npz",
    Path("research") / "offline_critic_pretrain" / "exported_carlacola_critic" / "critic_meta.json",
)


@dataclass
class CheckRecord:
    label: str
    status: str
    detail: str


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preflight checks for resuming the current CleanRL MAPPO run on an RTX 3090 machine."
    )
    parser.add_argument("--repo-root", type=str, default=None, help="Repo root. Defaults to the current working directory when it contains src/cleanrl_mappo.")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--env-id", type=str, default=DEFAULT_ENV_ID)
    parser.add_argument("--npc-reward-version", type=str, default=DEFAULT_NPC_REWARD_VERSION)
    parser.add_argument("--total-timesteps", type=int, default=200000)
    parser.add_argument("--expected-device-substring", type=str, default=DEFAULT_EXPECTED_DEVICE_SUBSTRING)
    parser.add_argument("--expected-arch", type=str, default=DEFAULT_EXPECTED_ARCH)
    parser.add_argument("--allow-missing-cuda", action="store_true", help="Downgrade missing-CUDA checks to warnings so the script can be dry-run on a CPU-only machine.")
    parser.add_argument("--skip-train-help", action="store_true", help="Skip the train entrypoint --help subprocess check.")
    return parser.parse_args(argv)


def resolve_repo_root(repo_root_arg: Optional[str]) -> Path:
    if repo_root_arg:
        return Path(repo_root_arg).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "src" / "cleanrl_mappo").exists():
        return cwd
    return Path(__file__).resolve().parents[3]


def resolve_checkpoint_path(repo_root: Path, checkpoint_arg: str) -> Path:
    checkpoint_path = Path(checkpoint_arg).expanduser()
    if checkpoint_path.is_absolute():
        return checkpoint_path.resolve()
    return (repo_root / checkpoint_path).resolve()


def inspect_checkpoint(checkpoint_path: Path) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "path": str(checkpoint_path),
        "exists": checkpoint_path.exists(),
    }
    if not checkpoint_path.exists():
        return summary
    if torch is None:
        summary["error"] = "torch is not installed"
        return summary
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            try:
                payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
            except TypeError:
                payload = torch.load(str(checkpoint_path), map_location="cpu")
    except Exception as exc:  # pragma: no cover - depends on target checkpoint state
        summary["error"] = str(exc)
        return summary
    saved_config = payload.get("config", {}) or {}
    summary["global_step"] = int(payload.get("global_step", 0))
    summary["global_step_unit"] = payload.get("global_step_unit", saved_config.get("global_step_unit"))
    summary["env_id"] = saved_config.get("env_id")
    summary["npc_reward_version"] = saved_config.get("npc_reward_version")
    summary["image_encoder_variant"] = saved_config.get("image_encoder_variant")
    summary["frame_stack"] = saved_config.get("frame_stack")
    summary["run_name"] = saved_config.get("run_name")
    return summary


def render_resume_command(
    repo_root: Path,
    checkpoint_path: Path,
    env_id: str,
    npc_reward_version: str,
    total_timesteps: int,
) -> str:
    try:
        checkpoint_arg = checkpoint_path.relative_to(repo_root).as_posix()
    except ValueError:
        checkpoint_arg = str(checkpoint_path)
    return (
        "cd {repo_root} && PYTHONPATH=src python -m cleanrl_mappo.cli.train "
        "--resume {checkpoint} --env-id {env_id} --npc-reward-version {reward} "
        "--cuda --total-timesteps {total_timesteps}"
    ).format(
        repo_root=shlex.quote(str(repo_root)),
        checkpoint=shlex.quote(checkpoint_arg),
        env_id=shlex.quote(env_id),
        reward=shlex.quote(npc_reward_version),
        total_timesteps=total_timesteps,
    )


def _run_train_help(repo_root: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    pythonpath_entries = [str(repo_root / "src")]
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    return subprocess.run(
        [sys.executable, "-m", "cleanrl_mappo.cli.train", "--help"],
        cwd=str(repo_root),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


def _format_record(record: CheckRecord) -> str:
    return "[{status}] {label}: {detail}".format(
        status=record.status,
        label=record.label,
        detail=record.detail,
    )


def _record_path_checks(repo_root: Path, checkpoint_path: Path) -> List[CheckRecord]:
    records: List[CheckRecord] = []
    records.append(
        CheckRecord(
            "repo_root",
            "PASS" if repo_root.exists() else "FAIL",
            str(repo_root),
        )
    )
    for relative_path in CRITICAL_RELATIVE_PATHS:
        absolute_path = repo_root / relative_path
        records.append(
            CheckRecord(
                f"path:{relative_path.as_posix()}",
                "PASS" if absolute_path.exists() else "FAIL",
                str(absolute_path),
            )
        )
    records.append(
        CheckRecord(
            "checkpoint_file",
            "PASS" if checkpoint_path.exists() else "FAIL",
            str(checkpoint_path),
        )
    )
    return records


def _record_import_checks() -> List[CheckRecord]:
    records: List[CheckRecord] = []
    modules = (
        "carla",
        "cleanrl_mappo",
        "cleanrl_mappo.cli.train",
        "research.offline_critic_pretrain.phase2_common",
    )
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
            detail = getattr(module, "__file__", module_name)
            records.append(CheckRecord(f"import:{module_name}", "PASS", str(detail)))
        except Exception as exc:  # pragma: no cover - exercised on target machine
            records.append(CheckRecord(f"import:{module_name}", "FAIL", str(exc)))
    return records


def _record_torch_checks(
    expected_device_substring: str,
    expected_arch: str,
    allow_missing_cuda: bool,
) -> List[CheckRecord]:
    records: List[CheckRecord] = []
    if torch is None:
        return [CheckRecord("import:torch", "FAIL", "torch is not installed")]

    records.append(CheckRecord("import:torch", "PASS", str(torch.__version__)))
    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available:
        status = "WARN" if allow_missing_cuda else "FAIL"
        detail = "torch.cuda.is_available() returned False"
        records.append(CheckRecord("cuda_available", status, detail))
        return records

    device_name = torch.cuda.get_device_name(0)
    records.append(
        CheckRecord(
            "cuda_device",
            "PASS" if expected_device_substring.lower() in device_name.lower() else "FAIL",
            device_name,
        )
    )
    capability = torch.cuda.get_device_capability(0)
    device_arch = f"sm_{capability[0]}{capability[1]}"
    compiled_arches = list(torch.cuda.get_arch_list())
    arch_supported = device_arch == expected_arch and expected_arch in set(compiled_arches)
    detail = "device_arch={0}, compiled_arches={1}".format(device_arch, ",".join(compiled_arches) or "<empty>")
    records.append(CheckRecord("cuda_arch", "PASS" if arch_supported else "FAIL", detail))
    return records


def _record_checkpoint_checks(
    checkpoint_path: Path,
    expected_env_id: str,
    expected_reward_version: str,
) -> List[CheckRecord]:
    summary = inspect_checkpoint(checkpoint_path)
    if not summary.get("exists"):
        return [CheckRecord("checkpoint_summary", "FAIL", str(checkpoint_path))]
    if summary.get("error"):
        return [CheckRecord("checkpoint_summary", "FAIL", str(summary["error"]))]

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
    )
    return [CheckRecord("checkpoint_summary", "PASS" if matches else "FAIL", detail)]


def run_preflight(args: argparse.Namespace) -> int:
    repo_root = resolve_repo_root(args.repo_root)
    checkpoint_path = resolve_checkpoint_path(repo_root, args.checkpoint)
    records: List[CheckRecord] = []
    records.extend(_record_path_checks(repo_root, checkpoint_path))
    records.extend(_record_import_checks())
    records.extend(_record_torch_checks(args.expected_device_substring, args.expected_arch, args.allow_missing_cuda))
    records.extend(_record_checkpoint_checks(checkpoint_path, args.env_id, args.npc_reward_version))

    if not args.skip_train_help:
        result = _run_train_help(repo_root)
        if result.returncode == 0 and "--rollout-length" in result.stdout:
            records.append(CheckRecord("train_help", "PASS", "python -m cleanrl_mappo.cli.train --help"))
        else:
            detail = result.stderr.strip() or result.stdout.strip() or "train help command failed"
            records.append(CheckRecord("train_help", "FAIL", detail))

    for record in records:
        print(_format_record(record))

    print()
    print("Recommended resume command:")
    print(
        render_resume_command(
            repo_root=repo_root,
            checkpoint_path=checkpoint_path,
            env_id=args.env_id,
            npc_reward_version=args.npc_reward_version,
            total_timesteps=args.total_timesteps,
        )
    )

    failed = any(record.status == "FAIL" for record in records)
    return 1 if failed else 0


def main(argv: Optional[List[str]] = None) -> None:
    raise SystemExit(run_preflight(parse_args(argv)))


if __name__ == "__main__":
    main()
