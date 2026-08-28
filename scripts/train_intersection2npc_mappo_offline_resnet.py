"""Run the established shared-critic MAPPO training with a frozen offline ResNet18."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# This is the source of truth for the established formal downstream run.  It
# starts from train_mappo_routeaware.py, enables the shared-PPO critic, resolves
# its manifests, injects the explicit offline ResNet checkpoint, and assigns a
# fresh run name.
from run_unified_critic_downstream import build_command as build_shared_critic_command  # noqa: E402


RIGHT_CLICK_PRETRAINED_CHECKPOINT = str(
    _REPO_ROOT
    / "artifacts"
    / "resnet_finetune"
    / "intersection2npc_resnet18_photoaug"
    / "best.pt"
)
RIGHT_CLICK_SHARED_PPO_CRITIC_MANIFEST = ""
RIGHT_CLICK_CRITIC_DYNAMICS_MANIFEST = str(
    _REPO_ROOT / "artifacts" / "shared_ppo_v1" / "dynamics" / "vehicle_dynamics_manifest_v3.json"
)
# Right-click starts a fresh MAPPO run.  Set this to a checkpoint path only
# when explicitly continuing an existing experiment.
RIGHT_CLICK_RESUME_CHECKPOINT = ""
RIGHT_CLICK_TOTAL_TIMESTEPS = 800_000
# C++ libcarla/Vulkan failures can abort the training interpreter without a
# Python traceback.  The right-click launcher stays alive and resumes the same
# run from latest.pt after cleaning only the CARLA process recorded by its
# child.  Set to 0 to disable this process-level safety net.
RIGHT_CLICK_MAX_AUTO_RESTARTS = 5


def _set_option(command: List[str], flag: str, value: str) -> None:
    while flag in command:
        index = command.index(flag)
        del command[index : index + 2]
    command.extend([flag, value])


def _enable_flag(command: List[str], flag: str, disabled_flag: str) -> None:
    while disabled_flag in command:
        command.remove(disabled_flag)
    if flag not in command:
        command.append(flag)


def _option_value(command: List[str], flag: str) -> str:
    if flag not in command:
        return ""
    index = command.index(flag)
    if index + 1 >= len(command):
        return ""
    return str(command[index + 1])


def _run_dir_from_command(command: List[str]) -> Path:
    log_dir = _option_value(command, "--log-dir") or "logs/cleanrl_mappo"
    run_name = _option_value(command, "--run-name")
    if not run_name:
        raise ValueError("Resolved training command is missing --run-name")
    log_root = Path(log_dir).expanduser()
    if not log_root.is_absolute():
        log_root = _REPO_ROOT / log_root
    return (log_root / run_name).resolve()


def _cleanup_recorded_carla_process(state_file: Path) -> None:
    """Kill only the CARLA process group recorded for this supervised run."""
    if not state_file.is_file():
        return
    try:
        payload = json.loads(state_file.read_text(encoding="utf-8"))
        pid = int(payload.get("pid", 0) or 0)
        pgid = int(payload.get("pgid", 0) or 0)
        port = int(payload.get("port", 0) or 0)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print("Could not read CARLA server state file: {}".format(exc), flush=True)
        return

    cleaned = False
    try:
        if os.name == "nt":
            if pid > 0:
                subprocess.call(["taskkill", "/F", "/T", "/PID", str(pid)])
                cleaned = True
        elif pgid > 1 and pgid != os.getpgrp():
            # A stale state file must never kill an unrelated process after a
            # Linux pid/pgid has been recycled.  Verify that the recorded
            # group still contains a CarlaUE4 command before sending SIGKILL.
            carla_group_found = False
            proc_root = Path("/proc")
            if proc_root.is_dir():
                for proc_dir in proc_root.iterdir():
                    if not proc_dir.name.isdigit():
                        continue
                    try:
                        member_pid = int(proc_dir.name)
                        if os.getpgid(member_pid) != pgid:
                            continue
                        command_line = (proc_dir / "cmdline").read_bytes().replace(
                            b"\x00", b" "
                        )
                        if b"CarlaUE4" in command_line:
                            carla_group_found = True
                            break
                    except (OSError, ProcessLookupError, ValueError):
                        continue
            if carla_group_found:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                    cleaned = True
                except ProcessLookupError:
                    pass
            else:
                print(
                    "Skipped stale CARLA cleanup record because pgid={0} no longer "
                    "contains a CarlaUE4 process.".format(pgid),
                    flush=True,
                )
        if cleaned:
            print(
                "Cleaned supervised CARLA process after training failure: "
                "pid={0}, pgid={1}, port={2}".format(pid, pgid, port),
                flush=True,
            )
    finally:
        try:
            state_file.unlink()
        except OSError:
            pass


def _run_supervised(command: List[str], max_auto_restarts: int) -> None:
    run_dir = _run_dir_from_command(command)
    run_dir.mkdir(parents=True, exist_ok=True)
    state_file = run_dir / ".carla_server_process.json"
    # A previous hard abort may have left this exact run's renderer alive.
    _cleanup_recorded_carla_process(state_file)
    child_env = dict(os.environ)
    child_env["MAPPO_CARLA_SERVER_STATE_FILE"] = str(state_file)
    python_paths = [str(_SRC_ROOT), str(_REPO_ROOT)]
    if child_env.get("PYTHONPATH"):
        python_paths.append(child_env["PYTHONPATH"])
    child_env["PYTHONPATH"] = os.pathsep.join(python_paths)
    active_command = list(command)
    restart_count = 0
    print(
        "Training crash supervisor enabled: max_auto_restarts={0}, run_dir={1}".format(
            max_auto_restarts,
            run_dir,
        ),
        flush=True,
    )

    while True:
        process = subprocess.Popen(active_command, env=child_env, cwd=str(_REPO_ROOT))
        try:
            return_code = process.wait()
        except KeyboardInterrupt:
            try:
                process.terminate()
                process.wait(timeout=10.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                except OSError:
                    pass
            _cleanup_recorded_carla_process(state_file)
            raise

        if return_code == 0:
            _cleanup_recorded_carla_process(state_file)
            return

        _cleanup_recorded_carla_process(state_file)
        latest_checkpoint = run_dir / "checkpoints" / "latest.pt"
        if restart_count >= max_auto_restarts or not latest_checkpoint.is_file():
            raise RuntimeError(
                "Training process exited with code {0}; automatic resume is unavailable "
                "(restart_count={1}/{2}, latest_checkpoint_exists={3}).".format(
                    return_code,
                    restart_count,
                    max_auto_restarts,
                    latest_checkpoint.is_file(),
                )
            )

        restart_count += 1
        _set_option(active_command, "--resume", str(latest_checkpoint))
        # Keep both metrics and checkpoints in the original run directory.
        _set_option(active_command, "--log-dir", str(run_dir.parent))
        _set_option(active_command, "--run-name", run_dir.name)
        print(
            "Training process failed with code {0}. Auto-resuming {1}/{2} from {3}".format(
                return_code,
                restart_count,
                max_auto_restarts,
                latest_checkpoint,
            ),
            flush=True,
        )
        time.sleep(5.0)


def build_command(args: argparse.Namespace) -> List[str]:
    checkpoint = Path(args.pretrained_checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            "The offline ResNet checkpoint was not found: "
            f"{checkpoint}. Run pretrain_resnet18_intersection2npc.py first."
        )

    # No training/environment/critic parameter is redefined here.  The shared
    # critic launcher owns all remaining training and environment settings.
    shared_args = argparse.Namespace(
        shared_ppo_critic_manifest=str(args.shared_ppo_critic_manifest),
        critic_dynamics_manifest=str(args.critic_dynamics_manifest),
        total_timesteps=args.total_timesteps,
        resume=str(args.resume),
        dry_run=False,
    )
    command = build_shared_critic_command(shared_args)
    _set_option(command, "--resnet-pretrained-checkpoint", str(checkpoint))
    _set_option(command, "--resnet-online-mode", "frozen")
    _enable_flag(command, "--share-frozen-resnet-backbone", "--no-share-frozen-resnet-backbone")
    _enable_flag(command, "--frozen-resnet-feature-cache", "--no-frozen-resnet-feature-cache")
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the established shared-critic intersection2npc MAPPO configuration with a frozen offline-fine-tuned ResNet18."
    )
    parser.add_argument("--pretrained-checkpoint", default=RIGHT_CLICK_PRETRAINED_CHECKPOINT)
    parser.add_argument("--shared-ppo-critic-manifest", default=RIGHT_CLICK_SHARED_PPO_CRITIC_MANIFEST)
    parser.add_argument("--critic-dynamics-manifest", default=RIGHT_CLICK_CRITIC_DYNAMICS_MANIFEST)
    parser.add_argument("--total-timesteps", type=int, default=RIGHT_CLICK_TOTAL_TIMESTEPS)
    parser.add_argument(
        "--max-auto-restarts",
        type=int,
        default=RIGHT_CLICK_MAX_AUTO_RESTARTS,
        help="restart the training child from latest.pt after a fatal CARLA/libcarla exit",
    )
    parser.add_argument(
        "--resume",
        default=RIGHT_CLICK_RESUME_CHECKPOINT,
        help="optional MAPPO checkpoint; empty (default) starts from scratch",
    )
    parser.add_argument("--execute", dest="execute", action="store_true")
    parser.add_argument("--dry-run", dest="execute", action="store_false")
    parser.set_defaults(execute=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = build_command(args)
    print("Resolved formal shared-critic command:", " ".join(command), flush=True)
    if args.execute:
        _run_supervised(command, max(0, int(args.max_auto_restarts)))


if __name__ == "__main__":
    main()
