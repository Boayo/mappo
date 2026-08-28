from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import List


def _set_option(command: List[str], flag: str, value: str) -> None:
    while flag in command:
        index = command.index(flag)
        del command[index : index + 2]
    command.extend([flag, value])


def cleanup_recorded_carla_process(state_file: Path) -> None:
    """Kill only the CARLA process group recorded for this supervised run."""

    if not state_file.is_file():
        return
    try:
        payload = json.loads(state_file.read_text(encoding="utf-8"))
        pid = int(payload.get("pid", 0) or 0)
        pgid = int(payload.get("pgid", 0) or 0)
        port = int(payload.get("port", 0) or 0)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print("Could not read CARLA process state: {}".format(exc), flush=True)
        return
    cleaned = False
    try:
        if os.name == "nt":
            if pid > 0:
                subprocess.call(["taskkill", "/F", "/T", "/PID", str(pid)])
                cleaned = True
        elif pgid > 1 and pgid != os.getpgrp():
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
                    "Skipped stale CARLA record: pgid={} no longer contains CarlaUE4.".format(
                        pgid
                    ),
                    flush=True,
                )
        if cleaned:
            print(
                "Cleaned supervised CARLA process: pid={}, pgid={}, port={}".format(
                    pid, pgid, port
                ),
                flush=True,
            )
    finally:
        try:
            state_file.unlink()
        except OSError:
            pass


def run_supervised(
    *,
    command: List[str],
    repo_root: Path,
    run_dir: Path,
    max_auto_restarts: int,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    state_file = run_dir / ".carla_server_process.json"
    cleanup_recorded_carla_process(state_file)
    child_env = dict(os.environ)
    child_env["MAPPO_CARLA_SERVER_STATE_FILE"] = str(state_file)
    python_paths = [str(repo_root), str(repo_root / "src")]
    if child_env.get("PYTHONPATH"):
        python_paths.append(child_env["PYTHONPATH"])
    child_env["PYTHONPATH"] = os.pathsep.join(python_paths)
    active_command = list(command)
    restart_count = 0
    print(
        "RPS-MAPPO CARLA crash supervisor: max_auto_restarts={}, run_dir={}".format(
            max_auto_restarts, run_dir
        ),
        flush=True,
    )
    while True:
        process = subprocess.Popen(active_command, env=child_env, cwd=str(repo_root))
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
            cleanup_recorded_carla_process(state_file)
            raise
        if return_code == 0:
            cleanup_recorded_carla_process(state_file)
            return
        cleanup_recorded_carla_process(state_file)
        latest = run_dir / "checkpoints" / "latest.pt"
        if restart_count >= int(max_auto_restarts) or not latest.is_file():
            raise RuntimeError(
                "RPS-MAPPO worker exited with code {}; automatic resume unavailable "
                "(restart_count={}/{}, latest_checkpoint_exists={}).".format(
                    return_code,
                    restart_count,
                    max_auto_restarts,
                    latest.is_file(),
                )
            )
        restart_count += 1
        _set_option(active_command, "--resume", str(latest))
        _set_option(active_command, "--run-name", run_dir.name)
        _set_option(active_command, "--log-dir", str(run_dir.parent))
        print(
            "RPS-MAPPO worker failed with code {}. Auto-resuming {}/{} from {}".format(
                return_code, restart_count, max_auto_restarts, latest
            ),
            flush=True,
        )
        time.sleep(5.0)
