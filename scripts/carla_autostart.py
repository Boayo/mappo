"""Small reusable CARLA launcher for right-click experiment scripts."""
from __future__ import annotations

import os
import json
import signal
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple


class ManagedCarlaServer:
    def __init__(self, process, log_handle, log_path: Path) -> None:
        self.process = process
        self.log_handle = log_handle
        self.log_path = log_path
        self.closed = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            try:
                if os.name == "nt":
                    self.process.terminate()
                else:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                self.process.wait(timeout=10.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    if os.name == "nt":
                        self.process.kill()
                    else:
                        os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    self.process.wait(timeout=5.0)
                except OSError:
                    pass
        try:
            self.log_handle.close()
        except OSError:
            pass


def _unique_paths(paths: Iterable[Path]) -> list[Path]:
    result = []
    seen = set()
    for path in paths:
        expanded = path.expanduser()
        key = str(expanded)
        if key not in seen:
            result.append(expanded)
            seen.add(key)
    return result


def resolve_carla_server_path(
    repo_root: Path,
    explicit_path: Optional[str] = None,
) -> Path:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    raw_server = os.environ.get("CARLA_SERVER")
    if raw_server:
        candidates.append(Path(raw_server))
    for env_name in ("CARLA_ROOT", "CARLA_HOME"):
        raw_root = os.environ.get(env_name)
        if raw_root:
            candidates.append(Path(raw_root) / "CarlaUE4.sh")
    for root in [repo_root, *list(repo_root.parents)[:4], Path.home()]:
        candidates.extend(
            [
                root / "CARLA_0.9.13" / "CarlaUE4.sh",
                root / "CARLA_0.9.13-2" / "CarlaUE4.sh",
                root / "carla" / "CarlaUE4.sh",
            ]
        )
    executable_on_path = shutil.which("CarlaUE4.sh")
    if executable_on_path:
        candidates.append(Path(executable_on_path))
    if os.name != "nt":
        # A server may have been launched from an installation path that is
        # not exported through CARLA_SERVER. Recover its root from /proc.
        proc_root = Path("/proc")
        if proc_root.exists():
            for process_dir in proc_root.glob("[0-9]*"):
                try:
                    command_line = (process_dir / "cmdline").read_bytes().replace(b"\x00", b" ")
                    executable = (process_dir / "exe").resolve()
                except (OSError, RuntimeError):
                    continue
                if b"CarlaUE4" not in command_line and "CarlaUE4" not in str(executable):
                    continue
                process_paths = [executable.parent]
                try:
                    process_paths.append((process_dir / "cwd").resolve())
                except (OSError, RuntimeError):
                    pass
                for process_path in process_paths:
                    candidates.extend(
                        parent / "CarlaUE4.sh"
                        for parent in [process_path, *list(process_path.parents)[:5]]
                    )
        search_patterns = (
            "media/*/*/CARLA*/CarlaUE4.sh",
            "media/*/CARLA*/CarlaUE4.sh",
            "mnt/*/CARLA*/CarlaUE4.sh",
            "mnt/*/*/CARLA*/CarlaUE4.sh",
            "data/*/CARLA*/CarlaUE4.sh",
            "home/*/CARLA*/CarlaUE4.sh",
            "home/*/*/CARLA*/CarlaUE4.sh",
            "home/*/*/*/CARLA*/CarlaUE4.sh",
        )
        for pattern in search_patterns:
            candidates.extend(Path("/").glob(pattern))
        candidates.extend(
            [
                Path("/opt/CARLA_0.9.13/CarlaUE4.sh"),
                Path("/opt/carla/CarlaUE4.sh"),
            ]
        )
    for candidate in _unique_paths(candidates):
        if candidate.is_file():
            return candidate.resolve()
    searched = "\n  - ".join(str(path) for path in _unique_paths(candidates))
    raise FileNotFoundError(
        "Could not find CarlaUE4.sh. Set CARLA_SERVER or SCRIPT_CARLA_SERVER_PATH. "
        "Searched:\n  - " + searched
    )


def _free_port() -> int:
    sock = socket.socket()
    try:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _set_cli_value(argv: Sequence[str], flag: str, value: str) -> list[str]:
    updated = list(argv)
    if flag in updated:
        index = updated.index(flag)
        if index + 1 >= len(updated):
            raise ValueError("Expected a value after {0}".format(flag))
        updated[index + 1] = str(value)
    else:
        updated.extend([flag, str(value)])
    return updated


def _tcp_listener_ready(host: str, port: int, timeout_s: float = 0.5) -> bool:
    try:
        connection = socket.create_connection((str(host), int(port)), timeout=float(timeout_s))
        connection.close()
        return True
    except OSError:
        return False


def _server_ready(host: str, port: int, timeout_s: float = 30.0) -> bool:
    try:
        import carla

        client = carla.Client(str(host), int(port))
        client.set_timeout(float(timeout_s))
        client.get_server_version()
        return True
    except Exception:
        return False


def _world_ready(
    host: str,
    port: int,
    *,
    timeout_s: float,
    expected_map: Optional[str] = None,
) -> bool:
    try:
        import carla

        client = carla.Client(str(host), int(port))
        client.set_timeout(float(timeout_s))
        world = client.get_world()
        map_name = str(world.get_map().name).split("/")[-1]
        return expected_map is None or map_name == str(expected_map)
    except Exception:
        return False


def _startup_map_argument(startup_map: Optional[str]) -> Optional[str]:
    """Return the packaged-map path expected by the CARLA executable."""
    if not startup_map:
        return None
    value = str(startup_map)
    if value.startswith("/") or value.startswith("-"):
        return value
    return "/Game/Carla/Maps/{0}".format(value)


def require_carla_python_api() -> None:
    try:
        import carla  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "The selected Python interpreter cannot import CARLA: {0}. "
            "Select /home/anaconda3/envs/amac-mappo37/bin/python in the IDE, "
            "or install the CARLA 0.9.13 PythonAPI into this interpreter.".format(
                sys.executable
            )
        ) from exc


def launch_or_reuse_carla(
    argv: Sequence[str],
    *,
    repo_root: Path,
    log_dir: Path,
    explicit_server_path: Optional[str] = None,
    host: str = "127.0.0.1",
    preferred_port: int = 2000,
    reuse_preferred_server: bool = True,
    ready_timeout_s: float = 180.0,
    poll_interval_s: float = 2.0,
    render_offscreen: bool = False,
    quality_level: Optional[str] = "Low",
    resolution: Tuple[int, int] = (800, 600),
    benchmark_fps: int = 10,
    existing_server_wait_s: float = 180.0,
    startup_map: Optional[str] = None,
) -> tuple[Optional[ManagedCarlaServer], list[str]]:
    """Reuse a ready preferred port or launch a temporary CARLA server."""
    require_carla_python_api()
    resolved_argv = _set_cli_value(argv, "--host", str(host))
    preferred_port = int(preferred_port)
    preferred_listener_detected = (
        bool(reuse_preferred_server)
        and preferred_port > 0
        and _tcp_listener_ready(host, preferred_port)
    )
    if bool(reuse_preferred_server) and preferred_port > 0 and (
        preferred_listener_detected or _server_ready(host, preferred_port)
    ):
        print(
            "Detected a CARLA listener at {0}:{1}; waiting for RPC readiness...".format(
                host, preferred_port
            )
        )
        existing_deadline = time.monotonic() + float(existing_server_wait_s)
        while time.monotonic() < existing_deadline:
            if _server_ready(host, preferred_port, timeout_s=30.0):
                print("Reusing CARLA server at {0}:{1}".format(host, preferred_port))
                return None, _set_cli_value(
                    resolved_argv, "--port", str(preferred_port)
                )
            time.sleep(max(float(poll_interval_s), 0.1))
        print(
            "Existing listener did not become RPC-ready within {0:.0f}s; "
            "trying a separate CARLA process.".format(existing_server_wait_s)
        )

    try:
        server_path = resolve_carla_server_path(repo_root, explicit_server_path)
    except FileNotFoundError:
        if not bool(reuse_preferred_server):
            raise
        # Do not reject a separately managed server merely because its launch
        # script is unavailable. The experiment client below has the final,
        # long RPC timeout and will produce the authoritative connection error.
        print(
            "CarlaUE4.sh was not found; falling back to the configured CARLA "
            "endpoint {0}:{1} with the experiment client's long timeout.".format(
                host, preferred_port
            )
        )
        return None, _set_cli_value(
            resolved_argv, "--port", str(preferred_port)
        )
    port = _free_port()
    resolved_argv = _set_cli_value(resolved_argv, "--port", str(port))
    log_dir = Path(log_dir).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "carla_server_{0}.log".format(port)
    command = [
        str(server_path),
    ]
    startup_map_argument = _startup_map_argument(startup_map)
    if startup_map_argument:
        command.append(startup_map_argument)
    if not render_offscreen:
        command.extend(
            [
                "-windowed",
                "-ResX={0}".format(int(resolution[0])),
                "-ResY={0}".format(int(resolution[1])),
            ]
        )
    if quality_level:
        command.append("-quality-level={0}".format(quality_level))
    command.extend(
        [
            "-benchmark",
            "-fps={0}".format(int(benchmark_fps)),
            "-carla-server",
            "-carla-rpc-port={0}".format(port),
            "-carla-streaming-port=0",
        ]
    )
    if render_offscreen:
        command.append("-RenderOffScreen")
    print("Launching CARLA on {0}:{1}".format(host, port))
    print("CARLA executable: {0}".format(server_path))
    print("CARLA command: {0}".format(" ".join(command)))
    print("CARLA log: {0}".format(log_path))
    log_handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=str(server_path.parent),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        preexec_fn=None if os.name == "nt" else os.setsid,
        creationflags=(
            subprocess.CREATE_NEW_PROCESS_GROUP
            if os.name == "nt"
            else 0
        ),
    )
    managed = ManagedCarlaServer(process, log_handle, log_path)
    deadline = time.monotonic() + float(ready_timeout_s)
    started_at = time.monotonic()
    next_progress_at = started_at + 30.0
    tcp_listener_seen = False
    while time.monotonic() < deadline:
        if process.poll() is not None:
            diagnostics_path = _write_startup_diagnostics(
                log_path=log_path,
                server_path=server_path,
                host=host,
                port=port,
                process=process,
                tcp_listener_seen=tcp_listener_seen,
                command=command,
            )
            managed.close()
            raise RuntimeError(
                "CARLA exited before becoming ready; inspect {0} and {1}".format(
                    log_path, diagnostics_path
                )
            )
        tcp_listener_seen = tcp_listener_seen or _tcp_listener_ready(host, port)
        # Startup readiness only means that the RPC endpoint responds. Loading
        # and verifying the requested map belongs to the experiment client,
        # which has a longer reconnect loop. Requiring get_world/get_map here
        # used to kill healthy CARLA processes while Town03 was still loading.
        if _server_ready(host, port, timeout_s=20.0):
            print(
                "CARLA RPC is ready at {0}:{1}; requested startup map: {2}".format(
                    host, port, startup_map or "default"
                )
            )
            return managed, resolved_argv
        now = time.monotonic()
        if now >= next_progress_at:
            print(
                "Waiting for CARLA RPC: elapsed={0:.0f}s, process_alive={1}, "
                "tcp_listener_seen={2}".format(
                    now - started_at, process.poll() is None, tcp_listener_seen
                )
            )
            next_progress_at = now + 30.0
        time.sleep(max(float(poll_interval_s), 0.1))
    diagnostics_path = _write_startup_diagnostics(
        log_path=log_path,
        server_path=server_path,
        host=host,
        port=port,
        process=process,
        tcp_listener_seen=tcp_listener_seen,
        command=command,
    )
    managed.close()
    raise TimeoutError(
        "Timed out after {0:.0f}s waiting for CARLA RPC (TCP listener seen: {1}); "
        "inspect {2} and {3}".format(
            ready_timeout_s, tcp_listener_seen, log_path, diagnostics_path
        )
    )


def _command_diagnostics(command: Sequence[str], *, timeout_s: float = 10.0) -> dict[str, object]:
    executable = shutil.which(str(command[0]))
    if not executable:
        return {"available": False, "command": list(command)}
    try:
        completed = subprocess.run(
            [executable, *list(command[1:])],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            timeout=float(timeout_s),
            check=False,
        )
        return {
            "available": True,
            "returncode": int(completed.returncode),
            "output": completed.stdout[-12000:],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": True, "error": repr(exc)}


def _write_startup_diagnostics(
    *,
    log_path: Path,
    server_path: Path,
    host: str,
    port: int,
    process: subprocess.Popen,
    tcp_listener_seen: bool,
    command: Sequence[str],
) -> Path:
    """Persist enough evidence to distinguish launcher, display and GPU failures."""
    engine_log = server_path.parent / "CarlaUE4" / "Saved" / "Logs" / "CarlaUE4.log"
    engine_log_tail = None
    if engine_log.is_file():
        try:
            engine_log_tail = engine_log.read_text(encoding="utf-8", errors="replace")[-20000:]
        except OSError as exc:
            engine_log_tail = "Could not read engine log: {0!r}".format(exc)
    payload = {
        "host": str(host),
        "port": int(port),
        "process_pid": int(process.pid),
        "process_returncode_before_termination": process.poll(),
        "tcp_listener_seen": bool(tcp_listener_seen),
        "command": list(command),
        "environment": {
            key: os.environ.get(key)
            for key in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_SESSION_TYPE", "CUDA_VISIBLE_DEVICES")
        },
        "nvidia_smi": _command_diagnostics(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader",
            ]
        ),
        "vulkaninfo": _command_diagnostics(["vulkaninfo", "--summary"]),
        "engine_log": str(engine_log),
        "engine_log_tail": engine_log_tail,
    }
    diagnostics_path = log_path.with_suffix(".diagnostics.json")
    diagnostics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return diagnostics_path
