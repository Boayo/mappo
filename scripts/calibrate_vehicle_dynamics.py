from __future__ import annotations

import atexit
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cleanrl_mappo.cli.calibrate_vehicle_dynamics import *  # noqa: F401,F403
from cleanrl_mappo.cli.calibrate_vehicle_dynamics import main

# Right-click / Run File mode:
# 1. Set SCRIPT_OUTPUT_DIR to where you want the calibration assets written.
# 2. Optionally tweak host/port/map/vehicle probe settings below.
# 3. Run this file directly from the IDE with no extra CLI args; the wrapper will
#    auto-launch a local CARLA server when needed.
#
# When you do pass CLI args explicitly, the original calibration interface stays unchanged.
SCRIPT_HOST = "127.0.0.1"
SCRIPT_PORT = 2000
SCRIPT_MAP_NAME = "Town03"
SCRIPT_OUTPUT_DIR = str(_REPO_ROOT / "artifacts" / "shared_ppo_v1" / "dynamics")
SCRIPT_VEHICLE_TYPES: list[str] = []
SCRIPT_VEHICLE_SPECS = [
    "microlino,vehicle.micro.microlino,tesla",
    "audi_a2,vehicle.audi.a2,tesla",
    "audi_tt,vehicle.audi.tt,tesla",
    "citroen_c3,vehicle.citroen.c3,tesla",
    "toyota_prius,vehicle.toyota.prius,tesla",
    "tesla_model3,vehicle.tesla.model3,tesla",
    "ford_mustang,vehicle.ford.mustang,tesla",
    "bmw_grandtourer,vehicle.bmw.grandtourer,tesla",
    "jeep_wrangler,vehicle.jeep.wrangler_rubicon,tesla",
    "nissan_patrol,vehicle.nissan.patrol,tesla",
    "mercedes_sprinter,vehicle.mercedes.sprinter,carlacola",
    "volkswagen_t2,vehicle.volkswagen.t2,carlacola",
    "carlacola,vehicle.carlamotors.carlacola,carlacola",
    "firetruck,vehicle.carlamotors.firetruck,firetruck",
]
SCRIPT_SPAWN_INDEX = 0
SCRIPT_AUTO_SELECT_SPAWN_INDEX = True
SCRIPT_SPAWN_SETTLE_SECONDS = 1.0
SCRIPT_FIXED_DELTA_SECONDS = 0.025
SCRIPT_PROBE_SECONDS = 30.0
SCRIPT_ACCEL_PROBE_REPEATS = 3
SCRIPT_BRAKE_ENTRY_SPEED = 10.0
SCRIPT_BRAKE_PROBE_REPEATS = 3
SCRIPT_STEER_RATE_PROBE_REPEATS = 3
SCRIPT_STEER_RATE_PROBE_SECONDS = 0.75
SCRIPT_STEER_RATE_SETTLE_SECONDS = 0.5
SCRIPT_STEER_RATE_TARGET_SPEED = 4.0
SCRIPT_LAUNCH_PROBE_SECONDS = 1.5
SCRIPT_LOW_SPEED_THRESHOLD = 2.0
SCRIPT_THROTTLE_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SCRIPT_LATERAL_PROBE_SECONDS = 8.0
SCRIPT_LATERAL_SETTLE_SECONDS = 2.0
SCRIPT_LATERAL_STEER_GRID = [0.2, 0.4, 0.6]
SCRIPT_LATERAL_THROTTLE_GRID = [0.3]
SCRIPT_LATERAL_TARGET_SPEED_GRID = [2.0, 4.0]
SCRIPT_LATERAL_TARGET_SPEED_WARMUP_SECONDS = 3.0
SCRIPT_LATERAL_TARGET_SPEED_KP = 0.4
SCRIPT_LATERAL_MAX_THROTTLE = 0.7
SCRIPT_LATERAL_MAX_BRAKE = 0.5
SCRIPT_LATERAL_LOW_SPEED_CAP = 3.0
SCRIPT_SKIP_LATERAL_PROBES = True
SCRIPT_OPERATING_SPEED_CAP: float | None = 15.0
SCRIPT_FORMAL_SHARED_PPO = True
SCRIPT_MAX_REPEAT_CV = 0.20
SCRIPT_NO_RENDERING = False
SCRIPT_AUTO_LAUNCH_CARLA = True
SCRIPT_CARLA_SERVER_PATH: str | None = None
SCRIPT_CARLA_RPC_PORT: int | None = None
SCRIPT_CARLA_QUALITY_LEVEL: str | None = None
SCRIPT_CARLA_RENDER_OFFSCREEN = False
SCRIPT_CARLA_WINDOWED = True
SCRIPT_CARLA_RENDER_X_RES = 800
SCRIPT_CARLA_RENDER_Y_RES = 600
SCRIPT_CARLA_BENCHMARK_FPS = 10
SCRIPT_CARLA_READY_TIMEOUT_SECONDS = 180.0
SCRIPT_CARLA_POLL_INTERVAL_SECONDS = 2.0
SCRIPT_CARLA_LOG_PATH: str | None = None
SCRIPT_CARLA_EXTRA_ARGS: list[str] = []
SCRIPT_EXTRA_ARGS: list[str] = []


class _ManagedCarlaServer:
    def __init__(self, process: subprocess.Popen[bytes], log_file: object, log_path: Path) -> None:
        self._process = process
        self._log_file = log_file
        self.log_path = log_path
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process.poll() is None:
            try:
                if os.name == "nt":
                    process.terminate()
                else:
                    os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    if os.name == "nt":
                        process.kill()
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
        try:
            self._log_file.close()
        except OSError:
            pass


def _extract_cli_value(argv: list[str], flag: str, default: str | None = None) -> str | None:
    try:
        index = argv.index(flag)
    except ValueError:
        return default
    if index + 1 >= len(argv):
        raise ValueError(f"Expected a value after {flag}")
    return argv[index + 1]


def _has_cli_flag(argv: list[str], flag: str) -> bool:
    return flag in argv


def _replace_cli_value(argv: list[str], flag: str, value: str) -> list[str]:
    updated = list(argv)
    try:
        index = updated.index(flag)
    except ValueError:
        updated.extend([flag, value])
        return updated
    if index + 1 >= len(updated):
        raise ValueError(f"Expected a value after {flag}")
    updated[index + 1] = value
    return updated


def _get_tcp_port(port: int = 0) -> int:
    sock = socket.socket()
    try:
        sock.bind(("", int(port)))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _carla_server_ready(host: str, port: int, timeout: float = 2.0) -> bool:
    try:
        import carla

        client = carla.Client(str(host), int(port))
        client.set_timeout(float(timeout))
        client.get_server_version()
        return True
    except Exception:
        return False


def _resolve_carla_server_path() -> Path | None:
    candidates: list[Path] = []
    if SCRIPT_CARLA_SERVER_PATH:
        candidates.append(Path(SCRIPT_CARLA_SERVER_PATH).expanduser())
    env_path = os.environ.get("CARLA_SERVER")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    for env_name in ("CARLA_ROOT", "CARLA_HOME"):
        env_root = os.environ.get(env_name)
        if env_root:
            candidates.append(Path(env_root).expanduser() / "CarlaUE4.sh")
    candidates.extend(
        [
            _REPO_ROOT.parent / "CARLA_0.9.13" / "CarlaUE4.sh",
            Path.home() / "CARLA_0.9.13" / "CarlaUE4.sh",
        ]
    )
    candidates.extend(
        root / "CARLA_0.9.13" / "CarlaUE4.sh"
        for root in list(_REPO_ROOT.parents)[:4]
    )
    if os.name != "nt":
        media_root = Path("/media") / str(os.environ.get("USER", ""))
        if media_root.exists():
            candidates.extend(media_root.glob("*/CARLA_0.9.13/CarlaUE4.sh"))
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return candidate.resolve()
    return None


def _build_carla_launch_command(server_path: Path, *, port: int, no_rendering: bool) -> list[str]:
    command = [
        str(server_path),
    ]
    if SCRIPT_CARLA_WINDOWED:
        command.append("-windowed")
    command.extend(
        [
            f"-ResX={int(SCRIPT_CARLA_RENDER_X_RES)}",
            f"-ResY={int(SCRIPT_CARLA_RENDER_Y_RES)}",
            "-benchmark",
            f"-fps={int(SCRIPT_CARLA_BENCHMARK_FPS)}",
        ]
    )
    if SCRIPT_CARLA_QUALITY_LEVEL:
        command.append(f"-quality-level={SCRIPT_CARLA_QUALITY_LEVEL}")
    command.extend(
        [
        "-carla-server",
        f"-carla-rpc-port={port}",
        "-carla-streaming-port=0",
        ]
    )
    if no_rendering and SCRIPT_CARLA_RENDER_OFFSCREEN:
        command.append("-RenderOffScreen")
    command.extend(str(item) for item in SCRIPT_CARLA_EXTRA_ARGS)
    return command


def maybe_launch_carla_for_script(
    argv: list[str],
    *,
    enabled: bool,
) -> tuple[_ManagedCarlaServer | None, list[str]]:
    if not enabled:
        return None, list(argv)

    server_path = _resolve_carla_server_path()
    if server_path is None:
        raise FileNotFoundError(
            "Could not find CarlaUE4.sh for auto-launch. Set SCRIPT_CARLA_SERVER_PATH or CARLA_SERVER."
        )

    host = "127.0.0.1"
    selected_port = _get_tcp_port(0 if SCRIPT_CARLA_RPC_PORT is None else int(SCRIPT_CARLA_RPC_PORT))
    updated_argv = _replace_cli_value(list(argv), "--host", host)
    updated_argv = _replace_cli_value(updated_argv, "--port", str(selected_port))
    no_rendering = _has_cli_flag(updated_argv, "--no-rendering")
    output_dir = Path(_extract_cli_value(updated_argv, "--output-dir", str(SCRIPT_OUTPUT_DIR)) or SCRIPT_OUTPUT_DIR).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = (
        Path(SCRIPT_CARLA_LOG_PATH).expanduser().resolve()
        if SCRIPT_CARLA_LOG_PATH
        else (output_dir / f"carla_server_{selected_port}.log").resolve()
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = _build_carla_launch_command(
        server_path,
        port=selected_port,
        no_rendering=no_rendering,
    )
    print("Launching CARLA:", " ".join(command))
    log_file = open(log_path, "w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=str(server_path.parent),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        preexec_fn=None if os.name == "nt" else os.setsid,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    managed_server = _ManagedCarlaServer(process, log_file, log_path)
    atexit.register(managed_server.close)

    deadline = time.monotonic() + float(SCRIPT_CARLA_READY_TIMEOUT_SECONDS)
    while time.monotonic() < deadline:
        if process.poll() is not None:
            managed_server.close()
            raise RuntimeError(
                f"CARLA exited before becoming ready. Check the server log: {log_path}"
            )
        if _carla_server_ready(host, selected_port):
            print(f"CARLA is ready at {host}:{selected_port} (log: {log_path})")
            return managed_server, updated_argv
        time.sleep(float(SCRIPT_CARLA_POLL_INTERVAL_SECONDS))

    managed_server.close()
    raise TimeoutError(
        f"Timed out waiting for CARLA at {host}:{selected_port}. Check the server log: {log_path}"
    )


def _format_throttle_grid(values: list[float] | tuple[float, ...] | str) -> str:
    if isinstance(values, str):
        return values
    return ",".join(str(float(value)) for value in values)


def build_script_argv(argv: list[str]) -> list[str]:
    if len(argv) > 1:
        return list(argv)

    cli_args = [
        argv[0],
        "--host",
        str(SCRIPT_HOST),
        "--port",
        str(int(SCRIPT_PORT)),
        "--map-name",
        str(SCRIPT_MAP_NAME),
        "--output-dir",
        str(SCRIPT_OUTPUT_DIR),
        "--spawn-index",
        str(int(SCRIPT_SPAWN_INDEX)),
        "--spawn-settle-seconds",
        str(float(SCRIPT_SPAWN_SETTLE_SECONDS)),
        "--fixed-delta-seconds",
        str(float(SCRIPT_FIXED_DELTA_SECONDS)),
        "--probe-seconds",
        str(float(SCRIPT_PROBE_SECONDS)),
        "--accel-probe-repeats",
        str(int(SCRIPT_ACCEL_PROBE_REPEATS)),
        "--brake-entry-speed",
        str(float(SCRIPT_BRAKE_ENTRY_SPEED)),
        "--brake-probe-repeats",
        str(int(SCRIPT_BRAKE_PROBE_REPEATS)),
        "--steer-rate-probe-repeats",
        str(int(SCRIPT_STEER_RATE_PROBE_REPEATS)),
        "--steer-rate-probe-seconds",
        str(float(SCRIPT_STEER_RATE_PROBE_SECONDS)),
        "--steer-rate-settle-seconds",
        str(float(SCRIPT_STEER_RATE_SETTLE_SECONDS)),
        "--steer-rate-target-speed",
        str(float(SCRIPT_STEER_RATE_TARGET_SPEED)),
        "--max-repeat-cv",
        str(float(SCRIPT_MAX_REPEAT_CV)),
        "--launch-probe-seconds",
        str(float(SCRIPT_LAUNCH_PROBE_SECONDS)),
        "--low-speed-threshold",
        str(float(SCRIPT_LOW_SPEED_THRESHOLD)),
        "--throttle-grid",
        _format_throttle_grid(SCRIPT_THROTTLE_GRID),
        "--lateral-probe-seconds",
        str(float(SCRIPT_LATERAL_PROBE_SECONDS)),
        "--lateral-settle-seconds",
        str(float(SCRIPT_LATERAL_SETTLE_SECONDS)),
        "--lateral-steer-grid",
        _format_throttle_grid(SCRIPT_LATERAL_STEER_GRID),
        "--lateral-throttle-grid",
        _format_throttle_grid(SCRIPT_LATERAL_THROTTLE_GRID),
        "--lateral-target-speed-grid",
        _format_throttle_grid(SCRIPT_LATERAL_TARGET_SPEED_GRID),
        "--lateral-target-speed-warmup-seconds",
        str(float(SCRIPT_LATERAL_TARGET_SPEED_WARMUP_SECONDS)),
        "--lateral-target-speed-kp",
        str(float(SCRIPT_LATERAL_TARGET_SPEED_KP)),
        "--lateral-max-throttle",
        str(float(SCRIPT_LATERAL_MAX_THROTTLE)),
        "--lateral-max-brake",
        str(float(SCRIPT_LATERAL_MAX_BRAKE)),
        "--lateral-low-speed-cap",
        str(float(SCRIPT_LATERAL_LOW_SPEED_CAP)),
    ]
    if SCRIPT_AUTO_SELECT_SPAWN_INDEX:
        cli_args.append("--auto-select-spawn-index")
    for vehicle_type in SCRIPT_VEHICLE_TYPES:
        cli_args.extend(["--vehicle-type", str(vehicle_type)])
    for vehicle_spec in SCRIPT_VEHICLE_SPECS:
        cli_args.extend(["--vehicle-spec", str(vehicle_spec)])
    if SCRIPT_FORMAL_SHARED_PPO:
        cli_args.append("--formal-shared-ppo")
    if SCRIPT_SKIP_LATERAL_PROBES:
        cli_args.append("--skip-lateral-probes")
    if SCRIPT_OPERATING_SPEED_CAP is not None:
        cli_args.extend(["--operating-speed-cap", str(float(SCRIPT_OPERATING_SPEED_CAP))])
    if SCRIPT_NO_RENDERING:
        cli_args.append("--no-rendering")
    cli_args.extend(SCRIPT_EXTRA_ARGS)
    return cli_args


def apply_script_defaults(argv: list[str] | None = None) -> list[str]:
    current_argv = list(sys.argv if argv is None else argv)
    resolved_argv = build_script_argv(current_argv)
    if argv is None:
        sys.argv[:] = resolved_argv
    return resolved_argv


if __name__ == "__main__":
    original_argv = list(sys.argv)
    resolved_argv = apply_script_defaults()
    launched_server = None
    try:
        launched_server, resolved_argv = maybe_launch_carla_for_script(
            resolved_argv,
            enabled=bool(SCRIPT_AUTO_LAUNCH_CARLA and len(original_argv) == 1),
        )
        sys.argv[:] = resolved_argv
        if len(original_argv) == 1:
            print("Right-click vehicle calibration mode")
            print(
                "Target map={0} host={1}:{2} vehicles={3} output_dir={4}".format(
                    SCRIPT_MAP_NAME,
                    _extract_cli_value(resolved_argv, "--host", str(SCRIPT_HOST)) or SCRIPT_HOST,
                    int(_extract_cli_value(resolved_argv, "--port", str(SCRIPT_PORT)) or SCRIPT_PORT),
                    ",".join(item.split(",", 2)[1] for item in SCRIPT_VEHICLE_SPECS),
                    SCRIPT_OUTPUT_DIR,
                )
            )
            print("Resolved argv:", " ".join(resolved_argv))
        main()
    finally:
        if launched_server is not None:
            launched_server.close()
