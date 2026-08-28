from __future__ import annotations

import argparse
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_TIMEOUT = 10.0
DEFAULT_MAP = "/Game/Carla/Maps/Town03"
DEFAULT_CARLA_DIR = "CARLA_0.9.13"
DEFAULT_XODR_RELATIVE = Path("CarlaUE4") / "Content" / "Carla" / "Maps" / "OpenDrive" / "Town03.xodr"
DEFAULT_X_MIN = 20.0
DEFAULT_X_MAX = 80.0
DEFAULT_Y_MIN = -30.0
DEFAULT_Y_MAX = 30.0
DEFAULT_STEP = 5.0

# Edit these values when running this file directly from an IDE.
SCRIPT_MODE = "offline"  # offline, live, or launch
SCRIPT_PORT: int | None = None
SCRIPT_X_MIN = DEFAULT_X_MIN
SCRIPT_X_MAX = DEFAULT_X_MAX
SCRIPT_Y_MIN = DEFAULT_Y_MIN
SCRIPT_Y_MAX = DEFAULT_Y_MAX
SCRIPT_STEP = DEFAULT_STEP
SCRIPT_FILTER = "stable"  # all, stable, or junction
SCRIPT_ROAD_ID: int | None = None
SCRIPT_LANE_ID: int | None = None
SCRIPT_DEDUPE = True
SCRIPT_MAX_DIST: float | None = 5.0


def _candidate_python_interpreters() -> list[Path]:
    candidates = []
    for env_name in ("ROUNDABOUT_WAYPOINT_PYTHON", "MAPPO_PYTHON"):
        raw_value = os.environ.get(env_name)
        if raw_value:
            candidates.append(Path(raw_value))
    candidates.extend(
        [
            Path.home() / "anaconda3" / "envs" / "amac-mappo37" / "bin" / "python",
            Path("/home/ubuntu22/anaconda3/envs/amac-mappo37/bin/python"),
        ]
    )
    return _unique_paths(candidates)


def _maybe_reexec_with_project_python() -> None:
    if os.environ.get("ROUNDABOUT_WAYPOINT_REEXECED"):
        return
    current = Path(sys.executable).expanduser()
    try:
        current_resolved = current.resolve()
    except OSError:
        current_resolved = current
    for candidate in _candidate_python_interpreters():
        if not candidate.exists():
            continue
        try:
            candidate_resolved = candidate.resolve()
        except OSError:
            candidate_resolved = candidate
        if candidate_resolved == current_resolved:
            continue
        os.environ["ROUNDABOUT_WAYPOINT_REEXECED"] = "1"
        os.execv(str(candidate_resolved), [str(candidate_resolved)] + sys.argv)


def _unique_paths(paths: Iterable[Path]) -> list[Path]:
    unique = []
    seen = set()
    for path in paths:
        expanded = path.expanduser()
        key = str(expanded)
        if key in seen:
            continue
        seen.add(key)
        unique.append(expanded)
    return unique


def _candidate_carla_roots() -> list[Path]:
    roots = []
    for env_name in ("CARLA_ROOT", "CARLA_HOME"):
        raw_value = os.environ.get(env_name)
        if raw_value:
            roots.append(Path(raw_value))
    server_path = os.environ.get("CARLA_SERVER")
    if server_path:
        roots.append(Path(server_path).expanduser().parent)
    roots.extend(
        [
            _REPO_ROOT.parent / DEFAULT_CARLA_DIR,
            Path.home() / DEFAULT_CARLA_DIR,
        ]
    )
    return _unique_paths(roots)


def _first_existing_path(candidates: Iterable[Path], fallback: Path) -> Path:
    for candidate in _unique_paths(candidates):
        if candidate.exists():
            return candidate.resolve()
    return fallback.expanduser()


def _default_xodr_path() -> str:
    explicit_candidates = []
    for env_name in ("CARLA_TOWN03_XODR", "CARLA_XODR"):
        raw_value = os.environ.get(env_name)
        if raw_value:
            explicit_candidates.append(Path(raw_value))
    root_candidates = [root / DEFAULT_XODR_RELATIVE for root in _candidate_carla_roots()]
    fallback = _REPO_ROOT.parent / DEFAULT_CARLA_DIR / DEFAULT_XODR_RELATIVE
    return str(_first_existing_path(explicit_candidates + root_candidates, fallback))


def _default_carla_server_path() -> str:
    candidates = []
    raw_server = os.environ.get("CARLA_SERVER")
    if raw_server:
        candidates.append(Path(raw_server))
    candidates.extend(root / "CarlaUE4.sh" for root in _candidate_carla_roots())
    fallback = _REPO_ROOT.parent / DEFAULT_CARLA_DIR / "CarlaUE4.sh"
    return str(_first_existing_path(candidates, fallback))


def _add_carla_python_api_path() -> Path | None:
    version = "{0}.{1}".format(sys.version_info.major, sys.version_info.minor)
    egg_name = "carla-0.9.13-py{0}-linux-x86_64.egg".format(version)
    for root in _candidate_carla_roots():
        candidate = root / "PythonAPI" / "carla" / "dist" / egg_name
        if not candidate.exists():
            continue
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)
        return candidate
    return None


def _import_carla_module():
    try:
        import carla as carla_module

        return carla_module
    except ImportError as original_error:
        added_path = _add_carla_python_api_path()
        if added_path is not None:
            try:
                import carla as carla_module

                return carla_module
            except ImportError:
                pass
        _maybe_reexec_with_project_python()
        raise ImportError(
            "Unable to import the CARLA Python module. Select the amac-mappo37 "
            "interpreter in the IDE, or install CARLA PythonAPI for this Python. "
            "The local CARLA path searched was under {0}.".format(DEFAULT_CARLA_DIR)
        ) from original_error


carla = _import_carla_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Print CARLA waypoints snapped from a raw grid around the Town03 roundabout. "
            "Use this to pick stable route_via/end coordinates."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live", "launch"),
        default=SCRIPT_MODE,
        help="offline reads Town03.xodr and needs no simulator; live connects to an existing CARLA.",
    )
    parser.add_argument(
        "--live",
        dest="mode",
        action="store_const",
        const="live",
        help="Shortcut for --mode live.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--map", default=DEFAULT_MAP)
    parser.add_argument(
        "--offline-xodr",
        nargs="?",
        const=_default_xodr_path(),
        default=None,
        help=(
            "Load waypoints directly from an OpenDRIVE .xodr file instead of connecting "
            "to a running CARLA simulator. If passed without a value, uses Town03.xodr."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=SCRIPT_PORT,
        help=(
            "CARLA RPC port. If omitted, the script tries CARLA_PORT/CARLA_RPC_PORT, "
            "then the latest CleanRL runtime log port, then 2000."
        ),
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--x-min", type=float, default=SCRIPT_X_MIN)
    parser.add_argument("--x-max", type=float, default=SCRIPT_X_MAX)
    parser.add_argument("--y-min", type=float, default=SCRIPT_Y_MIN)
    parser.add_argument("--y-max", type=float, default=SCRIPT_Y_MAX)
    parser.add_argument("--step", type=float, default=SCRIPT_STEP)
    parser.add_argument(
        "--filter",
        choices=("all", "stable", "junction"),
        default=SCRIPT_FILTER,
        help="stable means junction=False; use stable for route endpoints outside the roundabout.",
    )
    parser.add_argument("--road-id", type=int, default=SCRIPT_ROAD_ID)
    parser.add_argument("--lane-id", type=int, default=SCRIPT_LANE_ID)
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Hide repeated snapped points that multiple raw samples project onto.",
    )
    parser.add_argument(
        "--no-dedupe",
        dest="dedupe",
        action="store_false",
        help="Show repeated snapped points.",
    )
    parser.set_defaults(dedupe=SCRIPT_DEDUPE)
    parser.add_argument(
        "--dedupe-resolution",
        type=float,
        default=0.5,
        help="Meters used to bucket snapped points when --dedupe is enabled.",
    )
    parser.add_argument(
        "--max-dist",
        type=float,
        default=SCRIPT_MAX_DIST,
        help="Hide points whose raw grid sample snapped farther than this many meters; use -1 to disable.",
    )
    parser.add_argument(
        "--draw",
        action="store_true",
        help="Also draw candidate labels in the current CARLA world debug overlay.",
    )
    parser.add_argument("--draw-lifetime", type=float, default=120.0)
    parser.add_argument("--z-offset", type=float, default=1.0)
    parser.add_argument(
        "--label-every",
        type=int,
        default=1,
        help="When --draw is set, draw a visible label for every Nth printed waypoint.",
    )
    parser.add_argument(
        "--launch-server",
        action="store_true",
        help="Launch a temporary CARLA server, print waypoints, then terminate it.",
    )
    parser.add_argument(
        "--carla-server",
        default=_default_carla_server_path(),
    )
    args = parser.parse_args()
    if bool(args.launch_server):
        args.mode = "launch"
    if str(args.mode) == "offline" and not args.offline_xodr:
        args.offline_xodr = _default_xodr_path()
    if str(args.mode) != "offline":
        args.offline_xodr = None
    return args


def _append_unique_port(ports, raw_value) -> None:
    try:
        port = int(raw_value)
    except (TypeError, ValueError):
        return
    if port <= 0 or port > 65535:
        return
    if port not in ports:
        ports.append(port)


def _latest_logged_carla_port() -> int:
    log_path = _REPO_ROOT / "logs" / "cleanrl-runtime.log"
    if not log_path.exists():
        return 0
    pattern = re.compile(r"\bPort:\s*(\d+)\b")
    latest_port = 0
    try:
        with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                match = pattern.search(line)
                if match:
                    latest_port = int(match.group(1))
    except OSError:
        return 0
    return latest_port


def _candidate_ports(explicit_port) -> list:
    ports = []
    if explicit_port is not None:
        _append_unique_port(ports, explicit_port)
        return ports
    for env_name in ("CARLA_PORT", "CARLA_RPC_PORT"):
        _append_unique_port(ports, os.environ.get(env_name))
    _append_unique_port(ports, _latest_logged_carla_port())
    _append_unique_port(ports, 2000)
    return ports


def _tcp_connect_error(host: str, port: int, timeout: float) -> str | None:
    connect_timeout = max(min(float(timeout), 1.0), 0.05)
    try:
        with socket.create_connection((str(host), int(port)), timeout=connect_timeout):
            return None
    except OSError as exc:
        return str(exc)


def _free_tcp_port() -> int:
    sock = socket.socket()
    sock.bind(("", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def _launch_server(args: argparse.Namespace, port: int):
    server_path = Path(str(args.carla_server)).expanduser()
    if not server_path.exists():
        raise FileNotFoundError(
            "CARLA server not found at {0}; pass --carla-server or set CARLA_SERVER".format(server_path)
        )
    log_path = _REPO_ROOT / "logs" / "waypoint_probe_server_{0}.log".format(port)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(server_path),
        "-RenderOffScreen",
        "-quality-level=Low",
        "-benchmark",
        "-fps=10",
        "-carla-server",
        "-carla-rpc-port={0}".format(port),
        "-carla-streaming-port=0",
    ]
    print("launching temporary CARLA server on port {0}".format(port))
    print("server_log={0}".format(log_path))
    return subprocess.Popen(
        command,
        cwd=str(server_path.parent),
        stdout=log_path.open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )


def _terminate_server(process) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except OSError:
        process.terminate()
    try:
        process.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except OSError:
            process.kill()
        process.wait(timeout=10.0)


def _connect_world(host: str, ports, timeout: float):
    errors = []
    for port in ports:
        print("trying CARLA at {0}:{1} ...".format(host, port))
        tcp_error = _tcp_connect_error(str(host), int(port), float(timeout))
        if tcp_error is not None:
            errors.append(
                (
                    port,
                    "no TCP listener at {0}:{1} ({2})".format(host, port, tcp_error),
                )
            )
            continue
        client = carla.Client(str(host), int(port))
        client.set_timeout(float(timeout))
        try:
            return port, client.get_world()
        except RuntimeError as exc:
            errors.append((port, str(exc)))
    detail = "\n".join("  port {0}: {1}".format(port, message) for port, message in errors)
    raise RuntimeError(
        "Unable to connect to CARLA on any candidate port.\n{0}\n\n"
        "A port from logs/cleanrl-runtime.log can be stale after the env exits. "
        "If the env is already running, pass its printed port explicitly, e.g. --port 59407. "
        "If no CarlaUE4 process is running, start the env first or use --launch-server. "
        "For waypoint coordinates without a live simulator, run the script with the default "
        "offline mode or pass --mode offline.".format(detail)
    )


def _wait_for_launched_world(host: str, port: int, timeout: float, map_name: str):
    deadline = time.time() + max(float(timeout), 1.0)
    last_error = None
    while time.time() < deadline:
        client = carla.Client(str(host), int(port))
        client.set_timeout(5.0)
        try:
            print("waiting for temporary CARLA at {0}:{1} ...".format(host, port))
            client.get_server_version()
            client.set_timeout(max(float(timeout), 10.0))
            client.load_world(str(map_name))
            return client.get_world()
        except RuntimeError as exc:
            last_error = exc
            time.sleep(2.0)
    raise RuntimeError("temporary CARLA did not become ready: {0}".format(last_error))


def _load_offline_map(xodr_path: str, map_name: str):
    path = Path(str(xodr_path)).expanduser()
    if not path.exists():
        raise FileNotFoundError("OpenDRIVE file not found: {0}".format(path))
    label = Path(str(map_name)).name or path.stem
    return carla.Map(label, path.read_text(encoding="utf-8"))


def _float_range(start: float, stop: float, step: float) -> Iterable[float]:
    if step <= 0.0:
        raise ValueError("step must be positive")
    current = float(start)
    eps = abs(float(step)) * 1e-6
    while current <= float(stop) + eps:
        yield current
        current += float(step)


def _matches_filters(waypoint, args: argparse.Namespace) -> bool:
    is_junction = bool(getattr(waypoint, "is_junction", False))
    if args.filter == "stable" and is_junction:
        return False
    if args.filter == "junction" and not is_junction:
        return False
    if args.road_id is not None and int(getattr(waypoint, "road_id", -1)) != int(args.road_id):
        return False
    if args.lane_id is not None and int(getattr(waypoint, "lane_id", 0)) != int(args.lane_id):
        return False
    return True


def _matches_distance(waypoint, raw_x: float, raw_y: float, args: argparse.Namespace) -> bool:
    max_dist = getattr(args, "max_dist", None)
    if max_dist is None or float(max_dist) < 0.0:
        return True
    loc = waypoint.transform.location
    distance = math.hypot(float(loc.x) - float(raw_x), float(loc.y) - float(raw_y))
    return distance <= float(max_dist)


def _dedupe_key(waypoint, resolution: float) -> tuple:
    location = waypoint.transform.location
    bucket = max(float(resolution), 1e-6)
    return (
        round(float(location.x) / bucket),
        round(float(location.y) / bucket),
        round(float(location.z) / bucket),
        int(getattr(waypoint, "road_id", -1)),
        int(getattr(waypoint, "lane_id", 0)),
    )


def _format_waypoint(label: str, raw_x: float, raw_y: float, waypoint) -> str:
    transform = waypoint.transform
    loc = transform.location
    rot = transform.rotation
    distance = math.hypot(float(loc.x) - float(raw_x), float(loc.y) - float(raw_y))
    return (
        "{label} raw=({rx:7.2f}, {ry:7.2f}) "
        "snapped=[{sx:8.3f}, {sy:8.3f}, {sz:6.3f}] "
        "dist={dist:5.2f} yaw={yaw:7.2f} "
        "road={road:>4} section={section:>2} lane={lane:>3} junction={junction}"
    ).format(
        label=label,
        rx=float(raw_x),
        ry=float(raw_y),
        sx=float(loc.x),
        sy=float(loc.y),
        sz=float(loc.z),
        dist=float(distance),
        yaw=float(rot.yaw),
        road=getattr(waypoint, "road_id", "?"),
        section=getattr(waypoint, "section_id", "?"),
        lane=getattr(waypoint, "lane_id", "?"),
        junction=bool(getattr(waypoint, "is_junction", False)),
    )


def _debug_color(waypoint) -> carla.Color:
    if bool(getattr(waypoint, "is_junction", False)):
        return carla.Color(255, 150, 0)
    return carla.Color(70, 255, 110)


def _draw_waypoint_label(world, label: str, waypoint, args: argparse.Namespace) -> None:
    debug = world.debug
    transform = waypoint.transform
    loc = transform.location + carla.Location(z=float(args.z_offset))
    color = _debug_color(waypoint)
    debug.draw_point(
        loc,
        size=0.35,
        color=color,
        life_time=float(args.draw_lifetime),
        persistent_lines=False,
    )
    debug.draw_line(
        loc,
        loc + carla.Location(z=5.0),
        thickness=0.10,
        color=color,
        life_time=float(args.draw_lifetime),
    )
    yaw = math.radians(float(transform.rotation.yaw))
    debug.draw_arrow(
        loc,
        loc + carla.Location(x=math.cos(yaw), y=math.sin(yaw), z=0.0),
        thickness=0.06,
        arrow_size=0.20,
        color=color,
        life_time=float(args.draw_lifetime),
    )
    debug.draw_string(
        loc + carla.Location(z=5.3),
        "{0} r{1} l{2}".format(
            label,
            getattr(waypoint, "road_id", "?"),
            getattr(waypoint, "lane_id", "?"),
        ),
        draw_shadow=True,
        color=color,
        life_time=float(args.draw_lifetime),
    )


def main() -> None:
    args = parse_args()
    launched_process = None
    try:
        world = None
        if str(args.mode) == "offline":
            port = "offline"
            world_map = _load_offline_map(str(args.offline_xodr), str(args.map))
            if bool(args.draw):
                print("--draw ignored in --offline-xodr mode; no live CARLA world is connected.")
        elif str(args.mode) == "launch":
            launch_port = int(args.port) if args.port is not None else _free_tcp_port()
            launched_process = _launch_server(args, launch_port)
            port = launch_port
            world = _wait_for_launched_world(
                str(args.host),
                int(port),
                max(float(args.timeout), 90.0),
                str(args.map),
            )
            world_map = world.get_map()
        else:
            port, world = _connect_world(
                str(args.host),
                _candidate_ports(args.port),
                float(args.timeout),
            )
            world_map = world.get_map()
        map_name = str(world_map.name)
        print("connected_port={0}".format(port))
        print("map={0}".format(map_name))
        print(
            "grid x=[{0:.1f},{1:.1f}] y=[{2:.1f},{3:.1f}] step={4:.1f} filter={5} max_dist={6}".format(
                float(args.x_min),
                float(args.x_max),
                float(args.y_min),
                float(args.y_max),
                float(args.step),
                str(args.filter),
                "off" if args.max_dist is None or float(args.max_dist) < 0.0 else "{0:.1f}".format(float(args.max_dist)),
            )
        )
        print("Use snapped=[x, y, z] for scenario route_via/end candidates.")
        print("")

        seen = set()
        printed = 0
        scanned = 0
        for raw_x in _float_range(args.x_min, args.x_max, args.step):
            for raw_y in _float_range(args.y_min, args.y_max, args.step):
                scanned += 1
                raw_loc = carla.Location(x=float(raw_x), y=float(raw_y), z=0.4)
                waypoint = world_map.get_waypoint(raw_loc, project_to_road=True)
                if waypoint is None or not _matches_filters(waypoint, args):
                    continue
                if not _matches_distance(waypoint, raw_x, raw_y, args):
                    continue
                if bool(args.dedupe):
                    key = _dedupe_key(waypoint, float(args.dedupe_resolution))
                    if key in seen:
                        continue
                    seen.add(key)
                printed += 1
                label = "P{0:03d}".format(printed)
                print(_format_waypoint(label, raw_x, raw_y, waypoint))
                if (
                    bool(args.draw)
                    and world is not None
                    and (printed - 1) % max(int(args.label_every), 1) == 0
                ):
                    _draw_waypoint_label(world, label, waypoint, args)

        print("")
        print("printed={0} scanned={1}".format(printed, scanned))
    finally:
        _terminate_server(launched_process)


if __name__ == "__main__":
    main()
