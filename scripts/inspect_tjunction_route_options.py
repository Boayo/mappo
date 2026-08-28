"""Start/connect to CARLA and inspect the actual T-junction route maneuvers.

Right-click this file with the ``amac-mappo37`` interpreter.  The script uses
the original (non-swapped) T-junction scenario so that car2 is Carlacola and
car3 is Tesla, matching the run that motivated the route swap.
"""

from __future__ import annotations

import os
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import carla  # noqa: E402

from cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.global_route_planner import (  # noqa: E402
    GlobalRoutePlanner,
)
from cleanrl_mappo.runtime.carla.scenarios import Scenarios  # noqa: E402


HOST = "localhost"
PORT = 31234
CLIENT_TIMEOUT_SECONDS = 120.0
SERVER_START_TIMEOUT_SECONDS = 180.0
MAP_NAME = "Town03_Opt"
VIEW_SECONDS = 120.0
TRAINING_SPECTATOR_LOC = (170.5, 60.0, 30.0)
CARLA_SERVER = Path(
    os.environ.get(
        "CARLA_SERVER",
        "/home/simplexity/CARLA_0.9.13/CarlaUE4.sh",
    )
).expanduser()
SCENARIO = Scenarios.SSUI3C_TOWN3
ACTOR_LABELS = {
    "car2": "Carlacola",
    "car3": "Tesla",
}
ROUTE_COLORS = {
    "car2": carla.Color(r=0, g=120, b=255),
    "car3": carla.Color(r=255, g=50, b=50),
}


def _new_client(timeout: float) -> carla.Client:
    client = carla.Client(HOST, PORT)
    client.set_timeout(float(timeout))
    return client


def _start_carla_server() -> subprocess.Popen:
    if not CARLA_SERVER.is_file():
        raise FileNotFoundError(
            "CARLA server script was not found: {}\n"
            "Set CARLA_SERVER to the correct CarlaUE4.sh path.".format(CARLA_SERVER)
        )

    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "carla_route_inspector_{}.log".format(PORT)
    log_handle = log_path.open("a", encoding="utf-8")
    env = dict(os.environ)
    env.pop("SDL_VIDEODRIVER", None)
    env.pop("SDL_AUDIODRIVER", None)
    command = [
        str(CARLA_SERVER),
        "-quality-level=Low",
        "-windowed",
        "-ResX=800",
        "-ResY=600",
        "-carla-server",
        "-carla-rpc-port={}".format(PORT),
    ]
    print("Starting CARLA:", " ".join(command), flush=True)
    print("CARLA log:", log_path, flush=True)
    process = subprocess.Popen(
        command,
        cwd=str(CARLA_SERVER.parent),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    # Popen owns a duplicated descriptor; the parent no longer needs its copy.
    log_handle.close()
    return process


def _wait_for_server(process: subprocess.Popen) -> carla.Client:
    deadline = time.monotonic() + SERVER_START_TIMEOUT_SECONDS
    last_error = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                "CARLA exited during startup with code {}. Check the server log above.".format(
                    process.returncode
                )
            )
        try:
            client = _new_client(5.0)
            client.get_world()
            print("CARLA is ready on port {} (pid={}).".format(PORT, process.pid), flush=True)
            client.set_timeout(CLIENT_TIMEOUT_SECONDS)
            return client
        except RuntimeError as exc:
            last_error = exc
            time.sleep(2.0)
    raise RuntimeError(
        "CARLA did not become ready within {:.0f} seconds: {}".format(
            SERVER_START_TIMEOUT_SECONDS,
            last_error,
        )
    )


def _connect_or_start() -> carla.Client:
    try:
        client = _new_client(5.0)
        world = client.get_world()
        print(
            "Connected to existing CARLA on port {}: {}".format(
                PORT,
                world.get_map().name,
            ),
            flush=True,
        )
        client.set_timeout(CLIENT_TIMEOUT_SECONDS)
        return client
    except RuntimeError:
        return _wait_for_server(_start_carla_server())


def _ensure_map(client: carla.Client) -> carla.World:
    world = client.get_world()
    current_name = world.get_map().name
    if current_name.endswith("/{}".format(MAP_NAME)):
        print("Map already loaded:", current_name, flush=True)
        return world

    print("Current map:", current_name, flush=True)
    print("Loading {} (this can take 30-120 seconds)...".format(MAP_NAME), flush=True)
    world = client.load_world(MAP_NAME)
    print("Loaded map:", world.get_map().name, flush=True)
    return world


def _enable_live_view(world: carla.World) -> None:
    settings = world.get_settings()
    if settings.synchronous_mode:
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        print("Switched diagnostic world to asynchronous rendering.", flush=True)


def _training_spectator_transform():
    spectator_loc = carla.Location(*TRAINING_SPECTATOR_LOC)
    distance = 6.4
    angle_degrees = 160.0
    angle_radians = math.radians(angle_degrees)
    location = (
        carla.Location(
            distance * math.cos(angle_radians),
            distance * math.sin(angle_radians),
            2.0,
        )
        + spectator_loc
    )
    return carla.Transform(
        location,
        carla.Rotation(pitch=-90.0),
    )


def _set_training_junction_view(world: carla.World):
    transform = _training_spectator_transform()
    world.get_spectator().set_transform(transform)
    print(
        "Applied the exact training spectator view from spectator_loc={}.".format(
            list(TRAINING_SPECTATOR_LOC)
        ),
        flush=True,
    )
    return transform


def _collapsed_maneuvers(route: Iterable[Tuple[carla.Waypoint, object]]) -> List[str]:
    maneuvers: List[str] = []
    for _, option in route:
        name = getattr(option, "name", str(option).split(".")[-1])
        if name in {"LANEFOLLOW", "VOID"}:
            continue
        if not maneuvers or maneuvers[-1] != name:
            maneuvers.append(name)
    return maneuvers


def _draw_route(world: carla.World, actor_id: str, route) -> None:
    color = ROUTE_COLORS[actor_id]
    points = [waypoint.transform.location + carla.Location(z=0.35) for waypoint, _ in route]
    for start, end in zip(points, points[1:]):
        world.debug.draw_line(
            start,
            end,
            thickness=0.08,
            color=color,
            life_time=120.0,
            persistent_lines=False,
        )
    if points:
        world.debug.draw_point(
            points[0],
            size=0.25,
            color=color,
            life_time=120.0,
            persistent_lines=False,
        )
        world.debug.draw_string(
            points[0] + carla.Location(z=1.0),
            "{} START".format(ACTOR_LABELS[actor_id]),
            draw_shadow=True,
            color=color,
            life_time=120.0,
            persistent_lines=False,
        )
        world.debug.draw_point(
            points[-1],
            size=0.25,
            color=color,
            life_time=120.0,
            persistent_lines=False,
        )
        world.debug.draw_string(
            points[-1] + carla.Location(z=1.0),
            "{} END".format(ACTOR_LABELS[actor_id]),
            draw_shadow=True,
            color=color,
            life_time=120.0,
            persistent_lines=False,
        )


def _hold_live_view(world: carla.World, transform) -> None:
    print(
        "Keeping the CARLA window focused on the junction for {:.0f} seconds. "
        "Press Ctrl+C to finish early.".format(VIEW_SECONDS),
        flush=True,
    )
    spectator = world.get_spectator()
    deadline = time.monotonic() + VIEW_SECONDS
    while time.monotonic() < deadline:
        spectator.set_transform(transform)
        try:
            world.wait_for_tick(2.0)
        except RuntimeError:
            time.sleep(0.1)


def _inspect_routes(world: carla.World):
    world_map = world.get_map()
    planner = GlobalRoutePlanner(world_map, 2.0)
    print("\nActual routes generated by GlobalRoutePlanner:", flush=True)
    for actor_id in ("car2", "car3"):
        actor = SCENARIO["actors"][actor_id]
        start_values = actor["start"][:3]
        end_values = actor["end"][:3]
        start = carla.Location(*start_values)
        end = carla.Location(*end_values)
        route = planner.trace_route(start, end)
        maneuvers = _collapsed_maneuvers(route)
        start_wp = world_map.get_waypoint(start, project_to_road=True)
        end_wp = world_map.get_waypoint(end, project_to_road=True)

        print("- {} ({})".format(actor_id, ACTOR_LABELS[actor_id]), flush=True)
        print("  start:", list(start_values), flush=True)
        print("  end:  ", list(end_values), flush=True)
        print("  maneuvers:", maneuvers or ["LANEFOLLOW only"], flush=True)
        print(
            "  snapped start: road={} lane={} yaw={:.1f}".format(
                start_wp.road_id,
                start_wp.lane_id,
                start_wp.transform.rotation.yaw,
            ),
            flush=True,
        )
        print(
            "  snapped end:   road={} lane={} yaw={:.1f}".format(
                end_wp.road_id,
                end_wp.lane_id,
                end_wp.transform.rotation.yaw,
            ),
            flush=True,
        )
        _draw_route(world, actor_id, route)

    print(
        "\nRoute colors in the CARLA window: Carlacola=blue, Tesla=red (visible for 120 s).",
        flush=True,
    )


def main() -> None:
    print("T-junction route inspector", flush=True)
    print("Target server: {}:{}".format(HOST, PORT), flush=True)
    client = _connect_or_start()
    world = _ensure_map(client)
    _enable_live_view(world)
    spectator_transform = _set_training_junction_view(world)
    _inspect_routes(world)
    _hold_live_view(world, spectator_transform)


if __name__ == "__main__":
    main()
