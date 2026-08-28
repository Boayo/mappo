from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from research.offline_critic_pretrain.build_town03_route_bank import main
from carla_autostart import launch_or_reuse_carla


# Right-click settings. CARLA_SERVER, CARLA_ROOT and CARLA_HOME are also read.
SCRIPT_AUTO_LAUNCH_CARLA = True
SCRIPT_CARLA_SERVER_PATH: str | None = None
SCRIPT_HOST = "127.0.0.1"
SCRIPT_PREFERRED_PORT = 0
# The server used for this project has a working desktop/Vulkan session. A
# windowed server is more reliable on CARLA 0.9.13; RGB sensors still save all
# screenshots automatically, so no manual window inspection is required.
SCRIPT_RENDER_OFFSCREEN = False
SCRIPT_VISUAL_INSPECTION_SECONDS = 0.0
SCRIPT_READY_TIMEOUT_SECONDS = 180.0


if __name__ == "__main__":
    original_argv = list(sys.argv)
    managed_server = None
    try:
        if len(original_argv) == 1 and SCRIPT_AUTO_LAUNCH_CARLA:
            sys.argv.extend(
                ["--inspection-wait-seconds", str(SCRIPT_VISUAL_INSPECTION_SECONDS)]
            )
            managed_server, resolved_argv = launch_or_reuse_carla(
                sys.argv,
                repo_root=_REPO_ROOT,
                log_dir=_REPO_ROOT / "artifacts" / "shared_ppo_v1" / "logs",
                explicit_server_path=SCRIPT_CARLA_SERVER_PATH,
                host=SCRIPT_HOST,
                preferred_port=SCRIPT_PREFERRED_PORT,
                reuse_preferred_server=False,
                ready_timeout_s=SCRIPT_READY_TIMEOUT_SECONDS,
                render_offscreen=SCRIPT_RENDER_OFFSCREEN,
                quality_level=None,
                # Start the lightweight default world first. The experiment
                # client then loads Town03 with its reconnect/topology checks;
                # loading Town03 inside Unreal startup can keep RPC unavailable
                # for the entire launcher timeout on CARLA 0.9.13.
                startup_map=None,
            )
            sys.argv[:] = resolved_argv
        main()
    finally:
        if managed_server is not None:
            managed_server.close()
