"""Right-click entry point for the frozen unseen-vehicle paired experiment."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from research.offline_critic_pretrain.build_town03_route_bank import (
    connect_town03_world,
)
from research.offline_critic_pretrain.unseen_vehicle_paired_validation import (
    FORMAL_UNSEEN_CATEGORIES,
    collect_main,
    validate_manifest_pair,
)
from scripts.carla_autostart import launch_or_reuse_carla


SCRIPT_CONDITIONED_MANIFEST = (
    _REPO_ROOT
    / "artifacts/shared_ppo_v1"
    / "shared_ppo_formal_v2_seed1_20260721_181655"
    / "shared_ppo_manifest.json"
)
SCRIPT_NO_DYNAMICS_MANIFEST = (
    _REPO_ROOT
    / "artifacts/shared_ppo_v1"
    / "shared_ppo_no_dynamics_formal_v2_seed1_20260727_220526"
    / "shared_ppo_manifest.json"
)
SCRIPT_OUTPUT = (
    _REPO_ROOT
    / "artifacts/shared_ppo_v1/unseen_vehicle"
    / "shared_ppo_unseen_vehicle_paired_v4.csv"
)

SCRIPT_AUTO_LAUNCH_CARLA = True
SCRIPT_CARLA_SERVER_PATH: Optional[str] = None
SCRIPT_HOST = "127.0.0.1"
SCRIPT_PREFERRED_PORT = 0
SCRIPT_READY_TIMEOUT_SECONDS = 180.0
SCRIPT_MAP_READY_TIMEOUT_SECONDS = 240.0
SCRIPT_RENDER_OFFSCREEN = False
SCRIPT_CARLA_NO_RENDERING = True
SCRIPT_FLUSH_EVERY_GROUPS = 10


def _manifest_weights_exist(path: Path, conditioned: bool) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if bool(payload.get("dynamics_conditioned", True)) != bool(conditioned):
            return False
        value = payload.get("critic_weights") or payload.get("weights")
        if not value:
            return False
        weights = Path(str(value)).expanduser()
        if not weights.is_absolute():
            weights = path.parent / weights
        return weights.is_file() and "2000000" in weights.name
    except (OSError, TypeError, ValueError):
        return False


def _resolve_manifest(configured: Path, conditioned: bool) -> Path:
    configured = configured.expanduser().resolve()
    if _manifest_weights_exist(configured, conditioned):
        return configured
    artifacts = _REPO_ROOT / "artifacts/shared_ppo_v1"
    pattern = (
        "shared_ppo_formal*/shared_ppo_manifest.json"
        if conditioned
        else "shared_ppo_no_dynamics_formal*/shared_ppo_manifest.json"
    )
    candidates = [
        path.resolve()
        for path in artifacts.glob(pattern)
        if _manifest_weights_exist(path, conditioned)
    ]
    if not candidates:
        kind = "conditioned" if conditioned else "no-dynamics"
        raise FileNotFoundError(
            "Could not find a complete 2M {0} shared-PPO manifest. "
            "Configured path: {1}".format(kind, configured)
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _cli_value(argv: List[str], flag: str) -> str:
    if flag not in argv:
        raise ValueError("generated CARLA arguments do not contain {0}".format(flag))
    index = argv.index(flag)
    if index + 1 >= len(argv):
        raise ValueError("generated CARLA argument {0} has no value".format(flag))
    return str(argv[index + 1])


def _right_click_argv(program: str) -> List[str]:
    conditioned = _resolve_manifest(Path(SCRIPT_CONDITIONED_MANIFEST), True)
    no_dynamics = _resolve_manifest(Path(SCRIPT_NO_DYNAMICS_MANIFEST), False)
    pair = validate_manifest_pair(conditioned, no_dynamics)
    print(
        json.dumps(
            {
                "conditioned_manifest": str(conditioned),
                "conditioned_checkpoint": str(pair["conditioned_weights"]),
                "no_dynamics_manifest": str(no_dynamics),
                "no_dynamics_checkpoint": str(pair["no_dynamics_weights"]),
                "unseen_vehicles": FORMAL_UNSEEN_CATEGORIES,
                "mismatched_dynamics": "all three other unseen blueprints per candidate",
                "output": str(Path(SCRIPT_OUTPUT).resolve()),
                "flush_every_complete_groups": int(SCRIPT_FLUSH_EVERY_GROUPS),
                "resume_enabled": True,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    argv = [
        program,
        "--conditioned-manifest",
        str(conditioned),
        "--no-dynamics-manifest",
        str(no_dynamics),
        "--output",
        str(Path(SCRIPT_OUTPUT)),
        "--flush-every-groups",
        str(int(SCRIPT_FLUSH_EVERY_GROUPS)),
    ]
    if SCRIPT_CARLA_NO_RENDERING:
        argv.append("--no-rendering")
    return argv


if __name__ == "__main__":
    original_argv = list(sys.argv)
    resolved_argv = (
        _right_click_argv(original_argv[0])
        if len(original_argv) == 1
        else original_argv
    )
    managed_server = None
    try:
        if len(original_argv) == 1 and SCRIPT_AUTO_LAUNCH_CARLA:
            managed_server, resolved_argv = launch_or_reuse_carla(
                resolved_argv,
                repo_root=_REPO_ROOT,
                log_dir=(
                    _REPO_ROOT
                    / "artifacts/shared_ppo_v1/unseen_vehicle/logs"
                ),
                explicit_server_path=SCRIPT_CARLA_SERVER_PATH,
                host=SCRIPT_HOST,
                preferred_port=SCRIPT_PREFERRED_PORT,
                reuse_preferred_server=False,
                ready_timeout_s=SCRIPT_READY_TIMEOUT_SECONDS,
                render_offscreen=SCRIPT_RENDER_OFFSCREEN,
                quality_level=None,
                startup_map=None,
            )
            import carla

            connect_town03_world(
                carla,
                host=_cli_value(resolved_argv, "--host"),
                port=int(_cli_value(resolved_argv, "--port")),
                rpc_timeout_s=60.0,
                map_ready_timeout_s=SCRIPT_MAP_READY_TIMEOUT_SECONDS,
            )
        collect_main(resolved_argv[1:])
    finally:
        if managed_server is not None:
            try:
                managed_server.close()
            except Exception as exc:
                print(
                    json.dumps(
                        {
                            "cleanup_warning": str(exc),
                            "persisted_validation_data_unchanged": True,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
