"""Right-click entry point for the formal shared waypoint PPO experiment."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.carla_autostart import launch_or_reuse_carla
from research.offline_critic_pretrain.build_town03_route_bank import connect_town03_world


# Right-click settings. The formal run trains the complete 2M-step curriculum.
SCRIPT_MODE = "formal"  # "pilot" or "formal"
SCRIPT_VARIANT = "no_dynamics"  # "conditioned" or "no_dynamics"
SCRIPT_SEED = 1
SCRIPT_DEVICE = "cuda"
SCRIPT_CARLA_NO_RENDERING = True
SCRIPT_ALLOW_EXISTING_CHECKPOINTS = False
SCRIPT_TIMESTAMPED_OUTPUT_DIRS = True

SCRIPT_SCENARIO_BANK = _REPO_ROOT / "research/offline_critic_pretrain/assets/shared_ppo_v1/town03_route_bank_v1.json"
SCRIPT_DYNAMICS_MANIFEST = _REPO_ROOT / "artifacts/shared_ppo_v1/dynamics/vehicle_dynamics_manifest_v3.json"
SCRIPT_SPLIT_MANIFEST = _REPO_ROOT / "artifacts/shared_ppo_v1/vehicle_split_8_2_4_v1.json"
SCRIPT_PILOT_OUTPUT_DIR = (
    _REPO_ROOT / "artifacts/shared_ppo_v1/shared_ppo_pilot_seed1_rewardlog"
)
SCRIPT_FORMAL_OUTPUT_DIR = _REPO_ROOT / "artifacts/shared_ppo_v1/shared_ppo_formal_v2_seed1"
SCRIPT_NO_DYNAMICS_PILOT_OUTPUT_DIR = (
    _REPO_ROOT / "artifacts/shared_ppo_v1/shared_ppo_no_dynamics_pilot_seed1"
)
SCRIPT_NO_DYNAMICS_FORMAL_OUTPUT_DIR = (
    _REPO_ROOT / "artifacts/shared_ppo_v1/shared_ppo_no_dynamics_formal_v2_seed1"
)

SCRIPT_AUTO_LAUNCH_CARLA = True
SCRIPT_CARLA_SERVER_PATH: str | None = None
SCRIPT_HOST = "127.0.0.1"
SCRIPT_PREFERRED_PORT = 0
SCRIPT_CARLA_READY_TIMEOUT_SECONDS = 180.0
SCRIPT_MAP_READY_TIMEOUT_SECONDS = 240.0
SCRIPT_RENDER_OFFSCREEN = False


def _run_timestamp() -> str:
    """Return a filename-safe local launch timestamp."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _cli_value(argv: list[str], flag: str) -> str:
    if flag not in argv:
        raise ValueError("missing required generated argument {0}".format(flag))
    index = argv.index(flag)
    if index + 1 >= len(argv):
        raise ValueError("missing value after {0}".format(flag))
    return str(argv[index + 1])


def _validate_inputs() -> None:
    for label, path in (
        ("route bank", SCRIPT_SCENARIO_BANK),
        ("dynamics manifest", SCRIPT_DYNAMICS_MANIFEST),
        ("vehicle split", SCRIPT_SPLIT_MANIFEST),
    ):
        if not Path(path).is_file():
            raise FileNotFoundError("Shared PPO {0} does not exist: {1}".format(label, path))


def build_right_click_argv(argv: list[str]) -> tuple[list[str], Path | None]:
    if len(argv) != 1:
        return list(argv), None
    mode = str(SCRIPT_MODE).strip().lower()
    if mode not in {"pilot", "formal"}:
        raise ValueError("SCRIPT_MODE must be 'pilot' or 'formal'")
    variant = str(SCRIPT_VARIANT).strip().lower()
    if variant not in {"conditioned", "no_dynamics"}:
        raise ValueError(
            "SCRIPT_VARIANT must be 'conditioned' or 'no_dynamics'"
        )
    _validate_inputs()
    output_dirs = {
        ("conditioned", "pilot"): Path(SCRIPT_PILOT_OUTPUT_DIR),
        ("conditioned", "formal"): Path(SCRIPT_FORMAL_OUTPUT_DIR),
        ("no_dynamics", "pilot"): Path(
            SCRIPT_NO_DYNAMICS_PILOT_OUTPUT_DIR
        ),
        ("no_dynamics", "formal"): Path(
            SCRIPT_NO_DYNAMICS_FORMAL_OUTPUT_DIR
        ),
    }
    output_base = output_dirs[(variant, mode)]
    output_dir = (
        Path(str(output_base) + "_" + _run_timestamp())
        if SCRIPT_TIMESTAMPED_OUTPUT_DIRS
        else output_base
    )
    if not SCRIPT_ALLOW_EXISTING_CHECKPOINTS and output_dir.exists():
        existing = list(output_dir.glob("shared_ppo_step_*.pt"))
        if (output_dir / "shared_ppo_manifest.json").exists() or existing:
            raise FileExistsError(
                "Refusing to overwrite an existing shared-PPO run in {0}. "
                "Change the output directory or set SCRIPT_ALLOW_EXISTING_CHECKPOINTS=True."
                .format(output_dir)
            )
    resolved = [
        str(argv[0]),
        "--scenario-bank", str(SCRIPT_SCENARIO_BANK),
        "--vehicle-split-manifest", str(SCRIPT_SPLIT_MANIFEST),
        "--vehicle-dynamics-manifest", str(SCRIPT_DYNAMICS_MANIFEST),
        "--output-dir", str(output_dir),
        "--seed", str(int(SCRIPT_SEED)),
        "--device", str(SCRIPT_DEVICE),
    ]
    if mode == "pilot":
        resolved.append("--pilot")
    if variant == "no_dynamics":
        resolved.append("--no-dynamics-conditioning")
    if SCRIPT_CARLA_NO_RENDERING:
        resolved.append("--carla-no-rendering")
    return resolved, output_dir


if __name__ == "__main__":
    from research.offline_critic_pretrain.train_shared_waypoint_ppo import parse_args, train

    original_argv = list(sys.argv)
    resolved_argv, output_dir = build_right_click_argv(original_argv)
    managed_server = None
    try:
        if len(original_argv) == 1 and SCRIPT_AUTO_LAUNCH_CARLA:
            managed_server, resolved_argv = launch_or_reuse_carla(
                resolved_argv,
                repo_root=_REPO_ROOT,
                log_dir=Path(output_dir) / "logs",
                explicit_server_path=SCRIPT_CARLA_SERVER_PATH,
                host=SCRIPT_HOST,
                preferred_port=SCRIPT_PREFERRED_PORT,
                reuse_preferred_server=False,
                ready_timeout_s=SCRIPT_CARLA_READY_TIMEOUT_SECONDS,
                render_offscreen=SCRIPT_RENDER_OFFSCREEN,
                quality_level=None,
                startup_map=None,
            )
            sys.argv[:] = resolved_argv
            import carla

            connect_town03_world(
                carla,
                host=_cli_value(resolved_argv, "--host"),
                port=int(_cli_value(resolved_argv, "--port")),
                rpc_timeout_s=60.0,
                map_ready_timeout_s=SCRIPT_MAP_READY_TIMEOUT_SECONDS,
            )
            print(
                "Right-click shared PPO mode={0}, variant={1}, seed={2}, "
                "device={3}, output={4}".format(
                    SCRIPT_MODE,
                    SCRIPT_VARIANT,
                    SCRIPT_SEED,
                    SCRIPT_DEVICE,
                    output_dir,
                )
            )
        else:
            sys.argv[:] = resolved_argv
        train(parse_args())
    finally:
        if managed_server is not None:
            managed_server.close()
