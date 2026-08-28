from __future__ import annotations

import json
import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cleanrl_mappo.cli.calibrate_route_score_thresholds import *  # noqa: F401,F403
from cleanrl_mappo.cli.calibrate_route_score_thresholds import main
from cleanrl_mappo.core.config import normalize_image_encoder_variant, normalize_npc_reward_version
from cleanrl_mappo.core.vehicle_dynamics import normalize_vehicle_dynamics_source
from cleanrl_mappo.scene_presets import ScenePreset, resolve_scene_preset


LOGS_ROOT = _REPO_ROOT / "logs" / "cleanrl_mappo"

SCRIPT_SCENE_KEY = "roundabout2npc"
SCRIPT_CHECKPOINT_PATH: str | None = (
    "/home/simplexity/zxr/mappo/logs/cleanrl_mappo/"
    "roundabout2npc_routeaware_pilot_geomfix_calibdyn_200k/checkpoints/latest.pt"
)
SCRIPT_NPC_REWARD_VERSION: str | None = None
SCRIPT_IMAGE_ENCODER_VARIANT: str | None = "resnet18_frozen"
SCRIPT_FRAMESTACK: int | None = 3
SCRIPT_VEHICLE_DYNAMICS_SOURCE: str | None = "carla_calibrated"
SCRIPT_VEHICLE_DYNAMICS_MANIFEST: str | None = (
    "/home/simplexity/zxr/mappo/logs/vehicle_dynamics/"
    "town03_default_calibration/calibrated_vehicle_dynamics.json"
)
CALIBRATION_SCRIPT_PROFILES = {
    "quick_calibration": {
        "episodes": 10,
        "device": "cpu",
        "quantile": 0.10,
        "greedy": True,
        "output_path": None,
    },
    "stable_calibration": {
        "episodes": 20,
        "device": "cpu",
        "quantile": 0.10,
        "greedy": True,
        "output_path": None,
    },
}
SCRIPT_CALIBRATION_PROFILE_KEY = "stable_calibration"
SCRIPT_CALIBRATION_OVERRIDES = {}
SCRIPT_EXTRA_ARGS: list[str] = []


def resolve_script_scene(scene_key: str) -> ScenePreset:
    return resolve_scene_preset(scene_key)


def resolve_calibration_profile(profile_key: str) -> dict[str, object]:
    profile = CALIBRATION_SCRIPT_PROFILES.get(profile_key)
    if profile is None:
        raise ValueError(
            "Unknown SCRIPT_CALIBRATION_PROFILE_KEY={!r}. Available profiles: {}".format(
                profile_key,
                ", ".join(sorted(CALIBRATION_SCRIPT_PROFILES)),
            )
        )
    return dict(profile)


def _load_run_env_id(run_dir: Path) -> str | None:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return None
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    env_id = payload.get("env_id")
    return env_id if isinstance(env_id, str) else None


def resolve_latest_scene_checkpoint(scene: ScenePreset) -> Path:
    candidates = []
    if not LOGS_ROOT.exists():
        raise FileNotFoundError("Logs root not found: {0}".format(LOGS_ROOT))
    for checkpoint in LOGS_ROOT.rglob("checkpoints/latest.pt"):
        try:
            stat = checkpoint.stat()
        except OSError:
            continue
        if stat.st_size <= 0:
            continue
        run_dir = checkpoint.parent.parent
        env_id = _load_run_env_id(run_dir)
        name_matches = run_dir.name.startswith(scene.key + "_")
        env_matches = env_id == scene.env_id
        if not (name_matches or env_matches):
            continue
        candidates.append((1 if name_matches else 0, stat.st_mtime, checkpoint))
    if not candidates:
        raise FileNotFoundError(
            "No latest.pt matching scene {0} ({1}) found under {2}".format(
                scene.label,
                scene.env_id,
                LOGS_ROOT,
            )
        )
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def build_script_argv(argv: list[str]) -> list[str]:
    if len(argv) > 1:
        return list(argv)

    scene = resolve_script_scene(SCRIPT_SCENE_KEY)
    checkpoint_path = SCRIPT_CHECKPOINT_PATH or str(resolve_latest_scene_checkpoint(scene))
    overrides = resolve_calibration_profile(SCRIPT_CALIBRATION_PROFILE_KEY)
    overrides.update(SCRIPT_CALIBRATION_OVERRIDES)
    cli_args = [argv[0], checkpoint_path]
    if SCRIPT_NPC_REWARD_VERSION is not None:
        cli_args.extend(["--npc-reward-version", normalize_npc_reward_version(SCRIPT_NPC_REWARD_VERSION)])
    if SCRIPT_IMAGE_ENCODER_VARIANT is not None:
        cli_args.extend(["--image-encoder-variant", normalize_image_encoder_variant(SCRIPT_IMAGE_ENCODER_VARIANT)])
    if SCRIPT_FRAMESTACK is not None:
        cli_args.extend(["--frame-stack", str(int(SCRIPT_FRAMESTACK))])
    if SCRIPT_VEHICLE_DYNAMICS_SOURCE is not None:
        cli_args.extend(["--vehicle-dynamics-source", normalize_vehicle_dynamics_source(SCRIPT_VEHICLE_DYNAMICS_SOURCE)])
    if SCRIPT_VEHICLE_DYNAMICS_MANIFEST is not None:
        cli_args.extend(["--vehicle-dynamics-manifest", str(SCRIPT_VEHICLE_DYNAMICS_MANIFEST)])
    for key, value in overrides.items():
        if value is None:
            continue
        if isinstance(value, bool):
            if key == "greedy":
                cli_args.append("--greedy" if value else "--stochastic")
            elif value:
                cli_args.append("--{0}".format(key.replace("_", "-")))
            continue
        cli_args.extend(["--{0}".format(key.replace("_", "-")), str(value)])
    cli_args.extend(SCRIPT_EXTRA_ARGS)
    return cli_args


def apply_script_defaults(argv: list[str] | None = None) -> list[str]:
    current_argv = list(sys.argv if argv is None else argv)
    resolved_argv = build_script_argv(current_argv)
    if argv is None:
        sys.argv[:] = resolved_argv
    return resolved_argv


if __name__ == '__main__':
    original_argv = list(sys.argv)
    resolved_argv = apply_script_defaults()
    if len(original_argv) == 1:
        scene = resolve_script_scene(SCRIPT_SCENE_KEY)
        print("Right-click calibration profile:", SCRIPT_CALIBRATION_PROFILE_KEY)
        print(
            "Right-click calibration mode: scene={0} env_id={1} reward_version={2} image_encoder_variant={3} frame_stack={4}".format(
                scene.label,
                scene.env_id,
                "checkpoint-default"
                if SCRIPT_NPC_REWARD_VERSION is None
                else normalize_npc_reward_version(SCRIPT_NPC_REWARD_VERSION),
                "checkpoint-default"
                if SCRIPT_IMAGE_ENCODER_VARIANT is None
                else normalize_image_encoder_variant(SCRIPT_IMAGE_ENCODER_VARIANT),
                "checkpoint-default" if SCRIPT_FRAMESTACK is None else int(SCRIPT_FRAMESTACK),
            )
        )
        print("Resolved argv:", " ".join(resolved_argv))
    main()
