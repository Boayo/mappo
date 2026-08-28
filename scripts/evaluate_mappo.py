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

from cleanrl_mappo.cli.evaluate import *  # noqa: F401,F403
from cleanrl_mappo.cli.evaluate import main
from cleanrl_mappo.core.config import normalize_image_encoder_variant, normalize_npc_reward_version
from cleanrl_mappo.core.vehicle_dynamics import normalize_vehicle_dynamics_source
from cleanrl_mappo.scene_presets import SCENE_PRESETS, ScenePreset, resolve_scene_preset


LOGS_ROOT = _REPO_ROOT / "logs" / "cleanrl_mappo"

# Right-click / Run File mode:
# 1. Change SCRIPT_SCENE_KEY to the scene you want.
# 2. If needed, set SCRIPT_CHECKPOINT_PATH to a specific checkpoint.
# 3. Pick a SCRIPT_EVAL_PROFILE_KEY.
# 4. Otherwise the latest checkpoint matching the selected scene is used.
# 5. Run this file directly from the IDE with no extra CLI args.
#
# Supported keys live in cleanrl_mappo/scene_presets.py.
# When you do pass CLI args explicitly, the original evaluation interface stays unchanged.
SCRIPT_SCENE_KEY = "tjunction2npc"
SCRIPT_CHECKPOINT_PATH: str | None = "/home/ubuntu22/AMACollision/logs/cleanrl_mappo/tjunction2npc_mappo_20260331_191540/checkpoints/mappo_step_159360.pt"
SCRIPT_NPC_REWARD_VERSION: str | None = None
SCRIPT_IMAGE_ENCODER_VARIANT: str | None = None
SCRIPT_FRAMESTACK: int | None = None
SCRIPT_VEHICLE_DYNAMICS_SOURCE: str | None = None
SCRIPT_VEHICLE_DYNAMICS_MANIFEST: str | None = None
EVAL_SCRIPT_PROFILES = {
    # Recommended first pass while validating a newly trained baseline.
    "baseline_verify": {
        "episodes": 10,
        "output_dir": None,
        "device": "cpu",
        "greedy": True,
    },
    # Recommended report setting for paper tables / summaries.
    "paper_report": {
        "episodes": 20,
        "output_dir": None,
        "device": "cpu",
        "greedy": True,
    },
    # Quick sanity check before a longer evaluation.
    "quick_check": {
        "episodes": 5,
        "output_dir": None,
        "device": "cpu",
        "greedy": True,
    },
}
SCRIPT_EVAL_PROFILE_KEY = "baseline_verify"
SCRIPT_EVAL_OVERRIDES = {
    # Put only per-run overrides here when needed.
}
SCRIPT_EXTRA_ARGS: list[str] = []


def resolve_script_scene(scene_key: str) -> ScenePreset:
    return resolve_scene_preset(scene_key)


def resolve_eval_profile(profile_key: str) -> dict[str, object]:
    profile = EVAL_SCRIPT_PROFILES.get(profile_key)
    if profile is None:
        raise ValueError(
            "Unknown SCRIPT_EVAL_PROFILE_KEY={!r}. Available profiles: {}".format(
                profile_key,
                ", ".join(sorted(EVAL_SCRIPT_PROFILES)),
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
    overrides = resolve_eval_profile(SCRIPT_EVAL_PROFILE_KEY)
    overrides.update(SCRIPT_EVAL_OVERRIDES)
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
                if value:
                    cli_args.append("--greedy")
                else:
                    cli_args.append("--stochastic")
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
        print("Right-click eval profile:", SCRIPT_EVAL_PROFILE_KEY)
        print(
            "Right-click eval mode: scene={0} env_id={1} reward_version={2} image_encoder_variant={3} frame_stack={4}".format(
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
