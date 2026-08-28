from __future__ import annotations

from datetime import datetime
import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cleanrl_mappo.cli.train import *  # noqa: F401,F403
from cleanrl_mappo.cli.train import main
from cleanrl_mappo.core.config import normalize_image_encoder_variant, normalize_npc_reward_version
from cleanrl_mappo.core.vehicle_dynamics import normalize_vehicle_dynamics_source
from cleanrl_mappo.scene_presets import SCENE_PRESETS, ScenePreset, resolve_scene_preset

# Right-click / Run File mode:
# 1. Change SCRIPT_SCENE_KEY to the scene you want.
# 2. Pick a SCRIPT_TRAIN_PROFILE_KEY.
# 3. Optionally tweak SCRIPT_TRAIN_OVERRIDES below.
# 4. Run this file directly from the IDE with no extra CLI args.
#
# Supported keys live in cleanrl_mappo/scene_presets.py.
# When you do pass CLI args explicitly, the original training interface stays unchanged.
SCRIPT_SCENE_KEY = "intersection2npc"
TRAIN_SCRIPT_PROFILES = {
    # Recommended first pass after architecture changes.
    "baseline_verify": {
        "total_timesteps": 200_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 1e-4,
        "final_learning_rate": 2e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 128,
        "ent_coef": 0.01,
        "final_ent_coef": 0.005,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.25,
        "train_reward_scale": 1.0,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    # Closest right-click profile to the strong 2026-03-31 legacy run.
    # Reward version is controlled separately via SCRIPT_NPC_REWARD_VERSION.
    # This profile now prefers GPU and will fall back to CPU if CUDA is unavailable.
    "legacy_mar31": {
        "total_timesteps": 300_000,
        "rollout_length": 128,
        "num_envs": 1,
        "learning_rate": 3e-4,
        "final_learning_rate": 3e-4,
        "lr_schedule": "constant",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "ent_coef": 0.01,
        "final_ent_coef": 0.01,
        "ent_schedule": "constant",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.5,
        "train_reward_scale": 1.0,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 200,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "base_target_speed": 8.0,
        "low_speed_threshold": 1.0,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    # Recommended single-scene run before launching multi-scene sweeps.
    "baseline_formal": {
        "total_timesteps": 1_000_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 1e-4,
        "final_learning_rate": 2e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 128,
        "ent_coef": 0.01,
        "final_ent_coef": 0.005,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.25,
        "train_reward_scale": 1.0,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    # Stabilized continuous-action profile: single-env long rollout + PopArt critic.
    "continuous_popart_stable": {
        "total_timesteps": 2_000_000,
        "rollout_length": 512,
        "num_envs": 1,
        "learning_rate": 5e-5,
        "final_learning_rate": 1e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "update_epochs": 4,
        "ent_coef": 0.003,
        "final_ent_coef": 0.001,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.1,
        "clip_vloss": False,
        "train_reward_scale": 1.0,
        "train_reward_clip": None,
        "popart_enabled": True,
        "popart_beta": 0.999,
        "popart_eps": 1e-5,
        "actor_init_logstd": -0.5,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 512,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "carlacola_base_target_speed": 8.0,
        "tesla_base_target_speed": 4.0,
        "low_speed_threshold": 2.0,
        "router_resample": False,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
    # Short smoke test when you only want to check plumbing.
    "smoke_fast": {
        "total_timesteps": 2_000,
        "rollout_length": 128,
        "num_envs": 1,
        "learning_rate": 1e-4,
        "final_learning_rate": 2e-5,
        "lr_schedule": "hold_then_cosine",
        "lr_hold_ratio": 0.3,
        "minibatch_size": 64,
        "ent_coef": 0.01,
        "final_ent_coef": 0.005,
        "ent_schedule": "hold_then_cosine",
        "ent_hold_ratio": 0.3,
        "vf_coef": 0.25,
        "train_reward_scale": 1.0,
        "seed": 1,
        "cuda": True,
        "max_episode_steps": 256,
        "num_candidates": 5,
        "candidate_horizon": 24,
        "log_dir": "logs/cleanrl_mappo",
        "checkpoint_dir": "checkpoints/cleanrl_mappo",
        "resume": None,
        "run_name": None,
    },
}
SCRIPT_TRAIN_PROFILE_KEY = "continuous_popart_stable"
SCRIPT_NPC_REWARD_VERSION = "advrs_hybrid_localff"
SCRIPT_IMAGE_ENCODER_VARIANT = "resnet18_frozen"
SCRIPT_FRAMESTACK = 3
SCRIPT_VEHICLE_DYNAMICS_SOURCE: str | None = None
SCRIPT_VEHICLE_DYNAMICS_MANIFEST: str | None = None
SCRIPT_TRAIN_OVERRIDES = {}
SCRIPT_EXTRA_ARGS: list[str] = []


def resolve_script_scene(scene_key: str) -> ScenePreset:
    return resolve_scene_preset(scene_key)


def resolve_train_profile(profile_key: str) -> dict[str, object]:
    profile = TRAIN_SCRIPT_PROFILES.get(profile_key)
    if profile is None:
        raise ValueError(
            "Unknown SCRIPT_TRAIN_PROFILE_KEY={!r}. Available profiles: {}".format(
                profile_key,
                ", ".join(sorted(TRAIN_SCRIPT_PROFILES)),
            )
        )
    return dict(profile)


def _script_resume_requested(overrides: dict[str, object]) -> bool:
    if overrides.get("resume"):
        return True
    return "--resume" in SCRIPT_EXTRA_ARGS


def build_script_argv(argv: list[str]) -> list[str]:
    if len(argv) > 1:
        return list(argv)

    preset = resolve_script_scene(SCRIPT_SCENE_KEY)
    overrides = resolve_train_profile(SCRIPT_TRAIN_PROFILE_KEY)
    overrides.update(SCRIPT_TRAIN_OVERRIDES)
    reward_version = normalize_npc_reward_version(SCRIPT_NPC_REWARD_VERSION)
    image_encoder_variant = normalize_image_encoder_variant(SCRIPT_IMAGE_ENCODER_VARIANT)
    overrides["npc_reward_version"] = reward_version
    overrides["image_encoder_variant"] = image_encoder_variant
    if SCRIPT_VEHICLE_DYNAMICS_SOURCE is not None:
        overrides["vehicle_dynamics_source"] = normalize_vehicle_dynamics_source(SCRIPT_VEHICLE_DYNAMICS_SOURCE)
    if SCRIPT_VEHICLE_DYNAMICS_MANIFEST is not None:
        overrides["vehicle_dynamics_manifest"] = str(SCRIPT_VEHICLE_DYNAMICS_MANIFEST)
    if SCRIPT_FRAMESTACK is not None:
        overrides["frame_stack"] = int(SCRIPT_FRAMESTACK)
    run_name = overrides.pop("run_name", None)
    resume_requested = _script_resume_requested(overrides)
    if not run_name and not resume_requested:
        run_name = "{0}_{1}_mappo_{2}".format(
            preset.key,
            f"{reward_version}_{image_encoder_variant}_fs{int(SCRIPT_FRAMESTACK)}",
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        )

    cli_args = [
        argv[0],
        "--env-id",
        preset.env_id,
    ]
    if run_name:
        cli_args.extend(["--run-name", str(run_name)])
    bool_flag_overrides = {
        "clip_vloss": ("--clip-vloss", "--no-clip-vloss"),
        "popart_enabled": ("--popart-enabled", "--no-popart-enabled"),
        "router_resample": ("--router-resample", "--no-router-resample"),
    }
    for key, value in overrides.items():
        if value is None:
            continue
        flag = "--{0}".format(key.replace("_", "-"))
        if isinstance(value, bool):
            positive_flag, negative_flag = bool_flag_overrides.get(key, (flag, None))
            if value:
                cli_args.append(positive_flag)
            elif negative_flag is not None:
                cli_args.append(negative_flag)
            continue
        cli_args.extend([flag, str(value)])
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
        preset = resolve_script_scene(SCRIPT_SCENE_KEY)
        print("Right-click train profile:", SCRIPT_TRAIN_PROFILE_KEY)
        print(
            "Right-click run mode: scene={0} env_id={1} reward_version={2} image_encoder_variant={3} frame_stack={4}".format(
                preset.label,
                preset.env_id,
                normalize_npc_reward_version(SCRIPT_NPC_REWARD_VERSION),
                normalize_image_encoder_variant(SCRIPT_IMAGE_ENCODER_VARIANT),
                int(SCRIPT_FRAMESTACK),
            )
        )
        print("Resolved argv:", " ".join(resolved_argv))
    main()
