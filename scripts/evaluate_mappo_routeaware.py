from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cleanrl_mappo.cli.evaluate_routeaware import *  # noqa: F401,F403
from cleanrl_mappo.cli.evaluate_routeaware import main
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
SCRIPT_SCENE_KEY = "roundabout2npc"
# Set this to the exact checkpoint that you want to evaluate.  To compare an
# earlier checkpoint with latest.pt, only change this value and run this file.
SCRIPT_CHECKPOINT_PATH: str | None = None
SCRIPT_BASELINE_CONFIG_PATH = _REPO_ROOT / "configs/evaluation/roundabout_os_rs.json"
SCRIPT_NPC_REWARD_VERSION: str | None = None
SCRIPT_IMAGE_ENCODER_VARIANT: str | None = None
SCRIPT_FRAMESTACK: int | None = None
SCRIPT_ROUTE_SCORE_THRESHOLD_MANIFEST: str | None = None
SCRIPT_VEHICLE_DYNAMICS_SOURCE: str | None = None
SCRIPT_VEHICLE_DYNAMICS_MANIFEST: str | None = (
    "/home/simplexity/zxr/mappo/mappo/logs/vehicle_dynamics/"
    "town03_default_calibration/calibrated_vehicle_dynamics.json"
)
# Evaluation-only vehicle replacement.  Unlisted controlled agents keep the
# blueprint declared by the selected scenario.  Change only this mapping for
# future vehicle-generalization evaluations.
SCRIPT_EVALUATION_VEHICLE_BLUEPRINTS: dict[str, str] = {}
SCRIPT_EVALUATION_VEHICLE_DYNAMICS_MANIFEST: str | None = (
    "/home/simplexity/zxr/mappo/mappo/artifacts/shared_ppo_v1/dynamics/"
    "vehicle_dynamics_manifest_v3.json"
)
SCRIPT_EVALUATION_VEHICLE_DYNAMICS_SOURCE = "carla_calibrated"
# Reusable causal-diagnostic conditions. Change SCRIPT_DIAGNOSTIC_CONDITION_KEY
# to compare launch compensation and dynamics-manifest variants.
SCRIPT_DIAGNOSTIC_CONDITIONS: dict[str, dict[str, object]] = {
    "seen_old_raw": {
        "blueprints": {
            "car2": "vehicle.carlamotors.carlacola",
            "car3": "vehicle.tesla.model3",
        },
        "manifest": "/home/simplexity/zxr/mappo/mappo/logs/vehicle_dynamics/"
        "town03_default_calibration/calibrated_vehicle_dynamics.json",
        "launch_compensation": False,
    },
    "seen_v3_raw": {
        "blueprints": {
            "car2": "vehicle.carlamotors.carlacola",
            "car3": "vehicle.tesla.model3",
        },
        "manifest": "/home/simplexity/zxr/mappo/mappo/artifacts/shared_ppo_v1/dynamics/"
        "vehicle_dynamics_manifest_v3.json",
        "launch_compensation": False,
    },
    "seen_v3_launch": {
        "blueprints": {
            "car2": "vehicle.carlamotors.carlacola",
            "car3": "vehicle.tesla.model3",
        },
        "manifest": "/home/simplexity/zxr/mappo/mappo/artifacts/shared_ppo_v1/dynamics/"
        "vehicle_dynamics_manifest_v3.json",
        "launch_compensation": True,
    },
    "unseen_v3_launch": {
        "blueprints": {
            "car2": "vehicle.volkswagen.t2",
            "car3": "vehicle.citroen.c3",
        },
        "manifest": "/home/simplexity/zxr/mappo/mappo/artifacts/shared_ppo_v1/dynamics/"
        "vehicle_dynamics_manifest_v3.json",
        "launch_compensation": True,
    },
    "unseen_v3_role_capped": {
        "blueprints": {
            "car2": "vehicle.volkswagen.t2",
            "car3": "vehicle.citroen.c3",
        },
        "manifest": "/home/simplexity/zxr/mappo/mappo/artifacts/shared_ppo_v1/dynamics/"
        "vehicle_dynamics_manifest_v3.json",
        "launch_compensation": True,
        "accel_cap_mps2": 2.5,
    },
    "unseen_v3_role_uncapped": {
        "blueprints": {
            "car2": "vehicle.volkswagen.t2",
            "car3": "vehicle.citroen.c3",
        },
        "manifest": "/home/simplexity/zxr/mappo/mappo/artifacts/shared_ppo_v1/dynamics/"
        "vehicle_dynamics_manifest_v3.json",
        "launch_compensation": True,
        "accel_cap_mps2": None,
    },
}
SCRIPT_DIAGNOSTIC_CONDITION_KEY: str | None = None
EVAL_SCRIPT_PROFILES = {
    # Use this first to compare candidate checkpoints.  It preserves the
    # training episode boundary (a collision does not terminate the episode).
    "checkpoint_compare": {
        "episodes": 500,
        "output_dir": None,
        "device": "cuda",
        "greedy": False,
        "terminate_on_collision_to_ego": False,
        "eval_start_jitter_enabled": True,
        "eval_start_jitter_longitudinal_m": 5.0,
        "eval_start_jitter_lateral_m": 0.4,
        "eval_start_jitter_yaw_deg": 5.0,
        "eval_start_jitter_seed": 1,
    },
    # Recommended first pass while validating a newly trained baseline.
    # Matches the original AMACollision inference scripts, which sample actions.
    "baseline_verify": {
        "episodes": 10,
        "output_dir": None,
        "device": "cpu",
        "greedy": False,
        "terminate_on_collision_to_ego": False,
    },
    # Recommended report setting for paper tables / summaries.
    "paper_report": {
        "episodes": 500,
        "output_dir": None,
        "device": "cuda",
        "greedy": False,
        "terminate_on_collision_to_ego": True,
        "eval_start_jitter_enabled": True,
        "eval_start_jitter_longitudinal_m": 5.0,
        "eval_start_jitter_lateral_m": 0.4,
        "eval_start_jitter_yaw_deg": 5.0,
        "eval_start_jitter_seed": 1,
    },
    # OS/RS use AMACollision evaluation's five Ego BehaviorAgent speed caps;
    # spawn velocity is unchanged. 100 episodes per speed, 200-step horizon.
    "os_rs_comparison": {
        "episodes": 100,
        "output_dir": None,
        "device": "cuda",
        "greedy": False,
        "terminate_on_collision_to_ego": True,
        "eval_start_jitter_enabled": True,
        "eval_start_jitter_longitudinal_m": 5.0,
        "eval_start_jitter_lateral_m": 0.4,
        "eval_start_jitter_yaw_deg": 5.0,
        "eval_start_jitter_seed": 1,
        "evaluation_max_episode_steps": 200,
    },
    # Quick sanity check before a longer evaluation.
    "quick_check": {
        "episodes": 5,
        "output_dir": None,
        "device": "cpu",
        "greedy": False,
        "terminate_on_collision_to_ego": False,
    },
    # Short CUDA run used to separate policy speed output from CARLA execution.
    "speed_diagnostic": {
        "episodes": 10,
        "output_dir": None,
        "device": "cuda",
        "greedy": False,
        "terminate_on_collision_to_ego": False,
        "eval_start_jitter_enabled": False,
    },
}
SCRIPT_EVAL_PROFILE_KEY = "os_rs_comparison"
SCRIPT_EVALUATION_POLICY = "optimal_strategy"
SCRIPT_RANDOM_STRATEGY_SEED = 1
SCRIPT_EGO_TARGET_SPEEDS_MPS = (4.0, 5.0, 6.0, 7.0, 8.0)
# Match the formal training launcher's process-level CARLA safety net.
# Set to 0 to disable automatic evaluation recovery.
SCRIPT_MAX_AUTO_RESTARTS = 5
SCRIPT_EVAL_OVERRIDES = {
    # Formal evaluation executes the candidate selected by the real Router.
    "force_eval_center_candidate": False,
    # Let the launcher create a checkpoint/profile-specific output directory.
    "output_dir": None,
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


def resolve_script_diagnostic_condition() -> dict[str, object] | None:
    """Resolve the configured diagnostic condition without silent fallback."""
    requested_key = SCRIPT_DIAGNOSTIC_CONDITION_KEY
    if not requested_key:
        return None
    try:
        return SCRIPT_DIAGNOSTIC_CONDITIONS[requested_key]
    except KeyError as exc:
        available_keys = ", ".join(sorted(SCRIPT_DIAGNOSTIC_CONDITIONS))
        raise ValueError(
            "Unknown diagnostic condition requested key {!r}; available "
            "diagnostic keys: {}".format(requested_key, available_keys)
        ) from exc


def _default_script_output_dir(
    checkpoint_path: str,
    scene_key: str,
    profile_key: str,
    evaluation_vehicle_blueprints: dict[str, str] | None = None,
    evaluation_policy: str = "mappo",
    evaluation_max_episode_steps: int | None = None,
) -> Path:
    checkpoint = Path(checkpoint_path).expanduser()
    if profile_key == "os_rs_comparison":
        max_steps = int(evaluation_max_episode_steps or 100)
        policy_root = (
            checkpoint.parent.parent
            / "evaluation"
            / scene_key
            / "comparison_{}step".format(max_steps)
            / str(evaluation_policy)
        )
        if evaluation_policy == "random_strategy":
            return policy_root / RANDOM_STRATEGY_IMPLEMENTATION_VERSION / "ego_target_speed_sweep"
        return policy_root / OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION / "ego_target_speed_sweep"
    condition_suffix = evaluation_vehicle_condition_slug(
        evaluation_vehicle_blueprints or {}
    )
    output_name = "{0}_{1}".format(checkpoint.stem, profile_key)
    if condition_suffix:
        output_name = "{0}_{1}".format(output_name, condition_suffix)
    return (
        checkpoint.parent.parent
        / "evaluation"
        / scene_key
        / output_name
    )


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
    evaluation_policy = normalize_evaluation_policy(SCRIPT_EVALUATION_POLICY)
    baseline_mode = evaluation_policy in {"optimal_strategy", "random_strategy"}
    checkpoint_path = (
        str(SCRIPT_BASELINE_CONFIG_PATH) if baseline_mode
        else SCRIPT_CHECKPOINT_PATH or str(resolve_latest_scene_checkpoint(scene))
    )
    if baseline_mode:
        saved = json.loads(Path(checkpoint_path).read_text(encoding="utf-8-sig"))
        if saved.get("env_id") != scene.env_id:
            raise ValueError("Baseline config scene does not match SCRIPT_SCENE_KEY")
    overrides = resolve_eval_profile(SCRIPT_EVAL_PROFILE_KEY)
    overrides.update(SCRIPT_EVAL_OVERRIDES)
    if baseline_mode and overrides.get("output_dir") is None:
        version = (RANDOM_STRATEGY_IMPLEMENTATION_VERSION if evaluation_policy == "random_strategy"
                   else OPTIMAL_STRATEGY_IMPLEMENTATION_VERSION)
        overrides["output_dir"] = str(
            LOGS_ROOT.parent / "baseline_evaluation" / scene.key
            / evaluation_policy / version / "ego_target_speed_sweep"
        )
    diagnostic_condition = resolve_script_diagnostic_condition()
    evaluation_blueprints = dict(SCRIPT_EVALUATION_VEHICLE_BLUEPRINTS)
    evaluation_manifest = SCRIPT_EVALUATION_VEHICLE_DYNAMICS_MANIFEST
    launch_compensation = None
    accel_cap_mps2 = None
    accel_cap_configured = False
    if diagnostic_condition is not None:
        evaluation_blueprints = dict(
            diagnostic_condition.get("blueprints", evaluation_blueprints)
        )
        evaluation_manifest = diagnostic_condition.get(
            "manifest", evaluation_manifest
        )
        launch_compensation = diagnostic_condition.get("launch_compensation")
        if "accel_cap_mps2" in diagnostic_condition:
            accel_cap_configured = True
            accel_cap_mps2 = diagnostic_condition.get("accel_cap_mps2")
    if overrides.get("output_dir") is None:
        output_profile_key = SCRIPT_EVAL_PROFILE_KEY
        if diagnostic_condition is not None:
            output_profile_key = "{0}_{1}".format(
                SCRIPT_EVAL_PROFILE_KEY,
                SCRIPT_DIAGNOSTIC_CONDITION_KEY,
            )
        overrides["output_dir"] = str(
            _default_script_output_dir(
                checkpoint_path,
                scene.key,
                output_profile_key,
                evaluation_blueprints,
                evaluation_policy,
                int(overrides.get("evaluation_max_episode_steps", 100)),
            )
        )
    cli_args = ([argv[0], "--baseline-config", checkpoint_path] if baseline_mode
                else [argv[0], checkpoint_path])
    cli_args.extend(["--evaluation-policy", evaluation_policy])
    cli_args.extend(
        ["--random-strategy-seed", str(int(SCRIPT_RANDOM_STRATEGY_SEED))]
    )
    if SCRIPT_NPC_REWARD_VERSION is not None:
        cli_args.extend(["--npc-reward-version", normalize_npc_reward_version(SCRIPT_NPC_REWARD_VERSION)])
    if SCRIPT_IMAGE_ENCODER_VARIANT is not None:
        cli_args.extend(["--image-encoder-variant", normalize_image_encoder_variant(SCRIPT_IMAGE_ENCODER_VARIANT)])
    if SCRIPT_FRAMESTACK is not None:
        cli_args.extend(["--frame-stack", str(int(SCRIPT_FRAMESTACK))])
    if SCRIPT_ROUTE_SCORE_THRESHOLD_MANIFEST is not None:
        cli_args.extend(["--route-score-threshold-manifest", str(SCRIPT_ROUTE_SCORE_THRESHOLD_MANIFEST)])
    effective_vehicle_dynamics_source = (
        SCRIPT_EVALUATION_VEHICLE_DYNAMICS_SOURCE
        if evaluation_blueprints
        else SCRIPT_VEHICLE_DYNAMICS_SOURCE
    )
    if effective_vehicle_dynamics_source is not None:
        cli_args.extend(
            [
                "--vehicle-dynamics-source",
                normalize_vehicle_dynamics_source(effective_vehicle_dynamics_source),
            ]
        )
    effective_vehicle_dynamics_manifest = (
        evaluation_manifest
        if evaluation_blueprints
        else SCRIPT_VEHICLE_DYNAMICS_MANIFEST
    )
    if baseline_mode and not evaluation_blueprints:
        # Preserve the standalone config's portable dynamics resource path.
        effective_vehicle_dynamics_manifest = None
    if effective_vehicle_dynamics_manifest is not None:
        cli_args.extend(
            ["--vehicle-dynamics-manifest", str(effective_vehicle_dynamics_manifest)]
        )
    for agent_id, blueprint in sorted(evaluation_blueprints.items()):
        cli_args.extend(
            ["--evaluation-agent-blueprint", "{}={}".format(agent_id, blueprint)]
        )
    if launch_compensation is True:
        cli_args.append("--target-speed-launch-compensation")
    elif launch_compensation is False:
        cli_args.append("--no-target-speed-launch-compensation")
    if accel_cap_configured:
        if accel_cap_mps2 is None:
            cli_args.append("--target-speed-uncapped-accel")
        else:
            cli_args.extend(["--target-speed-max-accel-mps2", str(accel_cap_mps2)])
    for key, value in overrides.items():
        if value is None:
            continue
        if isinstance(value, bool):
            if key == "greedy":
                if value:
                    cli_args.append("--greedy")
                else:
                    cli_args.append("--stochastic")
            elif key == "terminate_on_collision_to_ego":
                cli_args.append(
                    "--terminate-on-collision-to-ego"
                    if value
                    else "--no-terminate-on-collision-to-ego"
                )
            elif value:
                cli_args.append("--{0}".format(key.replace("_", "-")))
            continue
        cli_args.extend(["--{0}".format(key.replace("_", "-")), str(value)])
    cli_args.extend(SCRIPT_EXTRA_ARGS)
    return cli_args


def validate_right_click_checkpoint(checkpoint_path: str, scene: ScenePreset) -> None:
    checkpoint = Path(checkpoint_path).expanduser()
    if not checkpoint.is_file() or checkpoint.stat().st_size <= 0:
        raise FileNotFoundError(
            "Evaluation checkpoint does not exist or is empty: {0}".format(checkpoint)
        )


def _option_value(command: List[str], flag: str) -> str:
    if flag not in command:
        return ""
    index = command.index(flag)
    if index + 1 >= len(command):
        return ""
    return str(command[index + 1])


def _enable_flag(command: List[str], flag: str, disabled_flag: str) -> None:
    while disabled_flag in command:
        command.remove(disabled_flag)
    if flag not in command:
        command.append(flag)


def _cleanup_recorded_carla_process(state_file: Path) -> None:
    """Kill only the CARLA process group recorded for this evaluation."""
    if not state_file.is_file():
        return
    try:
        payload = json.loads(state_file.read_text(encoding="utf-8"))
        pid = int(payload.get("pid", 0) or 0)
        pgid = int(payload.get("pgid", 0) or 0)
        port = int(payload.get("port", 0) or 0)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print("Could not read CARLA server state file: {}".format(exc), flush=True)
        return

    cleaned = False
    try:
        if os.name == "nt":
            if pid > 0:
                subprocess.call(["taskkill", "/F", "/T", "/PID", str(pid)])
                cleaned = True
        elif pgid > 1 and pgid != os.getpgrp():
            carla_group_found = False
            proc_root = Path("/proc")
            if proc_root.is_dir():
                for proc_dir in proc_root.iterdir():
                    if not proc_dir.name.isdigit():
                        continue
                    try:
                        member_pid = int(proc_dir.name)
                        if os.getpgid(member_pid) != pgid:
                            continue
                        command_line = (proc_dir / "cmdline").read_bytes().replace(
                            b"\x00", b" "
                        )
                        if b"CarlaUE4" in command_line:
                            carla_group_found = True
                            break
                    except (OSError, ProcessLookupError, ValueError):
                        continue
            if carla_group_found:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                    cleaned = True
                except ProcessLookupError:
                    pass
            else:
                print(
                    "Skipped stale CARLA cleanup record because pgid={} no longer "
                    "contains a CarlaUE4 process.".format(pgid),
                    flush=True,
                )
        if cleaned:
            print(
                "Cleaned supervised CARLA process after evaluation failure: "
                "pid={}, pgid={}, port={}".format(pid, pgid, port),
                flush=True,
            )
    finally:
        try:
            state_file.unlink()
        except OSError:
            pass


def _run_supervised(command: List[str], max_auto_restarts: int) -> None:
    output_dir_value = _option_value(command, "--output-dir")
    if not output_dir_value:
        raise ValueError("Resolved evaluation command is missing --output-dir")
    output_dir = Path(output_dir_value).expanduser()
    if not output_dir.is_absolute():
        output_dir = _REPO_ROOT / output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    carla_state_file = output_dir / ".carla_server_process.json"
    _cleanup_recorded_carla_process(carla_state_file)

    child_env = dict(os.environ)
    child_env["MAPPO_CARLA_SERVER_STATE_FILE"] = str(carla_state_file)
    python_paths = [str(_SRC_ROOT), str(_REPO_ROOT)]
    if child_env.get("PYTHONPATH"):
        python_paths.append(child_env["PYTHONPATH"])
    child_env["PYTHONPATH"] = os.pathsep.join(python_paths)

    active_command = list(command)
    restart_count = 0
    print(
        "Evaluation crash supervisor enabled: max_auto_restarts={}, output_dir={}".format(
            max_auto_restarts,
            output_dir,
        ),
        flush=True,
    )
    while True:
        process = subprocess.Popen(active_command, env=child_env, cwd=str(_REPO_ROOT))
        try:
            return_code = process.wait()
        except KeyboardInterrupt:
            try:
                process.terminate()
                process.wait(timeout=10.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                except OSError:
                    pass
            _cleanup_recorded_carla_process(carla_state_file)
            raise

        if return_code == 0:
            _cleanup_recorded_carla_process(carla_state_file)
            return

        _cleanup_recorded_carla_process(carla_state_file)
        if restart_count >= max_auto_restarts:
            raise RuntimeError(
                "Evaluation process exited with code {}; automatic recovery is "
                "unavailable (restart_count={}/{}).".format(
                    return_code,
                    restart_count,
                    max_auto_restarts,
                )
            )

        restart_count += 1
        _enable_flag(active_command, "--resume-evaluation", "--no-resume-evaluation")
        print(
            "Evaluation process failed with code {}. Auto-resuming {}/{} from "
            "the last completed episode.".format(
                return_code,
                restart_count,
                max_auto_restarts,
            ),
            flush=True,
        )
        time.sleep(5.0)
    run_env_id = _load_run_env_id(checkpoint.parent.parent)
    if run_env_id is not None and run_env_id != scene.env_id:
        raise ValueError(
            "Checkpoint scene mismatch: config.json has env_id={0}, but "
            "SCRIPT_SCENE_KEY={1} expects {2}.".format(
                run_env_id,
                scene.key,
                scene.env_id,
            )
        )


def apply_script_defaults(argv: list[str] | None = None) -> list[str]:
    current_argv = list(sys.argv if argv is None else argv)
    resolved_argv = build_script_argv(current_argv)
    if argv is None:
        sys.argv[:] = resolved_argv
    return resolved_argv


def _run_script_speed_sweep(resolved_argv: List[str]) -> None:
    # Reuse the formal MAPPO sweep's result validation and aggregation.
    from evaluate_ego_initial_speed_sweep import aggregate_results

    output = Path(_option_value(resolved_argv, "--output-dir"))
    episodes = int(_option_value(resolved_argv, "--episodes"))
    commands = []
    for index, speed in enumerate(SCRIPT_EGO_TARGET_SPEEDS_MPS):
        folder = output / "{:02d}_ego_target_{:g}mps".format(index, speed)
        command = [sys.executable, str(_THIS_FILE)] + list(resolved_argv[1:])
        command[command.index("--output-dir") + 1] = str(folder)
        command.extend(["--ego-target-speed-mps", str(speed)])
        commands.append((speed, folder, command))
    print("Ego speed caps (m/s):", SCRIPT_EGO_TARGET_SPEEDS_MPS, flush=True)
    print("Episodes per speed:", episodes, "; spawn velocity unchanged", flush=True)
    for speed, _, command in commands:
        print("Evaluating Ego speed cap: {} m/s".format(speed), flush=True)
        _run_supervised(command, max(0, int(SCRIPT_MAX_AUTO_RESTARTS)))
    print(json.dumps(aggregate_results(output, commands, episodes, speed_mode="target"), indent=2), flush=True)


if __name__ == '__main__':
    original_argv = list(sys.argv)
    resolved_argv = apply_script_defaults()
    if len(original_argv) == 1:
        diagnostic_condition = resolve_script_diagnostic_condition()
        scene = resolve_script_scene(SCRIPT_SCENE_KEY)
        if "--baseline-config" not in resolved_argv:
            validate_right_click_checkpoint(resolved_argv[1], scene)
        print("Right-click eval profile:", SCRIPT_EVAL_PROFILE_KEY)
        print("Right-click evaluation policy:", SCRIPT_EVALUATION_POLICY)
        if "--baseline-config" in resolved_argv:
            print("Standalone baseline config:", _option_value(resolved_argv, "--baseline-config"))
        else:
            print("Evaluation checkpoint:", resolved_argv[1])
            print("Model/environment configuration source: checkpoint config")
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
        print(
            "Right-click evaluation vehicles:",
            json.dumps(
                dict(
                    (diagnostic_condition or {}).get(
                        "blueprints", SCRIPT_EVALUATION_VEHICLE_BLUEPRINTS
                    )
                ),
                sort_keys=True,
            ),
        )
        print("Right-click diagnostic condition:", SCRIPT_DIAGNOSTIC_CONDITION_KEY)
        print("Resolved argv:", " ".join(resolved_argv))
        if SCRIPT_EVAL_PROFILE_KEY == "os_rs_comparison":
            _run_script_speed_sweep(resolved_argv)
        else:
            supervised_command = [sys.executable, str(_THIS_FILE)] + resolved_argv[1:]
            _run_supervised(supervised_command, max(0, int(SCRIPT_MAX_AUTO_RESTARTS)))
    else:
        main()
