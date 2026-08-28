from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


_THIS_FILE = Path(__file__).resolve()
_SRC_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[3]

if __package__ in (None, ''):
    for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

from cleanrl_mappo.core.config import SUPPORTED_NPC_REWARD_VERSIONS


@dataclass(frozen=True)
class SceneSpec:
    key: str
    label: str
    env_id: str


DEFAULT_SCENE_SPECS = {
    "tjunction2npc": SceneSpec(
        key="tjunction2npc",
        label="T-junction 2NPC",
        env_id="Town03I3C2_measure_continuous-v0",
    ),
    "tjunction2npc_car2assist": SceneSpec(
        key="tjunction2npc_car2assist",
        label="T-junction 2NPC (car2 assist geometry)",
        env_id="Town03I3C2_car2assist_measure_continuous-v0",
    ),
    "tjunction2npc_swapsym": SceneSpec(
        key="tjunction2npc_swapsym",
        label="T-junction 2NPC (swapped NPC lane geometry)",
        env_id="Town03I3C2_swapsym_measure_continuous-v0",
    ),
    "intersection2npc": SceneSpec(
        key="intersection2npc",
        label="4-way intersection 2NPC",
        env_id="Town03I4C2_measure_continuous-v0",
    ),
    "intersection3npc": SceneSpec(
        key="intersection3npc",
        label="4-way intersection 3NPC",
        env_id="Town03I4C3_measure_continuous-v0",
    ),
    "roundabout2npc": SceneSpec(
        key="roundabout2npc",
        label="Roundabout 2NPC",
        env_id="Town03Roundabout2NPC_measure_continuous-v0",
    ),
}
DEFAULT_SCENE_KEYS = [
    "tjunction2npc",
    "intersection2npc",
    "intersection3npc",
    "roundabout2npc",
]
DEFAULT_SEEDS = [1, 2, 3, 4, 5]
_TRAIN_SWEEP_DEFAULTS = {
    "final_learning_rate": 2e-5,
    "lr_schedule": "hold_then_cosine",
    "lr_hold_ratio": 0.3,
    "ent_coef": 0.01,
    "final_ent_coef": 0.005,
    "ent_schedule": "hold_then_cosine",
    "ent_hold_ratio": 0.3,
    "vf_coef": 0.25,
    "minibatch_size": 128,
    "train_reward_scale": 1.0,
    "npc_reward_version": "advrs_local",
}


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "scene"


def scene_label_from_env_id(env_id: str) -> str:
    for spec in DEFAULT_SCENE_SPECS.values():
        if spec.env_id == env_id:
            return spec.label
    return env_id


def resolve_scene_specs(scene_values: Sequence[str]) -> List[SceneSpec]:
    specs: List[SceneSpec] = []
    for value in scene_values:
        if value in DEFAULT_SCENE_SPECS:
            specs.append(DEFAULT_SCENE_SPECS[value])
            continue
        specs.append(
            SceneSpec(
                key=_slugify(value),
                label=scene_label_from_env_id(value),
                env_id=value,
            )
        )
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a multi-scene, multi-seed CleanRL MAPPO sweep."
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=DEFAULT_SCENE_KEYS,
        help="Scene keys or env_ids to run. Defaults to the built-in paper comparison scenes.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Random seeds to run for each scene.",
    )
    parser.add_argument(
        "--sweep-name",
        type=str,
        default=None,
        help="Folder name under logs/cleanrl_mappo/scene_sweeps. Defaults to a timestamped name.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(_REPO_ROOT / "logs" / "cleanrl_mappo" / "scene_sweeps"),
        help="Parent directory used to store sweep outputs.",
    )
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--rollout-length", type=int, default=512)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--final-learning-rate", type=float, default=2e-5)
    parser.add_argument("--lr-schedule", type=str, default="hold_then_cosine")
    parser.add_argument("--lr-hold-ratio", type=float, default=0.3)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--final-ent-coef", type=float, default=0.005)
    parser.add_argument("--ent-schedule", type=str, default="hold_then_cosine")
    parser.add_argument("--ent-hold-ratio", type=float, default=0.3)
    parser.add_argument("--vf-coef", type=float, default=0.25)
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--train-reward-scale", type=float, default=_TRAIN_SWEEP_DEFAULTS["train_reward_scale"])
    parser.add_argument("--npc-reward-version", type=str, choices=SUPPORTED_NPC_REWARD_VERSIONS, default=_TRAIN_SWEEP_DEFAULTS["npc_reward_version"])
    parser.add_argument("--max-episode-steps", type=int, default=512)
    parser.add_argument("--num-candidates", type=int, default=5)
    parser.add_argument("--candidate-horizon", type=int, default=24)
    parser.add_argument("--python-executable", type=str, default=sys.executable)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=False,
        help="Skip runs whose metrics.csv already exists and is non-empty.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=False,
        help="Generate aggregated comparison plots after the sweep finishes.",
    )
    parser.add_argument(
        "--export-paper",
        action="store_true",
        default=False,
        help="Export paper-ready summary CSV files after the sweep finishes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print commands and create the manifest without launching training.",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        default=False,
        help="Pass --cuda through to the training command.",
    )
    return parser.parse_args()


def _resolve_sweep_root(args: argparse.Namespace) -> Path:
    output_root = Path(args.output_root).expanduser().resolve()
    sweep_name = args.sweep_name or "scene_sweep_{0}".format(
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    return output_root / sweep_name


def build_run_command(
    python_executable: str,
    scene: SceneSpec,
    seed: int,
    scene_output_dir: Path,
    args: argparse.Namespace,
) -> List[str]:
    final_learning_rate = getattr(args, "final_learning_rate", _TRAIN_SWEEP_DEFAULTS["final_learning_rate"])
    lr_schedule = getattr(args, "lr_schedule", _TRAIN_SWEEP_DEFAULTS["lr_schedule"])
    lr_hold_ratio = getattr(args, "lr_hold_ratio", _TRAIN_SWEEP_DEFAULTS["lr_hold_ratio"])
    ent_coef = getattr(args, "ent_coef", _TRAIN_SWEEP_DEFAULTS["ent_coef"])
    final_ent_coef = getattr(args, "final_ent_coef", _TRAIN_SWEEP_DEFAULTS["final_ent_coef"])
    ent_schedule = getattr(args, "ent_schedule", _TRAIN_SWEEP_DEFAULTS["ent_schedule"])
    ent_hold_ratio = getattr(args, "ent_hold_ratio", _TRAIN_SWEEP_DEFAULTS["ent_hold_ratio"])
    vf_coef = getattr(args, "vf_coef", _TRAIN_SWEEP_DEFAULTS["vf_coef"])
    minibatch_size = getattr(args, "minibatch_size", _TRAIN_SWEEP_DEFAULTS["minibatch_size"])
    train_reward_scale = getattr(args, "train_reward_scale", _TRAIN_SWEEP_DEFAULTS["train_reward_scale"])
    npc_reward_version = getattr(args, "npc_reward_version", _TRAIN_SWEEP_DEFAULTS["npc_reward_version"])
    command = [
        python_executable,
        "-m",
        "cleanrl_mappo.cli.train",
        "--env-id",
        scene.env_id,
        "--seed",
        str(seed),
        "--total-timesteps",
        str(args.total_timesteps),
        "--rollout-length",
        str(args.rollout_length),
        "--num-envs",
        str(args.num_envs),
        "--learning-rate",
        str(args.learning_rate),
        "--final-learning-rate",
        str(final_learning_rate),
        "--lr-schedule",
        str(lr_schedule),
        "--lr-hold-ratio",
        str(lr_hold_ratio),
        "--ent-coef",
        str(ent_coef),
        "--final-ent-coef",
        str(final_ent_coef),
        "--ent-schedule",
        str(ent_schedule),
        "--ent-hold-ratio",
        str(ent_hold_ratio),
        "--vf-coef",
        str(vf_coef),
        "--minibatch-size",
        str(minibatch_size),
        "--train-reward-scale",
        str(train_reward_scale),
        "--npc-reward-version",
        str(npc_reward_version),
        "--max-episode-steps",
        str(args.max_episode_steps),
        "--num-candidates",
        str(args.num_candidates),
        "--candidate-horizon",
        str(args.candidate_horizon),
        "--log-dir",
        str(scene_output_dir),
        "--run-name",
        "seed_{0}".format(seed),
    ]
    if args.cuda:
        command.append("--cuda")
    return command


def _prepare_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    pythonpath_parts = [str(_SRC_ROOT)]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    return env


def _write_manifest(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _plot_sweep_root(python_executable: str, sweep_root: Path) -> int:
    plot_script = _REPO_ROOT / "plot_cleanrl_metrics.py"
    command = [python_executable, str(plot_script), str(sweep_root), "--no-show"]
    return subprocess.run(command, cwd=str(_REPO_ROOT), env=_prepare_subprocess_env()).returncode


def _export_paper_tables_for_root(sweep_root: Path) -> None:
    from .export_paper_tables import export_paper_tables

    export_paper_tables(sweep_root)


def main() -> None:
    args = parse_args()
    scenes = resolve_scene_specs(args.scenes)
    sweep_root = _resolve_sweep_root(args)
    manifest_path = sweep_root / "sweep_manifest.json"

    run_entries: List[Dict[str, Any]] = []
    for scene in scenes:
        scene_output_dir = sweep_root / scene.key
        for seed in args.seeds:
            run_dir = scene_output_dir / "seed_{0}".format(seed)
            run_entries.append(
                {
                    "scene_key": scene.key,
                    "scene_label": scene.label,
                    "env_id": scene.env_id,
                    "seed": seed,
                    "run_dir": str(run_dir),
                    "metrics_path": str(run_dir / "metrics.csv"),
                    "command": build_run_command(
                        args.python_executable,
                        scene,
                        seed,
                        scene_output_dir,
                        args,
                    ),
                    "status": "pending",
                    "return_code": None,
                }
            )

    manifest: Dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "output_root": str(sweep_root),
        "scenes": [scene.__dict__ for scene in scenes],
        "seeds": list(args.seeds),
        "common_args": {
            "total_timesteps": args.total_timesteps,
            "rollout_length": args.rollout_length,
            "num_envs": args.num_envs,
            "learning_rate": args.learning_rate,
            "npc_reward_version": args.npc_reward_version,
            "max_episode_steps": args.max_episode_steps,
            "num_candidates": args.num_candidates,
            "candidate_horizon": args.candidate_horizon,
            "cuda": args.cuda,
        },
        "runs": run_entries,
    }
    _write_manifest(manifest_path, manifest)

    print("Sweep root:", sweep_root)
    print("Scenes:", ", ".join("{0} ({1})".format(scene.label, scene.env_id) for scene in scenes))
    print("Seeds:", ", ".join(str(seed) for seed in args.seeds))

    env = _prepare_subprocess_env()
    for entry in run_entries:
        metrics_path = Path(entry["metrics_path"])
        if (
            args.skip_existing
            and metrics_path.exists()
            and metrics_path.stat().st_size > 0
        ):
            entry["status"] = "skipped_existing"
            entry["return_code"] = 0
            print("[skip]", entry["scene_key"], "seed", entry["seed"], "->", metrics_path)
            _write_manifest(manifest_path, manifest)
            continue

        command = list(entry["command"])
        print("[run]", " ".join(command))
        if args.dry_run:
            entry["status"] = "dry_run"
            entry["return_code"] = 0
            _write_manifest(manifest_path, manifest)
            continue

        completed = subprocess.run(command, cwd=str(_REPO_ROOT), env=env)
        entry["return_code"] = completed.returncode
        entry["status"] = "completed" if completed.returncode == 0 else "failed"
        _write_manifest(manifest_path, manifest)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)

    manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
    _write_manifest(manifest_path, manifest)
    print("Manifest:", manifest_path)

    if args.plot:
        plot_return_code = _plot_sweep_root(args.python_executable, sweep_root)
        if plot_return_code != 0:
            raise SystemExit(plot_return_code)
    if args.export_paper:
        _export_paper_tables_for_root(sweep_root)


if __name__ == "__main__":
    main()
