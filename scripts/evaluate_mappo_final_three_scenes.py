"""Re-evaluate the three explicitly selected final MAPPO checkpoints.

Uses the target-speed sweep, never the OS/RS right-click defaults.
Run --dry-run to review all 15 evaluation commands without CARLA/torch.
"""
import argparse
from datetime import datetime
import json
import importlib.util
import pickletools
import zipfile
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
_resource_spec = importlib.util.spec_from_file_location(
    "_portable_eval_assets", ROOT / "src/cleanrl_mappo/utils/portable_asset_paths.py"
)
_resource_module = importlib.util.module_from_spec(_resource_spec)
_resource_spec.loader.exec_module(_resource_module)
resolve_project_resource = _resource_module.resolve_project_resource
import evaluate_ego_initial_speed_sweep as sweep

# Explicit checkpoint selection matches each final directory's previous protocol.
MODELS = {
    "intersection2npc": ("latest.pt", 100),
    "roundabout2npc": ("mappo_step_494080.pt", 200),
    "tjunction2npc": ("mappo_step_345600.pt", 200),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--episodes-per-speed", type=int, default=100)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--evaluation-max-episode-steps", type=int,
                        help="Override all scenes; default preserves old 100/200/200 horizons")
    parser.add_argument("--carla-server")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-assets", action="store_true",
                        help="Check checkpoint resource paths and nested critic weights without torch/CARLA")
    args = parser.parse_args(argv)
    if args.resume and args.output_root is None:
        parser.error("--resume requires the original --output-root")
    if len(set(args.scenes)) != len(args.scenes):
        parser.error("Duplicate scenes are not allowed")
    return args


def check_checkpoint_assets(checkpoint):
    # Inspect pickle string literals without executing/deserializing the model.
    with zipfile.ZipFile(checkpoint) as archive:
        data_name = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        strings = [arg for _, arg, _ in pickletools.genops(archive.read(data_name))
                   if isinstance(arg, str)]
    references = sorted(set(value for value in strings if
                            "/artifacts/" in value.replace(chr(92), "/")
                            or "/logs/vehicle_dynamics/" in value.replace(chr(92), "/")))
    if not references:
        raise ValueError("No serialized evaluation resource paths found in {}".format(checkpoint))
    for original in references:
        resolved = Path(resolve_project_resource(original, ROOT))
        print("Resource:", resolved, flush=True)
        if not resolved.is_file() or resolved.stat().st_size <= 0:
            raise FileNotFoundError(resolved)
        if resolved.suffix == ".json":
            manifest = json.loads(resolved.read_text(encoding="utf-8-sig"))
            weights = manifest.get("critic_weights") or manifest.get("weights")
            if weights:
                weights_path = Path(weights)
                if not weights_path.is_absolute():
                    weights_path = resolved.parent / weights_path
                weights_path = Path(resolve_project_resource(str(weights_path), ROOT))
                if not weights_path.is_file() or weights_path.stat().st_size <= 0:
                    raise FileNotFoundError(weights_path)
                print("Nested weights:", weights_path.resolve(), flush=True)
    return len(references)


def main(argv=None):
    args = parse_args(argv)
    output = (args.output_root or ROOT / "outputs" / "evaluation" /
              ("mappo_final_target_speed_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    plans = []
    # Validate all selected files before starting any scene.
    for scene in args.scenes:
        checkpoint_name, old_horizon = MODELS[scene]
        checkpoint = ROOT / "logs" / "cleanrl_mappo" / (scene + "-final") / "checkpoints" / checkpoint_name
        if not checkpoint.is_file() or checkpoint.stat().st_size <= 0:
            raise FileNotFoundError(checkpoint)
        horizon = args.evaluation_max_episode_steps if args.evaluation_max_episode_steps is not None else old_horizon
        options = [str(checkpoint), "--output-dir", str(output / scene),
                   "--episodes-per-speed", str(args.episodes_per_speed),
                   "--device", args.device, "--evaluation-max-episode-steps", str(horizon)]
        if args.carla_server:
            options.extend(["--carla-server", args.carla_server])
        if args.resume:
            options.append("--resume")
        parsed = sweep.parse_args(options)
        _, _, commands = sweep.build_commands(parsed)
        plans.append((scene, options, commands))
    if args.check_assets:
        for scene, _, commands in plans:
            count = check_checkpoint_assets(Path(commands[0][2][3]))
            print("Asset check passed:", scene, count, "serialized resource references", flush=True)
        return
    print("Output root:", output, flush=True)
    print("Ego caps: 4/5/6/7/8 m/s; spawn speed unchanged; stochastic MAPPO/Router T=0.5", flush=True)
    for scene, options, commands in plans:
        print("Scene:", scene, flush=True)
        for speed, folder, command in commands:
            print(json.dumps(command, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    # The existing sweep owns protocols, per-speed recovery and aggregation.
    for scene, options, _ in plans:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_ego_initial_speed_sweep.py")]
                       + options, cwd=str(ROOT), check=True)


if __name__ == "__main__":
    main()
