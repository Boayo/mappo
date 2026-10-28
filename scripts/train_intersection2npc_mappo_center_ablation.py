"""Fresh center-candidate B training using the pure-Critic training script.

Right-click uses the current configuration of
train_intersection2npc_mappo_critic_only.py. No A checkpoint is needed or read.
The same formal training command/supervisor is used; only candidate selection
and the new run identity change. Use --dry-run to print the command.
"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


# Explicit configuration source. Importing it does not start its training.
import train_intersection2npc_mappo_critic_only as reference_training

RIGHT_CLICK_REFERENCE_TRAINING_SCRIPT = str(Path(reference_training.__file__).resolve())
RIGHT_CLICK_CARLA_SERVER = "/home/simplexity/CARLA_0.9.13/CarlaUE4.sh"


def parse_args(argv=None):
    # Inherit the source's current defaults instead of duplicating training settings.
    source = reference_training.parse_args([])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--total-timesteps", type=int, default=source.total_timesteps)
    p.add_argument("--pretrained-checkpoint", default=source.pretrained_checkpoint,
                   help="Inherited offline ResNet asset, not a MAPPO A checkpoint")
    p.add_argument("--shared-ppo-critic-manifest", default=source.shared_ppo_critic_manifest)
    p.add_argument("--critic-dynamics-manifest", default=source.critic_dynamics_manifest)
    p.add_argument("--run-name", default="intersection2npc_center_ablation_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    p.add_argument("--log-dir", default=None, help="Optional output root; otherwise inherited")
    p.add_argument("--carla-server", default=RIGHT_CLICK_CARLA_SERVER)
    p.add_argument("--max-auto-restarts", type=int, default=source.max_auto_restarts)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.total_timesteps <= 0:
        p.error("--total-timesteps must be positive")
    return args


def build_commands(args):
    from train_intersection2npc_mappo_offline_resnet import _set_option
    source_args = argparse.Namespace(
        total_timesteps=args.total_timesteps,
        pretrained_checkpoint=args.pretrained_checkpoint,
        shared_ppo_critic_manifest=args.shared_ppo_critic_manifest,
        critic_dynamics_manifest=args.critic_dynamics_manifest,
        max_auto_restarts=args.max_auto_restarts,
        dry_run=args.dry_run,
    )
    source_command = list(reference_training.build_command(source_args))
    command = list(source_command)
    _set_option(command, "--router-selection-mode", "center_candidate")
    _set_option(command, "--run-name", args.run_name)
    if args.log_dir is not None:
        _set_option(command, "--log-dir", str(Path(args.log_dir).expanduser().resolve()))
    return source_command, command


def build_command(args):
    return build_commands(args)[1]


def main():
    args = parse_args()
    source_command, command = build_commands(args)
    from train_intersection2npc_mappo_offline_resnet import (
        _option_value, _run_dir_from_command, _run_supervised,
    )
    print("Configuration source:", RIGHT_CLICK_REFERENCE_TRAINING_SCRIPT, flush=True)
    print("Fresh MAPPO B training; explicit center candidate; no A checkpoint", flush=True)
    for flag in ("--seed", "--total-timesteps", "--router-selection-mode",
                 "--lambda-router-follow", "--target-speed-max-accel-mps2"):
        print(flag + ":", _option_value(command, flag) or "same source/default setting", flush=True)
    print("Resolved command:", " ".join(command), flush=True)
    if args.dry_run:
        return
    if args.carla_server:
        server = Path(args.carla_server).expanduser().resolve()
        if not server.is_file():
            raise FileNotFoundError(f"Set RIGHT_CLICK_CARLA_SERVER or --carla-server: {server}")
        os.environ["CARLA_SERVER"] = str(server)
    run_dir = _run_dir_from_command(command)
    if run_dir.exists():
        raise FileExistsError(f"Use a fresh B run name: {run_dir}")
    from cleanrl_mappo.utils.trajectory_ablation import atomic_json
    atomic_json(run_dir / "center_ablation_protocol.json", {
        "reference_training_script": RIGHT_CLICK_REFERENCE_TRAINING_SCRIPT,
        "source_command": source_command, "B_command": command,
        "changed_settings": ["router_selection_mode", "run_name"] + (["log_dir"] if args.log_dir is not None else []),
        "scope": "single-seed fresh B training; same pure-Critic source configuration and existing trainer",
    })
    _run_supervised(command, max(0, args.max_auto_restarts))


if __name__ == "__main__":
    main()
