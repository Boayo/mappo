"""Right-click custom conservative navigation baseline, not paper OS reproduction.

Use checkpoint environment/vehicle settings only; no learned model is executed.
Default protocol: 500 episodes, 100 joint steps, existing start jitter and Ego
collision termination. CARLA timestamps are recorded separately from legacy
step-based seconds. Parameters are fixed before the formal run, not fitted to CR.
"""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cleanrl_mappo.core.conservative_os import Settings, IMPLEMENTATION_VERSION

MANUAL_CHECKPOINT = (
    "/home/simplexity/zxr/mappo/mappo/logs/cleanrl_mappo/"
    "intersection2npc_critic_only_lstm_20260923_105826_161171/"
    "checkpoints/mappo_step_601600.pt"
)
MANUAL_CARLA_SERVER = "/home/simplexity/CARLA_0.9.13/CarlaUE4.sh"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=MANUAL_CHECKPOINT)
    parser.add_argument("--carla-server", default=MANUAL_CARLA_SERVER)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--evaluation-max-episode-steps", type=int, default=100)
    parser.add_argument("--max-auto-restarts", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.evaluation_max_episode_steps < 1 or args.max_auto_restarts < 0:
        parser.error("episodes/step limit must be positive; restarts must be nonnegative")
    return args


def build_command(args, output_dir):
    return [
        sys.executable, str(ROOT / "scripts/evaluate_mappo_routeaware.py"), str(args.checkpoint),
        "--evaluation-policy", "conservative_os", "--device", "cpu",
        "--episodes", str(args.episodes), "--evaluation-max-episode-steps", str(args.evaluation_max_episode_steps),
        "--terminate-on-collision-to-ego", "--eval-start-jitter-enabled",
        "--eval-start-jitter-longitudinal-m", "5.0", "--eval-start-jitter-lateral-m", "0.4",
        "--eval-start-jitter-yaw-deg", "5.0", "--eval-start-jitter-seed", "1",
        "--output-dir", str(output_dir),
    ]


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(checkpoint))
    server = Path(args.carla_server).expanduser().resolve()
    if not server.is_file():
        raise FileNotFoundError("CARLA server not found: {}".format(server))
    args.checkpoint = str(checkpoint)
    os.environ["CARLA_SERVER"] = str(server)
    # No inherited GUI backend is needed by this evaluation.
    os.environ["MPLBACKEND"] = "Agg"
    import torch
    from cleanrl_mappo.cli.evaluate_routeaware import load_config_from_checkpoint_path
    from evaluate_mappo_routeaware import _run_supervised

    config = load_config_from_checkpoint_path(args.checkpoint, torch.device("cpu"))
    output = checkpoint.parent.parent / "evaluation" / config.env_id / "conservative_os" / (
        IMPLEMENTATION_VERSION + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    command = build_command(args, output)
    print("Custom Conservative OS: BasicAgent + Ego-priority yielding; not original AMACollision OS", flush=True)
    print("Environment:", config.env_id, flush=True)
    print("Fixed settings:", json.dumps(asdict(Settings()), sort_keys=True), flush=True)
    print("No MAPPO model or trajectory Critic is executed", flush=True)
    print("Output:", output, flush=True)
    print("Resolved command:", " ".join(command), flush=True)
    if not args.dry_run:
        _run_supervised(command, args.max_auto_restarts)


if __name__ == "__main__":
    main()
