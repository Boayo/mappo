"""Train the formal shared-critic MAPPO configuration on the T-junction scene.

This is a scene-specific right-click launcher.  It deliberately reuses the
established intersection launcher for every model, optimizer, controller, and
CARLA crash-supervision setting; only the environment and fresh-run name are
changed here.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import List


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_SCRIPTS_ROOT = _THIS_FILE.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_SCRIPTS_ROOT), str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import train_mappo_routeaware as routeaware_launcher  # noqa: E402
from train_intersection2npc_mappo_offline_resnet import (  # noqa: E402
    RIGHT_CLICK_CRITIC_DYNAMICS_MANIFEST,
    RIGHT_CLICK_MAX_AUTO_RESTARTS,
    RIGHT_CLICK_PRETRAINED_CHECKPOINT,
    RIGHT_CLICK_SHARED_PPO_CRITIC_MANIFEST,
    RIGHT_CLICK_TOTAL_TIMESTEPS,
    _run_supervised,
    _set_option,
    build_command as build_established_command,
)


# Use the same SSUI3C_TOWN3 start/end geometry as AMACollision.  The historical
# swapsym preset remains available for reproducing older runs, but is no longer
# the default formal training scene.
RIGHT_CLICK_SCENE_KEY = "tjunction2npc"
RIGHT_CLICK_RESUME_CHECKPOINT = ""
# Keep any explicitly requested resume separate from earlier T-junction runs.
RIGHT_CLICK_BRANCH_LOG_DIR = "/home/simplexity/zxr/mappo/mappo/logs/cleanrl_mappo"
RIGHT_CLICK_BRANCH_RUN_NAME = "tjunction2npc_swapsym_sharedcritic_resume"


def build_command(args: argparse.Namespace) -> List[str]:
    """Build the formal command while replacing only the scene preset."""
    previous_scene_key = routeaware_launcher.SCRIPT_SCENE_KEY
    try:
        routeaware_launcher.SCRIPT_SCENE_KEY = RIGHT_CLICK_SCENE_KEY
        command = build_established_command(args)
    finally:
        routeaware_launcher.SCRIPT_SCENE_KEY = previous_scene_key

    # Causal T-junction branch: keep the shared Critic and Router selection
    # unchanged, but stop distilling the Router-selected action into the actor.
    _set_option(command, "--lambda-router-follow", "0.0")

    if args.resume:
        _set_option(command, "--log-dir", RIGHT_CLICK_BRANCH_LOG_DIR)
        _set_option(command, "--run-name", RIGHT_CLICK_BRANCH_RUN_NAME)
    else:
        _set_option(
            command,
            "--run-name",
            "tjunction2npc_swapsym_sharedcritic_" + datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the Router-follow ablation of formal shared-critic MAPPO from "
            "scratch on Town03I3C2_swapsym_measure_continuous-v0."
        )
    )
    parser.add_argument("--pretrained-checkpoint", default=RIGHT_CLICK_PRETRAINED_CHECKPOINT)
    parser.add_argument(
        "--shared-ppo-critic-manifest",
        default=RIGHT_CLICK_SHARED_PPO_CRITIC_MANIFEST,
    )
    parser.add_argument(
        "--critic-dynamics-manifest",
        default=RIGHT_CLICK_CRITIC_DYNAMICS_MANIFEST,
    )
    parser.add_argument("--total-timesteps", type=int, default=RIGHT_CLICK_TOTAL_TIMESTEPS)
    parser.add_argument(
        "--max-auto-restarts",
        type=int,
        default=RIGHT_CLICK_MAX_AUTO_RESTARTS,
        help="resume the same run from latest.pt after a fatal CARLA/libcarla exit",
    )
    parser.add_argument(
        "--resume",
        default=RIGHT_CLICK_RESUME_CHECKPOINT,
        help="MAPPO checkpoint used to initialize this causal branch; pass an empty value to start fresh",
    )
    parser.add_argument("--execute", dest="execute", action="store_true")
    parser.add_argument("--dry-run", dest="execute", action="store_false")
    parser.set_defaults(execute=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = build_command(args)
    print("Resolved formal T-junction command:", " ".join(command), flush=True)
    if args.execute:
        _run_supervised(command, max(0, int(args.max_auto_restarts)))


if __name__ == "__main__":
    main()
