"""Right-click Critic-only Intersection training without the extra accel cap.

Reuse the formal frozen-ResNet/shared-critic launcher, including its 800,000
step fresh-run default and crash supervisor. Vehicle a_max, braking and target
speed limits still apply. --dry-run prints the command without starting CARLA.
Candidate selection uses only the shared trajectory Critic score; auxiliary
route-score weights are zero. MAPPO's actor and centralized critic still train.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import List


_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(_REPO_ROOT), str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import train_mappo_routeaware as routeaware_launcher  # noqa: E402
import train_intersection2npc_mappo_offline_resnet as established  # noqa: E402


CRITIC_ONLY_SCORE_WEIGHTS = {
    "router_goal_progress_weight": 0.0,
    "router_heading_alignment_weight": 0.0,
    "router_launch_turn_penalty_weight": 0.0,
    "router_anchor_deviation_penalty_weight": 0.0,
    "route_center_deviation_penalty_weight": 0.0,
}
RIGHT_CLICK_TOTAL_TIMESTEPS = 800_000


def _has_explicit_total_timesteps(argv: List[str]) -> bool:
    return any(
        value == "--total-timesteps" or value.startswith("--total-timesteps=")
        for value in argv[1:]
    )


def parse_args() -> argparse.Namespace:
    """Keep direct VS Code right-click runs independent of legacy defaults."""
    args = established.parse_args()
    if not _has_explicit_total_timesteps(sys.argv):
        args.total_timesteps = RIGHT_CLICK_TOTAL_TIMESTEPS
    return args


def build_command(args: argparse.Namespace) -> List[str]:
    previous_scene = routeaware_launcher.SCRIPT_SCENE_KEY
    try:
        routeaware_launcher.SCRIPT_SCENE_KEY = "intersection2npc"
        command = established.build_command(args)
    finally:
        routeaware_launcher.SCRIPT_SCENE_KEY = previous_scene

    for key, value in CRITIC_ONLY_SCORE_WEIGHTS.items():
        established._set_option(command, "--" + key.replace("_", "-"), str(value))
    established._enable_flag(command, "--no-route-score-gate-enabled", "--route-score-gate-enabled")
    # Make the final child command explicit as well, so a smoke-mode setting
    # in the inherited right-click wrapper cannot silently shorten this run.
    established._set_option(command, "--total-timesteps", str(args.total_timesteps))

    while "--target-speed-max-accel-mps2" in command:
        index = command.index("--target-speed-max-accel-mps2")
        del command[index:index + 2]
    if "--target-speed-uncapped-accel" not in command:
        command.append("--target-speed-uncapped-accel")
    if not args.resume:
        established._set_option(
            command, "--run-name",
            "intersection2npc_sharedcritic_uncapped_accel_"
            + datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        )
    return command


def main() -> None:
    args = parse_args()
    command = build_command(args)
    print("Intersection candidate scoring: shared Critic only (five auxiliary weights = 0)", flush=True)
    print("Intersection acceleration: vehicle a_max only (no additional cap)", flush=True)
    print("Resolved training command:", " ".join(command), flush=True)
    if args.execute:
        established._run_supervised(command, max(0, int(args.max_auto_restarts)))


if __name__ == "__main__":
    main()
