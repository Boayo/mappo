"""Run the frozen E1--E4 signal/curriculum experiment protocol.

Set ``SCRIPT_EXPERIMENT`` and run this file directly, or pass
``--experiment E1|E2|E3|E4``.  E3/E4 execute L0, L1 and L2 sequentially while
keeping the total environment-step budget at 600k.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
SIGNAL_ENV_ID = "Town03I4C2_signal_measure_continuous-v0"
SCRIPT_EXPERIMENT = "E3"
SCRIPT_DRY_RUN = False


def _base_args(*, run_name: str, rule_reward_enabled: bool, curriculum_level: int, total_steps: int) -> list[str]:
    position_jitter = 0.0 if curriculum_level == 0 else 2.0
    speed_jitter = 0.5 if curriculum_level == 2 else 0.0
    return [
        sys.executable,
        "-m",
        "cleanrl_mappo.cli.train_routeaware",
        "--env-id",
        SIGNAL_ENV_ID,
        "--run-name",
        run_name,
        "--total-timesteps",
        str(total_steps),
        "--schedule-total-timesteps",
        "600000",
        "--num-envs",
        "1",
        "--cuda",
        "--max-episode-steps",
        "1500",
        "--seed",
        "1",
        "--offline-critic-mode",
        "legacy_per_vehicle",
        "--npc-reward-version",
        "advrs_residual_collision",
        "--no-dynamics-conditioning-enabled",
        "--route-control-mode",
        "target_speed_route",
        "--route-follower-execution-mode",
        "route_only",
        "--route-candidate-in-loop",
        "--num-candidates",
        "5",
        "--candidate-horizon",
        "96",
        "--steer-offset-span",
        "0.25",
        "--speed-offset-span",
        "0.30",
        "--planner-anchor-mix",
        "1.0",
        "--planner-steer-mode",
        "residual",
        "--planner-residual-steer-span",
        "0.45",
        "--selected-steer-feedforward-weight",
        "0.5",
        "--rl-steer-residual-span",
        "0.45",
        "--tesla-route-follower-target-speed",
        "3.0",
        "--carlacola-route-follower-target-speed",
        "2.5",
        "--tesla-target-speed-max-mps",
        "6.0",
        "--carlacola-target-speed-max-mps",
        "5.0",
        "--no-route-follower-brake-guard-enabled",
        "--behavior-agent-behavior",
        "cautious",
        "--route-tracking-min-lookahead",
        "4.0",
        "--route-tracking-speed-lookahead-gain",
        "1.0",
        "--signal-observation-enabled",
        "--signal-event-detection-enabled",
        "--signal-rule-reward-enabled" if rule_reward_enabled else "--no-signal-rule-reward-enabled",
        "--signal-red-crossing-penalty",
        "10.0",
        "--scenario-curriculum-level",
        str(curriculum_level),
        "--scenario-curriculum-seed",
        "1",
        "--scenario-position-jitter-m",
        str(position_jitter),
        "--scenario-speed-jitter-mps",
        str(speed_jitter),
        "--scenario-signal-phase-jitter-s",
        "0.0",
        "--team-collision-to-ego-bonus",
        "0.0",
        "--team-ego-offroad-bonus",
        "0.0",
        "--team-ego-otherlane-bonus",
        "0.0",
        "--team-internal-collision-penalty",
        "0.0",
    ]


def build_commands(experiment: str) -> list[list[str]]:
    experiment = str(experiment).strip().upper()
    if experiment == "E1":
        return [_base_args(run_name="intersec2npc_signal_E1_fixed_seed1", rule_reward_enabled=True, curriculum_level=0, total_steps=600_000)]
    if experiment == "E2":
        return [_base_args(run_name="intersec2npc_signal_E2_direct_L2_seed1", rule_reward_enabled=True, curriculum_level=2, total_steps=600_000)]
    if experiment not in {"E3", "E4"}:
        raise ValueError("experiment must be one of E1, E2, E3, E4")

    run_name = (
        "intersec2npc_signal_E3_curriculum_seed1"
        if experiment == "E3"
        else "intersec2npc_signal_E4_curriculum_no_red_penalty_seed1"
    )
    rule_reward_enabled = experiment == "E3"
    checkpoint = REPO_ROOT / "logs" / "cleanrl_mappo" / run_name / "checkpoints" / "latest.pt"
    commands = [
        _base_args(run_name=run_name, rule_reward_enabled=rule_reward_enabled, curriculum_level=0, total_steps=200_000),
        _base_args(run_name=run_name, rule_reward_enabled=rule_reward_enabled, curriculum_level=1, total_steps=350_000),
        _base_args(run_name=run_name, rule_reward_enabled=rule_reward_enabled, curriculum_level=2, total_steps=600_000),
    ]
    for command in commands[1:]:
        command.extend(["--resume", str(checkpoint)])
    return commands


def _display(command: Iterable[str]) -> str:
    return subprocess.list2cmdline(list(command))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen signal curriculum experiment protocol")
    parser.add_argument("--experiment", choices=("E1", "E2", "E3", "E4"), default=SCRIPT_EXPERIMENT)
    parser.add_argument("--dry-run", action="store_true", default=SCRIPT_DRY_RUN)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commands = build_commands(args.experiment)
    env = dict(os.environ)
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src if not env.get("PYTHONPATH") else src + os.pathsep + env["PYTHONPATH"]
    for stage_index, command in enumerate(commands):
        print(f"[{args.experiment}] stage {stage_index + 1}/{len(commands)}: {_display(command)}", flush=True)
        if args.dry_run:
            continue
        subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
