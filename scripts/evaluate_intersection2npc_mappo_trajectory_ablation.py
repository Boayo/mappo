"""Paired preflight/formal Critic-vs-center evaluation with tracking diagnostics.

preflight: two inference conditions of A's checkpoint (default 100 cases).
formal: independently trained A/B checkpoints (default 500 cases).
All simulator hooks are confined to spawned children of this entry.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("preflight", "formal"), default="preflight")
    p.add_argument("--critic-checkpoint", required=True)
    p.add_argument("--center-checkpoint")
    p.add_argument("--episodes", type=int)
    p.add_argument("--base-seed", type=int)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    p.add_argument("--max-episode-steps", type=int, default=100)
    p.add_argument("--output-dir")
    p.add_argument("--carla-server", default=os.environ.get("CARLA_SERVER", ""))
    p.add_argument("--max-auto-restarts", type=int, default=5)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args(argv)
    args.episodes = args.episodes if args.episodes is not None else (100 if args.stage == "preflight" else 500)
    args.base_seed = args.base_seed if args.base_seed is not None else (202610140 if args.stage == "preflight" else 202610141)
    if args.episodes <= 0 or args.max_episode_steps <= 0 or args.base_seed < 0:
        p.error("episodes/max-episode-steps must be positive; base-seed nonnegative")
    if args.stage == "formal" and not args.center_checkpoint:
        p.error("formal requires --center-checkpoint from a fresh B training run")
    if args.analyze_only and not args.output_dir:
        p.error("--analyze-only requires --output-dir")
    return args


def load_payload(path):
    import torch
    return torch.load(str(Path(path).expanduser().resolve()), map_location="cpu", weights_only=False)


def check_checkpoints(a, b, stage):
    from cleanrl_mappo.utils.trajectory_ablation import validate_joint_selection_config, config_differences
    ac = dict(a.get("config", {}) or {})
    validate_joint_selection_config(ac)
    if ac.get("env_id") != "Town03I4C2_measure_continuous-v0":
        raise ValueError("This entry is for the intersection experiment")
    if stage == "formal":
        bc = dict(b.get("config", {}) or {})
        validate_joint_selection_config(bc, center=True)
        differences = config_differences(ac, bc)
        if differences:
            raise ValueError("A/B settings differ beyond candidate selection: " + str(differences))
        if a.get("global_step") != b.get("global_step"):
            raise ValueError("A/B checkpoint global_step differs; use matched checkpoint budgets")
    return ac


def build_condition_command(args, condition, output):
    checkpoint = args.critic_checkpoint if condition == "critic" or args.stage == "preflight" else args.center_checkpoint
    command = [sys.executable, str(Path(__file__).resolve()), "--condition-child", condition,
               "--study-base-seed", str(args.base_seed),
               str(Path(checkpoint).expanduser().resolve()),
               "--evaluation-policy", "mappo", "--episodes", str(args.episodes),
               "--device", args.device, "--stochastic",
               "--evaluation-max-episode-steps", str(args.max_episode_steps),
               "--terminate-on-collision-to-ego", "--eval-start-jitter-enabled",
               "--eval-start-jitter-longitudinal-m", "5.0",
               "--eval-start-jitter-lateral-m", "0.4",
               "--eval-start-jitter-yaw-deg", "5.0",
               "--eval-start-jitter-seed", str(args.base_seed),
               "--output-dir", str(output)]
    if condition == "center":
        command.append("--force-eval-center-candidate")
    return command


def run_child(argv):
    condition = argv[1]
    seed = int(argv[3])
    evaluation_args = argv[4:]
    output = evaluation_args[evaluation_args.index("--output-dir") + 1]
    from cleanrl_mappo.cli import evaluate_routeaware as cli
    from _trajectory_ablation_instrumentation import Instrumentation
    instrumentation = Instrumentation(output, seed, condition)
    instrumentation.install(cli)
    old_argv = sys.argv
    try:
        sys.argv = [str(Path(__file__).resolve())] + evaluation_args
        cli.main()
    finally:
        sys.argv = old_argv
        instrumentation.uninstall()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--condition-child":
        run_child(sys.argv[1:])
        return
    args = parse_args()
    if args.analyze_only:
        from _trajectory_ablation_report import analyze
        print(json.dumps(analyze(Path(args.output_dir)), ensure_ascii=False, indent=2))
        return
    a = load_payload(args.critic_checkpoint)
    b = load_payload(args.center_checkpoint) if args.stage == "formal" else None
    config = check_checkpoints(a, b, args.stage)
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        Path(args.critic_checkpoint).expanduser().resolve().parent.parent / "evaluation" /
        ("trajectory_ablation_" + args.stage + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    commands = {c: build_condition_command(args, c, output / c) for c in ("critic", "center")}
    protocol = {
        "stage": args.stage, "episodes": args.episodes, "base_seed": args.base_seed,
        "scope": "same-checkpoint inference diagnostic" if args.stage == "preflight" else "single-seed training-loop ablation",
        "critic_checkpoint": str(Path(args.critic_checkpoint).expanduser().resolve()),
        "center_checkpoint": str(Path(args.center_checkpoint).expanduser().resolve()) if b else None,
        "A_config": dict(a["config"]), "B_config": dict(b["config"]) if b else None,
        "A_global_step": a.get("global_step"), "B_global_step": b.get("global_step") if b else None,
        "max_episode_steps": args.max_episode_steps,
        "expected_physical_horizon_s": args.max_episode_steps * float(config["fixed_delta_seconds"]),
        "commands": commands,
        "randomness": "per-case reset seed; independent per-step Actor and Router torch streams",
        "tracking": "control-step endpoint, actual active candidate, before first scene collision; time-aligned world XY",
        "threshold_metrics": "not included",
    }
    print(json.dumps(protocol, ensure_ascii=False, indent=2))
    del a, b
    if args.dry_run:
        return
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory (analyze-only for existing results): {output}")
    if args.carla_server:
        server = Path(args.carla_server).expanduser().resolve()
        if not server.is_file():
            raise FileNotFoundError(server)
        os.environ["CARLA_SERVER"] = str(server)
    from cleanrl_mappo.utils.trajectory_ablation import atomic_json
    atomic_json(output / "ablation_protocol.json", protocol)
    from evaluate_mappo_routeaware import _run_supervised
    for condition in ("critic", "center"):
        _run_supervised(commands[condition], max(0, args.max_auto_restarts))
    from _trajectory_ablation_report import analyze
    summary = analyze(output)
    print("Ablation summary:", output / "ablation_summary.json")
    print("Valid paired cases:", summary["valid_pairs"])
    if summary["invalid_pairs"]:
        raise RuntimeError("Invalid/missing paired cases; inspect paired_case_manifest.csv")


if __name__ == "__main__":
    main()
