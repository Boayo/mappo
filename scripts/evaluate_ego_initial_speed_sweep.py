"""Evaluate one existing checkpoint at five Ego speed caps; no training.

Default: 4/5/6/7/8 m/s, 100 episodes each, stochastic MAPPO/Router (T=0.5),
200-step horizon, existing +/-5 m, +/-0.4 m, +/-5 degree start jitter.
Only the Ego BehaviorAgent speed cap is changed after each reset; spawn
velocity, NPC speeds and all other controller settings are preserved.
Each speed uses the same jitter seed for matched resets.
The historical script filename is retained for existing launch commands.
Edit RIGHT_CLICK_CHECKPOINT or pass a checkpoint path on the command line.
Use --dry-run to print commands, --resume --output-dir PATH to recover a run.
"""

import argparse
import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "scripts", ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RIGHT_CLICK_CHECKPOINT = str(
    ROOT / "logs/cleanrl_mappo/tjunction2npc_swaproutes_simplified_joint_lstm_speed10_uncapped_accel_20261015_204912_896459/checkpoints/mappo_step_345600.pt"
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default=RIGHT_CLICK_CHECKPOINT)
    parser.add_argument("--speeds", nargs="+", type=float, default=[4., 5., 6., 7., 8.])
    parser.add_argument("--episodes-per-speed", type=int, default=100)
    parser.add_argument("--output-dir")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--evaluation-max-episode-steps", type=int, default=200)
    parser.add_argument("--eval-router-temperature", type=float, default=0.5)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--max-auto-restarts", type=int, default=5)
    parser.add_argument("--carla-server", default=os.environ.get("CARLA_SERVER"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if any(not math.isfinite(s) or s <= 0 for s in args.speeds) or len(set(args.speeds)) != len(args.speeds):
        parser.error("Speed caps must be unique finite positive values in m/s")
    if args.episodes_per_speed < 1 or args.evaluation_max_episode_steps < 1:
        parser.error("Episode count and step horizon must be positive")
    if not math.isfinite(args.eval_router_temperature) or args.eval_router_temperature <= 0:
        parser.error("Router temperature must be finite and positive")
    if args.max_auto_restarts < 0:
        parser.error("max-auto-restarts must be non-negative")
    if args.resume and not args.output_dir:
        parser.error("--resume requires the original --output-dir")
    return args


def build_commands(args):
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output = (Path(args.output_dir).expanduser().resolve() if args.output_dir else
              checkpoint.parent.parent / "evaluation" /
              ("ego_target_speed_sweep_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    commands = []
    for index, speed in enumerate(args.speeds):
        # Include index so distinct floating-point speeds cannot collide after formatting.
        folder = output / ("{:02d}_ego_target_{:g}mps".format(index, speed))
        command = [sys.executable, "-m", "cleanrl_mappo.cli.evaluate_routeaware", str(checkpoint),
                   "--episodes", str(args.episodes_per_speed), "--output-dir", str(folder),
                   "--ego-target-speed-mps", str(speed), "--device", args.device,
                   "--evaluation-max-episode-steps", str(args.evaluation_max_episode_steps),
                   "--eval-router-temperature", str(args.eval_router_temperature),
                   "--eval-start-jitter-enabled", "--eval-start-jitter-longitudinal-m", "5.0",
                   "--eval-start-jitter-lateral-m", "0.4", "--eval-start-jitter-yaw-deg", "5.0",
                   "--eval-start-jitter-seed", str(args.seed), "--scenario-curriculum-seed", str(args.seed),
                   "--bootstrap-seed", str(args.seed), "--terminate-on-collision-to-ego",
                   "--greedy" if args.greedy else "--stochastic"]
        if args.resume:
            command.append("--resume-evaluation")
        commands.append((speed, folder, command))
    return checkpoint, output, commands


def protocol_payload(args, checkpoint):
    return {
        "version": 2, "experiment": "ego_target_speed_sweep",
        "checkpoint": str(checkpoint), "speeds_mps": args.speeds,
        "episodes_per_speed": args.episodes_per_speed, "seed": args.seed,
        "evaluation_max_episode_steps": args.evaluation_max_episode_steps,
        "mode": "greedy" if args.greedy else "stochastic",
        "eval_router_temperature": args.eval_router_temperature,
        "start_jitter": {"longitudinal_m": 5., "lateral_m": .4, "yaw_deg": 5.},
        "ego_initial_speed": "unchanged",
        "target_speed_semantics": "BehaviorAgent.max_speed = speed_mps * 3.6 after every reset; actual speed may be lower",
    }


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def aggregate_results(output, commands, episodes_per_speed, speed_mode="initial"):
    if speed_mode not in {"initial", "target"}:
        raise ValueError("Unknown Ego speed mode: {}".format(speed_mode))
    config_speed_key = "ego_{}_speed_mps".format(speed_mode)
    row_speed_key = "ego_{}_speed_requested_mps".format(speed_mode)
    merged = {"eval_episode_metrics.csv": [], "paper_metrics.csv": []}
    summaries = {"eval_summary.csv": [], "paper_metrics_summary.csv": []}
    for speed, folder, _ in commands:
        config = json.loads((folder / "eval_run_config.json").read_text(encoding="utf-8"))
        if (config.get("status") != "complete" or config.get("episodes_completed") != episodes_per_speed
                or config.get(config_speed_key) != speed
                or (speed_mode == "target" and config.get("ego_initial_speed_mps") is not None)):
            raise RuntimeError("Incomplete or mismatched speed group: {}".format(folder))
        for name, target in merged.items():
            rows = read_rows(folder / name)
            if len(rows) != episodes_per_speed or {int(r['episode']) for r in rows} != set(range(episodes_per_speed)):
                raise RuntimeError("Missing/duplicate episode IDs: {}".format(folder / name))
            for row in rows:
                if float(row[row_speed_key]) != speed:
                    raise RuntimeError("Episode speed does not match group")
                if speed_mode == "target" and not math.isclose(
                        float(row['ego_behavior_max_speed_kmh']), speed * 3.6):
                    raise RuntimeError("Ego controller speed cap does not match group")
                # Older per-episode paper tables already contain this metric.
                # Backfill its explicit alias when aggregating those results.
                if name == 'paper_metrics.csv':
                    rc = float(row['ego_road_completion'])
                    if not math.isfinite(rc) or not 0.0 <= rc <= 1.0:
                        raise ValueError("Invalid Ego road completion in {}".format(folder))
                    row['RC'] = rc
                row['episode_within_speed'] = row['episode']
                row['episode'] = len(target)
                target.append(row)
        for name, target in summaries.items():
            rows = read_rows(folder / name)
            if len(rows) != 1:
                raise RuntimeError("Expected one summary row: {}".format(folder / name))
            rows[0][row_speed_key] = speed
            if name == 'paper_metrics_summary.csv' and 'Ego_RC' in rows[0]:
                rows[0]['RC'] = rows[0]['Ego_RC']
            target.extend(rows)
    for name, rows in merged.items():
        write_rows(output / name, rows)
    for name, rows in summaries.items():
        write_rows(output / ("by_speed_" + name), rows)
    paper = merged['paper_metrics.csv']
    def avg(key, rows=paper):
        values = [float(r[key]) for r in rows if r.get(key, '') != '']
        return sum(values) / len(values) if values else None
    hits = [r for r in paper if float(r['npc_to_ego_collision_flag']) > 0]
    overall = {
        "episodes": len(paper), "collision_episodes": len(hits),
        "CR": len(hits) / len(paper),
        "RC": avg('ego_road_completion'),
        "NPC_internal_collision_rate": avg('npc_internal_collision_flag'),
        "NPC_LDE_RMSE_m": avg('npc_lde_mean_m'),
        "RCBR": avg('team_rcbr'), "RCCS": avg('rccs_team_episode'),
        "Attacker_RCCS": avg('rccs_attacker_episode'),
        "TTFC_on_hit_s_mean": avg('ttfc_s', hits),
        "ego_speed_mode": speed_mode,
        "scope": "fixed evaluation configuration, {} speeds; not independent training seeds".format(speed_mode),
    }
    # Import the standalone metric helper without triggering CARLA/torch package imports.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        '_sweep_p95_tte', ROOT / 'src/cleanrl_mappo/utils/p95_tte.py')
    tte_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tte_module)
    overall.update(tte_module.summarize_tte_rows(paper))
    (output / 'overall_summary.json').write_text(json.dumps(overall, indent=2), encoding='utf-8')
    return overall


def main():
    args = parse_args()
    checkpoint, output, commands = build_commands(args)
    print("Ego speed caps (m/s):", args.speeds, "; spawn velocity unchanged", flush=True)
    print("Output:", output, flush=True)
    for speed, folder, command in commands:
        print("speed={:g} m/s -> {}".format(speed, folder), flush=True)
        print(" ".join(command), flush=True)
    if args.dry_run:
        return
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if args.carla_server:
        server = Path(args.carla_server).expanduser().resolve()
        if not server.is_file():
            raise FileNotFoundError(server)
        os.environ['CARLA_SERVER'] = str(server)
    protocol = protocol_payload(args, checkpoint)
    protocol_path = output / 'ego_target_speed_protocol.json'
    if protocol_path.is_file():
        if not args.resume:
            raise FileExistsError("Use a new output directory or --resume")
        if json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
            raise ValueError("Resume protocol does not match the existing sweep")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory contains files but no matching sweep protocol")
    output.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    from evaluate_mappo_routeaware import _run_supervised
    for speed, folder, command in commands:
        completed = folder / 'eval_run_config.json'
        if args.resume and completed.is_file():
            state = json.loads(completed.read_text(encoding='utf-8'))
            if (state.get('status') == 'complete'
                    and state.get('episodes_completed') == args.episodes_per_speed
                    and state.get('ego_target_speed_mps') == speed
                    and state.get('ego_initial_speed_mps') is None):
                continue
        _run_supervised(command, args.max_auto_restarts)
    print(json.dumps(aggregate_results(output, commands, args.episodes_per_speed, speed_mode="target"), indent=2), flush=True)


if __name__ == '__main__':
    main()
