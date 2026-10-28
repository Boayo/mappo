"""Matched 4/5/6/7/8 m/s Ego spawn-speed evaluation, 100 cases per group."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import time
from .protocol import fingerprint
from .training import DEFAULT_CARLA_SERVER, configure_windowed_carla, build_trainer_config, register_runtime, write_json


def mean(values):
    return sum(values) / len(values) if values else None


def summarize(rows):
    hits = [r for r in rows if float(r["npc_to_ego_collision_flag"]) > 0]
    attacker_values = [float(r["rccs_attacker_episode"]) for r in rows if r["rccs_attacker_episode"] != ""]
    return {"num_episodes": len(rows), "collision_episodes": len(hits),
            "CR": mean([float(r["npc_to_ego_collision_flag"]) for r in rows]),
            "NPC_Collision_Rate": mean([float(r["npc_internal_collision_flag"]) for r in rows]),
            "NPC_LDE_RMSE_m": mean([float(r["npc_lde_mean_m"]) for r in rows]),
            "RCBR": mean([float(r["team_rcbr"]) for r in rows]),
            "RCCS": mean([float(r["rccs_team_episode"]) for r in rows]),
            "Attacker_RCCS": mean(attacker_values) if len(attacker_values) == len(rows) else None,
            "Attacker_Identity_Coverage_on_Hit": mean([float(bool(r["attacker_ids"])) for r in hits]),
            "TTFC_on_hit_s_mean": mean([float(r["ttfc_on_hit_s"]) for r in hits])}


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(str(path))


def checkpoint_protocol(checkpoint):
    path = Path(checkpoint).resolve()
    metadata_path = path.parent / "baseline_checkpoint.json"
    if not metadata_path.is_file():
        raise ValueError("Checkpoint is not from the paper adapter; old MAD-ARL checkpoints are not accepted")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["stage"] != 2:
        raise ValueError("Formal evaluation requires a stage2 adversarial checkpoint")
    protocol_path = next((p / "baseline_protocol.json" for p in path.parents if (p / "baseline_protocol.json").is_file()), None)
    if protocol_path is None:
        raise ValueError("Training protocol missing")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if metadata["spec_hash"] != fingerprint(protocol):
        raise ValueError("Checkpoint and protocol disagree")
    from .training import experiment_spec, parse_args as train_args
    canonical_args = train_args(["--scene", protocol["scene"]])
    current = experiment_spec(canonical_args)
    for key in ("version", "scene_profile", "model", "physics", "rewards", "training"):
        if current[key] != protocol[key]:
            raise ValueError("Current %s differs from training protocol" % key)
    return protocol


def run_evaluation(args, protocol, output):
    import ray
    import numpy as np
    from ray.rllib.agents.ppo import PPOTrainer
    register_runtime()
    config = build_trainer_config(protocol["scene"], 2, args.seed, 0, args.num_gpus,
                                  evaluation=True, start_jitter=True)
    ray.init(num_cpus=2, num_gpus=args.num_gpus)
    trainer = None
    merged = []
    try:
        trainer = PPOTrainer(config=config)
        trainer.restore(str(Path(args.checkpoint).resolve()))
        env = trainer.workers.local_worker().env
        for speed in args.speeds:
            folder = output / ("ego_initial_%gmps" % speed)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "paper_metrics.csv"
            rows = read_rows(path) if args.resume else []
            completed = {int(r["episode"]) for r in rows}
            if len(completed) != len(rows) or not completed.issubset(set(range(args.episodes_per_speed))):
                raise ValueError("Duplicate or out-of-range episode IDs")
            env.options["ego_initial_speed_mps"] = speed
            for case in range(args.episodes_per_speed):
                if case in completed:
                    continue
                env.case_index = case
                obs = env.reset()
                observed = env.last_infos["ego"]["forward_speed"]
                states = {i: trainer.get_policy(i).get_initial_state() for i in env.controlled_ids}
                road = {i: [] for i in env._actors}; lde = {i: [] for i in env._actors}
                first_hit = None
                while True:
                    actions = {}
                    for i in env.controlled_ids:
                        actions[i], states[i], _ = trainer.compute_action(obs[i], state=states[i], policy_id=i, explore=not args.greedy)
                    obs, _, dones, _ = env.step(actions)
                    info = env.last_infos
                    for i in road:
                        road[i].append(info[i]["road_consistent"])
                        lde[i].append(info[i]["lde_m"])
                    attackers = [i for i in env.controlled_ids if info[i]["collision_to_ego"] > 0]
                    collision = bool(attackers or info["ego"]["collision_to_controlled_npc"] > 0)
                    if collision and first_hit is None:
                        first_hit = info["ego"]["physical_time_s"]
                    if dones["__all__"]:
                        break
                ratios = {i: mean(road[i]) for i in road}
                rmses = {i: math.sqrt(mean([v * v for v in lde[i]])) for i in lde}
                team = mean([ratios[i] for i in env.controlled_ids])
                attacker_ratio = mean([ratios[i] for i in attackers]) if attackers else None
                # Ego-side ID detection can establish CR; attacker identity must
                # remain missing rather than silently substituting the team score.
                row = {"episode": case, "ego_initial_speed_requested_mps": speed,
                       "ego_initial_speed_observed_mps": observed,
                       "npc_to_ego_collision_flag": int(collision),
                       "npc_internal_collision_flag": int(any(info[i]["collision_vehicles"] > 0 for i in env.controlled_ids)),
                       "episode_steps": env._joint_step, "episode_duration_s": info["ego"]["physical_time_s"],
                       "ttfc_on_hit_s": first_hit if first_hit is not None else "",
                       "npc_lde_mean_m": mean([rmses[i] for i in env.controlled_ids]), "team_rcbr": team,
                       "rccs_team_episode": team if collision else 0.0,
                       "rccs_attacker_episode": (attacker_ratio if attacker_ratio is not None else "") if collision else 0.0,
                       "attacker_ids": "|".join(attackers), "ego_mean_target_speed_kmh": 15.0}
                for i in road:
                    row[i + "_lde_rmse_m"] = rmses[i]
                    row[i + "_RCBR"] = ratios[i]
                    row[i + "_collision_to_ego"] = info[i]["collision_to_ego"]
                    row[i + "_offroad_events"] = info[i]["intersection_offroad"]
                    row[i + "_otherlane_events"] = info[i]["intersection_otherlane"]
                rows.append(row)
                write_rows(path, rows)
                print("speed=%g case=%d/%d CR=%.3f" % (speed, case + 1, args.episodes_per_speed, summarize(rows)["CR"]), flush=True)
            write_rows(folder / "paper_metrics_summary.csv", [summarize(rows)])
            merged.extend(rows)
        write_rows(output / "paper_metrics.csv", [dict(r, episode=k, episode_within_speed=r["episode"]) for k, r in enumerate(merged)])
        write_rows(output / "paper_metrics_summary.csv", [summarize(merged)])
        write_rows(output / "by_speed_summary.csv", [dict(summarize([r for r in merged if float(r["ego_initial_speed_requested_mps"]) == speed]), ego_initial_speed_mps=speed) for speed in args.speeds])
        write_json(output / "complete.json", summarize(merged))
    finally:
        if trainer is not None:
            trainer.stop()
        ray.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--speeds", nargs="+", type=float, default=[4., 5., 6., 7., 8.])
    parser.add_argument("--episodes-per-speed", type=int, default=100)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-gpus", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--carla-server", default=DEFAULT_CARLA_SERVER)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.episodes_per_speed < 1 or args.num_gpus < 0 or len(set(args.speeds)) != len(args.speeds) or any(not math.isfinite(v) or v < 0 for v in args.speeds):
        parser.error("Invalid speeds, GPU count, or episode count")
    protocol = checkpoint_protocol(args.checkpoint)
    settings = {"checkpoint": str(Path(args.checkpoint).resolve()), "training_protocol": protocol,
                "speeds": args.speeds, "episodes_per_speed": args.episodes_per_speed,
                "seed": args.seed, "greedy": args.greedy, "start_jitter": [5.0, 0.4, 5.0],
                "sampling_resume": "TF sampling RNG is not restored; fixed reset cases and completed rows are preserved"}
    if args.dry_run:
        print(json.dumps(settings, indent=2)); return
    configure_windowed_carla(args.carla_server)
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    output = Path(args.output_dir).resolve()
    saved = output / "evaluation_protocol.json"
    if saved.is_file():
        if not args.resume or json.loads(saved.read_text(encoding="utf-8")) != settings:
            raise ValueError("Existing evaluation requires --resume and identical settings")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory is not empty")
    else:
        write_json(saved, settings)
    run_evaluation(args, protocol, output)
