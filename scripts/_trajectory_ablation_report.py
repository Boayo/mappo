"""Offline matched-case report. Intervals describe testing fixed checkpoints."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from cleanrl_mappo.utils.trajectory_ablation import atomic_json, mean_or_none

TRACKING = ("mean_tracking_error_m", "tracking_p95_m", "noncenter_selection_rate",
            "mean_abs_delta_steer", "mean_abs_delta_forward", "mean_speed_mps",
            "valid_tracking_duration_s", "valid_tracking_samples")
SCENE = {"cr": "cr_flag", "npc_internal_collision_rate": "npc_internal_collision_flag",
         "road_deviation_rmse_m": "npc_lde_mean_m", "rccs": "rccs_team_episode"}


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def float_or_none(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def paired_summary(a, b, seed, repeats=5000):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return {"n_pairs": 0, "critic_mean": None, "center_mean": None,
                "delta_critic_minus_center": None, "delta_ci95": None}
    array = np.asarray(pairs, float)
    delta = array[:, 0] - array[:, 1]
    rng = np.random.default_rng(seed)
    boots = np.empty(repeats)
    for begin in range(0, repeats, 100):
        size = min(100, repeats - begin)
        boots[begin:begin + size] = delta[rng.integers(0, len(delta), (size, len(delta)))].mean(1)
    return {"n_pairs": len(pairs), "critic_mean": float(array[:, 0].mean()),
            "center_mean": float(array[:, 1].mean()),
            "delta_critic_minus_center": float(delta.mean()),
            "delta_ci95": np.quantile(boots, [.025, .975]).tolist()}


def start_difference(a, b):
    if a["case_seed"] != b["case_seed"] or a["map"] != b["map"]:
        return "seed_or_map_mismatch"
    if a["scenario_episode_index"] != b["scenario_episode_index"]:
        return "scenario_index_mismatch"
    if set(a["actors"]) != set(b["actors"]):
        return "actor_set_mismatch"
    for name, x in a["actors"].items():
        y = b["actors"][name]
        if x["blueprint"] != y["blueprint"]:
            return "blueprint_mismatch"
        if math.sqrt(sum((x[k] - y[k])**2 for k in ("x", "y", "z"))) > .001:
            return "start_position_mismatch"
        for k in ("yaw", "pitch", "roll"):
            if abs((x[k] - y[k] + 180) % 360 - 180) > .001:
                return "start_rotation_mismatch"
        if math.sqrt(sum((x[k] - y[k])**2 for k in ("vx", "vy", "vz"))) > .001:
            return "start_velocity_mismatch"
    if a["configured_start_pos"] != b["configured_start_pos"] or a["configured_end_pos"] != b["configured_end_pos"]:
        return "route_configuration_mismatch"
    return "ok"


def analyze(root):
    root = Path(root)
    protocol = json.loads((root / "ablation_protocol.json").read_text(encoding="utf-8"))
    tables = {}
    for condition in ("critic", "center"):
        with (root / condition / "paper_metrics.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = [int(r["episode"]) for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate episode IDs")
        tables[condition] = {int(r["episode"]): r for r in rows}
    manifest, paired_rows, vehicles = [], [], []
    values = {k: ([], []) for k in (*TRACKING, *SCENE)}
    condition_teams = {c: [] for c in tables}
    for case in range(protocol["episodes"]):
        row = {"case_id": case}
        loaded = {}
        try:
            for condition in tables:
                if case not in tables[condition]:
                    raise FileNotFoundError("missing paper_metrics episode")
                folder = root / condition / "tracking_cases"
                loaded[condition] = (
                    json.loads((folder / f"case_{case:06d}_start.json").read_text(encoding="utf-8")),
                    json.loads((folder / f"case_{case:06d}_metrics.json").read_text(encoding="utf-8")))
            reason = start_difference(loaded["critic"][0], loaded["center"][0])
        except FileNotFoundError:
            reason = "missing_case_output"
        row.update({"pair_valid": reason == "ok", "pair_reason": reason})
        manifest.append(dict(row))
        if reason != "ok":
            continue
        for condition, (_, metrics) in loaded.items():
            if metrics["case_id"] != case or metrics["condition"] != condition:
                raise ValueError("Tracking case identity mismatch")
            team = metrics["team"]
            if condition == "center" and team["noncenter_selection_rate"] not in (0.0, None):
                raise ValueError("B executed non-center candidates")
            condition_teams[condition].append(team)
            for agent, agent_metrics in metrics["by_agent"].items():
                vehicles.append({"condition": condition, "case_id": case, "agent_id": agent,
                                 "blueprint": loaded[condition][0]["actors"][agent]["blueprint"],
                                 **agent_metrics})
            for key in TRACKING:
                row[f"{condition}_{key}"] = team[key]
            for key, field in SCENE.items():
                row[f"{condition}_{key}"] = float_or_none(tables[condition][case].get(field))
            row[f"{condition}_physical_episode_duration_s"] = metrics["physical_episode_duration_s"]
        for key in values:
            a, b = row[f"critic_{key}"], row[f"center_{key}"]
            values[key][0].append(a)
            values[key][1].append(b)
            row[f"delta_{key}"] = a - b if a is not None and b is not None else None
        paired_rows.append(row)
    summaries = {k: paired_summary(*v, protocol["base_seed"] + i)
                 for i, (k, v) in enumerate(values.items())}
    main = []
    for condition in tables:
        main.append({"method": condition, "paired_cases": len(paired_rows),
                     **{k: mean_or_none(r[f"{condition}_{k}"] for r in paired_rows) for k in values},
                     "mean_physical_episode_duration_s": mean_or_none(r[f"{condition}_physical_episode_duration_s"] for r in paired_rows),
                     "missing_tracking_cases": sum(t["mean_tracking_error_m"] is None for t in condition_teams[condition]),
                     "sampling": "control_step_endpoint"})
    by_vehicle = []
    for condition in tables:
        for agent in sorted({r["agent_id"] for r in vehicles}):
            sub = [r for r in vehicles if r["condition"] == condition and r["agent_id"] == agent]
            by_vehicle.append({"method": condition, "agent_id": agent,
                               "blueprint": sub[0]["blueprint"] if sub else None,
                               "cases": len(sub), **{k: mean_or_none(r.get(k) for r in sub) for k in TRACKING}})
    summary = {
        "status": "complete" if len(paired_rows) == protocol["episodes"] else "incomplete_pairs",
        "stage": protocol["stage"], "scope": protocol["scope"],
        "valid_pairs": len(paired_rows), "invalid_pairs": protocol["episodes"] - len(paired_rows),
        "metrics": summaries, "main_table": main, "by_vehicle": by_vehicle,
        "interpretation": "CI describes matched test cases of fixed checkpoints, not cross-training-seed stability. No automatic efficacy verdict.",
        "tracking_aggregation": "time-weighted within agent/episode; equal agents then equal episodes; missing is not zero",
        "p95": "inverse time-weighted empirical CDF within agent/episode; then equal averaging",
    }
    write_csv(root / "paired_case_manifest.csv", manifest)
    write_csv(root / "paired_episode_metrics.csv", paired_rows)
    write_csv(root / "ablation_main_table.csv", main)
    write_csv(root / "ablation_vehicle_metrics.csv", vehicles)
    write_csv(root / "ablation_vehicle_summary.csv", by_vehicle)
    atomic_json(root / "ablation_summary.json", summary)
    return summary
