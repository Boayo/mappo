"""Instrumentation installed only inside the new ablation evaluation child.

The standard evaluator and training processes never import/install these hooks.
CARLA is read, never ticked here. Samples are control-step endpoint observations.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

from cleanrl_mappo.utils.trajectory_ablation import (
    atomic_json, interpolate_candidate, mean_or_none, summarize_agent,
)


def case_seed(base, case):
    return (int(base) + int(case) * 1000003) % (2**31 - 1)


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def snapshot(raw):
    snap = raw.world.get_snapshot()
    return snap, int(snap.frame), float(snap.timestamp.elapsed_seconds)


def first_collision_frame(raw, start_frame):
    frames = [int(frame) for sensor in raw._collisions.values()
              for frame, _ in sensor.get_collision_history().items()
              if int(frame) > start_frame]
    return min(frames) if frames else None


class Instrumentation:
    def __init__(self, output_dir, base_seed, condition):
        self.output = Path(output_dir)
        self.base_seed = int(base_seed)
        self.condition = condition
        self.case = None
        self.next_case = None
        self.adapter = None
        self.rows = []
        self.pending = None
        self.step_index = 0
        self.committed = False
        self.first_observed_collision_frame = None

    def begin(self, adapter):
        self.adapter = adapter
        raw = adapter.env
        snap, self.start_frame, self.start_time = snapshot(raw)
        self.rows, self.pending = [], None
        self.step_index, self.committed = 0, False
        self.first_observed_collision_frame = None
        actors = {}
        for name, actor in sorted(raw._actors.items()):
            state = snap.find(actor.id)
            if state is None:
                raise RuntimeError(f"Actor {name} missing from initial snapshot")
            transform, velocity = state.get_transform(), state.get_velocity()
            actors[name] = {
                "blueprint": actor.type_id, "x": float(transform.location.x),
                "y": float(transform.location.y), "z": float(transform.location.z),
                "yaw": float(transform.rotation.yaw), "pitch": float(transform.rotation.pitch),
                "roll": float(transform.rotation.roll),
                "vx": float(velocity.x), "vy": float(velocity.y), "vz": float(velocity.z),
            }
        atomic_json(self.output / "tracking_cases" / f"case_{self.case:06d}_start.json", {
            "case_id": self.case, "case_seed": case_seed(self.base_seed, self.case),
            "map": raw.world.get_map().name, "actors": actors,
            "start_frame": self.start_frame, "start_sim_time_s": self.start_time,
            "scenario_episode_index": raw._scenario_instance.get("episode_index"),
            "configured_start_pos": raw._start_pos, "configured_end_pos": raw._end_pos,
        })

    def selected(self, config, generator, states, batch, routing):
        if self.adapter is None:
            raise RuntimeError("Control selected before instrumented reset")
        if self.pending is not None:
            raise RuntimeError("Unconsumed candidate execution interval")
        _, frame, sim_time = snapshot(self.adapter.env)
        selected = routing.selected_candidate_idx.detach().cpu().numpy()[0]
        # Templates are ordered around the middle candidate. Clipping can make
        # several actions identical; argmin(deviation) would then choose item 0.
        center = np.full(len(selected), batch.candidate_waypoints.shape[2] // 2, dtype=int)
        state = states.detach().cpu().numpy()[0]
        waypoints = batch.candidate_waypoints.detach().cpu().numpy()[0]
        actions = batch.candidate_backend_actions
        if actions is None:
            raise RuntimeError("Ablation requires explicit candidate backend actions")
        actions = actions.detach().cpu().numpy()[0]
        self.pending = []
        for slot, name in enumerate(config.controlled_agents):
            idx, cidx = int(selected[slot]), int(center[slot])
            if self.condition == "center" and idx != cidx:
                raise RuntimeError("Center ablation executed a non-center candidate")
            self.pending.append({
                "case_id": self.case, "step": self.step_index, "agent_id": name,
                "selected_index": idx, "center_index": cidx,
                "start_frame": frame, "start_sim_time_s": sim_time,
                "candidate_dt_s": float(generator.dt),
                "candidate_horizon_steps": int(waypoints.shape[2]),
                "initial_xy": state[slot, :2].astype(float).tolist(),
                "selected_waypoints_xy": waypoints[slot, idx, :, :2].astype(float).tolist(),
                "selected_backend_action": actions[slot, idx].astype(float).tolist(),
                "center_backend_action": actions[slot, cidx].astype(float).tolist(),
                "abs_delta_forward": float(abs(actions[slot, idx, 0] - actions[slot, cidx, 0])),
                "abs_delta_steer": float(abs(actions[slot, idx, 1] - actions[slot, cidx, 1])),
                "alive_at_start": not bool(self.adapter._agent_done.get(name, False)),
            })

    def after_step(self, result):
        if self.pending is None:
            raise RuntimeError("Environment step has no saved selected candidate")
        raw = self.adapter.env
        snap, frame, sim_time = snapshot(raw)
        infos = result[4]
        collision_frame = first_collision_frame(raw, self.start_frame)
        observed = any(float(info.get(key, 0) or 0) > 0 for info in infos.values()
                       for key in ("collision_to_ego", "collision_vehicles", "collision_other", "collision_pedestrians"))
        if collision_frame is None and observed and self.first_observed_collision_frame is None:
            # A delayed sensor callback must not make a collision step valid.
            self.first_observed_collision_frame = frame
        for row in self.pending:
            dt = sim_time - row["start_sim_time_s"]
            if dt <= 0:
                raise RuntimeError("Non-positive CARLA execution interval")
            target = interpolate_candidate(row["initial_xy"], row["selected_waypoints_xy"],
                                           row["candidate_dt_s"], dt)
            actor = raw._actors[row["agent_id"]]
            state = snap.find(actor.id)
            if state is None:
                raise RuntimeError("Actor disappeared from execution snapshot")
            location, velocity = state.get_transform().location, state.get_velocity()
            actual = [float(location.x), float(location.y)]
            row.update({
                "end_frame": frame, "end_sim_time_s": sim_time, "interval_s": dt,
                "target_xy": target, "actual_xy": actual,
                "tracking_error_m": math.hypot(actual[0] - target[0], actual[1] - target[1]),
                "speed_mps": math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2),
                "applied_env_action": self.last_actions[row["agent_id"]].tolist(),
            })
            # Retain every interpolation knot needed by this active interval,
            # not the 96-point tail that was superseded at the next decision.
            keep = min(len(row["selected_waypoints_xy"]), max(1, math.ceil(dt / row["candidate_dt_s"])))
            row["selected_waypoints_xy"] = row["selected_waypoints_xy"][:keep]
            self.rows.append(row)
        self.pending = None
        self.step_index += 1

    def commit(self):
        if self.case is None or self.committed:
            return
        raw = self.adapter.env
        _, end_frame, end_time = snapshot(raw)
        collision_frame = first_collision_frame(raw, self.start_frame)
        source = "sensor_frame" if collision_frame is not None else "none"
        if collision_frame is None and self.first_observed_collision_frame is not None:
            collision_frame = self.first_observed_collision_frame
            source = "info_first_observed_frame_conservative"
        agents = self.adapter.config.controlled_agents
        for row in self.rows:
            row["decision_valid"] = bool(row["alive_at_start"] and
                                         (collision_frame is None or row["start_frame"] < collision_frame))
            row["tracking_valid"] = bool(row["decision_valid"] and
                                         (collision_frame is None or row["end_frame"] < collision_frame))
        by_agent = {name: summarize_agent([r for r in self.rows if r["agent_id"] == name])
                    for name in agents}
        # Missing one vehicle is not silently replaced with zero or a smaller team.
        metric_keys = ("mean_tracking_error_m", "tracking_p95_m", "noncenter_selection_rate",
                       "mean_abs_delta_steer", "mean_abs_delta_forward", "mean_speed_mps",
                       "valid_tracking_duration_s", "valid_tracking_samples")
        team = {}
        for key in metric_keys:
            values = [by_agent[name][key] for name in agents]
            team[key] = mean_or_none(values) if all(v is not None for v in values) else None
        folder = self.output / "tracking_cases"
        atomic_json(folder / f"case_{self.case:06d}_metrics.json", {
            "case_id": self.case, "condition": self.condition, "by_agent": by_agent,
            "team": team, "first_collision_frame": collision_frame,
            "collision_time_source": source, "control_steps": self.step_index,
            "physical_episode_duration_s": end_time - self.start_time,
            "end_frame": end_frame, "sampling": "control_step_endpoint",
            "p95_definition": "inverse time-weighted empirical CDF; per-agent then equal team mean",
        })
        trace = folder / f"case_{self.case:06d}_trace.jsonl"
        tmp = trace.with_suffix(trace.suffix + ".tmp")
        tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in self.rows), encoding="utf-8")
        tmp.replace(trace)
        self.committed = True

    def install(self, cli):
        """Local child-process hooks; keep all originals for guaranteed restoration."""
        import torch
        inst = self
        self.originals = []
        def patch(obj, name, replacement):
            self.originals.append((obj, name, getattr(obj, name)))
            setattr(obj, name, replacement)
        reset, step = cli.TJunctionAdapter.reset, cli.TJunctionAdapter.step
        select = cli.select_routeaware_controls
        write = cli._write_csv_compatible
        route_for_execution = cli._routing_for_evaluation_execution

        def reset_hook(adapter, *args, **kwargs):
            if inst.next_case is None:
                path = inst.output / "eval_run_config.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                inst.next_case = int(data.get("episodes_completed", 0))
            inst.case = inst.next_case
            inst.next_case += 1
            seed_all(case_seed(inst.base_seed, inst.case))
            result = reset(adapter, *args, **kwargs)
            seed_all(case_seed(inst.base_seed, inst.case))
            inst.begin(adapter)
            return result

        def select_hook(config, generator, state_tensor, candidate_batch, routing, **kwargs):
            result = select(config, generator, state_tensor, candidate_batch, routing, **kwargs)
            inst.selected(config, generator, state_tensor, candidate_batch, routing)
            return result

        def step_hook(adapter, actions):
            inst.last_actions = {k: np.asarray(v, float) for k, v in actions.items()}
            result = step(adapter, actions)
            inst.after_step(result)
            return result

        def write_hook(path, rows):
            if Path(path).name == "paper_metrics.csv" and rows:
                if int(rows[-1]["episode"]) == inst.case:
                    inst.commit()
            return write(path, rows)

        patch(cli.TJunctionAdapter, "reset", reset_hook)
        patch(cli.TJunctionAdapter, "step", step_hook)
        patch(cli, "select_routeaware_controls", select_hook)
        patch(cli, "_write_csv_compatible", write_hook)
        def execution_hook(routing, force_eval_center_candidate):
            if inst.condition != "center":
                return route_for_execution(routing, force_eval_center_candidate)
            from dataclasses import replace
            idx = torch.full_like(routing.selected_candidate_idx, routing.route_scores.shape[-1] // 2)
            fields = {"selected_candidate_idx": idx, "best_candidate_idx": idx,
                      "selection_probs": torch.nn.functional.one_hot(idx, routing.route_scores.shape[-1]).to(routing.route_scores.dtype),
                      "selected_candidate_prob": torch.ones_like(routing.selected_route_score),
                      "selected_candidate_logprob": torch.zeros_like(routing.selected_route_score),
                      "selection_entropy": torch.zeros_like(routing.selected_route_score)}
            for selected_name, source_name in (("selected_route_score", "route_scores"),
                                              ("selected_risk_route_score", "risk_route_scores"),
                                              ("selected_augmented_route_score", "augmented_route_scores"),
                                              ("selected_goal_progress", "goal_progress"),
                                              ("selected_heading_alignment", "heading_alignment")):
                fields[selected_name] = getattr(routing, source_name).gather(-1, idx.unsqueeze(-1)).squeeze(-1)
            return replace(routing, **fields)
        patch(cli, "_routing_for_evaluation_execution", execution_hook)
        router_evaluate = cli.RouteAwareDynamicsRouter.evaluate
        def router_hook(router, *args, **kwargs):
            devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            seed = (case_seed(inst.base_seed, inst.case) + inst.step_index * 7919 + 104729) % (2**31 - 1)
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                if devices:
                    torch.cuda.manual_seed_all(seed)
                return router_evaluate(router, *args, **kwargs)
        patch(cli.RouteAwareDynamicsRouter, "evaluate", router_hook)
        # Actor sampling has its own per-case/per-step stream: the center arm
        # consumes no Router draw, which must not shift subsequent Actor draws.
        for name in ("get_action_and_value", "get_action_and_value_recurrent"):
            original = getattr(cli.MAPPOPolicyValueNet, name)
            def actor_hook(model, *args, _original=original, **kwargs):
                devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed((case_seed(inst.base_seed, inst.case) + inst.step_index * 7919) % (2**31 - 1))
                    if devices:
                        torch.cuda.manual_seed_all((case_seed(inst.base_seed, inst.case) + inst.step_index * 7919) % (2**31 - 1))
                    return _original(model, *args, **kwargs)
            patch(cli.MAPPOPolicyValueNet, name, actor_hook)

    def uninstall(self):
        for obj, name, original in reversed(self.originals):
            setattr(obj, name, original)
