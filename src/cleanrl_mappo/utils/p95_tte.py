"""Evaluation-only, frame-aligned selected-candidate tracking error (metres).

No interpolation, no collision filtering, no RNG or simulator stepping.
"""
from collections import Counter
import json
import math

import numpy as np

ALIGNMENT_VERSION = "selected_candidate_world_frame_v1"


def tracking_error_applicable(config, evaluation_policy="mappo"):
    """Direct control has no selected-trajectory reference for this metric."""
    return evaluation_policy == "mappo" and bool(getattr(config, "candidate_generation_enabled", True))


def _finite(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _xy(info):
    if not isinstance(info, dict):
        return None
    x, y = _finite(info.get("x")), _finite(info.get("y"))
    return None if x is None or y is None else (x, y)


def stamp_tracking_observation(raw_env, actor_id, measurement):
    """Annotate existing coordinates; never replace them or advance the world."""
    if not getattr(raw_env, "_p95_tte_enabled", False):
        return
    stamp = {"valid": False}
    measurement["tte_observation"] = stamp
    try:
        if not raw_env._sync_server:
            stamp["reason"] = "asynchronous_world"
            return
        snapshot = raw_env.world.get_snapshot()
        actor_state = snapshot.find(raw_env._actors[actor_id].id)
        position = _xy(measurement)
        if actor_state is None or position is None:
            stamp["reason"] = "missing_snapshot_position"
            return
        location = actor_state.get_transform().location
        if not all(math.isfinite(float(v)) for v in (location.x, location.y)):
            stamp["reason"] = "invalid_snapshot_position"
            return
        if math.hypot(position[0] - location.x, position[1] - location.y) > 1e-4:
            stamp["reason"] = "snapshot_position_mismatch"
            return
        stamp.update(valid=True, frame=int(snapshot.frame),
                     elapsed_s=float(snapshot.timestamp.elapsed_seconds),
                     delta_s=float(snapshot.timestamp.delta_seconds))
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        stamp["reason"] = "unavailable_world_snapshot"


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def capture_selected_references(batch, execution_routing, agents, source_infos,
                                states, active_agents, candidate_dt):
    """Capture the actual selected original trajectory and its input-state time."""
    waypoints = _array(batch.candidate_waypoints)
    indices = _array(execution_routing.selected_candidate_idx)
    states = _array(states)
    if (waypoints.ndim != 5 or waypoints.shape[0] != 1
            or waypoints.shape[1] != len(agents) or waypoints.shape[-1] < 2
            or indices.shape != (1, len(agents))
            or states.ndim != 3 or states.shape[:2] != (1, len(agents)) or states.shape[-1] < 2):
        raise ValueError("P95-TTE requires [1, agents, candidates, horizon, xy...] and executed indices")
    references = {}
    for slot, agent in enumerate(agents):
        reference = {"invalid": None, "dt": candidate_dt}
        references[agent] = reference
        if not active_agents.get(agent, False):
            reference["invalid"] = "inactive_agent"
            continue
        index = _finite(indices[0, slot])
        if index is None or index != int(index) or not 0 <= index < waypoints.shape[2]:
            reference["invalid"] = "invalid_executed_candidate"
            continue
        info = source_infos.get(agent, {}) or {}
        source_xy = _xy(info)
        if (source_xy is None or states.shape[:2] != (1, len(agents))
                or not np.all(np.isfinite(states[0, slot, :2]))
                or not np.allclose(states[0, slot, :2], source_xy, rtol=0, atol=1e-3)):
            reference["invalid"] = "missing_or_mismatched_source_position"
            continue
        reference.update(stamp=dict(info.get("tte_observation", {}) or {}),
                         waypoints=waypoints[0, slot, int(index), :, :2].copy())
    return references


def aligned_tracking_error(reference, info):
    """Return (error, reason, prediction_steps); missing values never become zero."""
    if reference.get("invalid"):
        return None, reference["invalid"], None
    if not isinstance(info, dict) or info.get("padded"):
        return None, "missing_or_padded_feedback", None
    if not info.get("tte_action_executed", False):
        return None, "candidate_action_not_executed", None
    actual = _xy(info)
    if actual is None:
        return None, "invalid_actual_position", None
    start = reference.get("stamp", {})
    end = info.get("tte_observation", {}) or {}
    if not start.get("valid") or not end.get("valid"):
        return None, "invalid_world_timestamp", None
    dt = _finite(reference.get("dt"))
    t0, t1 = _finite(start.get("elapsed_s")), _finite(end.get("elapsed_s"))
    f0, f1 = _finite(start.get("frame")), _finite(end.get("frame"))
    if (dt is None or dt <= 0 or t0 is None or t1 is None
            or f0 is None or f1 is None or f0 != int(f0) or f1 != int(f1)):
        return None, "invalid_world_timestamp", None
    steps = int(f1 - f0)
    if steps < 1 or t1 <= t0:
        return None, "nonpositive_execution_interval", None
    deltas = [_finite(start.get("delta_s")), _finite(end.get("delta_s"))]
    if (any(d is None or not math.isclose(d, dt, rel_tol=1e-6, abs_tol=1e-7) for d in deltas)
            or not math.isclose(t1 - t0, steps * dt, rel_tol=1e-6, abs_tol=1e-5)):
        return None, "unaligned_world_interval", None
    waypoints = reference["waypoints"]
    if steps > len(waypoints):
        return None, "prediction_horizon_exceeded", None
    predicted = waypoints[steps - 1]
    if not np.all(np.isfinite(predicted)):
        return None, "invalid_predicted_position", None
    error = math.hypot(actual[0] - predicted[0], actual[1] - predicted[1])
    if not math.isfinite(error):
        return None, "invalid_tracking_error", None
    return error, None, steps


def _p95(values):
    return float(np.percentile(values, 95)) if values else None


class EpisodeTrackingError:
    def __init__(self, agents, enabled=True):
        self.agents = list(agents)
        self.enabled = enabled
        self.errors = {agent: [] for agent in agents}
        self.skips = {agent: Counter() for agent in agents}
        self.steps = {agent: Counter() for agent in agents}

    def record(self, references, infos):
        if not self.enabled:
            return
        for agent in self.agents:
            error, reason, steps = aligned_tracking_error(references[agent], infos.get(agent))
            if error is None:
                self.skips[agent][reason] += 1
            else:
                self.errors[agent].append(error)
                self.steps[agent][str(steps)] += 1

    def fields(self):
        errors = [value for agent in self.agents for value in self.errors[agent]]
        skips, steps = Counter(), Counter()
        for agent in self.agents:
            skips.update(self.skips[agent])
            steps.update(self.steps[agent])
        result = {"p95_tte_m": _p95(errors), "tte_valid_samples": len(errors),
                  "tte_skipped_samples": sum(skips.values()),
                  "tte_skip_reasons_json": json.dumps(dict(skips), sort_keys=True),
                  "tte_reference_steps_json": json.dumps(dict(steps), sort_keys=True),
                  "tte_alignment_version": ALIGNMENT_VERSION if self.enabled else None}
        for agent in self.agents:
            result.update({agent + "_p95_tte_m": _p95(self.errors[agent]),
                           agent + "_tte_valid_samples": len(self.errors[agent]),
                           agent + "_tte_skipped_samples": sum(self.skips[agent].values())})
        return result


def summarize_tte_rows(rows, agents=None):
    """Equal episode weighting; supports legacy recovery rows and CSV strings."""
    if agents is None:
        agents = sorted({key[:-len("_p95_tte_m")] for row in rows for key in row
                         if key.endswith("_p95_tte_m")})
    result = {}
    for prefix in [""] + [agent + "_" for agent in agents]:
        values = [_finite(row.get(prefix + "p95_tte_m")) for row in rows]
        values = [value for value in values if value is not None]
        result[prefix + "mean_p95_tte_m"] = sum(values) / len(values) if values else None
        result[prefix + "tte_valid_episodes"] = len(values)
        for field in ("tte_valid_samples", "tte_skipped_samples"):
            result[prefix + field] = sum(int(_finite(row.get(prefix + field)) or 0) for row in rows)
    result["tte_episodes_without_valid_samples"] = len(rows) - result["tte_valid_episodes"]
    reasons, steps = Counter(), Counter()
    for row in rows:
        for field, target in (("tte_skip_reasons_json", reasons), ("tte_reference_steps_json", steps)):
            payload = row.get(field)
            if payload:
                target.update(json.loads(payload))
    result["tte_skip_reasons_json"] = json.dumps(dict(reasons), sort_keys=True)
    result["tte_reference_steps_json"] = json.dumps(dict(steps), sort_keys=True)
    return result
