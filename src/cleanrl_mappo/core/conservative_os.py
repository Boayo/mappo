"""Custom, non-adversarial route navigation with explicit Ego priority.

This is not a reproduction of AMACollision's OS and is not a safety guarantee.
The prediction is a conservative geometric approximation, not a vehicle model.
No CARLA import is required; the controller accepts CARLA-compatible objects.
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


IMPLEMENTATION_VERSION = "ego_priority_route_prediction_v1"


@dataclass(frozen=True)
class Settings:
    prediction_horizon_s: float = 4.0
    prediction_step_s: float = 0.1
    release_gap_s: float = 1.0
    prediction_accel_mps2: float = 2.5
    braking_deceleration_mps2: float = 3.0
    reaction_time_s: float = 0.3
    safety_margin_m: float = 1.0
    approach_speed_mps: float = 2.0
    approach_distance_m: float = 20.0
    emergency_brake: float = 1.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError("{} must be finite and positive".format(key))
        if self.prediction_step_s > self.prediction_horizon_s:
            raise ValueError("prediction step exceeds horizon")
        if self.emergency_brake > 1:
            raise ValueError("emergency_brake must not exceed 1")


@dataclass(frozen=True)
class Motion:
    position: tuple
    speed: float
    radius: float
    route: tuple
    speed_ceiling: float


def future_position(motion, t, accel=0.0):
    """Move along a polyline, including a bounded acceleration hypothesis."""
    speed = max(0.0, motion.speed)
    ceiling = max(speed, motion.speed_ceiling)
    accel_time = min(t, max(0.0, (ceiling - speed) / accel)) if accel > 0 else 0.0
    distance = (
        speed * t + accel * accel_time * (t - 0.5 * accel_time)
        if accel > 0 else speed * t
    )
    point = motion.position
    for target in motion.route:
        length = math.hypot(target[0] - point[0], target[1] - point[1])
        if length > 1e-8:
            if distance <= length:
                ratio = distance / length
                return (point[0] + ratio * (target[0] - point[0]),
                        point[1] + ratio * (target[1] - point[1]))
            distance -= length
        point = target
    # Stay at the route end rather than extrapolate outside the legal route.
    return point


def predict_conflict(npc, ego, settings):
    """Find overlapping route occupancy, allowing a one-second arrival gap.

    Test both constant-speed and accelerating Ego hypotheses. A stationary Ego
    remains an obstacle under the former; predicting its departure alone would
    incorrectly release a waiting NPC. Return earliest NPC arrival and distance.
    """
    if not npc.route or not ego.route:
        return {"time_s": 0.0, "distance_m": 0.0, "reason": "route_unavailable"}
    times = [i * settings.prediction_step_s for i in range(
        int(math.ceil(settings.prediction_horizon_s / settings.prediction_step_s)) + 1
    ) if i * settings.prediction_step_s <= settings.prediction_horizon_s]
    clearance = npc.radius + ego.radius + settings.safety_margin_m
    ego_predictions = [
        (t, future_position(ego, t, accel))
        for accel in (0.0, settings.prediction_accel_mps2) for t in times
    ]
    distance = 0.0
    previous = npc.position
    for t in times:
        point = future_position(npc, t, settings.prediction_accel_mps2)
        distance += math.hypot(point[0] - previous[0], point[1] - previous[1])
        previous = point
        for ego_t, ego_point in ego_predictions:
            if abs(t - ego_t) <= settings.release_gap_s:
                if math.hypot(point[0] - ego_point[0], point[1] - ego_point[1]) <= clearance:
                    return {"time_s": t, "distance_m": distance, "reason": "route_occupancy_conflict"}
    return None


class YieldState:
    def __init__(self, settings):
        self.settings = settings
        self.last_conflict_s = None
        self.state = "CRUISE"

    def decide(self, now, speed, ceiling, conflict, inside_junction):
        s = self.settings
        stopping_distance = speed * s.reaction_time_s + speed * speed / (2 * s.braking_deceleration_mps2)
        stop_time = s.reaction_time_s + speed / s.braking_deceleration_mps2
        if conflict is not None:
            self.last_conflict_s = now
            distance = conflict["distance_m"]
            if conflict["reason"] == "route_unavailable":
                self.state, target, brake = "WAIT", 0.0, s.emergency_brake
            elif conflict["time_s"] <= stop_time or distance <= stopping_distance:
                self.state, target, brake = "EMERGENCY", 0.0, s.emergency_brake
            elif inside_junction:
                self.state, target, brake = "CLEAR", ceiling, 0.0
            elif distance <= stopping_distance + s.safety_margin_m + 2.0:
                self.state, target, brake = "WAIT", 0.0, s.emergency_brake
            else:
                self.state = "APPROACH"
                target = min(ceiling, s.approach_speed_mps,
                             math.sqrt(2 * s.braking_deceleration_mps2 * max(0.0, distance - s.safety_margin_m)))
                brake = 0.0
        elif self.last_conflict_s is not None and now - self.last_conflict_s < s.release_gap_s and not inside_junction:
            self.state, target, brake = "WAIT", 0.0, s.emergency_brake
        else:
            self.state, target, brake = ("CLEAR" if inside_junction else "CRUISE"), ceiling, 0.0
        return {"state": self.state, "target_speed_mps": target, "brake_override": brake,
                "stopping_distance_m": stopping_distance,
                "reason": conflict["reason"] if conflict else "release_hold" if self.state == "WAIT" else "clear"}


def _route(actor, agent):
    plan = list(agent.get_local_planner().get_plan())
    points = [(float(wp.transform.location.x), float(wp.transform.location.y)) for wp, _ in plan]
    if not points:
        return ()
    loc = actor.get_location()
    nearest = min(range(len(points)), key=lambda i: math.hypot(points[i][0] - loc.x, points[i][1] - loc.y))
    # The nearest waypoint may be behind the actor. Start at its projection on
    # the nearest route segment, then keep only the forward route portion.
    candidates = []
    for i in range(max(0, nearest - 1), min(len(points) - 1, nearest + 1)):
        a, b = points[i], points[i + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        norm = dx * dx + dy * dy
        u = min(1.0, max(0.0, ((loc.x - a[0]) * dx + (loc.y - a[1]) * dy) / norm)) if norm else 0.0
        projected = (a[0] + u * dx, a[1] + u * dy)
        candidates.append((math.hypot(projected[0] - loc.x, projected[1] - loc.y), i, projected))
    if candidates:
        _, i, projected = min(candidates)
        return tuple([projected] + points[i + 1:])
    return tuple(points[nearest:])


def _motion(actor, agent, ceiling):
    loc, velocity = actor.get_location(), actor.get_velocity()
    extent = actor.bounding_box.extent
    return Motion((float(loc.x), float(loc.y)), math.hypot(velocity.x, velocity.y),
                  math.hypot(extent.x, extent.y), _route(actor, agent), ceiling)


class ConservativeOS:
    def __init__(self, raw_env, agents, target_speeds_kmh, output_dir, episode, settings=None):
        self.settings = settings or Settings()
        self.env, self.agents = raw_env, agents
        self.ceilings = {key: value / 3.6 for key, value in target_speeds_kmh.items()}
        self.states = {key: YieldState(self.settings) for key in agents}
        self.origin = self.env.world.get_snapshot().timestamp.elapsed_seconds
        self.trace = Path(output_dir) / "conservative_os_traces" / "episode_{:06d}.jsonl".format(episode)
        self.trace.parent.mkdir(parents=True, exist_ok=True)
        self.trace.write_text("", encoding="utf-8")  # Replace an interrupted episode on retry.
        self.pending = []
        self.last_time = self.origin
        self.control_dt = max(0.001, float(raw_env._fixed_delta_seconds) * len(raw_env._actors))
        self.wait_seconds = {key: 0.0 for key in agents}
        self.episode = episode

    def controls(self, ego_id):
        now = self.env.world.get_snapshot().timestamp.elapsed_seconds
        ego_actor = self.env._actors[ego_id]
        ego_agent = self.env._behavior_agents[ego_id]
        ego_ceiling = float(getattr(getattr(ego_agent, "_behavior", None), "max_speed", 15.0)) / 3.6
        ego = _motion(ego_actor, ego_agent, ego_ceiling)
        controls, self.pending = {}, []
        for key, agent in self.agents.items():
            planner = agent.get_local_planner()
            # In this backend one joint step advances several world ticks.
            # Use the measured joint interval for both PID controllers. Calling
            # change_lateral_PID() is avoided because the bundled helper writes
            # to its longitudinal controller by mistake.
            for controller, params in (
                (planner._vehicle_controller._lon_controller, planner._args_longitudinal_dict),
                (planner._vehicle_controller._lat_controller, planner._args_lateral_dict),
            ):
                controller.change_parameters(**dict(params, dt=self.control_dt))
            actor = self.env._actors[key]
            npc = _motion(actor, agent, self.ceilings[key])
            waypoint = actor.get_world().get_map().get_waypoint(actor.get_location())
            inside = bool(waypoint and waypoint.is_junction)
            conflict = predict_conflict(npc, ego, self.settings)
            decision = self.states[key].decide(now, npc.speed, self.ceilings[key], conflict, inside)
            target = decision["target_speed_mps"]
            if not inside and waypoint is not None:
                # Reduce speed before entering any junction, even without a
                # currently predicted conflict. BasicAgent still handles hazards.
                for wp, _ in agent.get_local_planner().get_plan():
                    if wp.is_junction:
                        d = math.hypot(wp.transform.location.x - npc.position[0], wp.transform.location.y - npc.position[1])
                        if d <= self.settings.approach_distance_m:
                            target = min(target, self.settings.approach_speed_mps)
                        break
            agent.set_target_speed(target * 3.6)
            control = agent.run_step()
            if decision["brake_override"] > 0:
                control.throttle = 0.0
                control.brake = max(float(control.brake), decision["brake_override"])
            controls[key] = control
            self.pending.append({"episode": self.episode, "agent_id": key,
                                 "sim_time_before_s": now, "elapsed_before_s": now - self.origin,
                                 "position_xy": npc.position, "ego_position_xy": ego.position,
                                 "horizontal_speed_mps": npc.speed, "ego_horizontal_speed_mps": ego.speed,
                                 "inside_junction": inside, "conflict": conflict, **decision,
                                 "pid_dt_s": self.control_dt,
                                 "target_speed_mps": target, "throttle": float(control.throttle),
                                 "brake": float(control.brake), "steer": float(control.steer)})
        return controls

    def record_step(self, step):
        snapshot = self.env.world.get_snapshot()
        now = snapshot.timestamp.elapsed_seconds
        dt = max(0.0, now - self.last_time)
        if dt > 0:
            self.control_dt = dt
        with self.trace.open("a", encoding="utf-8") as handle:
            for row in self.pending:
                actor = self.env._actors[row["agent_id"]]
                applied = actor.get_control()
                row.update({"step": step, "frame_after": snapshot.frame, "sim_time_after_s": now,
                            "elapsed_after_s": now - self.origin, "actual_joint_step_s": dt,
                            "applied_throttle": float(applied.throttle), "applied_brake": float(applied.brake),
                            "applied_steer": float(applied.steer)})
                if row["state"] in ("WAIT", "EMERGENCY"):
                    self.wait_seconds[row["agent_id"]] += dt
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        self.last_time = now

    def episode_metrics(self):
        return {"physical_episode_duration_s": max(0.0, self.last_time - self.origin),
                **{key + "_conservative_wait_s": seconds for key, seconds in self.wait_seconds.items()}}
