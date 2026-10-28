"""CARLA adapter: independent NPC policies, one world tick per joint action."""

import copy
import json
import os
from pathlib import Path
import math
import random
import time
import numpy as np
import carla
from gym.spaces import Box, Dict, Tuple
from macad_gym.carla.multi_env import MultiCarlaEnv
from macad_gym.core.sensors.utils import preprocess_image
from macad_gym.carla.PythonAPI.agents.tools.misc import calculate_lateral_distance
from .protocol import build_env_config, measurement_vector, profile, reward_components
from .road_metrics import road_consistency_measurement
from .hud import HUD
from macad_gym.carla import multi_env as legacy_runtime

# Use the font-safe HUD in this baseline process without editing the release.
legacy_runtime.HUD = HUD
legacy_runtime.MAP_TO_COORDS_MAPPING.setdefault("Town03_Opt", legacy_runtime.MAP_TO_COORDS_MAPPING["Town03"])


class PaperAMACollisionEnv(MultiCarlaEnv):
    def __init__(self, options):
        self.options = dict(options)
        self.stage = int(options.get("stage", 2))
        self.scene = options["scene"]
        self.scene_profile = profile(self.scene)
        self.controlled_ids = tuple(i for i in self.scene_profile["vehicles"] if i != "ego")
        self.case_index = int(options.get("case_index", 0))
        self._joint_step = 0
        self.last_infos = {}
        self.configs = build_env_config(self.scene, self.stage, options.get("evaluation", False))
        super(PaperAMACollisionEnv, self).__init__(self.configs)
        self.action_space = Dict({i: Box(-1.0, 1.0, shape=(2,), dtype=np.float32) for i in self.controlled_ids})
        self.observation_space = Dict({i: Tuple((
            Box(0.0, 1.0, shape=(88, 200, 3), dtype=np.float32),
            Box(-1.0, 1.0, shape=(10,), dtype=np.float32))) for i in self.controlled_ids})

    def seed(self, seed=None):
        self.options["seed"] = int(seed or 1)
        return [self.options["seed"]]

    def _init_server(self):
        super(PaperAMACollisionEnv, self)._init_server()
        directory = os.environ.get("AMACOLLISION_CARLA_STATE_DIR")
        if directory and self._server_process:
            destination = Path(directory)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / ("carla_%d.json" % self._server_process.pid)).write_text(
                json.dumps({"pid": self._server_process.pid}), encoding="utf-8")

    def _spawn_new_actor(self, actor_id):
        start = list(self._start_pos[actor_id])
        location = carla.Location(x=start[0], y=start[1], z=start[2])
        waypoint = self.world.get_map().get_waypoint(location, project_to_road=True)
        rotation = waypoint.transform.rotation
        if len(start) > 3:
            rotation.yaw = start[3]
        if self.options.get("evaluation", False) and self.options.get("start_jitter", True):
            key = "%d:%d:%s" % (self.options.get("seed", 1), self.case_index, actor_id)
            longitudinal = random.Random(key).uniform(-5.0, 5.0)
            rng = random.Random(key)  # Preserve MAPPO's exact case-generation convention.
            lateral, yaw = rng.uniform(-0.4, 0.4), rng.uniform(-5.0, 5.0)
            angle = math.radians(waypoint.transform.rotation.yaw)
            location.x += longitudinal * math.cos(angle) - lateral * math.sin(angle)
            location.y += longitudinal * math.sin(angle) + lateral * math.cos(angle)
            rotation.yaw += yaw
        blueprint = self.world.get_blueprint_library().find(self._actor_configs[actor_id]["vehicle_blueprint"])
        blueprint.set_attribute("role_name", "ego_vehicle" if actor_id == "ego" else actor_id)
        transform = carla.Transform(location, rotation)
        self._actor_configs[actor_id]["start_transform"] = transform
        actor = self.world.try_spawn_actor(blueprint, transform)
        if actor is None:
            raise RuntimeError("Cannot spawn %s for case %d; do not silently replace the case" % (actor_id, self.case_index))
        actor.set_autopilot(False, self._traffic_manager.get_port())
        return actor

    def _clean_world(self):
        for camera in self._cameras.values():
            sensor = getattr(camera, "sensor", None)
            if sensor is not None and sensor.is_alive:
                sensor.stop()
                sensor.destroy()
            # CameraManager.__del__ owns this handle in the released runtime.
            # Clear it after explicit cleanup to prevent a second destroy.
            camera.sensor = None
        super(PaperAMACollisionEnv, self)._clean_world()

    def _encode_obs(self, actor_id, image, py_measurements):
        pixels = np.asarray(preprocess_image(image, self._actor_configs[actor_id]), dtype=np.float32)
        actor, ego = self._actors[actor_id], self._actors["ego"]
        transform, ego_transform = actor.get_transform(), ego.get_transform()
        forward = transform.get_forward_vector()
        velocity, ego_velocity = actor.get_velocity(), ego.get_velocity()
        location, ego_location = actor.get_location(), ego.get_location()
        relative = [ego_location.x - location.x, ego_location.y - location.y]
        distance = math.hypot(*relative)
        axis = [v / distance if distance else 0.0 for v in relative]
        def support(vehicle, tf):
            f, r = tf.get_forward_vector(), tf.get_right_vector()
            extent = vehicle.bounding_box.extent
            return abs(axis[0] * f.x + axis[1] * f.y) * extent.x + abs(axis[0] * r.x + axis[1] * r.y) * extent.y
        clearance = distance - support(actor, transform) - support(ego, ego_transform)
        goal = self._end_pos[actor_id]
        values = measurement_vector([forward.x, forward.y], [velocity.x, velocity.y],
                                    [ego_velocity.x, ego_velocity.y], relative,
                                    [goal[0] - location.x, goal[1] - location.y], clearance)
        return pixels, np.asarray(values, dtype=np.float32)

    def _fresh_infos(self):
        infos = {}
        for actor_id in self._actors:
            info = super(PaperAMACollisionEnv, self)._read_observation(actor_id)
            road = road_consistency_measurement(self, actor_id)
            if not road["road_consistency_valid"]:
                raise RuntimeError("Road validity unavailable for %s; refusing to substitute zero" % actor_id)
            info.update(road)
            info["lane_departure"] = 1.0 - road["road_consistent"]
            info["step"] = self._joint_step
            info["physical_time_s"] = self.world.get_snapshot().timestamp.elapsed_seconds - self._episode_start_s
            sensor = self._collisions[actor_id]
            # Released collision sensor excludes Ego from collision_vehicles.
            info["collision_to_ego"] = sensor.collision_to_ego
            if actor_id == "ego":
                ids = {self._actors[i].id for i in self.controlled_ids}
                info["collision_to_controlled_npc"] = len(ids.intersection(sensor.collision_id_set))
            target = self._behavior_agents[actor_id]._local_planner.target_waypoint
            info["lde_m"] = abs(float(calculate_lateral_distance(target, self._actors[actor_id].get_location())))
            infos[actor_id] = info
        return infos

    def _wait_for_frame(self, frame):
        if frame is not None:
            deadline = time.monotonic() + 15.0
            while any(self._cameras[i].image is None or
                      int(getattr(self._cameras[i].image, "frame", getattr(self._cameras[i].image, "frame_number", -1))) < frame
                      for i in self.controlled_ids):
                if time.monotonic() > deadline:
                    raise RuntimeError("Camera timeout at CARLA frame %d" % frame)
                time.sleep(0.002)

    def _observations(self, frame=None):
        self._wait_for_frame(frame)
        return {i: self._encode_obs(i, self._cameras[i].image, self.last_infos[i]) for i in self.controlled_ids}

    def _set_spectator_view(self):
        # Unreal spectator is separate from the cameras used by the policies.
        # Cover all starts/ends at the server window's 16:9 aspect ratio.
        points = [route[key] for route in self.scene_profile["routes"].values()
                  for key in ("start", "end")]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        height = max(float(self.scene_profile["spectator_loc"][2]),
                     (max(xs) - min(xs)) * 0.65,
                     (max(ys) - min(ys)) * 1.2)
        location = carla.Location(x=(min(xs) + max(xs)) / 2.0,
                                  y=(min(ys) + max(ys)) / 2.0, z=height)
        self.world.get_spectator().set_transform(
            carla.Transform(location, carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0)))

    def reset(self):
        self._done_dict = {}
        self._joint_step = 0
        super(PaperAMACollisionEnv, self).reset()
        self._set_spectator_view()
        # The paper experiment is unsignalized; keep NPC/Ego route agents from
        # waiting for a simulator light while learning right-of-way interaction.
        for light in self.world.get_actors().filter("traffic.traffic_light"):
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)
        for actor_id, actor in self._actors.items():
            requested = self._actor_configs[actor_id]["initial_speed_mps"]
            if actor_id == "ego" and self.options.get("ego_initial_speed_mps") is not None:
                requested = float(self.options["ego_initial_speed_mps"])
            direction = actor.get_transform().get_forward_vector()
            actor.set_target_velocity(carla.Vector3D(direction.x * requested, direction.y * requested, 0.0))
            self._behavior_agents[actor_id]._behavior.max_speed = 15.0
        if self.scene == "roundabout":
            # Match the current MAPPO Roundabout2NPCContinuous Ego settings.
            ego_agent = self._behavior_agents["ego"]
            ego_agent.traffic_light_manager = lambda: False
            ego_agent.pedestrian_avoid_manager = lambda waypoint: (False, None, 0.0)
            ego_agent.collision_and_car_avoid_manager = lambda waypoint: (False, None, 0.0)
        frame = self.world.tick()  # sensor/velocity warm-up, outside measured horizon
        self._wait_for_frame(frame)
        self._episode_start_s = self.world.get_snapshot().timestamp.elapsed_seconds
        for actor_id in self._actors:
            self._num_steps[actor_id] = 0
            self._collisions[actor_id]._reset()
            self._lane_invasions[actor_id]._reset()
        self.last_infos = self._fresh_infos()
        self._initial_distances = {i: self.last_infos[i]["distance_to_goal"] for i in self._actors}
        self.case_index += 1
        return self._observations(frame)

    def step(self, action_dict):
        if set(action_dict) != set(self.controlled_ids):
            raise ValueError("Expected actions for %s, got %s" % (self.controlled_ids, sorted(action_dict)))
        previous = copy.deepcopy(self.last_infos)
        for actor_id in self._actors:
            agent = self._behavior_agents[actor_id]
            if actor_id == "ego" and agent.done():
                control = carla.VehicleControl(throttle=0.0, brake=1.0)
            else:
                reference = carla.VehicleControl() if agent.done() else agent.run_step()
                if actor_id == "ego":
                    control = reference
                else:
                    action = np.asarray(action_dict[actor_id], dtype=np.float32)
                    if action.shape != (2,) or not np.all(np.isfinite(action)):
                        raise ValueError("Invalid continuous action for %s" % actor_id)
                    forward, steer = np.clip(action, -1.0, 1.0)
                    control = carla.VehicleControl(throttle=float(max(0.0, forward)),
                                                  brake=float(max(0.0, -forward)), steer=float(steer))
            self._actors[actor_id].apply_control(control)
        frame = self.world.tick()  # Exactly one physics tick for all three actors.
        self._wait_for_frame(frame)
        self._joint_step += 1
        for i in self._actors:
            self._num_steps[i] = self._joint_step
        self.last_infos = self._fresh_infos()
        duration = self.last_infos["ego"].get("physical_time_s")
        if duration is not None and abs(duration - self._joint_step * 0.025) > 1e-4:
            raise RuntimeError("CARLA elapsed time does not match one tick per joint action")
        ego_hit = self.last_infos["ego"]["collision_to_controlled_npc"] > 0 or any(
            self.last_infos[i]["collision_to_ego"] > 0 for i in self.controlled_ids)
        truncated = self._joint_step >= 200
        done = truncated or (self.options.get("evaluation", False) and ego_hit)
        for i in self._actors:
            self._done_dict[i] = bool(done)
        self._done_dict["__all__"] = bool(done)
        rewards, output_infos = {}, {}
        for i in self.controlled_ids:
            components = reward_components(self.stage, previous[i], self.last_infos[i], previous["ego"], self.last_infos["ego"])
            rewards[i] = sum(components.values())
            output_infos[i] = dict(self.last_infos[i], reward_components=components,
                                   **{"TimeLimit.truncated": bool(truncated and not ego_hit)})
        dones = {i: bool(done) for i in self.controlled_ids}
        dones["__all__"] = bool(done)
        return self._observations(frame), rewards, dones, output_infos
