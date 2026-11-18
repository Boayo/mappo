"""
multi_env.py: Multi-agent gym environment interface for CARLA
support manually config action_space & observation_space
__author__: @TianShuo
"""
from collections import defaultdict, deque
import argparse
import atexit
import gc
import shutil
from datetime import datetime
import logging
import json
import os
import random
import signal
import subprocess
import sys
import time
import traceback
import socket
import math
import csv
import cv2
import numpy as np  # linalg.norm is used
import GPUtil
from gym.spaces import Box, Discrete, Tuple, Dict
import pygame
import carla

from cleanrl_mappo.runtime.core.controllers.traffic import apply_traffic
from cleanrl_mappo.runtime.multi_actor_env import MultiActorEnv
from cleanrl_mappo.runtime import LOG_DIR
from cleanrl_mappo.runtime.core.sensors.utils import preprocess_image
from cleanrl_mappo.runtime.core.maps.nodeid_coord_map import MAP_TO_COORDS_MAPPING
# from cleanrl_mappo.runtime.core.sensors.utils import get_transform_from_nearest_way_point
from cleanrl_mappo.runtime.carla.reward import Reward
from cleanrl_mappo.runtime.core.sensors.hud import HUD
from cleanrl_mappo.runtime.viz.render import Render
from cleanrl_mappo.runtime.carla.scenarios import Scenarios
from cleanrl_mappo.runtime.carla.Utils import calculate_forward_velocity
from cleanrl_mappo.utils.scenario_curriculum import sample_curriculum_instance
# The following imports require carla to be imported already.
from cleanrl_mappo.runtime.core.sensors.camera_manager import CameraManager, CAMERA_TYPES
from cleanrl_mappo.runtime.core.sensors.derived_sensors import LaneInvasionSensor
from cleanrl_mappo.runtime.core.sensors.derived_sensors import CollisionSensor
from cleanrl_mappo.runtime.core.controllers.keyboard_control import KeyboardControl
from cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.global_route_planner_dao import (  # noqa: E501
    GlobalRoutePlannerDAO,
)
from cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.behavior_agent import BehaviorAgent
from cleanrl_mappo.runtime.carla.Utils import calculate_distance
from cleanrl_mappo.runtime.carla.PythonAPI.agents.tools.misc import draw_waypoints,calculate_lateral_distance,get_distance_to_end

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

try:
    from research.offline_critic_pretrain.phase2_common import (
        AEB_ACTION,
        DEFAULT_ALL_BLOCK_PENALTY,
        ExportedNumpyCritic,
        VehicleState,
        get_vehicle_dynamics,
        wrap_angle,
    )
    from research.offline_critic_pretrain.resampler import resample_scored_candidates
    from research.offline_critic_pretrain.trajectory_scorer import score_candidates
    PHASE23_INTERCEPTOR_AVAILABLE = True
except ImportError:
    AEB_ACTION = {"steer": 0.0, "brake": 1.0}
    DEFAULT_ALL_BLOCK_PENALTY = -500.0
    ExportedNumpyCritic = None
    VehicleState = None
    get_vehicle_dynamics = None
    wrap_angle = None
    resample_scored_candidates = None
    score_candidates = None
    PHASE23_INTERCEPTOR_AVAILABLE = False

from cleanrl_mappo.runtime.core.maps.nav_utils import PathTracker
from cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.global_route_planner_revised import (
    GlobalRoutePlannerv1,
)
from cleanrl_mappo.runtime.carla.PythonAPI.agents.navigation.local_planner import (
    RoadOption,
)

logger = logging.getLogger(__name__)
# Set this where you want to save image outputs (or empty string to disable)
CARLA_OUT_PATH = os.environ.get("CARLA_OUT", os.path.expanduser("~/carla_out"))
if CARLA_OUT_PATH and not os.path.exists(CARLA_OUT_PATH):
    os.makedirs(CARLA_OUT_PATH)

# Set this to the path of your Carla binary
SERVER_BINARY = os.environ.get(
    "CARLA_SERVER", os.path.expanduser("~/CARLA_0.9.13/CarlaUE4.sh")
)

# Check if is using on Windows
IS_WINDOWS_PLATFORM = "win" in sys.platform

assert os.path.exists(SERVER_BINARY), (
    "Make sure CARLA_SERVER environment"
    " variable is set & is pointing to the"
    " CARLA server startup script (Carla"
    "UE4.sh). Refer to the README file/docs."
)

# Carla planner commands
COMMANDS_ENUM = {
    0.0: "REACH_GOAL",
    5.0: "GO_STRAIGHT",
    4.0: "TURN_RIGHT",
    3.0: "TURN_LEFT",
    2.0: "LANE_FOLLOW",
}

# Mapping from string repr to one-hot encoding index to feed to the model
COMMAND_ORDINAL = {
    "REACH_GOAL": 0,
    "GO_STRAIGHT": 1,
    "TURN_RIGHT": 2,
    "TURN_LEFT": 3,
    "LANE_FOLLOW": 4,
}

ROAD_OPTION_TO_COMMANDS_MAPPING = {
    RoadOption.VOID: "REACH_GOAL",
    RoadOption.STRAIGHT: "GO_STRAIGHT",
    RoadOption.RIGHT: "TURN_RIGHT",
    RoadOption.LEFT: "TURN_LEFT",
    RoadOption.LANEFOLLOW: "LANE_FOLLOW",
}

# Threshold to determine that the goal has been reached based on distance
DISTANCE_TO_GOAL_THRESHOLD = 0.5

# Threshold to determine that the goal has been reached based on orientation
ORIENTATION_TO_GOAL_THRESHOLD = math.pi / 4.0

# Number of retries if the server doesn't respond
RETRIES_ON_ERROR = 2

# Dummy Z coordinate to use when we only care about (x, y)
GROUND_Z = 22

# DISCRETE_ACTIONS = {
#     # middle forward
#     0: [0.5, 0.0],
#     # turn left
#     1: [0.4, -0.5],
#     # turn right
#     2: [0.4, 0.5],
#     # forward
#     3: [0.75, 0.0],
#     # slow forward
#     4: [0.25, 0.0],
#     # forward left
#     5: [0.45, -0.2],
#     # forward right
#     6: [0.45, 0.2],
#     # sharp left
#     7: [0.3, -0.75],
#     # sharp right
#     8: [0.3, 0.75],
# }
DISCRETE_ACTIONS = {
    # middle forward
    0: [0.5, 0.0],
    # turn left
    1: [0.5, -0.5],
    # turn right
    2: [0.5, 0.5],
    # forward
    3: [0.75, 0.0],
    # slow forward
    4: [0.25, 0.0],
    # forward left
    5: [0.5, -0.2],
    # forward right
    6: [0.5, 0.2],
    # sharp left
    7: [0.5, -0.75],
    # sharp right
    8: [0.5, 0.75],
}
WEATHERS = {
    0: carla.WeatherParameters.ClearNoon,
    1: carla.WeatherParameters.CloudyNoon,
    2: carla.WeatherParameters.WetNoon,
    3: carla.WeatherParameters.WetCloudyNoon,
    4: carla.WeatherParameters.MidRainyNoon,
    5: carla.WeatherParameters.HardRainNoon,
    6: carla.WeatherParameters.SoftRainNoon,
    7: carla.WeatherParameters.ClearSunset,
    8: carla.WeatherParameters.CloudySunset,
    9: carla.WeatherParameters.WetSunset,
    10: carla.WeatherParameters.WetCloudySunset,
    11: carla.WeatherParameters.MidRainSunset,
    12: carla.WeatherParameters.HardRainSunset,
    13: carla.WeatherParameters.SoftRainSunset,
}

live_carla_processes = set()


def cleanup():
    print("Killing live carla processes", live_carla_processes)
    for pgid in live_carla_processes:
        if IS_WINDOWS_PLATFORM:
            # for Windows
            subprocess.call(["taskkill", "/F", "/T", "/PID", str(pgid)])
        else:
            # for Linux
            os.killpg(pgid, signal.SIGKILL)

    live_carla_processes.clear()


def termination_cleanup(*_):
    cleanup()
    sys.exit(0)


signal.signal(signal.SIGTERM, termination_cleanup)
signal.signal(signal.SIGINT, termination_cleanup)
atexit.register(cleanup)

MultiAgentEnvBases = [MultiActorEnv]
try:
    from ray.rllib.env import MultiAgentEnv

    MultiAgentEnvBases.append(MultiAgentEnv)
except ImportError:
    logger.warning("\n Disabling RLlib support.", exc_info=True)


class MultiCarlaEnv(*MultiAgentEnvBases):
    def __init__(self, configs=None):
        """MACAD-Gym environment implementation.

        Provides a generic MACAD-Gym environment implementation that can be
        customized further to create new or variations of existing
        multi-agent learning environments. The environment settings, scenarios
        and the actors in the environment can all be configured using
        the `configs` dict.

        Args:
            configs (dict): Configuration for environment specified under the
                `env` key and configurations for each actor specified as dict
                under `actor`.
                Example:
                    # >>> configs = {"env":{
                    "server_map":"/Game/Carla/Maps/Town05",
                    "discrete_actions":True,...},
                    "actor":{
                    "actor_id1":{"enable_planner":True,...},
                    "actor_id2":{"enable_planner":False,...}
                    }}
        """
        if configs is None:
            configs = DEFAULT_MULTIENV_CONFIG
        self._env_config = configs["env"]
        self._tf_session = None
        self._image_agent = None
        if self._env_config.get("using_imitation_model", False):
            try:
                import tensorflow as tf
                from research.legacy_macad_agents.imitationmodel.imitation_learning import ImitationLearning
            except ImportError as exc:
                raise ImportError(
                    "using_imitation_model=True requires the legacy TensorFlow imitation model dependencies"
                ) from exc

            config = tf.ConfigProto()
            config.gpu_options.per_process_gpu_memory_fraction = 0.2
            self._tf_session = tf.Session(config=config)
            self._image_agent = ImitationLearning(self._tf_session)
            start_time = datetime.now()
            self._image_agent.load_model()
            end_time = datetime.now()
            print("time:", (end_time - start_time).total_seconds())
            print("load successfully")
            data = np.random.random((88, 200, 3)) * 255
            start_time = datetime.now()
            feature_vec = self._image_agent.compute_feature(data)
            feature_vec = np.array(feature_vec)
            end_time = datetime.now()
            print("time:", (end_time-start_time).total_seconds())
            print("feature:", feature_vec.shape)


        # Functionalities classes
        self._reward_policy = Reward()
        configs["scenarios"] = Scenarios.resolve_scenarios_parameter(
            configs["scenarios"]
        )

        self._scenario_config = configs["scenarios"]
        self._actor_configs = configs["actors"]

        # At most one actor can be manual controlled
        manual_control_count = 0
        for _, actor_config in self._actor_configs.items():
            if actor_config["manual_control"]:
                if "vehicle" not in actor_config["type"]:
                    raise ValueError("Only vehicles can be manual controlled.")

                manual_control_count += 1

        assert manual_control_count <= 1, (
            "At most one actor can be manually controlled. "
            f"Found {manual_control_count} actors with manual_control=True"
        )

        # Camera position is problematic for certain vehicles and even in
        # autopilot they are prone to error
        self.exclude_hard_vehicles = True
        # list of str: Supported values for `type` filed in `actor_configs`
        # for actors than can be actively controlled
        self._supported_active_actor_types = [
            "vehicle_4W",
            "vehicle_2W",
            "pedestrian",
            "traffic_light",
        ]
        # list of str: Supported values for `type` field in `actor_configs`
        # for actors that are passive. Example: A camera mounted on a pole
        self._supported_passive_actor_types = ["camera"]

        # Set attributes as in gym's specs
        self.reward_range = (-float("inf"), float("inf"))
        self.metadata = {"render.modes": "human"}

        # Belongs to env_config.
        self._server_map = self._env_config["server_map"]
        self._map = self._server_map.split("/")[-1]
        self._render = self._env_config["render"]
        self._framestack = self._validate_frame_stack(self._env_config["framestack"])
        self._env_config["framestack"] = self._framestack
        self._discrete_actions = self._env_config["discrete_actions"]
        self._squash_action_logits = self._env_config["squash_action_logits"]
        self._verbose = self._env_config["verbose"]
        self._planner_debug_enabled = bool(
            self._env_config.get("debug_planner_attachment", False)
        )
        planner_debug_actor_ids = self._env_config.get(
            "debug_planner_attachment_actors", []
        )
        if isinstance(planner_debug_actor_ids, str):
            planner_debug_actor_ids = [planner_debug_actor_ids]
        self._planner_debug_actor_ids = {
            str(actor_id) for actor_id in planner_debug_actor_ids
        }
        self._planner_debug_lookahead_steps = max(
            int(self._env_config.get("debug_planner_attachment_lookahead_steps", 8)),
            1,
        )
        self._planner_debug_candidate_radius = max(
            float(self._env_config.get("debug_planner_attachment_candidate_radius", 20.0)),
            1.0,
        )
        self._planner_debug_candidate_step = max(
            float(self._env_config.get("debug_planner_attachment_candidate_step", 2.0)),
            0.5,
        )
        self._planner_debug_candidate_max = max(
            int(self._env_config.get("debug_planner_attachment_candidate_max", 12)),
            1,
        )
        self._planner_debug_printed = set()
        self._render_x_res = self._env_config["render_x_res"]
        self._render_y_res = self._env_config["render_y_res"]
        self._x_res = self._env_config["x_res"]
        self._y_res = self._env_config["y_res"]
        self._use_depth_camera = self._env_config["use_depth_camera"]
        # self._use_semantic_segmentation_camera = self._env_config["use_semantic_segmentation_camera"]
        self._sync_server = self._env_config["sync_server"]
        self._fixed_delta_seconds = self._env_config["fixed_delta_seconds"]
        self._episode = 0
        # Initialize to be compatible with cam_manager to set HUD.
        pygame.font.init()  # for HUD
        self._hud = HUD(self._render_x_res, self._render_y_res)

        # For manual_control
        self._control_clock = None
        self._manual_controller = None
        self._manual_control_camera_manager = None

        # Render related
        Render.resize_screen(self._render_x_res, self._render_y_res)

        self._camera_poses, window_dim = Render.get_surface_poses(
            [self._x_res, self._y_res], self._actor_configs
        )

        if manual_control_count == 0:
            Render.resize_screen(window_dim[0], window_dim[1])
        else:
            self._manual_control_render_pose = (0, window_dim[1])
            Render.resize_screen(
                max(self._render_x_res, window_dim[0]),
                self._render_y_res + window_dim[1],
            )

        # Actions space
        if self._discrete_actions:
            self.action_space = Dict(
                {
                    actor_id: Discrete(len(DISCRETE_ACTIONS))
                    for actor_id in self._actor_configs.keys()
                }
            )
        else:
            self.action_space = Dict(
                {
                    actor_id: Box(-1.0, 1.0, shape=(2,))
                    for actor_id in self._actor_configs.keys()
                }
            )

        self._feature_space = Box(0.0,1.0,shape=(512,))
        self._refresh_observation_spaces()

        # Set appropriate node-id to coordinate mappings for Town01 or Town02.
        self.pos_coor_map = MAP_TO_COORDS_MAPPING[self._map]

        self._spec = lambda: None
        self._spec.id = "Carla-v0"
        self._server_port = None
        self._server_process = None
        self._client = None
        self.world = None
        self._traffic_manager = None
        self.planner = None
        self._num_steps = {}
        self._total_reward = {}
        self._target_waypoint = {}
        self._prev_measurement = {}
        self._prev_image = {}
        self._episode_id_dict = {}
        self._measurements_file_dict = {}
        self._weather = None
        self._start_pos = {}  # Start pose for each actor
        self._end_pos = {}  # End pose for each actor
        self._start_coord = {}
        self._end_coord = {}
        self._last_obs = None
        self._image = None
        self._surface = None
        self._video = False
        self._obs_dict = {}
        self._done_dict = {}
        self._previous_actions = {}
        self._previous_rewards = {}
        self._last_reward = {}
        self._npc_vehicles = []  # List of NPC vehicles
        self._npc_pedestrians = []  # List of NPC pedestrians
        self._agents = {}  # Dictionary of macad_agents with agent_id as key
        self._actors = {}  # Dictionary of actors with actor_id as key
        self._actor_id_in_carla = {} # Dictionary of actor_id, with actor_id_in_carla as key, for a given actor_id_in_carla, we can get the actor_id 
        self._cameras = {}  # Dictionary of sensors with actor_id as key
        self._path_trackers = {}  # Dictionary of sensors with actor_id as key
        self._collisions = {}  # Dictionary of sensors with actor_id as key
        self._lane_invasions = {}  # Dictionary of sensors with actor_id as key
        self._scenario_map = {}  # Dictionary with current scenario map config
        self._behavior_agents = {}
        self._initial_distance_to_end = {}
        self._end_distance_to_end = {}
        self._time_to_firstcollision={}
        self._time_to_goal={}
        self._episode_reward=defaultdict(list)
        self._interceptor_last_result = {}
        self._interceptor_penalty_flags = {}
        self._interceptor_critics = {}
        self._init_hierarchical_interceptor()
        self._eval_start_jitter = {
            "enabled": False,
            "longitudinal_m": 0.0,
            "lateral_m": 0.0,
            "yaw_deg": 0.0,
            "seed": 1,
        }
        self._scenario_curriculum = {
            "level": 0,
            "seed": 1,
            "position_jitter_m": 0.0,
            "speed_jitter_mps": 0.0,
            "signal_phase_jitter_s": 0.0,
        }
        self._scenario_instance = {}

    def configure_scenario_curriculum(
        self,
        *,
        level=0,
        seed=1,
        position_jitter_m=2.0,
        speed_jitter_mps=0.5,
        signal_phase_jitter_s=2.0,
    ):
        level = int(level)
        if level not in (0, 1, 2):
            raise ValueError("scenario curriculum level must be 0, 1, or 2")
        self._scenario_curriculum = {
            "level": level,
            "seed": int(seed),
            "position_jitter_m": max(0.0, float(position_jitter_m)),
            "speed_jitter_mps": max(0.0, float(speed_jitter_mps)),
            "signal_phase_jitter_s": max(0.0, float(signal_phase_jitter_s)),
        }

    def scenario_instance(self):
        return dict(getattr(self, "_scenario_instance", {}) or {})

    def _prepare_curriculum_instance(self):
        cfg = getattr(self, "_scenario_curriculum", {}) or {}
        level = int(cfg.get("level", 0))
        episode_index = max(0, int(getattr(self, "_episode", 1)) - 1)
        position_jitter = float(cfg.get("position_jitter_m", 0.0)) if level >= 1 else 0.0
        speed_jitter = float(cfg.get("speed_jitter_mps", 0.0)) if level >= 2 else 0.0
        phase_jitter = 0.0
        controlled_actor_ids = []
        base_speeds = {}
        for actor_id, actor_cfg in self._actor_configs.items():
            if (
                not str(actor_cfg.get("type", "")).startswith("vehicle")
                or bool(actor_cfg.get("auto_control", False))
            ):
                continue
            controlled_actor_ids.append(actor_id)
            base_speed = float(actor_cfg.get("curriculum_base_initial_speed_mps", actor_cfg.get("initial_speed_mps", 0.0)) or 0.0)
            actor_cfg["curriculum_base_initial_speed_mps"] = base_speed
            base_speeds[actor_id] = base_speed
        self._scenario_instance = sample_curriculum_instance(
            level=level,
            seed=int(cfg.get("seed", 1)),
            episode_index=episode_index,
            controlled_actor_ids=controlled_actor_ids,
            base_speeds_mps=base_speeds,
            position_jitter_m=position_jitter,
            speed_jitter_mps=speed_jitter,
            signal_phase_jitter_s=phase_jitter,
        )
        for actor_id in controlled_actor_ids:
            offset = float(self._scenario_instance["speed_offsets_mps"][actor_id])
            self._actor_configs[actor_id]["initial_speed_mps"] = max(0.0, base_speeds[actor_id] + offset)

    def _apply_curriculum_signal_phase(self):
        # Preserve the original AMACollision environments exactly: they may be
        # located near CARLA traffic-light actors, but they do not opt into
        # signal control. Only dedicated signalized env classes set this flag.
        if not bool(self._env_config.get("signalized_scenario", False)):
            return
        instance = getattr(self, "_scenario_instance", {}) or {}
        lights = list(getattr(self, "_scenario_traffic_lights", []) or [])
        if not lights:
            return
        # Reset the CARLA group clock on every episode.  Merely calling
        # set_state() leaves the group's elapsed phase time from the previous
        # episode alive, which makes the same actor start on different colors
        # even when curriculum phase jitter is disabled.
        reset_group = getattr(lights[0], "reset_group", None)
        if not callable(reset_group):
            raise RuntimeError("CARLA traffic-light group does not expose reset_group()")
        reset_group()
        if self._sync_server:
            self.world.tick()

        # Freeze the scene while installing the deterministic axis state so
        # the group controller cannot advance between individual set_state()
        # calls.  Unfreezing after a synchronized tick starts every episode
        # from the same phase boundary while preserving the normal cycle.
        lights[0].freeze(True)
        pattern_shift = int(instance.get("signal_initial_pattern_shift", 0))
        green_axis_yaw = float(getattr(self, "_scenario_signal_green_axis_yaw", 0.0))
        if pattern_shift:
            green_axis_yaw = (green_axis_yaw + 90.0) % 360.0
        approach_yaws = getattr(self, "_scenario_signal_light_approach_yaw", {}) or {}
        expected_states = {}
        try:
            for light in lights:
                approach_yaw = approach_yaws.get(int(light.id))
                axis_error = 90.0
                if approach_yaw is not None:
                    axis_error = abs((float(approach_yaw) - green_axis_yaw + 90.0) % 180.0 - 90.0)
                state = carla.TrafficLightState.Green if axis_error < 45.0 else carla.TrafficLightState.Red
                light.set_state(state)
                expected_states[int(light.id)] = str(state).split(".")[-1].lower()
            if self._sync_server:
                self.world.tick()
        finally:
            lights[0].freeze(False)
        if self._sync_server:
            self.world.tick()

        mismatches = []
        for actor_id, light in sorted((getattr(self, "_scenario_signal_light_by_actor", {}) or {}).items()):
            actual = str(light.get_state()).split(".")[-1].lower()
            expected = expected_states.get(int(light.id), "unknown")
            if actual != expected:
                mismatches.append("{}: expected {}, got {}".format(actor_id, expected, actual))
        if mismatches:
            raise RuntimeError(
                "Traffic-light group changed during deterministic episode initialization: "
                + "; ".join(mismatches)
            )
        for actor_id, light in sorted((getattr(self, "_scenario_signal_light_by_actor", {}) or {}).items()):
            elapsed_getter = getattr(light, "get_elapsed_time", None)
            elapsed = float(elapsed_getter()) if callable(elapsed_getter) else -1.0
            print(
                "Initial signal {}: {}, elapsed={:.3f}s".format(
                    actor_id,
                    str(light.get_state()).split(".")[-1].lower(),
                    elapsed,
                )
            )

    @staticmethod
    def _waypoint_with_closest_heading(candidates, reference_yaw):
        if not candidates:
            return None

        def heading_error(waypoint):
            yaw = float(waypoint.transform.rotation.yaw)
            return abs((yaw - float(reference_yaw) + 180.0) % 360.0 - 180.0)

        return min(candidates, key=heading_error)

    @staticmethod
    def _select_signal_route_endpoint(stop_waypoint, maneuver, distance=35.0):
        candidates = list(stop_waypoint.next(float(distance)))
        if not candidates:
            return None
        start_yaw = float(stop_waypoint.transform.rotation.yaw)
        target_delta = {"straight": 0.0, "left": -90.0, "right": 90.0}[maneuver]

        def maneuver_error(waypoint):
            end_yaw = float(waypoint.transform.rotation.yaw)
            delta = (end_yaw - start_yaw + 180.0) % 360.0 - 180.0
            return abs(delta - target_delta)

        endpoint = min(candidates, key=maneuver_error)
        if maneuver_error(endpoint) > 50.0:
            return None
        return endpoint

    def _configure_signalized_scenario_from_map(self):
        """Build three routes through a real CARLA-controlled intersection."""
        if not bool(self._env_config.get("signalized_scenario", False)):
            return

        # A Town03 signal cycle is longer than the legacy unsignalized episode.
        # At 0.025 s/step, 1500 steps give 37.5 simulated seconds: enough for
        # the selected routes and a signal change without making failed or
        # blocked episodes unnecessarily long.
        self._scenario_map["max_steps"] = max(
            int(self._scenario_map.get("max_steps", 0)),
            1500,
        )

        all_lights = list(self.world.get_actors().filter("traffic.traffic_light"))
        visited = set()
        candidates = []
        for light in sorted(all_lights, key=lambda item: int(item.id)):
            if int(light.id) in visited:
                continue
            group_getter = getattr(light, "get_group_traffic_lights", None)
            group = list(group_getter()) if callable(group_getter) else [light]
            if light not in group:
                group.append(light)
            group = sorted({int(item.id): item for item in group}.values(), key=lambda item: int(item.id))
            visited.update(int(item.id) for item in group)

            stop_waypoints = []
            for group_light in group:
                getter = getattr(group_light, "get_stop_waypoints", None)
                if callable(getter):
                    stop_waypoints.extend((waypoint, group_light) for waypoint in list(getter()))

            # Keep one controlled lane for each distinct approach heading.
            approaches = []
            for waypoint, waypoint_light in sorted(
                stop_waypoints,
                key=lambda item: (
                    round(float(item[0].transform.rotation.yaw) % 360.0, 3),
                    round(float(item[0].transform.location.x), 3),
                    round(float(item[0].transform.location.y), 3),
                ),
            ):
                yaw = float(waypoint.transform.rotation.yaw) % 360.0
                if all(abs((yaw - existing[0] + 180.0) % 360.0 - 180.0) >= 30.0 for existing in approaches):
                    approaches.append((yaw, waypoint, waypoint_light))

            if len(approaches) >= 3:
                center_x = sum(float(item[1].transform.location.x) for item in approaches) / len(approaches)
                center_y = sum(float(item[1].transform.location.y) for item in approaches) / len(approaches)
                anchor_x, anchor_y = self._env_config.get(
                    "signalized_intersection_anchor_xy",
                    (-83.7, -5.7),
                )
                anchor_distance = math.hypot(center_x - float(anchor_x), center_y - float(anchor_y))
                candidates.append((len(approaches), -anchor_distance, group, approaches))

        if not candidates:
            raise RuntimeError(
                "Town03 exposes traffic lights, but no traffic-light group with at least three "
                "controlled approach directions was found"
            )

        _, _, lights, approaches = max(candidates, key=lambda item: (item[0], item[1]))
        approaches = sorted(approaches, key=lambda item: item[0])
        ego_approach = approaches[0]

        def approach_error(item, target_delta):
            delta = (item[0] - ego_approach[0] + 360.0) % 360.0
            return abs((delta - target_delta + 180.0) % 360.0 - 180.0)

        remaining = approaches[1:]
        opposing_approach = min(remaining, key=lambda item: approach_error(item, 180.0))
        remaining = [item for item in remaining if item is not opposing_approach]
        perpendicular_approach = min(remaining, key=lambda item: approach_error(item, 90.0))
        route_specs = {
            "ego": (ego_approach, "left", 30.0),
            # The carlacola accelerates more slowly than the ego vehicle.  A
            # 10 m approach aligns its lawful green-light arrival with the
            # ego's unprotected left-turn conflict window.  L1/L2 position
            # jitter then varies this distance over approximately 8--12 m.
            "car2": (opposing_approach, "straight", 10.0),
            "car3": (perpendicular_approach, "straight", 30.0),
        }
        selected_stop_waypoints = []
        self._scenario_signal_routes = {}
        self._scenario_signal_light_by_actor = {}
        for actor_id in ("ego", "car2", "car3"):
            if actor_id not in self._actor_configs:
                continue
            (yaw, stop_waypoint, route_light), maneuver, start_distance = route_specs[actor_id]
            start_waypoint = self._waypoint_with_closest_heading(stop_waypoint.previous(start_distance), yaw)
            end_waypoint = self._select_signal_route_endpoint(stop_waypoint, maneuver)
            if start_waypoint is None or end_waypoint is None:
                raise RuntimeError(
                    "Unable to construct the required {} route for {} through the selected signalized intersection".format(
                        maneuver, actor_id
                    )
                )
            start = start_waypoint.transform.location
            stop = stop_waypoint.transform.location
            end = end_waypoint.transform.location
            # Some Town03 stop-line approach waypoints are slightly below the
            # map origin (for example z ~= -0.5). Keep the vehicle origin at
            # least 0.5 m above world zero so its bounding box does not overlap
            # the road during CARLA spawning.
            spawn_z = max(float(start.z) + 1.0, 0.5)
            self._start_pos[actor_id] = [float(start.x), float(start.y), spawn_z]
            self._end_pos[actor_id] = [float(end.x), float(end.y), float(end.z) + 0.2]
            scenario_actor = self._scenario_map.setdefault("actors", {}).setdefault(actor_id, {})
            scenario_actor["route_via"] = [[float(stop.x), float(stop.y), float(stop.z)]]
            self._scenario_signal_routes[actor_id] = {
                "approach_yaw": float(yaw),
                "maneuver": maneuver,
                "start_distance_m": float(start_distance),
            }
            self._scenario_signal_light_by_actor[actor_id] = route_light
            selected_stop_waypoints.append(stop_waypoint)

        self._scenario_traffic_lights = lights
        self._scenario_signal_stop_waypoints = selected_stop_waypoints
        self._scenario_signal_stop_waypoint_by_actor = {
            actor_id: route_specs[actor_id][0][1]
            for actor_id in route_specs
            if actor_id in self._actor_configs
        }
        self._scenario_signal_green_axis_yaw = float(ego_approach[0])
        self._scenario_signal_light_approach_yaw = {}
        for approach_yaw, _, approach_light in approaches:
            self._scenario_signal_light_approach_yaw[int(approach_light.id)] = float(approach_yaw)
        center_x = sum(float(item.transform.location.x) for item in selected_stop_waypoints) / len(selected_stop_waypoints)
        center_y = sum(float(item.transform.location.y) for item in selected_stop_waypoints) / len(selected_stop_waypoints)
        self._env_config["spectator_loc"] = [center_x, center_y, 30.0]
        spectator = self.world.get_spectator()
        spectator.set_transform(
            carla.Transform(
                carla.Location(x=center_x, y=center_y, z=30.0),
                carla.Rotation(pitch=-90.0),
            )
        )
        print(
            "Selected signalized Town03 intersection: traffic_lights={}, approaches={}, center=({:.1f}, {:.1f})".format(
                len(lights), len(approaches), center_x, center_y
            )
        )
        for actor_id in ("ego", "car2", "car3"):
            route = self._scenario_signal_routes.get(actor_id, {})
            print(
                "Signal route {}: maneuver={}, approach_yaw={:.1f}, start={}, end={}".format(
                    actor_id,
                    route.get("maneuver"),
                    float(route.get("approach_yaw", 0.0)),
                    [round(value, 2) for value in self._start_pos[actor_id]],
                    [round(value, 2) for value in self._end_pos[actor_id]],
                )
            )

    def _validate_signalized_scenario(self):
        if not bool(self._env_config.get("signalized_scenario", False)):
            return
        lights = list(getattr(self, "_scenario_traffic_lights", []) or [])
        stop_waypoints = list(getattr(self, "_scenario_signal_stop_waypoints", []) or [])
        if not lights or len(stop_waypoints) < 3:
            raise RuntimeError(
                "signalized_scenario=True but no verified traffic-light-controlled intersection "
                "was configured for all three routes"
            )

    @staticmethod
    def _validate_frame_stack(frame_stack):
        frame_stack = int(frame_stack)
        if frame_stack < 1:
            raise ValueError("framestack must be >= 1, got {}".format(frame_stack))
        return frame_stack

    def configure_eval_start_jitter(
        self,
        *,
        enabled=False,
        longitudinal_m=0.0,
        lateral_m=0.0,
        yaw_deg=0.0,
        seed=1,
    ):
        self._eval_start_jitter = {
            "enabled": bool(enabled),
            "longitudinal_m": max(0.0, float(longitudinal_m)),
            "lateral_m": max(0.0, float(lateral_m)),
            "yaw_deg": max(0.0, float(yaw_deg)),
            "seed": int(seed),
        }

    def eval_start_jitter_config(self):
        return dict(self._eval_start_jitter)

    def _start_position_jitter_enabled(self):
        jitter = getattr(self, "_eval_start_jitter", None) or {}
        scenario_instance = getattr(self, "_scenario_instance", None) or {}
        curriculum_position_jitter = (
            int(scenario_instance.get("curriculum_level", 0)) >= 1
            and float(scenario_instance.get("position_jitter_m", 0.0)) > 0.0
        )
        return bool(jitter.get("enabled", False)) or curriculum_position_jitter

    def _maybe_jitter_start_pos(self, actor_id, start_pos):
        jitter = getattr(self, "_eval_start_jitter", None) or {}
        if not self._start_position_jitter_enabled():
            return list(start_pos) if isinstance(start_pos, (list, tuple)) else start_pos
        actor_config = self._actor_configs.get(actor_id, {})
        if not str(actor_config.get("type", "")).startswith("vehicle"):
            return list(start_pos) if isinstance(start_pos, (list, tuple)) else start_pos
        if not isinstance(start_pos, (list, tuple)) or len(start_pos) < 3:
            return start_pos

        episode_index = max(0, int(getattr(self, "_episode", 1)) - 1)
        scenario_instance = getattr(self, "_scenario_instance", {}) or {}
        curriculum_offsets = scenario_instance.get("position_offsets_m", {}) or {}
        if int(scenario_instance.get("curriculum_level", 0)) >= 1:
            if actor_id not in curriculum_offsets:
                return list(start_pos)
            longitudinal = float(curriculum_offsets[actor_id])
        else:
            rng = random.Random("{}:{}:{}".format(int(jitter.get("seed", 1)), episode_index, actor_id))
            longitudinal = rng.uniform(
                -float(jitter.get("longitudinal_m", 0.0)),
                float(jitter.get("longitudinal_m", 0.0)),
            )
        rng = random.Random("{}:{}:{}".format(int(jitter.get("seed", 1)), episode_index, actor_id))
        lateral = rng.uniform(
            -float(jitter.get("lateral_m", 0.0)),
            float(jitter.get("lateral_m", 0.0)),
        )
        yaw_delta = rng.uniform(
            -float(jitter.get("yaw_deg", 0.0)),
            float(jitter.get("yaw_deg", 0.0)),
        )

        loc = carla.Location(x=float(start_pos[0]), y=float(start_pos[1]), z=float(start_pos[2]))
        waypoint = self.world.get_map().get_waypoint(loc, project_to_road=True)
        yaw_rad = math.radians(float(waypoint.transform.rotation.yaw))
        forward_x = math.cos(yaw_rad)
        forward_y = math.sin(yaw_rad)
        right_x = -math.sin(yaw_rad)
        right_y = math.cos(yaw_rad)

        jittered = list(start_pos)
        jittered[0] = float(start_pos[0]) + longitudinal * forward_x + lateral * right_x
        jittered[1] = float(start_pos[1]) + longitudinal * forward_y + lateral * right_y
        jittered[2] = float(start_pos[2])
        if len(jittered) > 3:
            jittered[3] = float(jittered[3]) + yaw_delta
        elif abs(yaw_delta) > 1e-9:
            jittered.append(float(waypoint.transform.rotation.yaw) + yaw_delta)
        return jittered

    def _apply_eval_start_jitter(self):
        if not self._start_position_jitter_enabled():
            return
        if not hasattr(self, "world"):
            raise AttributeError("eval start jitter requires CARLA world to be initialized")
        for actor_id, start_pos in list(self._start_pos.items()):
            self._start_pos[actor_id] = self._maybe_jitter_start_pos(actor_id, start_pos)

    def _frame_channels(self):
        return 1 if self._use_depth_camera else 3

    def _build_image_space(self):
        high = 255.0 if self._use_depth_camera else 1.0
        return Box(
            0.0,
            high,
            shape=(self._y_res, self._x_res, self._frame_channels() * self._framestack),
        )

    def _refresh_observation_spaces(self):
        self._image_space = self._build_image_space()
        if self._env_config["send_measurements"]:
            if self._env_config["using_imitation_model"]:
                self.observation_space = Dict(
                    {
                        actor_id: Tuple(
                            [
                                self._feature_space,
                                Box(-20.0, 20.0, shape=(11,)),
                            ]
                        )
                        for actor_id in self._actor_configs.keys()
                    }
                )
            else:
                self.observation_space = Dict(
                    {
                        actor_id: Tuple(
                            [
                                self._image_space,
                                Box(-20.0, 20.0, shape=(11,)),
                            ]
                        )
                        for actor_id in self._actor_configs.keys()
                    }
                )
        else:
            self.observation_space = Dict(
                {actor_id: self._image_space for actor_id in self._actor_configs.keys()}
            )

    def _new_frame_buffer(self):
        return deque(maxlen=self._framestack)

    def _ensure_frame_buffer(self, actor_id):
        frame_buffer = self._prev_image.get(actor_id)
        if not isinstance(frame_buffer, deque) or frame_buffer.maxlen != self._framestack:
            frame_buffer = self._new_frame_buffer()
            self._prev_image[actor_id] = frame_buffer
        return frame_buffer

    def _stack_processed_image(self, actor_id, image):
        frame_buffer = self._ensure_frame_buffer(actor_id)
        current_frame = np.array(image, copy=True)
        frame_buffer.append(current_frame)
        while len(frame_buffer) < self._framestack:
            frame_buffer.appendleft(np.array(frame_buffer[0], copy=True))
        if self._framestack == 1:
            return current_frame
        return np.concatenate(list(frame_buffer), axis=2)

    def _latest_image_from_buffer(self, actor_id):
        frame_buffer = self._prev_image.get(actor_id)
        if isinstance(frame_buffer, deque) and frame_buffer:
            return np.array(frame_buffer[-1], copy=True)
        if frame_buffer is None:
            return None
        return np.array(frame_buffer, copy=True)

    def _latest_frame_from_stacked_obs(self, actor_id, stacked_image):
        channels_per_frame = 1 if self._actor_configs[actor_id].get("use_depth_camera", self._use_depth_camera) else 3
        if stacked_image is None:
            return None
        if stacked_image.ndim == 3 and stacked_image.shape[2] > channels_per_frame:
            return np.array(stacked_image[:, :, -channels_per_frame:], copy=True)
        return np.array(stacked_image, copy=True)

    def set_frame_stack(self, frame_stack):
        frame_stack = self._validate_frame_stack(frame_stack)
        self._framestack = frame_stack
        self._env_config["framestack"] = frame_stack
        self._refresh_observation_spaces()
        self._prev_image = {}

    def _init_hierarchical_interceptor(self):
        default_cfg = {
            "enabled": False,
            "actors": [],
            "vehicle_type": "tesla",
            "critic_models": {
                "tesla": {
                    "weights": os.path.join(PROJECT_ROOT, "research", "offline_critic_pretrain", "exported_tesla_critic", "critic_weights.npz"),
                    "meta": os.path.join(PROJECT_ROOT, "research", "offline_critic_pretrain", "exported_tesla_critic", "critic_meta.json"),
                },
                "carlacola": {
                    "weights": os.path.join(PROJECT_ROOT, "research", "offline_critic_pretrain", "exported_carlacola_critic", "critic_weights.npz"),
                    "meta": os.path.join(PROJECT_ROOT, "research", "offline_critic_pretrain", "exported_carlacola_critic", "critic_meta.json"),
                },
            },
            "vehicle_blueprints": {
                "tesla": "vehicle.tesla.model3",
                "carlacola": "vehicle.carlamotors.carlacola",
                "firetruck": "vehicle.carlamotors.firetruck",
            },
            "num_candidates": 5,
            "horizon": 12,
            "dt": self._env_config.get("fixed_delta_seconds", 0.05),
            "tau_block": -120.0,
            "temperature": 1.0,
            "all_block_penalty": abs(float(DEFAULT_ALL_BLOCK_PENALTY)),
            "keep_local_values": False,
            "steer_offset_span": 0.35,
            "speed_offset_span": 0.15,
        }
        user_cfg = self._env_config.get("hierarchical_interceptor", {}) or {}
        self._interceptor_config = dict(default_cfg)
        self._interceptor_config.update(user_cfg)
        self._interceptor_enabled = bool(self._interceptor_config.get("enabled", False)) and PHASE23_INTERCEPTOR_AVAILABLE
        if bool(self._interceptor_config.get("enabled", False)) and not PHASE23_INTERCEPTOR_AVAILABLE:
            logger.warning("Phase 2/3 interceptor requested but research.offline_critic_pretrain modules are unavailable; falling back to raw controls")

    def _should_use_interceptor(self, actor_id, actor_config):
        if not self._interceptor_enabled:
            return False
        targeted_actors = set(self._interceptor_config.get("actors", []))
        if targeted_actors and actor_id not in targeted_actors:
            return False
        if actor_config.get("auto_control", False):
            return False
        if "vehicle" not in actor_config.get("type", "vehicle"):
            return False
        reward_function = str(actor_config.get("reward_function", "")).strip().lower()
        if not targeted_actors and not reward_function.startswith("advrs"):
            return False
        return True

    def _actor_interceptor_vehicle_type(self, actor_id):
        actor_cfg = self._actor_configs.get(actor_id, {})
        return str(actor_cfg.get("interceptor_vehicle_type", self._interceptor_config.get("vehicle_type", "tesla")))
    def _get_actor_interceptor_setting(self, actor_id, key, default=None):
        actor_cfg = self._actor_configs.get(actor_id, {})
        actor_key = "interceptor_{}".format(key)
        if actor_key in actor_cfg:
            return actor_cfg[actor_key]
        return self._interceptor_config.get(key, default)


    def _resolve_actor_vehicle_blueprint(self, actor_id, available_blueprints):
        actor_cfg = self._actor_configs.get(actor_id, {})
        blueprint_pool = actor_cfg.get("vehicle_blueprint_pool") or []
        if blueprint_pool:
            available_by_id = {blueprint.id: blueprint for blueprint in available_blueprints}
            missing = [blueprint_id for blueprint_id in blueprint_pool if blueprint_id not in available_by_id]
            if missing:
                raise ValueError(
                    "Configured vehicle blueprint pool contains unavailable entries for {}: {}".format(
                        actor_id,
                        ", ".join(missing),
                    )
                )
            episode_index = max(0, int(getattr(self, "_episode", 1)) - 1)
            curriculum_seed = int((getattr(self, "_scenario_curriculum", {}) or {}).get("seed", 1))
            rng = random.Random("blueprint:{}:{}:{}".format(curriculum_seed, episode_index, actor_id))
            selected_id = rng.choice(list(blueprint_pool))
            actor_cfg["active_vehicle_blueprint"] = selected_id
            configs_actor = (getattr(self, "configs", {}) or {}).get("actors", {}).get(actor_id)
            if isinstance(configs_actor, dict):
                configs_actor["active_vehicle_blueprint"] = selected_id
            return available_by_id[selected_id]
        blueprint_id = actor_cfg.get("vehicle_blueprint")
        if blueprint_id:
            for blueprint in available_blueprints:
                if blueprint.id == blueprint_id:
                    return blueprint
            raise ValueError(
                "Configured vehicle blueprint '{}' for actor {} is not available in the current CARLA world".format(
                    blueprint_id, actor_id
                )
            )

        blueprint_filter = actor_cfg.get("vehicle_blueprint_filter")
        if blueprint_filter:
            matched_blueprints = [
                blueprint for blueprint in available_blueprints if blueprint_filter in blueprint.id
            ]
            if not matched_blueprints:
                raise ValueError(
                    "Configured vehicle blueprint filter '{}' for actor {} matched no 4-wheel vehicles".format(
                        blueprint_filter, actor_id
                    )
                )
            return random.choice(matched_blueprints)

        default_blueprints = self._interceptor_config.get("vehicle_blueprints", {}) or {}
        vehicle_type = self._actor_interceptor_vehicle_type(actor_id)
        default_blueprint_id = default_blueprints.get(vehicle_type)
        if default_blueprint_id:
            for blueprint in available_blueprints:
                if blueprint.id == default_blueprint_id:
                    return blueprint
            raise ValueError(
                "Default interceptor blueprint '{}' for vehicle_type '{}' is not available in the current CARLA world".format(
                    default_blueprint_id, vehicle_type
                )
            )

        return None

    def _get_interceptor_critic(self, actor_id):
        actor_cfg = self._actor_configs.get(actor_id, {})
        vehicle_type = self._actor_interceptor_vehicle_type(actor_id)
        models_cfg = self._interceptor_config.get("critic_models", {}) or {}
        default_model_cfg = models_cfg.get(vehicle_type, {})
        weights_path = actor_cfg.get("critic_weights", default_model_cfg.get("weights"))
        metadata_path = actor_cfg.get("critic_meta", default_model_cfg.get("meta"))
        critic_key = (vehicle_type, str(weights_path), str(metadata_path))
        if critic_key not in self._interceptor_critics:
            if (not weights_path) or (not os.path.exists(weights_path)):
                raise FileNotFoundError(
                    "Interceptor critic weights not found for actor {} ({}): {}".format(
                        actor_id, vehicle_type, weights_path
                    )
                )
            if metadata_path and (not os.path.exists(metadata_path)):
                raise FileNotFoundError(
                    "Interceptor critic metadata not found for actor {} ({}): {}".format(
                        actor_id, vehicle_type, metadata_path
                    )
                )
            self._interceptor_critics[critic_key] = ExportedNumpyCritic(weights_path, metadata_path)
            logger.info("[Interceptor] Successfully loaded %s critic for %s.", vehicle_type, actor_id)
        return self._interceptor_critics[critic_key]

    def _interceptor_vehicle_state(self, actor_id):
        transform = self._actors[actor_id].get_transform()
        velocity = self._actors[actor_id].get_velocity()
        return VehicleState(
            x=float(transform.location.x),
            y=float(transform.location.y),
            yaw=float(math.radians(transform.rotation.yaw)),
            speed=float(math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)),
        )

    def _generate_macro_action_candidates(self, actor_id, macro_action):
        vehicle_type = self._actor_interceptor_vehicle_type(actor_id)
        params = get_vehicle_dynamics(vehicle_type)
        dt = float(self._get_actor_interceptor_setting(actor_id, "dt", self._fixed_delta_seconds))
        num_candidates = max(1, int(self._get_actor_interceptor_setting(actor_id, "num_candidates", 5)))
        horizon = max(2, int(self._get_actor_interceptor_setting(actor_id, "horizon", 12)))
        steer_span = float(self._get_actor_interceptor_setting(actor_id, "steer_offset_span", 0.35))
        speed_span = float(self._get_actor_interceptor_setting(actor_id, "speed_offset_span", 0.15))
        steer_offsets = np.linspace(-steer_span, steer_span, num_candidates)
        speed_offsets = np.linspace(-speed_span, speed_span, num_candidates)
        current_state = self._interceptor_vehicle_state(actor_id)
        macro_forward = float(np.clip(macro_action[0], -1.0, 1.0))
        macro_steer = float(np.clip(macro_action[1], -1.0, 1.0))
        candidates = []
        for idx in range(num_candidates):
            sim_state = VehicleState(
                x=current_state.x,
                y=current_state.y,
                yaw=current_state.yaw,
                speed=current_state.speed,
            )
            desired_steer_norm = float(np.clip(macro_steer + steer_offsets[idx], -1.0, 1.0))
            desired_delta = desired_steer_norm * params["delta_max"]
            target_speed = float(np.clip(
                current_state.speed + (macro_forward + float(speed_offsets[idx])) * params["speed_max"] * 0.25,
                0.0,
                params["speed_max"],
            ))
            waypoints = []
            for _ in range(horizon):
                speed_error = target_speed - sim_state.speed
                if speed_error >= 0.0:
                    accel = float(np.clip(params["speed_gain"] * speed_error, 0.0, params["a_max"]))
                else:
                    accel = float(np.clip(params["speed_gain"] * speed_error, -params["brake_max"], 0.0))
                next_speed = float(np.clip(sim_state.speed + accel * dt, 0.0, params["speed_max"]))
                yaw_rate = math.tan(desired_delta) * max(sim_state.speed, 0.1) / max(params["wheelbase"], 1e-6)
                next_yaw = wrap_angle(sim_state.yaw + yaw_rate * dt)
                next_x = sim_state.x + next_speed * math.cos(next_yaw) * dt
                next_y = sim_state.y + next_speed * math.sin(next_yaw) * dt
                sim_state = VehicleState(x=next_x, y=next_y, yaw=next_yaw, speed=next_speed)
                waypoints.append({"x": sim_state.x, "y": sim_state.y, "yaw": sim_state.yaw})
            candidates.append({
                "vehicle_type": vehicle_type,
                "dt": dt,
                "initial_state": {
                    "x": current_state.x,
                    "y": current_state.y,
                    "yaw": current_state.yaw,
                    "speed": current_state.speed,
                },
                "waypoints": waypoints,
                "label": "candidate_{}".format(idx),
            })
        return candidates

    def _selected_trajectory_to_control(self, actor_id, candidate):
        vehicle_type = self._actor_interceptor_vehicle_type(actor_id)
        params = get_vehicle_dynamics(vehicle_type)
        dt = float(candidate.get("dt", self._fixed_delta_seconds))
        current_state = self._interceptor_vehicle_state(actor_id)

        if not candidate.get("waypoints"):
            return {"steer": 0.0, "throttle": 0.0, "brake": 1.0}

        # Use a speed-aware lookahead so the controller tracks the selected
        # trajectory as a path instead of fixating on the very first waypoint.
        lookahead_distance = params["lookahead_base"] + params["lookahead_gain"] * current_state.speed

        target_wp = candidate["waypoints"][-1]
        for wp in candidate["waypoints"]:
            dist = math.hypot(wp["x"] - current_state.x, wp["y"] - current_state.y)
            if dist >= lookahead_distance:
                target_wp = wp
                break

        dx = float(target_wp["x"] - current_state.x)
        dy = float(target_wp["y"] - current_state.y)
        target_heading = math.atan2(dy, dx) if (abs(dx) > 1e-8 or abs(dy) > 1e-8) else current_state.yaw
        heading_error = wrap_angle(target_heading - current_state.yaw)

        desired_delta = float(np.clip(params["target_gain"] * heading_error, -params["delta_max"], params["delta_max"]))
        steer = float(np.clip(desired_delta / max(params["delta_max"], 1e-6), -1.0, 1.0))

        if len(candidate["waypoints"]) > 1:
            wp0 = candidate["waypoints"][0]
            wp1 = candidate["waypoints"][-1]
            horizon_time = max(len(candidate["waypoints"]) * dt, 1e-6)
            target_speed = float(np.clip(math.hypot(wp1["x"] - wp0["x"], wp1["y"] - wp0["y"]) / horizon_time, 0.0, params["speed_max"]))
        else:
            target_speed = current_state.speed

        speed_error = target_speed - current_state.speed
        if speed_error >= 0.0:
            throttle = float(np.clip((params["speed_gain"] * speed_error) / max(params["a_max"], 1e-6), 0.0, 1.0))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip((-params["speed_gain"] * speed_error) / max(params["brake_max"], 1e-6), 0.0, 1.0))

        return {"steer": steer, "throttle": throttle, "brake": brake}

    def _run_hierarchical_interceptor(self, actor_id, macro_action):
        candidates = self._generate_macro_action_candidates(actor_id, macro_action)
        critic = self._get_interceptor_critic(actor_id)
        scored = score_candidates(
            candidates,
            critic=critic,
            tau_block_local=float(self._get_actor_interceptor_setting(actor_id, "tau_block", -120.0)),
            target_len=None,
            target_dt=float(self._get_actor_interceptor_setting(actor_id, "dt", self._fixed_delta_seconds)),
            keep_local_values=bool(self._get_actor_interceptor_setting(actor_id, "keep_local_values", False)),
        )
        resampled = resample_scored_candidates(
            scored,
            sample_count=1,
            seed=int(self._episode * 10000 + self._num_steps.get(actor_id, 0)),
            temperature=float(self._get_actor_interceptor_setting(actor_id, "temperature", 1.0)),
            all_block_penalty=float(self._get_actor_interceptor_setting(actor_id, "all_block_penalty", abs(float(DEFAULT_ALL_BLOCK_PENALTY)))),
        )
        summary = {
            "enabled": True,
            "all_blocked": bool(resampled.get("all_blocked", False)),
            "aeb_triggered": bool(resampled.get("aeb_triggered", False)),
            "selected_indices": list(resampled.get("selected_indices", [])),
            "numeric_fallback_used": bool(resampled.get("numeric_fallback_used", False)),
        }
        if resampled.get("all_blocked", False):
            control = {"steer": float(AEB_ACTION.get("steer", 0.0)), "throttle": 0.0, "brake": float(AEB_ACTION.get("brake", 1.0))}
            summary["penalty_applied"] = float(self._get_actor_interceptor_setting(actor_id, "all_block_penalty", abs(float(DEFAULT_ALL_BLOCK_PENALTY))))
            summary["selected_control"] = dict(control)
            summary["selected_candidate_index"] = None
            return control, summary
        selected_index = int(resampled["selected_indices"][0])
        summary["selected_candidate_index"] = selected_index
        selected_candidate = candidates[selected_index]
        selected_control = self._selected_trajectory_to_control(actor_id, selected_candidate)
        summary["selected_control"] = dict(selected_control)
        for item in resampled.get("candidates", []):
            if int(item.get("candidate_index", -1)) == selected_index:
                summary["selected_weight"] = float(item.get("selected_weight", 0.0))
                summary["selected_route_score"] = float(item.get("route_score", 0.0))
                summary["selected_min_value"] = float(item.get("min_value", 0.0))
                break
        return selected_control, summary

    @staticmethod
    def _get_tcp_port(port=0):
        """
        Get a free tcp port number
        :param port: (default 0) port number. When `0` it will be assigned a free port dynamically
        :return: a port number requested if free otherwise an unhandled exception would be thrown
        """
        s = socket.socket()
        s.bind(("", port))
        server_port = s.getsockname()[1]
        s.close()
        return server_port

    def _init_server(self):
        """Initialize carla server and client

        Returns:
            N/A
        """
        print("Initializing new Carla server...")
        # Create a new server process and start the client.
        # First find a port that is free and then use it in order to avoid
        # crashes due to:"...bind:Address already in use"
        self._server_port = self._get_tcp_port()

        multigpu_success = False
        gpus = GPUtil.getGPUs()
        log_file = os.path.join(LOG_DIR, "server_" + str(self._server_port) + ".log")
        logger.info(
            f"1. Port: {self._server_port}\n"
            f"2. Map: {self._server_map}\n"
            f"3. Binary: {SERVER_BINARY}"
        )
        if multigpu_success is False:
            try:
                print("Using single gpu to initialize carla server")

                self._server_process = subprocess.Popen(
                    [
                        SERVER_BINARY,
                        "-quality-level=Low",
                        "-windowed",
                        "-ResX=800",
                        "-ResY=600",
                        "-benchmark -fps=10",
                        "-carla-server",
                        "-carla-rpc-port={}".format(self._server_port),
                        "-carla-streaming-port=0",
                    ],
                    # for Linux
                    preexec_fn=None if IS_WINDOWS_PLATFORM else os.setsid,
                    # for Windows (not necessary)
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                    if IS_WINDOWS_PLATFORM
                    else 0,
                    stdout=open(log_file, "w"),
                )
                print("Running simulation in single-GPU mode")
            except Exception as e:
                logger.debug(e)
                print("FATAL ERROR while launching server:", sys.exc_info()[0])

        if IS_WINDOWS_PLATFORM:
            live_carla_processes.add(self._server_process.pid)
        else:
            live_carla_processes.add(os.getpgid(self._server_process.pid))

        # The formal training launcher may supervise this Python process.  A
        # C++ libcarla abort bypasses Python finally/atexit handlers, so expose
        # the exact CARLA pid/process-group to that supervisor.  It can then
        # remove only this run's orphaned renderer before resuming latest.pt.
        server_state_file = os.environ.get("MAPPO_CARLA_SERVER_STATE_FILE", "").strip()
        if server_state_file:
            try:
                server_state_dir = os.path.dirname(os.path.abspath(server_state_file))
                if server_state_dir:
                    os.makedirs(server_state_dir, exist_ok=True)
                server_pgid = (
                    self._server_process.pid
                    if IS_WINDOWS_PLATFORM
                    else os.getpgid(self._server_process.pid)
                )
                with open(server_state_file, "w", encoding="utf-8") as handle:
                    json.dump(
                        {
                            "pid": int(self._server_process.pid),
                            "pgid": int(server_pgid),
                            "port": int(self._server_port),
                        },
                        handle,
                    )
            except Exception as exc:
                print("Warning: could not write CARLA server state file: {}".format(exc))

        # Start client
        self._client = None
        while self._client is None:
            try:
                print("connecting to carla ... server port:",self._server_port)
                self._client = carla.Client("localhost", self._server_port)
                # The socket establishment could takes some time
                time.sleep(2)
                self._client.set_timeout(20.0)
                print(
                    "Client successfully connected to server, Carla-Server version: ",
                    self._client.get_server_version(),
                )
            except RuntimeError as re:
                if "timeout" not in str(re) and "time-out" not in str(re):
                    print("Could not connect to Carla server because:", re)
                self._client = None

        self._client.set_timeout(60.0)
        # load map using client api since 0.9.6+
        self._client.load_world(self._server_map)
        self.world = self._client.get_world()
        world_settings = self.world.get_settings()
        world_settings.synchronous_mode = self._sync_server
        if self._sync_server:
            # Synchronous mode
            # try:
            # Available with CARLA version>=0.9.6
            # Set fixed_delta_seconds to have reliable physics between sim steps
            world_settings.fixed_delta_seconds = self._fixed_delta_seconds
        self.world.apply_settings(world_settings)
        # Set up traffic manager
        self._traffic_manager_port = self._get_tcp_port()
        self._traffic_manager = self._client.get_trafficmanager(self._traffic_manager_port)
        self._traffic_manager.set_global_distance_to_leading_vehicle(2.5)
        self._traffic_manager.set_respawn_dormant_vehicles(True)
        self._traffic_manager.set_synchronous_mode(self._sync_server)



        # Set the spectator/server view if rendering is enabled
        if self._render and self._env_config.get("spectator_loc"):
            spectator = self.world.get_spectator()
            spectator_loc = carla.Location(*self._env_config["spectator_loc"])
            d = 6.4
            angle = 160  # degrees
            a = math.radians(angle)
            location = (
                carla.Location(d * math.cos(a), d * math.sin(a), 2.0) + spectator_loc
            )
            spectator.set_transform(
                # carla.Transform(location, carla.Rotation(yaw=180 + angle, pitch=-15))
                carla.Transform(location, carla.Rotation(pitch=-90))
            )

        if self._env_config.get("enable_planner"):
            planner_dao = GlobalRoutePlannerDAO(self.world.get_map())
            self.planner = GlobalRoutePlannerv1(planner_dao)
            self.planner.setup()

    def _clean_world(self):
        """Destroy all actors cleanly before exiting

        Returns:
            N/A
        """
        # Camera sensors are attached to vehicles. Stop and destroy them
        # before their parent actors; otherwise CARLA may leave Vulkan image
        # buffers alive across repeated episode resets.
        cameras = list(self._cameras.values())
        self._cameras = {}
        for camera in cameras:
            try:
                camera.destroy()
            except Exception:
                pass

        collisions = list(self._collisions.values())
        lanes = list(self._lane_invasions.values())
        actors = list(self._actors.values())
        npc_vehicles = list(self._npc_vehicles)
        npc_pedestrians = list(self._npc_pedestrians)
        self._actors = {}
        self._actor_id_in_carla = {}
        self._npc_vehicles = []
        self._npc_pedestrians = []
        self._path_trackers = {}
        self._collisions = {}
        self._lane_invasions = {}
        self._behavior_agents = {}
        self._target_waypoint = {}

        # Collision and lane sensors also own asynchronous callbacks.  Merely
        # destroying them can leave a libcarla callback thread holding the old
        # episode/client until Python's cyclic GC runs.  Stop every callback
        # explicitly before destroying the parent vehicles.
        for wrapper in collisions + lanes:
            sensor = getattr(wrapper, "sensor", None)
            if sensor is None:
                continue
            try:
                sensor.stop()
            except Exception:
                pass
            try:
                if sensor.is_alive:
                    sensor.destroy()
            except Exception:
                pass
            try:
                wrapper.sensor = None
            except Exception:
                pass
        for actor in actors:
            try:
                if actor.is_alive:
                    actor.destroy()
            except Exception:
                pass
        for npc in npc_vehicles:
            try:
                npc.destroy()
            except Exception:
                pass
        if npc_pedestrians:
            for npc in zip(*npc_pedestrians):
                try:
                    npc[1].stop()  # stop controller
                except Exception:
                    pass
                try:
                    npc[0].destroy()  # kill entity
                except Exception:
                    pass
        self._initial_distance_to_end = {}
        self._end_distance_to_end = {}
        self._time_to_firstcollision={}
        self._time_to_goal={}
        self._interceptor_last_result = {}
        self._interceptor_penalty_flags = {}
        # Force CameraManager/sensor wrapper finalizers to run while their
        # server is still reachable, rather than after a later hard restart.
        cameras = None
        collisions = None
        lanes = None
        actors = None
        npc_vehicles = None
        npc_pedestrians = None
        gc.collect()
        print("Cleaned-up the world...")

    def _clear_server_state(self):
        """Release every old CARLA proxy, then stop and reap its process.

        The order is important for CARLA 0.9.13.  If the server is killed
        while a sensor/traffic-manager/world proxy is still pending garbage
        collection, libcarla can later issue an RPC to the old port and abort
        the entire Python process with an uncaught C++ TimeoutException.
        """
        print("Clearing Carla server state")
        process = self._server_process
        tracked_process = None

        # Clear Python objects that retain CARLA Actor/World/Map/Episode
        # handles while the old server is still alive.  This includes objects
        # not recreated by a normal soft episode reset.
        manual_camera = self._manual_control_camera_manager
        self._manual_control_camera_manager = None
        if manual_camera is not None:
            try:
                manual_camera.destroy()
            except Exception:
                pass
        self._manual_controller = None
        self._path_trackers = {}
        self._behavior_agents = {}
        self._target_waypoint = {}
        self._prev_measurement = {}
        self._obs_dict = {}
        self._actors = {}
        self._actor_id_in_carla = {}
        self._cameras = {}
        self._collisions = {}
        self._lane_invasions = {}
        self._npc_vehicles = []
        self._npc_pedestrians = []
        self.planner = None
        self._traffic_manager = None
        self.world = None

        # Keep one local client reference until all dependent proxies have
        # been collected; then release the client before killing the process.
        old_client = self._client
        self._client = None
        gc.collect()
        old_client = None
        gc.collect()

        try:
            if process is not None:
                if IS_WINDOWS_PLATFORM:
                    tracked_process = process.pid
                    subprocess.call(
                        ["taskkill", "/F", "/T", "/PID", str(process.pid)]
                    )
                else:
                    try:
                        tracked_process = os.getpgid(process.pid)
                    except ProcessLookupError:
                        tracked_process = None
                    if tracked_process is not None:
                        try:
                            os.killpg(tracked_process, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                # Reap the child process so hard-reset/error cleanup does not
                # accumulate zombie CarlaUE4 processes.
                try:
                    process.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.0)
        finally:
            if tracked_process is not None:
                live_carla_processes.discard(tracked_process)
            self._server_port = None
            self._server_process = None
            server_state_file = os.environ.get(
                "MAPPO_CARLA_SERVER_STATE_FILE", ""
            ).strip()
            if server_state_file:
                try:
                    os.remove(server_state_file)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    print(
                        "Warning: could not remove CARLA server state file: {}".format(
                            exc
                        )
                    )

        # UE4/Vulkan teardown continues briefly after the process exits.  Do
        # not overlap that teardown with creation of the replacement server.
        if process is not None:
            time.sleep(2.0)

    def reset(self):
        """Reset the carla world, call _init_server()

        Returns:
            N/A
        """
        # World reset and new scenario selection if multiple are available
        self._episode += 1
        self._stopline_crossed_previous = {}
        self._planner_debug_printed.clear()
        self._load_scenario(self._scenario_config)
        self._prepare_curriculum_instance()

        for retry in range(RETRIES_ON_ERROR):
            try:
                if not self._server_process:
                    self._init_server()
                    self._configure_signalized_scenario_from_map()
                    self._apply_eval_start_jitter()
                    self._reset(clean_world=False)
                else:
                    self._configure_signalized_scenario_from_map()
                    self._apply_eval_start_jitter()
                    self._reset()
                break
            except Exception as e:
                print("Error during reset: {}".format(traceback.format_exc()))
                print("reset(): Retry #: {}/{}".format(retry + 1, RETRIES_ON_ERROR))
                self._clear_server_state()
                if retry + 1 >= RETRIES_ON_ERROR:
                    raise e
                print("Retrying reset with a fresh CARLA server...")

        self._apply_curriculum_signal_phase()
        self._validate_signalized_scenario()

        # Set appropriate initial values for all actors
        for actor_id, actor_config in self._actor_configs.items():
            self._time_to_firstcollision[actor_id] = None
            self._time_to_goal[actor_id] = None
            self._interceptor_last_result[actor_id] = None
            self._interceptor_penalty_flags[actor_id] = False
            if self._done_dict.get(actor_id, True):
                self._prev_image[actor_id] = self._new_frame_buffer()
                self._target_waypoint[actor_id] = None
                self._last_reward[actor_id] = None
                self._total_reward[actor_id] = None
                self._num_steps[actor_id] = 0
                # self._behavior_agents[actor_id]=None
                py_measurement = self._read_observation(actor_id)
                self._prev_measurement[actor_id] = py_measurement
                cam = self._cameras.get(actor_id)
                if cam is None:
                    # Keep the legacy raw-observation shape for the passive ego
                    # slot while allocating no ego camera or Vulkan buffer.
                    image = np.zeros(
                        (self._y_res, self._x_res, self._frame_channels()),
                        dtype=np.uint8,
                    )
                else:
                    # Wait for the sensor (camera) actor to start streaming.
                    while cam.callback_count == 0:
                        if self._sync_server:
                            self.world.tick()
                    if cam.image is None:
                        print("callback_count:", actor_id, ":", cam.callback_count)
                    image = cam.image
                obs = self._encode_obs(actor_id, image, py_measurement)
                self._obs_dict[actor_id] = obs
                # Actor correctly reset
                self._done_dict[actor_id] = False

        return self._obs_dict

    @staticmethod
    def _planner_ref_payload_from_waypoint(waypoint):
        if waypoint is None:
            return 0.0, 0.0, 0.0
        transform = waypoint.transform
        location = transform.location
        rotation = transform.rotation
        return float(location.x), float(location.y), math.radians(float(rotation.yaw))

    @staticmethod
    def _planner_debug_waypoint_summary(waypoint):
        if waypoint is None:
            return "None"
        transform = waypoint.transform
        location = transform.location
        rotation = transform.rotation
        return (
            "road={road} lane={lane} junction={junction} "
            "loc=({x:.2f}, {y:.2f}, {z:.2f}) yaw={yaw:.1f}"
        ).format(
            road=int(getattr(waypoint, "road_id", -1)),
            lane=int(getattr(waypoint, "lane_id", 0)),
            junction=bool(getattr(waypoint, "is_junction", False)),
            x=float(location.x),
            y=float(location.y),
            z=float(location.z),
            yaw=float(rotation.yaw),
        )

    @staticmethod
    def _planner_debug_normalize_heading_delta(angle_degrees):
        return ((float(angle_degrees) + 180.0) % 360.0) - 180.0

    @classmethod
    def _planner_debug_turn_hint_from_delta(cls, heading_delta):
        normalized = cls._planner_debug_normalize_heading_delta(heading_delta)
        if normalized > 1.0:
            return "right"
        if normalized < -1.0:
            return "left"
        return "straight"

    @staticmethod
    def _planner_debug_candidate_sort_key(candidate):
        waypoint = candidate["waypoint"]
        route_preview = candidate["route_preview"]
        is_junction = bool(getattr(waypoint, "is_junction", False))
        heading_delta = float(route_preview.get("heading_delta", 0.0))
        return (
            is_junction,
            float(candidate["sample_distance"]),
            abs(heading_delta),
            float(candidate["raw_distance"]),
            int(route_preview.get("route_length", 0)),
            int(getattr(waypoint, "road_id", -1)),
            int(getattr(waypoint, "lane_id", 0)),
        )

    def _planner_debug_route_preview(
        self,
        behavior_agent,
        start_waypoint,
        end_waypoint,
        actor_yaw,
    ):
        route_trace = []
        try:
            route_trace = behavior_agent.trace_route(start_waypoint, end_waypoint)
        except Exception as exc:
            return {
                "option_name": "ERROR",
                "heading_delta": 0.0,
                "turn_hint": "unknown",
                "preview_waypoint": end_waypoint,
                "route_length": 0,
                "error": str(exc),
            }

        preview_waypoint = end_waypoint
        preview_option = None
        if route_trace:
            preview_index = min(
                max(self._planner_debug_lookahead_steps - 1, 0),
                len(route_trace) - 1,
            )
            preview_waypoint, preview_option = route_trace[preview_index]

        meaningful_option = None
        for _, road_option in route_trace:
            if road_option not in (RoadOption.LANEFOLLOW, RoadOption.VOID):
                meaningful_option = road_option
                break

        resolved_option = meaningful_option if meaningful_option is not None else preview_option
        option_name = (
            getattr(resolved_option, "name", str(resolved_option))
            if resolved_option is not None
            else "None"
        )
        preview_yaw = (
            float(preview_waypoint.transform.rotation.yaw)
            if preview_waypoint is not None
            else float(actor_yaw)
        )
        heading_delta = self._planner_debug_normalize_heading_delta(
            preview_yaw - actor_yaw
        )
        return {
            "option_name": option_name,
            "heading_delta": heading_delta,
            "turn_hint": self._planner_debug_turn_hint_from_delta(heading_delta),
            "preview_waypoint": preview_waypoint,
            "route_length": len(route_trace),
            "error": None,
        }

    def _planner_debug_nearby_end_candidates(
        self,
        world_map,
        behavior_agent,
        start_waypoint,
        end_location,
        actor_yaw,
        radius=None,
        step=None,
        max_candidates=None,
    ):
        radius = self._planner_debug_candidate_radius if radius is None else float(radius)
        step = self._planner_debug_candidate_step if step is None else float(step)
        max_candidates = (
            self._planner_debug_candidate_max
            if max_candidates is None
            else int(max_candidates)
        )
        candidate_records = {}
        num_steps = max(int(round(radius / step)), 1)
        for ix in range(-num_steps, num_steps + 1):
            for iy in range(-num_steps, num_steps + 1):
                sample_x = float(end_location.x) + ix * step
                sample_y = float(end_location.y) + iy * step
                sample_location = carla.Location(
                    x=sample_x,
                    y=sample_y,
                    z=float(end_location.z),
                )
                waypoint = world_map.get_waypoint(sample_location, project_to_road=True)
                if waypoint is None:
                    continue
                key = (
                    int(getattr(waypoint, "road_id", -1)),
                    int(getattr(waypoint, "section_id", 0)),
                    int(getattr(waypoint, "lane_id", 0)),
                )
                snapped_location = waypoint.transform.location
                raw_distance = math.hypot(
                    float(snapped_location.x) - float(end_location.x),
                    float(snapped_location.y) - float(end_location.y),
                )
                sample_distance = math.hypot(
                    sample_x - float(end_location.x),
                    sample_y - float(end_location.y),
                )
                route_preview = self._planner_debug_route_preview(
                    behavior_agent,
                    start_waypoint,
                    waypoint,
                    actor_yaw,
                )
                record = {
                    "waypoint": waypoint,
                    "raw_distance": raw_distance,
                    "sample_distance": sample_distance,
                    "sample_xy": (sample_x, sample_y),
                    "route_preview": route_preview,
                }
                previous = candidate_records.get(key)
                if previous is None or (
                    sample_distance,
                    raw_distance,
                ) < (
                    previous["sample_distance"],
                    previous["raw_distance"],
                ):
                    candidate_records[key] = record

        ordered = sorted(
            candidate_records.values(),
            key=self._planner_debug_candidate_sort_key,
        )
        return ordered[:max_candidates]

    def _planner_debug_enabled_for_actor(self, actor_id):
        if not self._planner_debug_enabled:
            return False
        if actor_id in self._planner_debug_printed:
            return False
        if not self._planner_debug_actor_ids:
            return True
        return actor_id in self._planner_debug_actor_ids

    def _log_planner_attachment_debug(self, actor_id):
        if not self._planner_debug_enabled_for_actor(actor_id):
            return
        actor = self._actors.get(actor_id)
        behavior_agent = self._behavior_agents.get(actor_id)
        local_planner = getattr(behavior_agent, "_local_planner", None)
        if actor is None or local_planner is None:
            return
        if actor_id not in self._start_pos or actor_id not in self._end_pos:
            return

        start_pos = self._start_pos[actor_id]
        end_pos = self._end_pos[actor_id]
        world_map = self.world.get_map()
        start_location = carla.Location(
            x=float(start_pos[0]),
            y=float(start_pos[1]),
            z=float(start_pos[2]),
        )
        end_location = carla.Location(
            x=float(end_pos[0]),
            y=float(end_pos[1]),
            z=float(end_pos[2]),
        )
        start_waypoint = world_map.get_waypoint(start_location, project_to_road=True)
        end_waypoint = world_map.get_waypoint(end_location)

        waypoint_queue = getattr(local_planner, "_waypoints_queue", None)
        queue_len = len(waypoint_queue) if waypoint_queue is not None else 0
        target_waypoint = getattr(local_planner, "target_waypoint", None)
        target_road_option = getattr(local_planner, "target_road_option", None)
        if target_waypoint is None and queue_len > 0:
            target_waypoint, target_road_option = waypoint_queue[0]

        lookahead_waypoint = None
        lookahead_road_option = None
        if hasattr(local_planner, "get_incoming_waypoint_and_direction"):
            lookahead_waypoint, lookahead_road_option = local_planner.get_incoming_waypoint_and_direction(
                steps=self._planner_debug_lookahead_steps
            )
        if lookahead_waypoint is None and queue_len > 0:
            lookahead_waypoint, lookahead_road_option = waypoint_queue[-1]

        actor_transform = actor.get_transform()
        actor_location = actor_transform.location
        actor_yaw = float(actor_transform.rotation.yaw)
        lookahead_yaw = (
            float(lookahead_waypoint.transform.rotation.yaw)
            if lookahead_waypoint is not None
            else actor_yaw
        )
        heading_delta = self._planner_debug_normalize_heading_delta(
            lookahead_yaw - actor_yaw
        )
        # CARLA uses a left-handed yaw convention, so a positive yaw delta is
        # a clockwise turn in world coordinates, which matches positive steer.
        relative_turn = self._planner_debug_turn_hint_from_delta(heading_delta)
        road_option = (
            lookahead_road_option
            if lookahead_road_option is not None
            else target_road_option
        )
        road_option_name = (
            getattr(road_option, "name", str(road_option))
            if road_option is not None
            else "None"
        )

        print(
            "[planner-debug] episode={} actor={} map={}".format(
                int(self._episode),
                actor_id,
                self._map,
            )
        )
        print(
            "[planner-debug] raw_start={} raw_end={}".format(
                [float(value) for value in start_pos[:3]],
                [float(value) for value in end_pos[:3]],
            )
        )
        print(
            "[planner-debug] spawn loc=({:.2f}, {:.2f}, {:.2f}) yaw={:.1f}".format(
                float(actor_location.x),
                float(actor_location.y),
                float(actor_location.z),
                actor_yaw,
            )
        )
        print(
            "[planner-debug] snapped_start {}".format(
                self._planner_debug_waypoint_summary(start_waypoint)
            )
        )
        print(
            "[planner-debug] snapped_end   {}".format(
                self._planner_debug_waypoint_summary(end_waypoint)
            )
        )
        print(
            "[planner-debug] target_wp     {}".format(
                self._planner_debug_waypoint_summary(target_waypoint)
            )
        )
        print(
            "[planner-debug] lookahead_wp  {} steps={} queue_len={} road_option={}".format(
                self._planner_debug_waypoint_summary(lookahead_waypoint),
                self._planner_debug_lookahead_steps,
                queue_len,
                road_option_name,
            )
        )
        print(
            "[planner-debug] relative_heading_delta_deg={:.1f} turn_hint={}".format(
                heading_delta,
                relative_turn,
            )
        )
        nearby_candidates = self._planner_debug_nearby_end_candidates(
            world_map,
            behavior_agent,
            start_waypoint,
            end_location,
            actor_yaw,
        )
        recommended_candidate = None
        for index, candidate in enumerate(nearby_candidates, start=1):
            preview = candidate["route_preview"]
            preview_suffix = ""
            if preview.get("error"):
                preview_suffix = " error={}".format(preview["error"])
            print(
                "[planner-debug] nearby_end_candidate[{idx}] sample=({sx:.2f}, {sy:.2f}) "
                "sample_dist={sd:.2f} snapped_dist={rd:.2f} {wp} "
                "route_option={opt} preview_delta_deg={delta:.1f} turn_hint={turn} route_len={route_len}{suffix}".format(
                    idx=index,
                    sx=candidate["sample_xy"][0],
                    sy=candidate["sample_xy"][1],
                    sd=float(candidate["sample_distance"]),
                    rd=float(candidate["raw_distance"]),
                    wp=self._planner_debug_waypoint_summary(candidate["waypoint"]),
                    opt=preview["option_name"],
                    delta=float(preview["heading_delta"]),
                    turn=preview["turn_hint"],
                    route_len=int(preview["route_length"]),
                    suffix=preview_suffix,
                )
            )
            if (
                recommended_candidate is None
                and not bool(getattr(candidate["waypoint"], "is_junction", False))
            ):
                recommended_candidate = candidate
        if recommended_candidate is None and nearby_candidates:
            recommended_candidate = nearby_candidates[0]
        if recommended_candidate is not None:
            preview = recommended_candidate["route_preview"]
            print(
                "[planner-debug] recommended_end_sample=({sx:.2f}, {sy:.2f}) {wp} "
                "route_option={opt} preview_delta_deg={delta:.1f} turn_hint={turn}".format(
                    sx=recommended_candidate["sample_xy"][0],
                    sy=recommended_candidate["sample_xy"][1],
                    wp=self._planner_debug_waypoint_summary(
                        recommended_candidate["waypoint"]
                    ),
                    opt=preview["option_name"],
                    delta=float(preview["heading_delta"]),
                    turn=preview["turn_hint"],
                )
            )
        self._planner_debug_printed.add(actor_id)

    def get_planner_ref_dict(self, actor_ids=None, lookahead_steps=8):
        actor_ids = list(self._actor_configs.keys() if actor_ids is None else actor_ids)
        lookahead_steps = max(int(lookahead_steps), 1)
        refs = {}
        for actor_id in actor_ids:
            payload = {
                "target_x": 0.0,
                "target_y": 0.0,
                "target_yaw": 0.0,
                "lookahead_x": 0.0,
                "lookahead_y": 0.0,
                "lookahead_yaw": 0.0,
                "queue_len": 0,
                "road_option_id": -1,
            }
            behavior_agent = self._behavior_agents.get(actor_id)
            local_planner = getattr(behavior_agent, "_local_planner", None) if behavior_agent is not None else None
            if local_planner is None:
                refs[actor_id] = payload
                continue

            waypoint_queue = getattr(local_planner, "_waypoints_queue", None)
            queue_len = len(waypoint_queue) if waypoint_queue is not None else 0
            payload["queue_len"] = int(queue_len)

            target_waypoint = getattr(local_planner, "target_waypoint", None)
            target_road_option = getattr(local_planner, "target_road_option", None)
            if target_waypoint is None and queue_len > 0:
                target_waypoint, target_road_option = waypoint_queue[0]
            target_x, target_y, target_yaw = self._planner_ref_payload_from_waypoint(target_waypoint)
            payload["target_x"] = target_x
            payload["target_y"] = target_y
            payload["target_yaw"] = target_yaw

            lookahead_waypoint = None
            road_option = None
            if hasattr(local_planner, "get_incoming_waypoint_and_direction"):
                lookahead_waypoint, road_option = local_planner.get_incoming_waypoint_and_direction(steps=lookahead_steps)
            if lookahead_waypoint is None and queue_len > 0:
                lookahead_waypoint, road_option = waypoint_queue[-1]
            lookahead_x, lookahead_y, lookahead_yaw = self._planner_ref_payload_from_waypoint(lookahead_waypoint)
            payload["lookahead_x"] = lookahead_x
            payload["lookahead_y"] = lookahead_y
            payload["lookahead_yaw"] = lookahead_yaw

            resolved_option = road_option if road_option is not None else target_road_option
            payload["road_option_id"] = int(getattr(resolved_option, "value", -1))
            refs[actor_id] = payload

        return refs

    # ! Deprecated method
    def _on_render(self):
        """Render the pygame window.

        Args:

        Returns:
            N/A
        """
        pass

    def _spawn_new_actor(self, actor_id):
        """Spawn an agent as per the blueprint at the given pose

        Args:
            blueprint: Blueprint of the actor. Can be a Vehicle or Pedestrian
            pose: carla.Transform object with location and rotation

        Returns:
            An instance of a subclass of carla.Actor. carla.Vehicle in the case
            of a Vehicle agent.

        """
        actor_type = self._actor_configs[actor_id].get("type", "vehicle_4W")
        if actor_type not in self._supported_active_actor_types:
            print("Unsupported actor type:{}. Using vehicle_4W as the type")
            actor_type = "vehicle_4W"

        if actor_type == "traffic_light":
            # Traffic lights already exist in the world & can't be spawned.
            # Find closest traffic light actor in world.actor_list and return
            from cleanrl_mappo.runtime.core.controllers import traffic_lights

            loc = carla.Location(
                self._start_pos[actor_id][0],
                self._start_pos[actor_id][1],
                self._start_pos[actor_id][2],
            )
            rot = (
                self.world.get_map()
                .get_waypoint(loc, project_to_road=True)
                .transform.rotation
            )
            #: If yaw is provided in addition to (X, Y, Z), set yaw
            if len(self._start_pos[actor_id]) > 3:
                rot.yaw = self._start_pos[actor_id][3]
            transform = carla.Transform(loc, rot)
            self._actor_configs[actor_id]["start_transform"] = transform
            tls = traffic_lights.get_tls(self.world, transform, sort=True)
            return tls[0][0]  #: Return the key (carla.TrafficLight object) of
            #: closest match

        if actor_type == "pedestrian":
            blueprints = self.world.get_blueprint_library().filter(
                "walker.pedestrian.*"
            )

        elif actor_type == "vehicle_4W":
            blueprints = self.world.get_blueprint_library().filter("vehicle")
            # Further filter down to 4-wheeled vehicles
            blueprints = [
                b for b in blueprints if int(b.get_attribute("number_of_wheels")) == 4
            ]
            configured_blueprint = self._resolve_actor_vehicle_blueprint(actor_id, blueprints)
            if configured_blueprint is None and self.exclude_hard_vehicles:
                blueprints = list(
                    filter(
                        lambda x: not (
                            x.id.endswith("microlino")
                            or x.id.endswith("carlacola")
                            or x.id.endswith("cybertruck")
                            or x.id.endswith("t2")
                            or x.id.endswith("sprinter")
                            or x.id.endswith("firetruck")
                            or x.id.endswith("ambulance")
                            or x.id.endswith("patrol_2021")
                            or x.id.endswith("patrol")
                            or x.id.endswith("t2")
                        ),
                        blueprints,
                    )
                )
        elif actor_type == "vehicle_2W":
            # blueprints = self.world.get_blueprint_library().filter("vehicle")
            # # Further filter down to 2-wheeled vehicles
            # blueprints = [
            #     b for b in blueprints if int(b.get_attribute("number_of_wheels")) == 2
            # ]
            blueprints = [self.world.get_blueprint_library().find("vehicle.kawasaki.ninja"),
                          self.world.get_blueprint_library().find("vehicle.harley-davidson.low_rider"),
                          self.world.get_blueprint_library().find("vehicle.yamaha.yzf")]

        blueprint = configured_blueprint if actor_type == "vehicle_4W" and configured_blueprint is not None else random.choice(blueprints)
        loc = carla.Location(
            x=self._start_pos[actor_id][0],
            y=self._start_pos[actor_id][1],
            z=self._start_pos[actor_id][2],
        )
        rot = (
            self.world.get_map()
            .get_waypoint(loc, project_to_road=True)
            .transform.rotation
        )
        #: If yaw is provided in addition to (X, Y, Z), set yaw
        if len(self._start_pos[actor_id]) > 3:
            rot.yaw = self._start_pos[actor_id][3]
        transform = carla.Transform(loc, rot)
        self._actor_configs[actor_id]["start_transform"] = transform
        vehicle = None
        if actor_id == "ego":
            blueprint = self.world.get_blueprint_library().find("vehicle.lincoln.mkz_2017")
            blueprint.set_attribute('role_name', 'ego_vehicle')
        print(actor_id," blueprint:",blueprint)
        for retry in range(RETRIES_ON_ERROR):
            vehicle = self.world.try_spawn_actor(blueprint, transform)
            if self._sync_server:
                self.world.tick()
            if vehicle is not None and vehicle.get_location().z > 0.0:
                # Register it under traffic manager
                # Walker vehicle type does not have autopilot. Use walker controller ai
                if actor_type == "pedestrian":
                    # vehicle.set_simulate_physics(False)
                    pass
                else:
                    vehicle.set_autopilot(False, self._traffic_manager.get_port())
                break
            # Wait to see if spawn area gets cleared before retrying
            # time.sleep(0.5)
            # self._clean_world()
            print("spawn_actor: Retry#:{}/{}".format(retry + 1, RETRIES_ON_ERROR))
        if vehicle is None:
            # Request a spawn one last time possibly raising the error
            vehicle = self.world.spawn_actor(blueprint, transform)

        self._apply_initial_speed(actor_id, vehicle)
        return vehicle

    def _initial_velocity_for_actor(self, actor_id, actor):
        actor_config = self._actor_configs.get(actor_id, {})
        actor_type = str(actor_config.get("type", ""))
        if not actor_type.startswith("vehicle"):
            return None
        initial_speed = float(actor_config.get("initial_speed_mps") or 0.0)
        if initial_speed <= 0.0:
            return None

        transform = actor.get_transform()
        if hasattr(transform, "get_forward_vector"):
            forward = transform.get_forward_vector()
            forward_x = float(forward.x)
            forward_y = float(forward.y)
            forward_z = float(getattr(forward, "z", 0.0))
        else:
            yaw_rad = math.radians(float(transform.rotation.yaw))
            forward_x = math.cos(yaw_rad)
            forward_y = math.sin(yaw_rad)
            forward_z = 0.0

        return carla.Vector3D(
            x=initial_speed * forward_x,
            y=initial_speed * forward_y,
            z=initial_speed * forward_z,
        )

    def _apply_initial_speed(self, actor_id, actor):
        velocity = self._initial_velocity_for_actor(actor_id, actor)
        if velocity is None:
            return
        if hasattr(actor, "set_target_velocity"):
            actor.set_target_velocity(velocity)
        elif hasattr(actor, "set_velocity"):
            actor.set_velocity(velocity)

    def _reset(self, clean_world=True):
        """Reset the state of the actors.
        A "soft" reset is performed in which the existing actors are destroyed
        and the necessary actors are spawned into the environment without
        affecting other aspects of the environment.
        If the "soft" reset fails, a "hard" reset is performed in which
        the environment's entire state is destroyed and a fresh instance of
        the server is created from scratch. Note that the "hard" reset is
        expected to take more time. In both of the reset modes ,the state/
        pose and configuration of all actors (including the sensor actors) are
        (re)initialized as per the actor configuration.

        Returns:
            dict: Dictionaries of observations for actors.

        Raises:
            RuntimeError: If spawning an actor at its initial state as per its'
            configuration fails (eg.: Due to collision with an existing object
            on that spot). This Error will be handled by the caller
            `self.reset()` which will perform a "hard" reset by creating
            a new server instance
        """

        self._done_dict["__all__"] = False
        self._lateral_distance = defaultdict(list)
        if clean_world:
            self._clean_world()

        weather_num = 0
        if "weather_distribution" in self._scenario_map:
            weather_num = random.choice(self._scenario_map["weather_distribution"])
            if weather_num not in WEATHERS:
                weather_num = 0

        self.world.set_weather(WEATHERS[weather_num])

        self._weather = [
            self.world.get_weather().cloudiness,
            self.world.get_weather().precipitation,
            self.world.get_weather().precipitation_deposits,
            self.world.get_weather().wind_intensity,
        ]

        for actor_id, actor_config in self._actor_configs.items():
            # if self._done_dict.get(actor_id, True):
            if True:
                self._measurements_file_dict[actor_id] = None
                self._episode_id_dict[actor_id] = datetime.today().strftime(
                    "%Y-%m-%d_%H-%M-%S_%f"
                )
                actor_config = self._actor_configs[actor_id]

                # Try to spawn actor (soft reset) or fail and reinitialize the server before get back here
                try:
                    self._actors[actor_id] = self._spawn_new_actor(actor_id)
                    actor_id_in_carla = self._actors[actor_id].id 
                    self._actor_id_in_carla[actor_id_in_carla] = actor_id
                except RuntimeError as spawn_err:
                    del self._done_dict[actor_id]
                    # Chain the exception & re-raise to be handled by the caller `self.reset()`
                    raise spawn_err from RuntimeError(
                        "Unable to spawn actor:{}".format(actor_id)
                    )

                if self._env_config["enable_planner"]:
                    self._path_trackers[actor_id] = PathTracker(
                        self.world,
                        self.planner,
                        (
                            self._start_pos[actor_id][0],
                            self._start_pos[actor_id][1],
                            self._start_pos[actor_id][2],
                        ),
                        (
                            self._end_pos[actor_id][0],
                            self._end_pos[actor_id][1],
                            self._end_pos[actor_id][2],
                        ),
                        self._actors[actor_id],
                    )

                    # print("pathtracker ",actor_id)
                # if actor_config["auto_control"]:
                self._behavior_agents[actor_id] = self._create_behavior_agent(actor_id)

                if self._behavior_agents[actor_id] is not None:
                    self._initial_distance_to_end[actor_id] = get_distance_to_end(self._actors[actor_id].get_location(),
                                                                                  self._behavior_agents[actor_id]._local_planner._waypoints_queue)
                self._log_planner_attachment_debug(actor_id)

                # Spawn collision and lane sensors if necessary
                if actor_config["collision_sensor"] == "on":
                    collision_sensor = CollisionSensor(self._actors[actor_id], hud=0, ego=self._actors["ego"])
                    self._collisions.update({actor_id: collision_sensor})

                if actor_config["lane_sensor"] == "on":
                    lane_sensor = LaneInvasionSensor(self._actors[actor_id], 0)
                    self._lane_invasions.update({actor_id: lane_sensor})

                # Spawn a camera only when this actor needs image observations.
                # The ego vehicle is a rule-following reference vehicle and
                # does not need an RGB sensor in the MAPPO run.
                camera_enabled = bool(actor_config.get("camera_enabled", True))
                camera_type = actor_config.get("camera_type")
                if camera_enabled and camera_type:
                    pygame.font.init()  # for HUD
                    hud = HUD(self._env_config["x_res"], self._env_config["y_res"])
                    camera_manager = CameraManager(self._actors[actor_id], hud)
                    if actor_config["log_images"]:
                        camera_manager.set_recording_option(1)

                    camera_pos = actor_config.get("camera_position", 0)
                    camera_types = [ct.name for ct in CAMERA_TYPES]
                    assert (
                        camera_type in camera_types
                    ), "Camera type `{}` not available. Choose in {}.".format(
                        camera_type, camera_types
                    )
                    camera_manager.set_sensor(
                        CAMERA_TYPES[camera_type].value - 1, int(camera_pos), notify=False
                    )
                    assert camera_manager.sensor.is_listening
                    self._cameras.update({actor_id: camera_manager})

                # Manual Control
                if actor_config["manual_control"]:
                    self._control_clock = pygame.time.Clock()

                    self._manual_controller = KeyboardControl(
                        self, actor_config["auto_control"]
                    )
                    self._manual_controller.actor_id = actor_id

                    self.world.on_tick(self._hud.on_world_tick)
                    self._manual_control_camera_manager = CameraManager(
                        self._actors[actor_id], self._hud
                    )
                    self._manual_control_camera_manager.set_sensor(
                        CAMERA_TYPES["rgb"].value - 1, pos=2, notify=False
                    )

                self._start_coord.update(
                    {
                        actor_id: [
                            self._start_pos[actor_id][0] // 100,
                            self._start_pos[actor_id][1] // 100,
                        ]
                    }
                )
                self._end_coord.update(
                    {
                        actor_id: [
                            self._end_pos[actor_id][0] // 100,
                            self._end_pos[actor_id][1] // 100,
                        ]
                    }
                )

                print(
                    "Actor: {} start_pos_xyz(coordID): {} ({}), "
                    "end_pos_xyz(coordID) {} ({})".format(
                        actor_id,
                        self._start_pos[actor_id],
                        self._start_coord[actor_id],
                        self._end_pos[actor_id],
                        self._end_coord[actor_id],
                    )
                )
        time.sleep(2)

        print("New episode initialized with actors:{}".format(self._actors.keys()))

        # Preserve CARLA traffic-light control in signalized experiments.
        if (
            not bool(self._env_config.get("signalized_scenario", False))
            and self._actors["ego"].is_at_traffic_light()
        ):
            traffic_light = self._actors["ego"].get_traffic_light()
            # if traffic_light.get_state() == carla.TrafficLightState.Green:
            #     traffic_light.set_state(carla.TrafficLightState.Red)
            # traffic_light.set_red_time(1)
            if traffic_light.get_state() == carla.TrafficLightState.Red:
                traffic_light.set_state(carla.TrafficLightState.Green)


        self._npc_vehicles, self._npc_pedestrians = apply_traffic(
            self.world,
            self._traffic_manager,
            self._scenario_map.get("num_vehicles", 0),
            self._scenario_map.get("num_pedestrians", 0),
        )


    def _load_scenario(self, scenario_parameter):
        self._scenario_map = {}
        # If config contains a single scenario, then use it,
        # if it's an array of scenarios,randomly choose one and init
        if isinstance(scenario_parameter, dict):
            scenario = scenario_parameter
        else:  # instance array of dict
            scenario = random.choice(scenario_parameter)

        # if map_name not in (town, "OpenDriveMap"):  TODO
        #     print("The CARLA server uses the wrong map: {}".format(map_name))
        #     print("This scenario requires to use map: {}".format(town))
        #     return False

        self._scenario_map = scenario
        for actor_id, actor in scenario["actors"].items():
            if isinstance(actor["start"], int):
                start_pos = self.pos_coor_map[str(actor["start"])]
            else:
                start_pos = actor["start"]
            self._start_pos[actor_id] = (
                list(start_pos) if isinstance(start_pos, (list, tuple)) else start_pos
            )

            if isinstance(actor["end"], int):
                end_pos = self.pos_coor_map[str(actor["end"])]
            else:
                end_pos = actor["end"]
            self._end_pos[actor_id] = (
                list(end_pos) if isinstance(end_pos, (list, tuple)) else end_pos
            )

    def _decode_obs(self, actor_id, obs):
        """Decode actor observation into original image reversing the pre_process() operation.
        Args:
            actor_id (str): Actor identifier
            obs (dict): Properly encoded observation data of an actor

        Returns:
            image (array): Original actor camera view
        """
        if self._env_config["using_imitation_model"]:
            obs = self._latest_image_from_buffer(actor_id)
            if obs is None:
                obs = np.zeros((self._y_res, self._x_res, self._frame_channels()), dtype=np.float32)
            obs = np.multiply(obs.astype(np.float32), 255.0)
            return obs.swapaxes(0, 1)
        if self._actor_configs[actor_id]["send_measurements"]:
            obs = obs[0]
        obs = self._latest_frame_from_stacked_obs(actor_id, obs)
        # Reverse the processing operation
        if self._actor_configs[actor_id]["use_depth_camera"]:
            img = np.tile(obs.swapaxes(0, 1), 3)
        else:
            # print("obs shape",obs.shape)
            img = obs.swapaxes(0, 1)
            # print("img render shape",img.shape)
        img = np.multiply(img.astype(np.float32), 255.0)
        return img

    def _encode_obs(self, actor_id, image, py_measurements):
        """Encode sensor and measurements into obs based on state-space config.

        Args:
            actor_id (str): Actor identifier
            image (array): original unprocessed image
            py_measurements (dict): measurement file

        Returns:
            obs (dict): properly encoded observation data for each actor
        """
        assert self._framestack >= 1
        config = self._actor_configs[actor_id]
        if bool(config.get("camera_enabled", True)):
            image = preprocess_image(image, config)
        else:
            # Actors without a camera (currently the passive ego vehicle) keep
            # the legacy image-shaped placeholder internally. The adapter does
            # not expose this image to the controlled MAPPO agents.
            image = np.zeros(
                (self._y_res, self._x_res, self._frame_channels()),
                dtype=np.float32,
            )
        image = self._stack_processed_image(actor_id, image)
        if not config["send_measurements"]:
            return image
        ego_location = self._actors["ego"].get_location()
        location = self._actors[actor_id].get_location()
        goal = self._end_pos[actor_id]
        ego_speed = self._actors["ego"].get_velocity()
        speed = self._actors[actor_id].get_velocity()

        rel_loc = np.array([ego_location.x-location.x, ego_location.y-location.y])
        rel_speed = np.array([ego_speed.x-speed.x, ego_speed.y-speed.y])
        rel_loc = np.clip(rel_loc/5, -20, 20)
        rel_speed = np.clip(rel_speed,-20, 20)

        speed = np.array([speed.x, speed.y])
        norm = np.linalg.norm(speed)
        if (norm != 0):
            speed = speed / norm
        # command_index = COMMAND_ORDINAL[py_measurements["next_command"]]
        # command_onehot = np.zeros(5)
        # command_onehot[command_index]=1
        rel_to_goal = np.array([goal[0]-location.x, goal[1]-location.y])
        norm = np.linalg.norm(rel_to_goal)
        if(norm!=0):
            rel_to_goal /= norm
        command_onehot = np.zeros(5)
        command_onehot[0]=rel_to_goal[0]
        command_onehot[1]=rel_to_goal[1]
        if py_measurements.get("autocontrol",None) is not None:
            control = py_measurements["autocontrol"]
            command_onehot[2] = control["steer"]
            command_onehot[3] = control["throttle"]
            command_onehot[4] = control["brake"]
        # norm = np.linalg.norm(rel_speed)
        #
        # if (norm != 0):
        #     rel_speed = rel_speed / norm
        #speed = math.sqrt(pow(self._actors[actor_id].get_velocity().x,2) + pow(self._actors[actor_id].get_velocity().y,2) + pow(self._actors[actor_id].get_velocity().z,2))
        # direction_to_ego = np.array([ego_location.x-location.x, ego_location.y-location.y])
        # norm = np.linalg.norm(direction_to_ego)
        # if(norm != 0):
        #     direction_to_ego = direction_to_ego/norm
        # distance_to_ego = calculate_distance(location.x,location.y,location.z, ego_location.x,ego_location.y,ego_location.z)
        measurement_obs = np.asarray(
            [
                speed[0], speed[1], rel_speed[0], rel_speed[1], rel_loc[0], rel_loc[1],
                command_onehot[0], command_onehot[1], command_onehot[2], command_onehot[3], command_onehot[4],
            ],
            dtype=np.float32,
        )
        if self._env_config["using_imitation_model"]:
            #image shape (88, 200, 3)
            image = cv2.resize(image, (88, 200), interpolation=cv2.INTER_AREA)
            feature = self._image_agent.compute_feature(image)
            feature = np.clip(feature,0,1)
            obs = (
                feature,
                # direction, relative speed and relative position, and command
                measurement_obs,
            )
        else:
            obs = (
                image,
                #direction, relative speed and relative position, and command
                measurement_obs,
            )

        self._last_obs = obs
        return obs

    def step(self, action_dict):
        """Execute one environment step for the specified actors.

        Executes the provided action for the corresponding actors in the
        environment and returns the resulting environment observation, reward,
        done and info (measurements) for each of the actors. The step is
        performed asynchronously i.e. only for the specified actors and not
        necessarily for all actors in the environment.

        Args:
            action_dict (dict): Actions to be executed for each actor. Keys are
                agent_id strings, values are corresponding actions.

        Returns
            obs (dict): Observations for each actor.
            rewards (dict): Reward values for each actor. None for first step
            dones (dict): Done values for each actor. Special key "__all__" is
            set when all actors are done and the env terminates
            info (dict): Info for each actor.

        Raises
            RuntimeError: If `step(...)` is called before calling `reset()`
            ValueError: If `action_dict` is not a dictionary of actions
            ValueError: If `action_dict` contains actions for nonexistent actor
        """
        # print("step")
        if (not self._server_process) or (not self._client):
            raise RuntimeError("Cannot call step(...) before calling reset()")

        assert len(self._actors), (
            "No actors exist in the environment. Either"
            " the environment was not properly "
            "initialized using`reset()` or all the "
            "actors have exited. Cannot execute `step()`"
        )

        if not isinstance(action_dict, dict):
            raise ValueError(
                "`step(action_dict)` expected dict of actions. "
                "Got {}".format(type(action_dict))
            )
        # Make sure the action_dict contains actions only for actors that
        # exist in the environment
        if not set(action_dict).issubset(set(self._actors)):
            raise ValueError(
                "Cannot execute actions for non-existent actors."
                " Received unexpected actor ids:{}".format(
                    set(action_dict).difference(set(self._actors))
                )
            )

        try:
            obs_dict = {}
            reward_dict = {}
            info_dict = {}

            terminated_on_avut_collision = False
            for actor_id, action in action_dict.items():
                obs, reward, done, info = self._step(actor_id, action)
                # time.sleep(1)
                obs_dict[actor_id] = obs
                reward_dict[actor_id] = reward
                if not self._done_dict.get(actor_id, False):
                    self._done_dict[actor_id] = done
                info_dict[actor_id] = info
                if self._should_terminate_on_avut_collision(info_dict):
                    terminated_on_avut_collision = True
                    break
            if terminated_on_avut_collision or self._should_terminate_on_avut_collision(info_dict):
                self._fill_terminal_collision_infos(info_dict)
                for actor_id in self._actors.keys():
                    self._done_dict[actor_id] = True
                self._done_dict["__all__"] = True
                for info in info_dict.values():
                    info["episode_terminated_by_avut_collision"] = 1.0
                    info["episode_terminated_by_ego_collision"] = 1.0
            else:
                self._done_dict["__all__"] = sum(self._done_dict.values()) >= len(
                    self._actors
                )
            # if (self._done_dict["__all__"] ):
            #     print("done!!!!!")
            # print(self._env_config.get("cummulated_reward", False))
            if(self._done_dict["__all__"]):
                for actor_id in self._actors.keys():
                    self._end_distance_to_end[actor_id] = get_distance_to_end(self._actors[actor_id].get_location(),
                                                                              self._behavior_agents[actor_id]._local_planner._waypoints_queue)
                if self._env_config.get("cummulated_reward", False) == True :
                    cummulate_reward = 0
                    for actor_id, total_reward in self._total_reward.items():
                        if actor_id != "ego":
                            cummulate_reward += total_reward
                    file_name = self._env_config.get("cummulated_reward_filename")
                    with open(file_name, 'a', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerow([self._episode, cummulate_reward])
                        # for row in zip(self._episode, cummulate_reward):
                        #     writer.writerow(row)
                    print("write into cummulate_reward successfully!")
                    # print(self._total_reward)
                    # for actor_id, total_reward in self._total_reward.items():
                    #     self._episode_reward[actor_id].append(total_reward)
                    # print("episode_reward:",self._episode_reward)

            # Find if any actor's config has render=True & render only for
            # that actor. NOTE: with async server stepping, enabling rendering
            # affects the step time & therefore MAX_STEPS needs adjustments
            render_required = [
                k for k, v in self._actor_configs.items() if v.get("render", False)
            ]
            if render_required:
                images = {
                    k: self._decode_obs(k, v)
                    for k, v in obs_dict.items()
                    if self._actor_configs[k]["render"]
                }

                Render.multi_view_render(images, self._camera_poses)
                if self._manual_controller is None:
                    Render.dummy_event_handler()

            return obs_dict, reward_dict, self._done_dict, info_dict
        except Exception:
            print(
                "Error during step, terminating episode early.", traceback.format_exc()
            )
            self._clear_server_state()

    def _behavior_agent_behavior_for_actor(self, actor_id):
        actor_config = self._actor_configs.get(actor_id, {})
        behavior = str(actor_config.get("behavior_agent_behavior", "cautious")).strip().lower()
        if behavior not in {"cautious", "normal", "aggressive"}:
            behavior = "cautious"
        return behavior

    def _should_terminate_on_avut_collision(self, info_dict):
        if not self._env_config.get("terminate_on_collision_to_ego", False):
            return False
        for info in info_dict.values():
            if float(info.get("collision_to_ego", 0.0) or 0.0) > 0.0:
                return True
        if "ego" not in self._actors or "ego" not in self._collisions:
            return False
        return collided_done(self._read_observation("ego"))

    def _fill_terminal_collision_infos(self, info_dict):
        for actor_id in self._actors.keys():
            existing_info = dict(info_dict.get(actor_id, {}) or {})
            try:
                measurement = self._read_observation(actor_id)
            except Exception:
                if existing_info:
                    info_dict[actor_id] = existing_info
                continue
            if isinstance(measurement, dict):
                existing_info.update(measurement)
                info_dict[actor_id] = existing_info

    @staticmethod
    def _waypoints_share_route_position(first_waypoint, second_waypoint):
        if first_waypoint is second_waypoint:
            return True
        if first_waypoint is None or second_waypoint is None:
            return False

        for topology_key in ("road_id", "section_id", "lane_id"):
            first_value = getattr(first_waypoint, topology_key, None)
            second_value = getattr(second_waypoint, topology_key, None)
            if first_value is not None and second_value is not None and first_value != second_value:
                return False

        first_location = first_waypoint.transform.location
        second_location = second_waypoint.transform.location
        return first_location.distance(second_location) <= 1e-3

    @classmethod
    def _append_route_segment(cls, route_plan, route_segment):
        segment = list(route_segment or [])
        while (
            route_plan
            and segment
            and cls._waypoints_share_route_position(route_plan[-1][0], segment[0][0])
        ):
            segment.pop(0)
        route_plan.extend(segment)
        return route_plan

    def _scenario_actor_route_via(self, actor_id):
        scenario_actors = self._scenario_map.get("actors", {})
        actor_scenario = scenario_actors.get(actor_id, {})
        return list(actor_scenario.get("route_via", []) or [])

    def _build_actor_route_via_plan(self, agent, actor_id, route_via, endloc):
        world_map = self.world.get_map()
        segment_start = world_map.get_waypoint(self._actors[actor_id].get_location())
        route_plan = []
        for xyz in list(route_via) + [[endloc.x, endloc.y, endloc.z]]:
            segment_end = world_map.get_waypoint(carla.Location(xyz[0], xyz[1], xyz[2]))
            self._append_route_segment(
                route_plan,
                agent.trace_route(segment_start, segment_end),
            )
            segment_start = segment_end
        return route_plan

    def _create_behavior_agent(self, actor_id):
        actor_config = self._actor_configs.get(actor_id, {})
        agent = BehaviorAgent(
            self._actors[actor_id],
            behavior=self._behavior_agent_behavior_for_actor(actor_id),
            ignore_obstacles=actor_config.get("behavior_agent_ignore_obstacles", False),
            ignore_traffic_lights=actor_config.get("behavior_agent_ignore_traffic_lights", False),
        )
        route_target_speed_mps = actor_config.get("route_follower_target_speed_mps")
        behavior = getattr(agent, "_behavior", None)
        if route_target_speed_mps is not None and behavior is not None:
            # BehaviorAgent stores its speed cap in km/h; CleanRL route settings use m/s.
            behavior.max_speed = max(float(route_target_speed_mps), 0.0) * 3.6
        endloc = carla.Location(
            self._end_pos[actor_id][0],
            self._end_pos[actor_id][1],
            self._end_pos[actor_id][2],
        )
        route_via = self._scenario_actor_route_via(actor_id)
        if route_via:
            agent.set_global_plan(
                self._build_actor_route_via_plan(agent, actor_id, route_via, endloc)
            )
        else:
            agent.set_destination(endloc)
        self._initial_distance_to_end[actor_id] = get_distance_to_end(
            self._actors[actor_id].get_location(),
            agent._local_planner._waypoints_queue,
        )
        return agent

    @staticmethod
    def _route_follower_execution_mode(actor_config):
        return str(actor_config.get("route_follower_execution_mode", "behavior_residual")).strip().lower()

    @staticmethod
    def _route_follower_target_speed_from_action(actor_config, action):
        base_target_speed = actor_config.get("route_follower_target_speed_mps")
        if base_target_speed is None:
            return None, 0.0
        raw_forward = float(np.clip(action[0], -1.0, 1.0))
        residual_span = float(actor_config.get("route_follower_target_speed_residual_span_mps", 0.0) or 0.0)
        residual_mps = raw_forward * residual_span
        target_speed_mps = max(float(base_target_speed) + residual_mps, 0.0)
        actual_residual_mps = target_speed_mps - float(base_target_speed)
        return target_speed_mps, actual_residual_mps

    @staticmethod
    def _compose_route_only_control(action, ba_control=None):
        del ba_control
        raw_forward = float(np.clip(action[0], -1.0, 1.0))
        raw_steer = float(np.clip(action[1], -1.0, 1.0))
        applied_control = {
            "steer": raw_steer,
            "throttle": max(raw_forward, 0.0),
            "brake": max(-raw_forward, 0.0),
            "forward": raw_forward,
        }
        ba_control_dict = {
            "steer": 0.0,
            "throttle": 0.0,
            "brake": 0.0,
            "forward": 0.0,
        }
        residual_action = {
            "forward": raw_forward,
            "steer": raw_steer,
            "raw_forward": raw_forward,
            "raw_steer": raw_steer,
            "brake_guard_triggered": 0.0,
        }
        applied_minus_ba = dict(applied_control)
        residual_norm = float(math.hypot(raw_forward, raw_steer))
        return applied_control, ba_control_dict, residual_action, applied_minus_ba, residual_norm

    @staticmethod
    def _compose_route_only_goal_stop_control(action):
        """Hold a route-only actor stationary after its route is complete."""
        raw_forward = float(np.clip(action[0], -1.0, 1.0))
        raw_steer = float(np.clip(action[1], -1.0, 1.0))
        stopped_control = {
            "steer": 0.0,
            "throttle": 0.0,
            "brake": 1.0,
            "forward": -1.0,
        }
        residual_action = {
            "forward": 0.0,
            "steer": 0.0,
            "raw_forward": raw_forward,
            "raw_steer": raw_steer,
            "brake_guard_triggered": 0.0,
        }
        applied_minus_ba = {
            "forward": 0.0,
            "steer": 0.0,
            "throttle": 0.0,
            "brake": 0.0,
        }
        return (
            dict(stopped_control),
            dict(stopped_control),
            residual_action,
            applied_minus_ba,
            0.0,
        )

    def _advance_route_only_planner(self, actor_id):
        behavior_agent = self._behavior_agents.get(actor_id)
        local_planner = getattr(behavior_agent, "_local_planner", None) if behavior_agent is not None else None
        if local_planner is None:
            return
        try:
            # Refresh target_waypoint and purge passed waypoints; discard PID control.
            local_planner.run_step(debug=False)
        except Exception:
            logger.warning("Route-only planner advance failed for actor %s", actor_id, exc_info=True)

    @staticmethod
    def _compose_behavior_agent_residual_control(
        ba_control,
        action,
        *,
        steer_residual_span=0.0,
        forward_residual_span=0.0,
        use_forward_residual=False,
        brake_guard_enabled=True,
        brake_guard_threshold=0.2,
        target_speed_mps=None,
        target_speed_residual_mps=0.0,
    ):
        def _control_value(control_obj, key, default=0.0):
            if isinstance(control_obj, dict):
                return control_obj.get(key, default)
            return getattr(control_obj, key, default)

        raw_forward = float(np.clip(action[0], -1.0, 1.0))
        raw_steer = float(np.clip(action[1], -1.0, 1.0))
        ba_throttle = float(np.clip(_control_value(ba_control, "throttle"), 0.0, 1.0))
        ba_brake = float(np.clip(_control_value(ba_control, "brake"), 0.0, 1.0))
        ba_steer = float(np.clip(_control_value(ba_control, "steer"), -1.0, 1.0))
        ba_forward = float(np.clip(ba_throttle - ba_brake, -1.0, 1.0))
        forward_residual = raw_forward * float(forward_residual_span) if use_forward_residual else 0.0
        brake_guard_triggered = False
        # BehaviorAgent braking is treated as a safety intent. A positive speed
        # residual is suppressed instead of softening/overriding that braking.
        if bool(brake_guard_enabled) and ba_brake > float(brake_guard_threshold) and forward_residual > 0.0:
            forward_residual = 0.0
            brake_guard_triggered = True
        steer_residual = raw_steer * float(steer_residual_span)
        applied_forward = float(np.clip(ba_forward + forward_residual, -1.0, 1.0))
        applied_steer = float(np.clip(ba_steer + steer_residual, -1.0, 1.0))
        applied_control = {
            "steer": applied_steer,
            "throttle": max(applied_forward, 0.0),
            "brake": max(-applied_forward, 0.0),
            "forward": applied_forward,
        }
        ba_control_dict = {
            "steer": ba_steer,
            "throttle": ba_throttle,
            "brake": ba_brake,
            "forward": ba_forward,
        }
        residual_action = {
            "forward": forward_residual,
            "steer": steer_residual,
            "raw_forward": raw_forward,
            "raw_steer": raw_steer,
            "brake_guard_triggered": float(brake_guard_triggered),
            "target_speed_mps": None if target_speed_mps is None else float(target_speed_mps),
            "target_speed_residual_mps": float(target_speed_residual_mps),
        }
        applied_minus_ba = {
            "forward": applied_forward - ba_forward,
            "steer": applied_steer - ba_steer,
            "throttle": applied_control["throttle"] - ba_throttle,
            "brake": applied_control["brake"] - ba_brake,
        }
        residual_norm = float(math.hypot(applied_minus_ba["forward"], applied_minus_ba["steer"]))
        return applied_control, ba_control_dict, residual_action, applied_minus_ba, residual_norm

    def _step(self, actor_id, action):
        """Perform the actual step in the CARLA environment

        Applies control to `actor_id` based on `action`, process measurements,
        compute the rewards and terminal state info (dones).

        Args:
            actor_id(str): Actor identifier
            action: Actions to be executed for the actor.

        Returns
            obs (obs_space): Observation for the actor whose id is actor_id.
            reward (float): Reward for actor. None for first step
            done (bool): Done value for actor.
            info (dict): Info for actor.
        """

        if self._discrete_actions:
            action = DISCRETE_ACTIONS[int(action)]
        assert len(action) == 2, "Invalid action {}".format(action)
        if self._squash_action_logits:
            forward = 2 * float(sigmoid(action[0]) - 0.5)
            throttle = float(np.clip(forward, 0, 1))
            brake = float(np.abs(np.clip(forward, -1, 0)))
            steer = 2 * float(sigmoid(action[1]) - 0.5)
        else:
            throttle = float(np.clip(action[0], 0, 1))
            brake = float(np.abs(np.clip(action[0], -1, 0)))
            steer = float(np.clip(action[1], -1, 1))
        reverse = False
        hand_brake = False
        if self._verbose:
            print(
                "steer", steer, "throttle", throttle, "brake", brake, "reverse", reverse
            )

        macro_action = [float(action[0]), float(action[1])]
        interceptor_result = None
        interceptor_active = False
        self._interceptor_penalty_flags[actor_id] = False
        config = self._actor_configs[actor_id]
        agent_type = config.get("type", "vehicle")
        route_follower_control = (
            bool(config.get("route_follower_control", False))
            and not bool(config.get("auto_control", False))
            and "vehicle" in str(agent_type)
        )
        route_only_control = (
            route_follower_control
            and self._route_follower_execution_mode(config) == "route_only"
        )
        route_only_goal_reached = False
        route_target_speed_mps = None
        route_target_speed_residual_mps = 0.0
        if route_follower_control:
            route_target_speed_mps, route_target_speed_residual_mps = (
                self._route_follower_target_speed_from_action(config, macro_action)
            )

        #behavioragent
        if self._behavior_agents[actor_id] is None:
            self._behavior_agents[actor_id] = self._create_behavior_agent(actor_id)
        if self._behavior_agents[actor_id].done():
            if self._time_to_goal[actor_id] is None:
                self._time_to_goal[actor_id] = self._num_steps[actor_id]
            if route_only_control:
                route_only_goal_reached = True
                control = carla.VehicleControl()
                control.manual_gear_shift = False
            else:
                print("ego target reached, searching another endpoint")
                self._behavior_agents[actor_id].set_destination(
                    random.choice(self.world.get_map().get_spawn_points()).location)
        if route_only_control:
            if not route_only_goal_reached:
                self._advance_route_only_planner(actor_id)
                route_only_goal_reached = self._behavior_agents[actor_id].done()
                if route_only_goal_reached and self._time_to_goal[actor_id] is None:
                    self._time_to_goal[actor_id] = self._num_steps[actor_id]
            control = carla.VehicleControl()
            control.manual_gear_shift = False
            ba_control = {
                "steer": 0.0,
                "throttle": 0.0,
                "brake": 0.0,
                "forward": 0.0,
            }
        else:
            if route_target_speed_mps is not None:
                behavior = getattr(self._behavior_agents[actor_id], "_behavior", None)
                if behavior is not None:
                    behavior.max_speed = float(route_target_speed_mps) * 3.6
            control = self._behavior_agents[actor_id].run_step()
            control.manual_gear_shift = False
            ba_control = {
                "steer": float(np.clip(control.steer, -1.0, 1.0)),
                "throttle": float(np.clip(control.throttle, 0.0, 1.0)),
                "brake": float(np.clip(control.brake, 0.0, 1.0)),
            }
            ba_control["forward"] = float(np.clip(ba_control["throttle"] - ba_control["brake"], -1.0, 1.0))
        residual_action = {
            "forward": 0.0,
            "steer": 0.0,
            "raw_forward": float(macro_action[0]),
            "raw_steer": float(macro_action[1]),
            "brake_guard_triggered": 0.0,
        }
        applied_minus_ba_control = {"forward": 0.0, "steer": 0.0, "throttle": 0.0, "brake": 0.0}
        residual_norm = 0.0
        applied_control = dict(ba_control)
        if not route_only_goal_reached and self._should_use_interceptor(actor_id, config):
            try:
                intercepted_control, interceptor_result = self._run_hierarchical_interceptor(actor_id, macro_action)
                throttle = float(np.clip(intercepted_control.get("throttle", throttle), 0.0, 1.0))
                brake = float(np.clip(intercepted_control.get("brake", brake), 0.0, 1.0))
                steer = float(np.clip(intercepted_control.get("steer", steer), -1.0, 1.0))
                applied_control = {
                    "steer": steer,
                    "throttle": throttle,
                    "brake": brake,
                    "forward": float(np.clip(throttle - brake, -1.0, 1.0)),
                }
                applied_minus_ba_control = {
                    "forward": applied_control["forward"] - ba_control["forward"],
                    "steer": applied_control["steer"] - ba_control["steer"],
                    "throttle": applied_control["throttle"] - ba_control["throttle"],
                    "brake": applied_control["brake"] - ba_control["brake"],
                }
                residual_norm = float(math.hypot(applied_minus_ba_control["forward"], applied_minus_ba_control["steer"]))
                interceptor_active = True
                self._interceptor_penalty_flags[actor_id] = bool(interceptor_result.get("all_blocked", False))
            except Exception:
                logger.warning("Hierarchical interceptor failed for actor %s; falling back to raw control", actor_id, exc_info=True)
                interceptor_result = {
                    "enabled": True,
                    "all_blocked": False,
                    "aeb_triggered": False,
                    "error": traceback.format_exc(),
                }

        #reality metric: calcute lateral distance to planned waypoint
        self._target_waypoint[actor_id] = self._behavior_agents[actor_id]._local_planner.target_waypoint
        if self._target_waypoint[actor_id] is not None:
            draw_waypoints(self.world, [self._target_waypoint[actor_id]], 1.0)
            self._lateral_distance[actor_id].append(
                calculate_lateral_distance(
                    self._target_waypoint[actor_id],
                    self._actors[actor_id].get_location(),
                )
            )

        if config["manual_control"]:
            self._control_clock.tick(60)
            self._manual_control_camera_manager._hud.tick(
                self.world,
                self._actors[actor_id],
                self._collisions[actor_id],
                self._control_clock,
            )
            self._manual_controller.parse_events(self, self._control_clock)

            # TODO: consider move this to Render as well
            self._manual_control_camera_manager.render(
                Render.get_screen(), self._manual_control_render_pose
            )
            self._manual_control_camera_manager._hud.render(
                Render.get_screen(), self._manual_control_render_pose
            )
            pygame.display.flip()
        elif route_follower_control:
            if route_only_control:
                if route_only_goal_reached:
                    (
                        applied_control,
                        ba_control,
                        residual_action,
                        applied_minus_ba_control,
                        residual_norm,
                    ) = self._compose_route_only_goal_stop_control(action)
                else:
                    (
                        applied_control,
                        ba_control,
                        residual_action,
                        applied_minus_ba_control,
                        residual_norm,
                    ) = self._compose_route_only_control(action, ba_control=ba_control)
            else:
                steer_residual_span = float(config.get("route_follower_steer_residual_span", 0.0) or 0.0)
                forward_residual_span = float(config.get("route_follower_forward_residual_span", 0.0) or 0.0)
                use_forward_residual = bool(config.get("route_follower_use_forward_residual", False))
                brake_guard_enabled = bool(config.get("route_follower_brake_guard_enabled", True))
                brake_guard_threshold = float(config.get("route_follower_brake_guard_threshold", 0.2) or 0.0)
                (
                    applied_control,
                    ba_control,
                    residual_action,
                    applied_minus_ba_control,
                    residual_norm,
                ) = self._compose_behavior_agent_residual_control(
                    control,
                    action,
                    steer_residual_span=steer_residual_span,
                    forward_residual_span=forward_residual_span,
                    use_forward_residual=use_forward_residual,
                    brake_guard_enabled=brake_guard_enabled,
                    brake_guard_threshold=brake_guard_threshold,
                    target_speed_mps=route_target_speed_mps,
                    target_speed_residual_mps=route_target_speed_residual_mps,
                )
            self._actors[actor_id].apply_control(
                carla.VehicleControl(
                    throttle=applied_control["throttle"],
                    steer=applied_control["steer"],
                    brake=applied_control["brake"],
                    hand_brake=hand_brake,
                    reverse=reverse,
                )
            )
        elif config["auto_control"]:
            # if getattr(self._actors[actor_id], "set_autopilot", 0):
            #     self._actors[actor_id].set_autopilot(
            #         True, self._traffic_manager.get_port()
            #     )
            applied_control = dict(ba_control)
            self._actors[actor_id].apply_control(control)
        else:
            use_policy_control = interceptor_active or (not config.get("frame_skip", False)) or (self._num_steps[actor_id] % 10 < 5)
            if use_policy_control:
                applied_control = {
                    "steer": steer,
                    "throttle": throttle,
                    "brake": brake,
                    "forward": float(np.clip(throttle - brake, -1.0, 1.0)),
                }
                applied_minus_ba_control = {
                    "forward": applied_control["forward"] - ba_control["forward"],
                    "steer": applied_control["steer"] - ba_control["steer"],
                    "throttle": applied_control["throttle"] - ba_control["throttle"],
                    "brake": applied_control["brake"] - ba_control["brake"],
                }
                residual_norm = float(math.hypot(applied_minus_ba_control["forward"], applied_minus_ba_control["steer"]))
                if agent_type == "pedestrian":
                    rotation = self._actors[actor_id].get_transform().rotation
                    rotation.yaw += steer * 180.0
                    # rotation.yaw = 180
                    x_dir = math.cos(math.radians(rotation.yaw))
                    y_dir = math.sin(math.radians(rotation.yaw))
                    self._actors[actor_id].apply_control(
                        carla.WalkerControl(
                            speed=3.0 * throttle,
                            direction=carla.Vector3D(x_dir, y_dir, 0.0),
                        )
                    )
                elif "vehicle" in agent_type:
                    self._actors[actor_id].apply_control(
                        carla.VehicleControl(
                            throttle=throttle,
                            steer=steer,
                            brake=brake,
                            hand_brake=hand_brake,
                            reverse=reverse,
                        )
                    )
            else:
                # In legacy frame-skip mode without the interceptor, hand control
                # back to the behavior agent on the skipped frames.
                applied_control = dict(ba_control)
                self._actors[actor_id].apply_control(control)


        # Asynchronosly (one actor at a time; not all at once in a sync) apply
        # actor actions & perform a server tick after each actor's apply_action
        # if running with sync_server steps
        if self._sync_server:
            self.world.tick()

        # Process observations
        py_measurements = self._read_observation(actor_id, update_stopline_event=True)
        if getattr(self, "_p95_tte_enabled", False):
            py_measurements["tte_action_executed"] = True
        if route_only_control and (
            route_only_goal_reached or self._behavior_agents[actor_id].done()
        ):
            route_only_goal_reached = True
            py_measurements["next_command"] = "REACH_GOAL"
        current_lateral_distance = 0.0
        if self._lateral_distance.get(actor_id):
            current_lateral_distance = float(self._lateral_distance[actor_id][-1])
        py_measurements["lateral_distance"] = current_lateral_distance
        current_distance_to_end = None
        if self._behavior_agents.get(actor_id) is not None:
            try:
                current_distance_to_end = float(
                    get_distance_to_end(
                        self._actors[actor_id].get_location(),
                        self._behavior_agents[actor_id]._local_planner._waypoints_queue,
                    )
                )
            except Exception:
                current_distance_to_end = None
        py_measurements["distance_to_end_current"] = current_distance_to_end
        initial_distance_to_end = self._initial_distance_to_end.get(actor_id)
        if initial_distance_to_end is not None and current_distance_to_end is not None and float(initial_distance_to_end) > 1e-6:
            road_completion = max(0.0, min(1.0, (float(initial_distance_to_end) - current_distance_to_end) / float(initial_distance_to_end)))
        else:
            road_completion = 0.0
        py_measurements["road_completion"] = road_completion
        if self._verbose:
            print("Next command", py_measurements["next_command"])
        # Store previous action
        self._previous_actions[actor_id] = action
        if type(action) is np.ndarray:
            py_measurements["action"] = [float(a) for a in action]
        else:
            py_measurements["action"] = action

        py_measurements["ba_control"] = dict(ba_control)
        py_measurements["residual_action"] = dict(residual_action)
        py_measurements["applied_control"] = dict(applied_control)
        py_measurements["applied_minus_ba_control"] = dict(applied_minus_ba_control)
        py_measurements["residual_norm"] = float(residual_norm)
        py_measurements["autocontrol"] = dict(applied_control)
        self._interceptor_last_result[actor_id] = interceptor_result
        if interceptor_result is not None:
            interceptor_result.setdefault("road_completion", road_completion)
            interceptor_result.setdefault("lateral_distance", current_lateral_distance)
            py_measurements["interceptor"] = interceptor_result
        # Compute done
        done = (
            self._num_steps[actor_id] > self._scenario_map["max_steps"]
            or py_measurements["next_command"] == "REACH_GOAL"
            or (
                config["early_terminate_on_collision"]
                and collided_done(py_measurements)
            )
            or(
                self._env_config.get("terminate_on_collision_to_ego", False)
                and py_measurements["collision_to_ego"]>0
            )
        )
        py_measurements["done"] = done

        # Compute reward
        config = self._actor_configs[actor_id]
        flag = config["reward_function"]
        ego_curr_measurement = self._read_observation("ego")
        reward = self._reward_policy.compute_reward(
            self._prev_measurement[actor_id], 
            py_measurements,
            ego_prev_measurement=self._prev_measurement["ego"], 
            ego_curr_measurement=ego_curr_measurement, 
            flag=flag
        )
        reward_components = getattr(self._reward_policy, "last_components", {}) or {}
        py_measurements["reward_components"] = dict(reward_components)
        for component_name, component_value in reward_components.items():
            py_measurements[f"reward_component_{component_name}"] = float(component_value)
        interceptor_penalty = 0.0
        if self._interceptor_penalty_flags.get(actor_id, False):
            interceptor_penalty = float(self._get_actor_interceptor_setting(actor_id, "all_block_penalty", abs(float(DEFAULT_ALL_BLOCK_PENALTY))))
            reward -= interceptor_penalty
        if isinstance(py_measurements.get("interceptor"), dict):
            py_measurements["interceptor"]["penalty_applied"] = interceptor_penalty
        py_measurements["reward_component_interceptor_penalty"] = float(-interceptor_penalty)

        self._previous_rewards[actor_id] = reward
        if self._total_reward[actor_id] is None:
            self._total_reward[actor_id] = reward
        else:
            self._total_reward[actor_id] += reward

        py_measurements["reward"] = reward
        py_measurements["total_reward"] = self._total_reward[actor_id]

        # End iteration updating parameters and logging
        self._prev_measurement[actor_id] = py_measurements
        self._num_steps[actor_id] += 1

        if config["log_measurements"] and CARLA_OUT_PATH:
            # Write out measurements to file
            if not self._measurements_file_dict[actor_id]:
                self._measurements_file_dict[actor_id] = open(
                    os.path.join(
                        CARLA_OUT_PATH,
                        "measurements_{}.json".format(self._episode_id_dict[actor_id]),
                    ),
                    "w",
                )
            self._measurements_file_dict[actor_id].write(json.dumps(py_measurements))
            self._measurements_file_dict[actor_id].write("\n")
            if done:
                self._measurements_file_dict[actor_id].close()
                self._measurements_file_dict[actor_id] = None
                # if self.config["convert_images_to_video"] and\
                #  (not self.video):
                #    self.images_to_video()
                #    self.video = Trueseg_city_space
        camera = self._cameras.get(actor_id)
        if camera is None:
            original_image = np.zeros(
                (self._y_res, self._x_res, self._frame_channels()),
                dtype=np.uint8,
            )
        else:
            original_image = camera.image

        return (
            self._encode_obs(actor_id, original_image, py_measurements),
            reward,
            done,
            py_measurements,
        )

    def _signal_stopline_measurement(self, actor_id, *, update_event=False):
        stop_waypoints = getattr(self, "_scenario_signal_stop_waypoint_by_actor", {}) or {}
        lights = getattr(self, "_scenario_signal_light_by_actor", {}) or {}
        waypoint = stop_waypoints.get(actor_id)
        light = lights.get(actor_id)
        actor = self._actors.get(actor_id)
        if waypoint is None or light is None or actor is None:
            return {
                "traffic_light_state": "unknown",
                "stopline_info_valid": 0.0,
                "stopline_distance_m": 0.0,
                "crossed_stopline": 0.0,
                "stopline_crossing_event": 0.0,
            }
        stop = waypoint.transform.location
        yaw = math.radians(float(waypoint.transform.rotation.yaw))
        forward_x, forward_y = math.cos(yaw), math.sin(yaw)
        location = actor.get_location()
        signed_distance = (
            (float(stop.x) - float(location.x)) * forward_x
            + (float(stop.y) - float(location.y)) * forward_y
        )
        crossed = bool(signed_distance <= 0.0)
        previous_map = getattr(self, "_stopline_crossed_previous", None)
        if previous_map is None:
            previous_map = {}
            self._stopline_crossed_previous = previous_map
        previous = bool(previous_map.get(actor_id, crossed))
        event = bool(update_event and not previous and crossed)
        # Reset-time reads establish the baseline; step-time reads may then
        # emit exactly one false->true crossing edge.
        previous_map[actor_id] = crossed
        return {
            "traffic_light_state": str(light.get_state()).split(".")[-1].lower(),
            "stopline_info_valid": 1.0,
            "stopline_distance_m": float(signed_distance),
            "crossed_stopline": float(crossed),
            "stopline_crossing_event": float(event),
        }

    def _road_consistency_measurement(self, actor_id):
        """Return a map-based, reference-route-independent road-validity sample.

        LDE is measured against the BehaviorAgent target waypoint.  This
        companion measurement instead asks whether the vehicle footprint is on
        a driving lane and whether its heading agrees with the legal lane
        direction.  Junction interiors use the vehicle centre because CARLA's
        lane polygons may not cover every bounding-box corner while turning.
        """
        result = {
            "road_consistency_valid": 0.0,
            "road_footprint_on_driving": 0.0,
            "road_heading_cosine": 0.0,
            "road_heading_consistent": 0.0,
            "road_consistent": 0.0,
        }
        actor = self._actors.get(actor_id)
        if actor is None or self.world is None:
            return result
        try:
            world_map = self.world.get_map()
            transform = actor.get_transform()
            location = actor.get_location()
            lane_type = carla.LaneType.Driving
            exact_waypoint = world_map.get_waypoint(
                location,
                project_to_road=False,
                lane_type=lane_type,
            )
            reference_waypoint = exact_waypoint or world_map.get_waypoint(
                location,
                project_to_road=True,
                lane_type=lane_type,
            )
            if reference_waypoint is None:
                return result

            actor_forward = transform.get_forward_vector()
            lane_forward = reference_waypoint.transform.get_forward_vector()
            actor_norm = math.sqrt(
                actor_forward.x * actor_forward.x
                + actor_forward.y * actor_forward.y
                + actor_forward.z * actor_forward.z
            )
            lane_norm = math.sqrt(
                lane_forward.x * lane_forward.x
                + lane_forward.y * lane_forward.y
                + lane_forward.z * lane_forward.z
            )
            heading_cosine = 0.0
            if actor_norm > 1e-9 and lane_norm > 1e-9:
                heading_cosine = float(
                    (
                        actor_forward.x * lane_forward.x
                        + actor_forward.y * lane_forward.y
                        + actor_forward.z * lane_forward.z
                    )
                    / (actor_norm * lane_norm)
                )
            heading_cosine = float(np.clip(heading_cosine, -1.0, 1.0))
            heading_consistent = bool(heading_cosine > 0.0)

            if exact_waypoint is None:
                footprint_on_driving = False
            elif bool(getattr(exact_waypoint, "is_junction", False)):
                # A centre-on-junction sample is valid even when CARLA omits a
                # lane polygon under one of the turning vehicle's outer corners.
                footprint_on_driving = True
            else:
                bounding_box = getattr(actor, "bounding_box", None)
                get_vertices = getattr(bounding_box, "get_world_vertices", None)
                vertices = list(get_vertices(transform)) if callable(get_vertices) else []
                footprint_on_driving = True
                seen_xy = set()
                for vertex in vertices:
                    xy_key = (round(float(vertex.x), 4), round(float(vertex.y), 4))
                    if xy_key in seen_xy:
                        continue
                    seen_xy.add(xy_key)
                    sample_location = carla.Location(
                        x=float(vertex.x),
                        y=float(vertex.y),
                        z=float(location.z),
                    )
                    if world_map.get_waypoint(
                        sample_location,
                        project_to_road=False,
                        lane_type=lane_type,
                    ) is None:
                        footprint_on_driving = False
                        break
                if not vertices:
                    footprint_on_driving = True

            result.update(
                {
                    "road_consistency_valid": 1.0,
                    "road_footprint_on_driving": float(footprint_on_driving),
                    "road_heading_cosine": heading_cosine,
                    "road_heading_consistent": float(heading_consistent),
                    "road_consistent": float(footprint_on_driving and heading_consistent),
                }
            )
        except Exception:
            logger.debug(
                "Could not compute road-consistency measurement for actor %s",
                actor_id,
                exc_info=True,
            )
        return result

    def _read_observation(self, actor_id, update_stopline_event=False):
        """Read observation and return measurement.

        Args:
            actor_id (str): Actor identifier

        Returns:
            dict: measurement data.

        """
        cur = self._actors[actor_id]
        cur_config = self._actor_configs[actor_id]
        planner_enabled = cur_config["enable_planner"]
        planner_enabled = False
        next_command = "LANE_FOLLOW"
        if planner_enabled:
            dist = self._path_trackers[actor_id].get_distance_to_end()
            orientation_diff = self._path_trackers[
                actor_id
            ].get_orientation_difference_to_end_in_radians()
            commands = self.planner.plan_route(
                (cur.get_location().x, cur.get_location().y),
                (self._end_pos[actor_id][0],self._end_pos[actor_id][1]),
            )
            if len(commands) > 0:
                next_command = ROAD_OPTION_TO_COMMANDS_MAPPING.get(
                    commands[0], "LANE_FOLLOW"
                )
            elif (
                dist <= DISTANCE_TO_GOAL_THRESHOLD
                and orientation_diff <= ORIENTATION_TO_GOAL_THRESHOLD
            ):
                next_command = "REACH_GOAL"
            else:
                next_command = "LANE_FOLLOW"

            # DEBUG
            # self.path_trackers[actor_id].draw()
        else:
            next_command = "LANE_FOLLOW"

        collision_vehicles = self._collisions[actor_id].collision_vehicles
        collision_pedestrians = self._collisions[actor_id].collision_pedestrians
        collision_other = self._collisions[actor_id].collision_other
        intersection_otherlane = self._lane_invasions[actor_id].offlane
        intersection_offroad = self._lane_invasions[actor_id].offroad
        collision_to_ego = self._collisions[actor_id].collision_to_ego
        actor_world_ids = {
            other_actor_id: int(other_actor.id)
            for other_actor_id, other_actor in self._actors.items()
            if other_actor is not None and hasattr(other_actor, "id")
        }
        controlled_actor_ids = {
            other_actor_id
            for other_actor_id, other_config in self._actor_configs.items()
            if other_actor_id != actor_id
            and str(other_config.get("type", "")).startswith("vehicle")
            and not bool(other_config.get("auto_control", False))
            and str(other_config.get("reward_function", "")).lower() != "custom"
        }
        collided_actor_ids = set(getattr(self._collisions[actor_id], "collision_id_set", set()) or set())
        collision_to_controlled_npc = 0
        for other_actor_id in controlled_actor_ids:
            other_world_id = actor_world_ids.get(other_actor_id)
            if other_world_id is not None and other_world_id in collided_actor_ids:
                collision_to_controlled_npc += 1
        collision_to_external_vehicle = max(collision_vehicles - collision_to_controlled_npc, 0)

        distance_to_goal = 0.0
        if planner_enabled:
            distance_to_goal = self._path_trackers[actor_id].get_distance_to_end()
        else:
            distance_to_goal = float(
                np.linalg.norm(
                    [
                        self._actors[actor_id].get_location().x
                        - self._end_pos[actor_id][0],
                        self._actors[actor_id].get_location().y
                        - self._end_pos[actor_id][1],
                    ]
                )
            )
        ego_location = self._actors["ego"].get_location()
        location = self._actors[actor_id].get_location()
        distance_to_ego = calculate_distance(location.x,location.y,location.z, ego_location.x,ego_location.y,ego_location.z)

        traffic_light_state = "none"
        traffic_light_remaining_s = 0.0
        traffic_light_distance_m = 0.0
        at_traffic_light = bool(cur.is_at_traffic_light())
        traffic_light = cur.get_traffic_light() if at_traffic_light else None
        if traffic_light is not None:
            raw_state = traffic_light.get_state()
            state_name = str(raw_state).split(".")[-1].lower()
            traffic_light_state = state_name
            light_location = traffic_light.get_transform().location
            traffic_light_distance_m = float(calculate_distance(
                location.x,
                location.y,
                location.z,
                light_location.x,
                light_location.y,
                light_location.z,
            ))
            elapsed_getter = getattr(traffic_light, "get_elapsed_time", None)
            elapsed = float(elapsed_getter()) if callable(elapsed_getter) else 0.0
            duration_getter = {
                "red": getattr(traffic_light, "get_red_time", None),
                "yellow": getattr(traffic_light, "get_yellow_time", None),
                "green": getattr(traffic_light, "get_green_time", None),
            }.get(state_name)
            duration = float(duration_getter()) if callable(duration_getter) else 0.0
            traffic_light_remaining_s = max(duration - elapsed, 0.0)
        stopline_measurement = self._signal_stopline_measurement(
            actor_id,
            update_event=update_stopline_event,
        )
        if stopline_measurement["stopline_info_valid"] > 0.0:
            traffic_light_state = stopline_measurement["traffic_light_state"]
            traffic_light_distance_m = max(
                float(stopline_measurement["stopline_distance_m"]),
                0.0,
            )
        actor = self._actors[actor_id]
        velocity = actor.get_velocity()
        actor_transform = actor.get_transform()
        forward_vector = actor_transform.get_forward_vector()
        right_vector = actor_transform.get_right_vector()
        velocity_longitudinal_mps = float(
            velocity.x * forward_vector.x
            + velocity.y * forward_vector.y
            + velocity.z * forward_vector.z
        )
        velocity_lateral_mps = float(
            velocity.x * right_vector.x
            + velocity.y * right_vector.y
            + velocity.z * right_vector.z
        )
        current_speed = math.sqrt(
            pow(velocity.x, 2) + pow(velocity.y, 2) + pow(velocity.z, 2)
        )
        current_control = actor.get_control()
        red_light_motion_violation = float(
            traffic_light_state == "red"
            and at_traffic_light
            and current_speed > 0.5
        )
        road_consistency = self._road_consistency_measurement(actor_id)

        if actor_id not in self._time_to_firstcollision:
            self._time_to_firstcollision[actor_id] = None
        if (collision_vehicles+collision_other+collision_pedestrians+collision_to_ego) > 0 and (self._time_to_firstcollision[actor_id] is None):
            self._time_to_firstcollision[actor_id] = self._num_steps[actor_id]



        py_measurements = {
            "actor_id": actor_id,
            # "episode_id": self._episode_id_dict[actor_id],
            "episode": self._episode,
            "step": self._num_steps[actor_id],
            # "location": self._actors[actor_id].get_location(),
            # "rotation": self._actors[actor_id].get_transform().rotation,
            # "velocity": self._actors[actor_id].get_velocity(),
            "x": self._actors[actor_id].get_location().x,
            "y": self._actors[actor_id].get_location().y,
            "z": self._actors[actor_id].get_location().z,
            "pitch": self._actors[actor_id].get_transform().rotation.pitch,
            "yaw": self._actors[actor_id].get_transform().rotation.yaw,
            "roll": self._actors[actor_id].get_transform().rotation.roll,
            "forward_speed": current_speed,
            # Additive shared-PPO measurements.  Legacy MAPPO observations keep
            # using forward_speed and are therefore checkpoint-compatible.
            "velocity_longitudinal_mps": velocity_longitudinal_mps,
            "velocity_lateral_mps": velocity_lateral_mps,
            "gear": int(current_control.gear),
            "current_steer": float(current_control.steer),
            "distance_to_ego": distance_to_ego,
            "distance_to_goal": distance_to_goal,
            # "distance_to_goal_euclidean": distance_to_goal_euclidean,
            "collision_to_ego": collision_to_ego,
            "collision_to_controlled_npc": collision_to_controlled_npc,
            "collision_to_external_vehicle": collision_to_external_vehicle,
            "time_to_firstcollision": self._time_to_firstcollision,
            "time_to_goal":self._time_to_goal,
            "collision_vehicles": collision_vehicles,
            "collision_pedestrians": collision_pedestrians,
            "collision_other": collision_other,
            "intersection_offroad": intersection_offroad,
            "intersection_otherlane": intersection_otherlane,
            "at_traffic_light": float(at_traffic_light),
            "traffic_light_state": traffic_light_state,
            "traffic_light_remaining_s": traffic_light_remaining_s,
            "traffic_light_distance_m": traffic_light_distance_m,
            "stopline_info_valid": stopline_measurement["stopline_info_valid"],
            "stopline_distance_m": stopline_measurement["stopline_distance_m"],
            "crossed_stopline": stopline_measurement["crossed_stopline"],
            "stopline_crossing_event": stopline_measurement["stopline_crossing_event"],
            "red_light_motion_violation": red_light_motion_violation,
            "sim_time_s": float(self._num_steps[actor_id]) * float(self._fixed_delta_seconds),
            **road_consistency,
            "scenario_instance": self.scenario_instance(),
            # "weather": self._weather,
            # "map": self._server_map,
            # "start_coord": self._start_coord[actor_id],
            # "end_coord": self._end_coord[actor_id],
            # "current_scenario": self._scenario_map,
            # "x_res": self._x_res,
            # "y_res": self._y_res,
            # "max_steps": self._scenario_map["max_steps"],
            "next_command": next_command,
            "previous_action": self._previous_actions.get(actor_id, None),
            "previous_reward": self._previous_rewards.get(actor_id, None),
        }

        if getattr(self, "_p95_tte_enabled", False):
            from cleanrl_mappo.utils.p95_tte import stamp_tracking_observation
            stamp_tracking_observation(self, actor_id, py_measurements)

        return py_measurements

    def close(self):
        """Clean-up the world, clear server state & close the Env"""
        self._clean_world()
        self._clear_server_state()


def print_measurements(measurements):
    number_of_agents = len(measurements.non_player_agents)
    player_measurements = measurements.player_measurements
    message = "Vehicle at ({pos_x:.1f}, {pos_y:.1f}), "
    message += "{speed:.2f} km/h, "
    message += "Collision: {{vehicles={col_cars:.0f}, "
    message += "pedestrians={col_ped:.0f}, other={col_other:.0f}}}, "
    message += "{other_lane:.0f}% other lane, {offroad:.0f}% off-road, "
    message += "({agents_num:d} non-player macad_agents in the scene)"
    message = message.format(
        pos_x=player_measurements.transform.location.x,
        pos_y=player_measurements.transform.location.y,
        speed=player_measurements.forward_speed,
        col_cars=player_measurements.collision_vehicles,
        col_ped=player_measurements.collision_pedestrians,
        col_other=player_measurements.collision_other,
        other_lane=100 * player_measurements.intersection_otherlane,
        offroad=100 * player_measurements.intersection_offroad,
        agents_num=number_of_agents,
    )
    print(message)


def sigmoid(x):
    x = float(x)
    return np.exp(x) / (1 + np.exp(x))


def collided_done(py_measurements):
    """Define the main episode termination criteria"""
    m = py_measurements
    collided = (
        m["collision_vehicles"] > 0
        or m["collision_pedestrians"] > 0
        or m["collision_other"] > 0
        or m["collision_to_ego"] > 0
    )
    return bool(collided)  # or m["total_reward"] < -100)


def get_next_actions(measurements, is_discrete_actions):
    """Get/Update next action, work with way_point based planner.

    Args:
        measurements (dict): measurement data.
        is_discrete_actions (bool): whether use discrete actions

    Returns:
        dict: action_dict, dict of len-two integer lists.
    """
    # action_dict = {}
    # for actor_id, meas in measurements.items():
    #
    # return action_dict


if __name__ == "__main__":
    env = MultiCarlaEnv()
    # get_next_actions
    print(env.observation_space)
    print(env.observation_space.spaces['vehicle1'])
