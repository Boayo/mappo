#continuous action, CleanRL-compatible 4-way intersection scenario
#!/usr/bin/env python

from cleanrl_mappo.runtime.carla.multi_env import MultiCarlaEnv


class Intersection2NPCContinuous(MultiCarlaEnv):
    """Continuous-control 4-way intersection with two controllable NPC vehicles."""

    def __init__(self):
        self.configs = {
            "scenarios": "C2B1P2_TOWN3_MADARL",
            "env": {
                "server_map": "/Game/Carla/Maps/Town03_Opt",
                "render": True,
                "render_x_res": 640,
                "render_y_res": 360,
                "x_res": 300,
                "y_res": 120,
                "framestack": 1,
                "discrete_actions": False,
                "squash_action_logits": False,
                "verbose": False,
                "use_depth_camera": False,
                "use_semantic_segmentation_camera": True,
                "send_measurements": True,
                "enable_planner": False,
                "spectator_loc": [-78.5, -140, 25],
                "sync_server": True,
                "fixed_delta_seconds": 0.025,
                "terminate_on_collision_to_ego": False,
                "using_imitation_model": False,
                "cummulated_reward": False,
                "cummulated_reward_filename": "Intersection2NPCContinuous_rewards.csv",
            },
            "actors": {
                "ego": {
                    "type": "vehicle_4W",
                    "enable_planner": True,
                    "convert_images_to_video": False,
                    "early_terminate_on_collision": False,
                    "reward_function": "custom",
                    "manual_control": False,
                    "auto_control": True,
                    "camera_type": "rgb",
                    "camera_enabled": False,
                    "collision_sensor": "on",
                    "lane_sensor": "on",
                    "log_images": False,
                    "log_measurements": False,
                    "render": False,
                    "x_res": 300,
                    "y_res": 120,
                    "use_depth_camera": False,
                    "send_measurements": True,
                    "frame_skip": False,
                    "vehicle_blueprint": "vehicle.tesla.model3",
                    "interceptor_vehicle_type": "tesla",
                },
                "car2": {
                    "type": "vehicle_4W",
                    "enable_planner": True,
                    "convert_images_to_video": False,
                    "early_terminate_on_collision": False,
                    "reward_function": "advrs",
                    "manual_control": False,
                    "auto_control": False,
                    "camera_type": "rgb",
                    "collision_sensor": "on",
                    "lane_sensor": "on",
                    "log_images": False,
                    "log_measurements": False,
                    "render": False,
                    "x_res": 300,
                    "y_res": 120,
                    "use_depth_camera": False,
                    "send_measurements": True,
                    "frame_skip": False,
                    "vehicle_blueprint": "vehicle.carlamotors.carlacola",
                    "interceptor_vehicle_type": "carlacola",
                    "launch_throttle_min": 0.0,
                },
                "car3": {
                    "type": "vehicle_4W",
                    "enable_planner": True,
                    "convert_images_to_video": False,
                    "early_terminate_on_collision": False,
                    "reward_function": "advrs",
                    "manual_control": False,
                    "auto_control": False,
                    "camera_type": "rgb",
                    "collision_sensor": "on",
                    "lane_sensor": "on",
                    "log_images": False,
                    "log_measurements": False,
                    "render": False,
                    "x_res": 300,
                    "y_res": 120,
                    "use_depth_camera": False,
                    "send_measurements": True,
                    "frame_skip": False,
                    "vehicle_blueprint": "vehicle.tesla.model3",
                    "interceptor_vehicle_type": "tesla",
                    "launch_throttle_min": 0.0,
                },
            },
        }
        super(Intersection2NPCContinuous, self).__init__(self.configs)


class SignalizedIntersection2NPCContinuous(Intersection2NPCContinuous):
    """Four-way geometry with CARLA traffic-light control preserved."""

    def __init__(self):
        super(SignalizedIntersection2NPCContinuous, self).__init__()
        self._env_config["signalized_scenario"] = True
        self.configs["env"]["signalized_scenario"] = True
        self._env_config["signalized_intersection_anchor_xy"] = [-83.7, -5.7]
        self.configs["env"]["signalized_intersection_anchor_xy"] = [-83.7, -5.7]
        # Ego remains a rule-following reference vehicle. The two MAPPO NPCs
        # must learn signal compliance from observations/rewards; their
        # route-only policy controls are not overridden by BehaviorAgent.
        self._actor_configs["ego"]["behavior_agent_ignore_traffic_lights"] = False
        self.configs["actors"]["ego"]["behavior_agent_ignore_traffic_lights"] = False
        for actor_id in ("car2", "car3"):
            self._actor_configs[actor_id]["behavior_agent_ignore_traffic_lights"] = True
            self.configs["actors"][actor_id]["behavior_agent_ignore_traffic_lights"] = True


if __name__ == "__main__":
    env = Intersection2NPCContinuous()
    env.reset()
