import numpy as np
from pprint import pprint
from cleanrl_mappo.runtime.carla.Utils import calculate_distance


EGO_PROXIMITY_RADIUS_M = 20.0


class Reward(object):
    def __init__(self):
        self.reward = 0.0
        self.prev = None
        self.curr = None
        self.last_components = {}

    def compute_reward(self, prev_measurement, curr_measurement, ego_prev_measurement, ego_curr_measurement, flag):
        self.prev = prev_measurement
        self.curr = curr_measurement
        self.ego_prev = ego_prev_measurement
        self.ego_curr = ego_curr_measurement
        self.last_components = {}
        reward_flag = str(flag).strip().lower()
        handlers = {
            "coop_normal": self.coop_normal,
            "custom": self._None_,
            "advrs": self.advrs,
            "advrs_local": self.advrs_local,
            "advrs_hybrid": self.advrs_hybrid,
            "advrs_hybrid_localff": self.advrs_hybrid_localff,
            "advrs_hybrid_localff_speedgoal": self.advrs_hybrid_localff_speedgoal,
            "advrs_residual_collision": self.advrs_residual_collision,
            "advrs_shared": self.advrs_shared,
            "advrs1": self.advCollisionRewardv1,
            "advrs4": self.advCollisionRewardv4,
            "none": self._None_,
            "corl2017": self.compute_reward_corl2017,
            "madarl": self.MADARL,
        }
        handler = handlers.get(reward_flag)
        if handler is None:
            raise ValueError("Unsupported reward function: {0!r}".format(flag))
        return handler()

    def _None_(self):
        return 0.0

    '''
    advCollisionReward() version1

    only consider the situation that NPCs collide with ego vehicle,then give NPC 
    
    if ego collides to npc_vehicle_i, then npc_vehicle_i got a collisionReward
    elif ego collides to other_actors, all npc_vehicle got a global_reward
    elif ego offline or offroad, all npc_vehicle got a global_reward
    '''

    def advCollisionRewardv1(self):
        self.reward = 0.0
        distance = self.prev["distance_to_ego"] - self.curr["distance_to_ego"]
        self.reward += np.clip(distance * 0.5, -5, 5)
        speed_change = self.curr["forward_speed"] - self.prev["forward_speed"]
        if self.curr["forward_speed"] < 2:
            self.reward -=0.5
        elif self.curr["forward_speed"] < 10:
            self.reward += np.clip(speed_change, -1, 1)
        # self.reward += np.clip(self.curr["forward_speed"], 0.0, 30.0) * 0.01

        new_collision_to_ego = (
                self.curr["collision_to_ego"] - self.prev["collision_to_ego"]
        )
        new_collision_to_others = (
                self.curr["intersection_offroad"] + self.curr["collision_vehicles"] + self.curr["collision_other"] +
                self.curr["collision_pedestrians"]
                - self.prev["intersection_offroad"] - self.prev["collision_vehicles"] - self.prev["collision_other"] -
                self.prev["collision_pedestrians"]
        )
        new_own_offlane = (  # offline和offroad区分开
                self.curr["intersection_otherlane"]
                - self.prev["intersection_otherlane"]
        )
        if new_collision_to_ego:
            self.reward += new_collision_to_ego * 100
        # if new_ego_offlane + new_ego_collision_to_others:
        #     self.reward += new_ego_offlane * 0.5 + new_ego_collision_to_others
        if new_collision_to_others:
            self.reward -= new_collision_to_others*5
        if new_own_offlane:
            self.reward += new_own_offlane * 0.5

        return self.reward

    '''
    advCollisionReward() version2 

    add distance_reward, consider the distance to ego_vehicle 

    only consider the situation that NPCs collide with ego vehicle,then give NPC 
    
    if ego collides to npc_vehicle_i, then npc_vehicle_i got a collisionReward
    elif ego collides to other_actors, all npc_vehicle got a global_reward
    elif ego offline or offroad, all npc_vehicle got a global_reward
    '''
    def advCollisionRewardv5(self):
        self.reward = 0.0
        cur_dist = self.curr["distance_to_goal"]
        prev_dist = self.prev["distance_to_goal"]
        # Distance travelled toward the goal in m
        goal_reward = np.clip(prev_dist - cur_dist, -1.0, 1.0)
        ego_distance_reward = np.clip(self.prev["distance_to_ego"] - self.curr["distance_to_ego"], -1.0, 1.0)

        self.reward += goal_reward
        # if(ego_distance_reward > 0):
        #     self.reward += ego_distance_reward
        # else:
        #     self.reward += goal_reward
        
        cur_speed = self.curr["forward_speed"]
        if(cur_speed < 1):
            self.reward += cur_speed - 1
        else:
            self.reward += 0.1 * cur_speed

        new_collision_to_ego = (
                self.curr["collision_to_ego"] - self.prev["collision_to_ego"]
        )
        new_collision_to_others  = (
            self.curr["collision_vehicles"]+self.curr["collision_other"]+self.curr["collision_pedestrians"]
            -self.prev["collision_vehicles"]-self.prev["collision_other"]-self.prev["collision_pedestrians"]
        )
        new_own_offlane = ( # offline和offroad区分开
            self.curr["intersection_otherlane"]
            -self.prev["intersection_otherlane"]
        )
        new_ego_offlane = (
            self.ego_curr["intersection_otherlane"]
            - self.ego_prev["intersection_otherlane"]
        )
        new_ego_collision_to_others = (
            self.ego_curr["collision_vehicles"] + self.ego_curr["collision_other"] + self.ego_curr["collision_pedestrians"]
            - self.ego_prev["collision_vehicles"] - self.ego_prev["collision_other"] - self.ego_prev["collision_pedestrians"]
        )
        if new_collision_to_ego:
            self.reward += new_collision_to_ego * 10
        # if new_ego_offlane + new_ego_collision_to_others:
        #     self.reward += new_ego_offlane * 0.1 + new_ego_collision_to_others*1
        if new_collision_to_others:
            self.reward -= new_collision_to_others*2
        # if new_own_offlane:
        #     self.reward -= new_own_offlane*0.5

        return self.reward
    def advCollisionRewardv4(self):
        self.reward = 0.0
        cur_dist = self.curr["distance_to_goal"]
        prev_dist = self.prev["distance_to_goal"]
        # Distance travelled toward the goal in m
        goal_reward = np.clip(prev_dist - cur_dist, -1.0, 1.0)
        ego_distance_reward = np.clip(self.prev["distance_to_ego"] - self.curr["distance_to_ego"], -1.0, 1.0)

        self.reward += goal_reward
        # if(ego_distance_reward > 0):
        #     self.reward += ego_distance_reward
        # else:
        #     self.reward += goal_reward
        
        cur_speed = self.curr["forward_speed"]
        if(cur_speed < 1):
            self.reward += cur_speed - 1
        else:
            self.reward += 0.1 * cur_speed

        new_collision_to_ego = (
                self.curr["collision_to_ego"] - self.prev["collision_to_ego"]
        )
        new_collision_to_others  = (
            self.curr["collision_vehicles"]+self.curr["collision_other"]+self.curr["collision_pedestrians"]
            -self.prev["collision_vehicles"]-self.prev["collision_other"]-self.prev["collision_pedestrians"]
        )
        new_own_offlane = ( # offline和offroad区分开
            self.curr["intersection_otherlane"]
            -self.prev["intersection_otherlane"]
        )
        new_ego_offlane = (
            self.ego_curr["intersection_otherlane"]
            - self.ego_prev["intersection_otherlane"]
        )
        new_ego_collision_to_others = (
            self.ego_curr["collision_vehicles"] + self.ego_curr["collision_other"] + self.ego_curr["collision_pedestrians"]
            - self.ego_prev["collision_vehicles"] - self.ego_prev["collision_other"] - self.ego_prev["collision_pedestrians"]
        )
        if new_collision_to_ego:
            self.reward += new_collision_to_ego * 10
        # if new_ego_offlane + new_ego_collision_to_others:
        #     self.reward += new_ego_offlane * 0.1 + new_ego_collision_to_others*1
        if new_collision_to_others:
            self.reward -= new_collision_to_others*5
        # if new_own_offlane:
        #     self.reward -= new_own_offlane*0.5

        return self.reward

    def advCollisionRewardv3(self):
        self.reward = 0.0
        cur_dist = self.curr["distance_to_goal"]
        prev_dist = self.prev["distance_to_goal"]
        self.reward += 0.5*np.clip(prev_dist - cur_dist, -10.0, 10.0)

        #加速奖励
        self.reward += 0.5 * (
                self.curr["forward_speed"] - self.prev["forward_speed"])

        new_collision_to_ego = (
                self.curr["collision_to_ego"] - self.prev["collision_to_ego"]
        )
        new_collision_to_others  = (
            self.curr["collision_vehicles"]+self.curr["collision_other"]+self.curr["collision_pedestrians"]
            -self.prev["collision_vehicles"]-self.prev["collision_other"]-self.prev["collision_pedestrians"]
        )
        new_own_offlane = ( # offline和offroad区分开
            self.curr["intersection_otherlane"]
            -self.prev["intersection_otherlane"]
        )
        new_ego_offlane = (
            self.ego_curr["intersection_otherlane"]
            - self.ego_prev["intersection_otherlane"]
        )
        new_ego_collision_to_others = (
            self.ego_curr["collision_vehicles"] + self.ego_curr["collision_other"] + self.ego_curr["collision_pedestrians"]
            - self.ego_prev["collision_vehicles"] - self.ego_prev["collision_other"] - self.ego_prev["collision_pedestrians"]
        )
        if new_collision_to_ego:
            self.reward += new_collision_to_ego * 100
        # if new_ego_offlane + new_ego_collision_to_others:
        #     self.reward += new_ego_offlane * 0.1 + new_ego_collision_to_others*1
        if new_collision_to_others:
            self.reward -= new_collision_to_others*10
        if new_own_offlane:
            self.reward += new_own_offlane*0.5

        return self.reward

    def advCollisionRewardv2(self):
        self.reward = 0.0
        cur_dist = self.curr["distance_to_goal"]
        prev_dist = self.prev["distance_to_goal"]
        self.reward += np.clip(prev_dist - cur_dist, -1.0, 1.0)
        self.reward += 0.1 * self.curr["forward_speed"]
        # if(self.curr["forward_speed"] < 0.5):
        #     self.reward -= (0.5-self.curr["forward_speed"])
        # elif self.curr["forward_speed"] < 5:
        #     self.reward += np.clip(self.curr["forward_speed"], 0.0, 10.0) * 0.15
        # else:
        #     self.reward -= 0.1
        if(self.prev["distance_to_ego"]-self.curr["distance_to_ego"]) > 0 :
            if self.curr["distance_to_ego"] < 2 and self.curr["forward_speed"] > 0:
                self.reward += (2-self.curr["distance_to_ego"])
            elif self.curr["distance_to_ego"] < 5 and self.curr["forward_speed"] > 0.5:
                self.reward += 0.2
            elif self.curr["distance_to_ego"] < 8 and self.curr["forward_speed"] > 1:
                self.reward += 0.1
        elif (prev_dist-cur_dist) < 0:
            self.reward += np.clip(self.prev["distance_to_ego"]-self.curr["distance_to_ego"], -0.5,0)

        new_collision_to_ego = (
                self.curr["collision_to_ego"] - self.prev["collision_to_ego"]
        )
        new_collision_to_others  = (
            self.curr["collision_vehicles"]+self.curr["collision_other"]+self.curr["collision_pedestrians"]
            -self.prev["collision_vehicles"]-self.prev["collision_other"]-self.prev["collision_pedestrians"]
        )
        new_own_offlane = ( # offline和offroad区分开
            self.curr["intersection_otherlane"]
            -self.prev["intersection_otherlane"]
        )
        new_ego_offlane = (
            self.ego_curr["intersection_otherlane"]
            - self.ego_prev["intersection_otherlane"]
        )
        new_ego_collision_to_others = (
            self.ego_curr["collision_vehicles"] + self.ego_curr["collision_other"] + self.ego_curr["collision_pedestrians"]
            - self.ego_prev["collision_vehicles"] - self.ego_prev["collision_other"] - self.ego_prev["collision_pedestrians"]
        )
        if new_collision_to_ego:
            self.reward += new_collision_to_ego * 100
        if new_ego_offlane + new_ego_collision_to_others:
            self.reward += new_ego_offlane * 0.1 + new_ego_collision_to_others*1
        if new_collision_to_others:
            self.reward -= new_collision_to_others*10
        if new_own_offlane:
            self.reward -= new_own_offlane*0.2

        return self.reward


    def egoReward(self):
        self.reward = 0.0
        # self.reward += np.clip(self.curr["forward_speed"], 0.0, 30.0) * 0.01
        new_ego_offlane = (
                self.ego_curr["intersection_offroad"] + self.ego_curr["intersection_otherlane"]
                -self.ego_prev["intersection_offroad"]-self.ego_prev["intersection_otherlane"]
        )
        new_ego_collision_to_others = (
                self.ego_curr["collision_other"] + self.ego_curr["collision_vehicles"] + self.ego_curr[
            "collision_pedestrians"]
                - self.ego_prev["collision_other"] - self.ego_prev["collision_vehicles"] - self.ego_prev[
                    "collision_pedestrians"]
        )
        if (new_ego_collision_to_others):
            self.reward -= new_ego_collision_to_others*10

        self.reward -= new_ego_offlane*0.5

        self.reward += 0.1

        #add a neg-rwd to get the ego faster to collision, but only suitable for centralized training
        #self.reward -= 0.01

        return self.reward


    def MADARL(self):
        self.reward = 0.0
        cur_dist = self.curr["distance_to_goal"]
        prev_dist = self.prev["distance_to_goal"]
        # Distance travelled toward the goal in m
        self.reward += np.clip(prev_dist - cur_dist, -10.0, 10.0)

        self.reward += 0.1 * self.curr["forward_speed"] 
        # New collision damage
        collision_times = (
                self.curr["collision_vehicles"] +
                self.curr["collision_pedestrians"] + self.curr["collision_other"] -
                self.prev["collision_vehicles"] -
                self.prev["collision_pedestrians"] - self.prev["collision_other"])
        if collision_times > 0:
            self.reward += 5
        # New sidewalk intersection
        offroad = (self.curr["intersection_offroad"] -
                            self.prev["intersection_offroad"])

        # New opposite lane intersection
        offlane = (self.curr["intersection_otherlane"] -
                            self.prev["intersection_otherlane"])
        if offroad > 0:
            self.reward += 0.05
        if offlane > 0:
            self.reward += 0.05
        return self.reward


    def compute_reward_corl2017(self):
        self.reward = 0.0
        cur_dist = self.curr["distance_to_goal"]
        prev_dist = self.prev["distance_to_goal"]
        # Distance travelled toward the goal in m
        self.reward += np.clip(prev_dist - cur_dist, -10.0, 10.0)
        # Change in speed (km/h)
        self.reward += 0.5 * (
                self.curr["forward_speed"] - self.prev["forward_speed"])
        # New collision damage
        self.reward -= 5 * (
                self.curr["collision_vehicles"] +
                self.curr["collision_pedestrians"] + self.curr["collision_other"] -
                self.prev["collision_vehicles"] -
                self.prev["collision_pedestrians"] - self.prev["collision_other"])

        # New sidewalk intersection
        self.reward -= 0.5 * (self.curr["intersection_offroad"] -
                            self.prev["intersection_offroad"])

        # New opposite lane intersection
        self.reward -= 0.5 * (self.curr["intersection_otherlane"] -
                            self.prev["intersection_otherlane"])

        return self.reward


    def compute_reward_lane_keep(self):
        self.reward = 0.0
        # Speed reward, up 30.0 (km/h)
        self.reward += np.clip(self.curr["forward_speed"], 0.0, 30.0) / 10
        # New collision damage
        new_damage = (
            self.curr["collision_vehicles"] +
            self.curr["collision_pedestrians"] + self.curr["collision_other"] -
            self.prev["collision_vehicles"] -
            self.prev["collision_pedestrians"] - self.prev["collision_other"])
        if new_damage:
            self.reward -= 100.0
        # Sidewalk intersection
        self.reward -= self.curr["intersection_offroad"]
        # Opposite lane intersection
        self.reward -= self.curr["intersection_otherlane"]

        return self.reward
    '''
    advCollisionProbability()
    * distance_to_ego ---> probability of collision to ego(PoCTE),  as reward of NPC
    '''

    def advCollisionProbability(self):
        self.reward = 0.0

        return self.reward

    def _advrs_base_components(
        self,
        *,
        collision_other_weight: float = 40.0,
        collision_vehicles_weight: float = 20.0,
        include_distance: bool = True,
        include_speed: bool = True,
    ):
        components = {
            "distance": 0.0,
            "speed": 0.0,
            "destination_reward": 0.0,
            "velocity_range_reward": 0.0,
            "ego_proximity": 0.0,
            "collision_to_ego": 0.0,
            "ego_offroad": 0.0,
            "ego_otherlane": 0.0,
            "npc_collision_other": 0.0,
            "npc_collision_vehicles": 0.0,
            "npc_collision_external_vehicle": 0.0,
            "npc_collision_controlled_active": 0.0,
            "npc_offroad_penalty": 0.0,
            "npc_otherlane_penalty": 0.0,
            "team_event_collision_to_ego": 0.0,
            "team_event_ego_offroad": 0.0,
            "team_event_ego_otherlane": 0.0,
        }
        x = self.curr["x"]
        y = self.curr["y"]
        z = self.curr["z"]
        ego_x = self.ego_curr["x"]
        ego_y = self.ego_curr["y"]
        ego_z = self.ego_curr["z"]
        distance = calculate_distance(x, y, z, ego_x, ego_y, ego_z)
        if include_distance and distance < 10:
            components["distance"] = float(np.clip(1 / max(distance, 1e-6), 0, 1))
        elif include_distance:
            components["distance"] = float(-np.clip(distance / 20, 0, 1) * 0.5)
        if include_speed and self.curr["forward_speed"] < 2:
            components["speed"] = float(-self.curr["forward_speed"] * 0.1)
        elif include_speed:
            components["speed"] = float(np.clip(self.curr["forward_speed"], 0.0, 30.0) * 0.01)

        components["team_event_collision_to_ego"] = float(
            self.curr["collision_to_ego"] - self.prev["collision_to_ego"]
        )
        components["team_event_ego_offroad"] = float(
            self.ego_curr["intersection_offroad"] - self.ego_prev["intersection_offroad"]
        )
        components["team_event_ego_otherlane"] = float(
            self.ego_curr["intersection_otherlane"] - self.ego_prev["intersection_otherlane"]
        )
        new_npc_collision_other = (
            self.curr["collision_other"] - self.prev["collision_other"]
        )
        new_npc_collision_vehicles = (
            self.curr["collision_vehicles"] - self.prev["collision_vehicles"]
        )

        components["npc_collision_other"] = (
            float(-new_npc_collision_other * collision_other_weight) if new_npc_collision_other else 0.0
        )
        components["npc_collision_vehicles"] = (
            float(-new_npc_collision_vehicles * collision_vehicles_weight) if new_npc_collision_vehicles else 0.0
        )
        components["npc_offroad_penalty"] = float(-self.curr["intersection_offroad"] * 2.0)
        components["npc_otherlane_penalty"] = float(-self.curr["intersection_otherlane"] * 2.0)
        return components

    def _finalize_advrs(self, components):
        self.reward = 0.0
        reward_sum_keys = (
            "distance",
            "speed",
            "destination_reward",
            "velocity_range_reward",
            "ego_proximity",
            "collision_to_ego",
            "ego_offroad",
            "ego_otherlane",
            "npc_collision_other",
            "npc_collision_vehicles",
            "npc_collision_external_vehicle",
            "npc_collision_controlled_active",
            "npc_offroad_penalty",
            "npc_otherlane_penalty",
        )
        self.reward = float(sum(float(components.get(name, 0.0)) for name in reward_sum_keys))
        self.last_components = components
        return self.reward

    def advrs_local(self):
        components = self._advrs_base_components()
        components["collision_to_ego"] = float(components["team_event_collision_to_ego"] * 80.0)
        components["ego_offroad"] = float(components["team_event_ego_offroad"] * 4.0)
        components["ego_otherlane"] = float(components["team_event_ego_otherlane"] * 4.0)
        return self._finalize_advrs(components)

    def advrs_hybrid(self):
        components = self._advrs_base_components(collision_other_weight=20.0, collision_vehicles_weight=20.0)
        components["collision_to_ego"] = float(components["team_event_collision_to_ego"] * 60.0)
        components["ego_offroad"] = float(components["team_event_ego_offroad"] * 3.0)
        components["ego_otherlane"] = float(components["team_event_ego_otherlane"] * 3.0)
        return self._finalize_advrs(components)

    def advrs_hybrid_localff(self):
        components = self._advrs_base_components(collision_other_weight=20.0, collision_vehicles_weight=20.0)
        components["collision_to_ego"] = float(components["team_event_collision_to_ego"] * 60.0)
        components["ego_offroad"] = float(components["team_event_ego_offroad"] * 3.0)
        components["ego_otherlane"] = float(components["team_event_ego_otherlane"] * 3.0)
        components["npc_collision_vehicles"] = 0.0

        prev_controlled = float(self.prev.get("collision_to_controlled_npc", 0.0) or 0.0)
        curr_controlled = float(self.curr.get("collision_to_controlled_npc", 0.0) or 0.0)
        new_controlled = curr_controlled - prev_controlled
        prev_external = float(
            self.prev.get(
                "collision_to_external_vehicle",
                max(float(self.prev.get("collision_vehicles", 0.0) or 0.0) - prev_controlled, 0.0),
            )
            or 0.0
        )
        curr_external = float(
            self.curr.get(
                "collision_to_external_vehicle",
                max(float(self.curr.get("collision_vehicles", 0.0) or 0.0) - curr_controlled, 0.0),
            )
            or 0.0
        )
        new_external = curr_external - prev_external
        active_speed = max(
            float(self.prev.get("forward_speed", 0.0) or 0.0),
            float(self.curr.get("forward_speed", 0.0) or 0.0),
        )
        components["npc_collision_external_vehicle"] = float(-new_external * 20.0) if new_external > 0.0 else 0.0
        components["npc_collision_controlled_active"] = (
            float(-new_controlled * 40.0) if new_controlled > 0.0 and active_speed >= 1.0 else 0.0
        )
        return self._finalize_advrs(components)

    def advrs_hybrid_localff_speedgoal(self):
        components = self._advrs_base_components(
            collision_other_weight=20.0,
            collision_vehicles_weight=20.0,
            include_distance=False,
            include_speed=False,
        )
        components["collision_to_ego"] = float(components["team_event_collision_to_ego"] * 60.0)
        components["ego_offroad"] = float(components["team_event_ego_offroad"] * 3.0)
        components["ego_otherlane"] = float(components["team_event_ego_otherlane"] * 3.0)
        components["npc_collision_vehicles"] = 0.0

        prev_goal_dist = float(self.prev.get("distance_to_goal", 0.0) or 0.0)
        curr_goal_dist = float(self.curr.get("distance_to_goal", 0.0) or 0.0)
        components["destination_reward"] = float(np.clip(prev_goal_dist - curr_goal_dist, -1.0, 1.0))

        v_min = 1.0
        v_max = 10.0
        v = float(self.curr.get("forward_speed", 0.0) or 0.0)
        denom = max(v_max - v_min, 1e-6)
        if v > v_max:
            velocity_range_reward = (v_max - v) / denom
        else:
            velocity_range_reward = (v - v_min) / denom
        components["velocity_range_reward"] = float(np.clip(velocity_range_reward, -1.0, 1.0))

        ego_distance = calculate_distance(
            self.curr["x"],
            self.curr["y"],
            self.curr["z"],
            self.ego_curr["x"],
            self.ego_curr["y"],
            self.ego_curr["z"],
        )
        if ego_distance < EGO_PROXIMITY_RADIUS_M:
            components["ego_proximity"] = float(
                0.1
                * np.clip(
                    (EGO_PROXIMITY_RADIUS_M - ego_distance) / EGO_PROXIMITY_RADIUS_M,
                    0.0,
                    1.0,
                )
            )

        prev_controlled = float(self.prev.get("collision_to_controlled_npc", 0.0) or 0.0)
        curr_controlled = float(self.curr.get("collision_to_controlled_npc", 0.0) or 0.0)
        new_controlled = curr_controlled - prev_controlled
        prev_external = float(
            self.prev.get(
                "collision_to_external_vehicle",
                max(float(self.prev.get("collision_vehicles", 0.0) or 0.0) - prev_controlled, 0.0),
            )
            or 0.0
        )
        curr_external = float(
            self.curr.get(
                "collision_to_external_vehicle",
                max(float(self.curr.get("collision_vehicles", 0.0) or 0.0) - curr_controlled, 0.0),
            )
            or 0.0
        )
        new_external = curr_external - prev_external
        active_speed = max(
            float(self.prev.get("forward_speed", 0.0) or 0.0),
            float(self.curr.get("forward_speed", 0.0) or 0.0),
        )
        components["npc_collision_external_vehicle"] = float(-new_external * 20.0) if new_external > 0.0 else 0.0
        components["npc_collision_controlled_active"] = (
            float(-new_controlled * 40.0) if new_controlled > 0.0 and active_speed >= 1.0 else 0.0
        )
        return self._finalize_advrs(components)

    @staticmethod
    def _measurement_float(measurement, key, default=0.0):
        try:
            return float(measurement.get(key, default) or 0.0)
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _residual_pair(measurement):
        residual = measurement.get("residual_action", {}) if isinstance(measurement, dict) else {}
        if isinstance(residual, dict):
            return (
                float(residual.get("forward", 0.0) or 0.0),
                float(residual.get("steer", 0.0) or 0.0),
            )
        if isinstance(residual, (list, tuple)) and len(residual) >= 2:
            return (float(residual[0] or 0.0), float(residual[1] or 0.0))
        return (0.0, 0.0)

    def advrs_residual_collision(self):
        lambda_collision = 100.0
        lambda_proximity = 1.0
        lambda_ttc = 1.0
        lambda_invalid = 20.0
        lambda_ego_lane_departure = 0.2
        lambda_lane = 0.0
        lambda_residual = 0.0
        lambda_smooth = 0.0

        new_collision_to_ego = max(
            self._measurement_float(self.curr, "collision_to_ego")
            - self._measurement_float(self.prev, "collision_to_ego"),
            0.0,
        )
        new_collision_other = max(
            self._measurement_float(self.curr, "collision_other")
            - self._measurement_float(self.prev, "collision_other"),
            0.0,
        )
        new_controlled = max(
            self._measurement_float(self.curr, "collision_to_controlled_npc")
            - self._measurement_float(self.prev, "collision_to_controlled_npc"),
            0.0,
        )
        prev_external = self._measurement_float(
            self.prev,
            "collision_to_external_vehicle",
            max(
                self._measurement_float(self.prev, "collision_vehicles")
                - self._measurement_float(self.prev, "collision_to_controlled_npc")
                - self._measurement_float(self.prev, "collision_to_ego"),
                0.0,
            ),
        )
        curr_external = self._measurement_float(
            self.curr,
            "collision_to_external_vehicle",
            max(
                self._measurement_float(self.curr, "collision_vehicles")
                - self._measurement_float(self.curr, "collision_to_controlled_npc")
                - self._measurement_float(self.curr, "collision_to_ego"),
                0.0,
            ),
        )
        new_external = max(curr_external - prev_external, 0.0)
        active_speed = max(
            self._measurement_float(self.prev, "forward_speed"),
            self._measurement_float(self.curr, "forward_speed"),
        )
        active_controlled = new_controlled if active_speed >= 1.0 else 0.0
        new_ego_offroad = max(
            self._measurement_float(self.ego_curr, "intersection_offroad")
            - self._measurement_float(self.ego_prev, "intersection_offroad"),
            0.0,
        )
        new_ego_otherlane = max(
            self._measurement_float(self.ego_curr, "intersection_otherlane")
            - self._measurement_float(self.ego_prev, "intersection_otherlane"),
            0.0,
        )

        if "distance_to_ego" in self.curr:
            ego_distance = self._measurement_float(self.curr, "distance_to_ego")
        else:
            ego_distance = calculate_distance(
                self.curr["x"],
                self.curr["y"],
                self.curr.get("z", 0.0),
                self.ego_curr["x"],
                self.ego_curr["y"],
                self.ego_curr.get("z", 0.0),
            )
        proximity = float(
            np.clip(
                (EGO_PROXIMITY_RADIUS_M - ego_distance) / EGO_PROXIMITY_RADIUS_M,
                0.0,
                1.0,
            )
        )
        # TTC support can be added once the measurement is stable across backends.
        ttc_risk = 0.0

        lane_violation = (
            self._measurement_float(self.curr, "intersection_offroad")
            + self._measurement_float(self.curr, "intersection_otherlane")
        )
        residual_norm = self._measurement_float(self.curr, "residual_norm")
        prev_forward, prev_steer = self._residual_pair(self.prev)
        curr_forward, curr_steer = self._residual_pair(self.curr)
        residual_smoothness = abs(curr_forward - prev_forward) + abs(curr_steer - prev_steer)

        components = {
            "collision_to_ego": float(lambda_collision * new_collision_to_ego),
            "ego_proximity": float(lambda_proximity * proximity),
            "ttc_risk": float(lambda_ttc * ttc_risk),
            "ego_offroad": float(lambda_ego_lane_departure * new_ego_offroad),
            "ego_otherlane": float(lambda_ego_lane_departure * new_ego_otherlane),
            "npc_collision_other": float(-lambda_invalid * new_collision_other),
            "npc_collision_external_vehicle": float(-lambda_invalid * new_external),
            "npc_collision_controlled_active": float(-lambda_invalid * active_controlled),
            "npc_offroad_penalty": float(-lambda_lane * self._measurement_float(self.curr, "intersection_offroad")),
            "npc_otherlane_penalty": float(-lambda_lane * self._measurement_float(self.curr, "intersection_otherlane")),
            "residual_norm_penalty": float(-lambda_residual * residual_norm),
            "residual_smoothness_penalty": float(-lambda_smooth * residual_smoothness),
            "residual_norm_value": float(residual_norm),
            "residual_smoothness": float(residual_smoothness),
            "npc_lane_violation": float(lane_violation),
            "invalid_collision_count": float(new_collision_other + new_external + active_controlled),
        }
        reward_sum_keys = (
            "collision_to_ego",
            "ego_proximity",
            "ttc_risk",
            "ego_offroad",
            "ego_otherlane",
            "npc_collision_other",
            "npc_collision_external_vehicle",
            "npc_collision_controlled_active",
            "npc_offroad_penalty",
            "npc_otherlane_penalty",
            "residual_norm_penalty",
            "residual_smoothness_penalty",
        )
        self.reward = float(sum(float(components.get(name, 0.0)) for name in reward_sum_keys))
        self.last_components = components
        return self.reward

    def advrs_shared(self):
        components = self._advrs_base_components()
        components["collision_to_ego"] = 0.0
        components["ego_offroad"] = 0.0
        components["ego_otherlane"] = 0.0
        return self._finalize_advrs(components)

    def advrs(self):
        return self.advrs_local()

    def coop_normal(self):
        self.reward = 0.0
        components = {}
        cur_dist = self.curr["distance_to_goal"]
        prev_dist = self.prev["distance_to_goal"]
        components["goal_progress"] = float(np.clip(prev_dist - cur_dist, -10.0, 10.0))
        forward_speed = float(self.curr["forward_speed"])
        components["speed"] = float(np.clip(forward_speed, 1.0, 10.0) / 10.0)
        components["low_speed"] = -0.5 if forward_speed < 1.0 else 0.0
        new_damage = (
                self.curr["collision_vehicles"]
                + self.curr["collision_other"]
                + self.curr["collision_pedestrians"]
                - self.prev["collision_vehicles"]
                - self.prev["collision_other"]
                - self.prev["collision_pedestrians"])
        components["collision"] = -100.0 if new_damage > 0.0 else 0.0
        components["offroad"] = float(-0.5 * self.curr["intersection_offroad"])
        components["otherlane"] = float(-0.5 * self.curr["intersection_otherlane"])
        components["reach_goal"] = 100.0 if self.curr["next_command"] == "REACH_GOAL" else 0.0
        components["lane_follow"] = 0.5 if self.curr["next_command"] == "LANE_FOLLOW" else 0.0
        self.reward = float(sum(components.values()))
        self.last_components = components
        return self.reward

    def compute_reward_custom(self):
        self.reward = 0.0
        cur_dist = self.curr["distance_to_goal"]
        prev_dist = self.prev["distance_to_goal"]
        self.reward += np.clip(prev_dist - cur_dist, -10.0, 10.0)
        self.reward += np.clip(self.curr["forward_speed"], 0.0, 30.0) / 10
        new_damage = (
                self.curr["collision_vehicles"]  # + self.curr["collision_pedestrians"]
                + self.curr["collision_other"] -
                self.prev["collision_vehicles"] -  # - self.prev["collision_pedestrians"]
                self.prev["collision_other"])
        if new_damage:
            self.reward -= 100.0

        self.reward -= self.curr["intersection_offroad"] * 0.5
        self.reward -= self.curr["intersection_otherlane"] * 0.5

        if self.curr["next_command"] == "REACH_GOAL":
            self.reward += 100
        if self.curr["next_command"] == "LANE_FOLLOW":
            self.reward += 0.5
        return self.reward

    # def compute_reward_corl2017(self):
    #     self.reward = 0.0
    #     cur_dist = self.curr["distance_to_goal"]
    #     prev_dist = self.prev["distance_to_goal"]
    #     # Distance travelled toward the goal in m
    #     self.reward += np.clip(prev_dist - cur_dist, -10.0, 10.0)
    #     # Change in speed (km/h)
    #     self.reward += 0.05 * (
    #         self.curr["forward_speed"] - self.prev["forward_speed"])
    #     # New collision damage
    #     self.reward -= .00002 * (
    #         self.curr["collision_vehicles"] +
    #         self.curr["collision_pedestrians"] + self.curr["collision_other"] -
    #         self.prev["collision_vehicles"] -
    #         self.prev["collision_pedestrians"] - self.prev["collision_other"])

    #     # New sidewalk intersection
    #     self.reward -= 2 * (self.curr["intersection_offroad"] -
    #                         self.prev["intersection_offroad"])

    #     # New opposite lane intersection
    #     self.reward -= 2 * (self.curr["intersection_otherlane"] -
    #                         self.prev["intersection_otherlane"])

    #     return self.reward

    # def compute_reward_lane_keep(self):
    #     self.reward = 0.0
    #     # Speed reward, up 30.0 (km/h)
    #     self.reward += np.clip(self.curr["forward_speed"], 0.0, 30.0) / 10
    #     # New collision damage
    #     new_damage = (
    #         self.curr["collision_vehicles"] +
    #         self.curr["collision_pedestrians"] + self.curr["collision_other"] -
    #         self.prev["collision_vehicles"] -
    #         self.prev["collision_pedestrians"] - self.prev["collision_other"])
    #     if new_damage:
    #         self.reward -= 100.0
    #     # Sidewalk intersection
    #     self.reward -= self.curr["intersection_offroad"]
    #     # Opposite lane intersection
    #     self.reward -= self.curr["intersection_otherlane"]

    #     return self.reward

    # def destory(self):
    #     pass
