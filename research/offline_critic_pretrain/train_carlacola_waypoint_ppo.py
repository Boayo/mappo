#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在 CARLA 0.9.13 中使用 Ray RLlib PPO 训练 Carlacola 进行路点跟随，
并在训练结束后保存 local-frame + NoFilter 的 RLlib checkpoint，供后续导出 NumPy critic 使用。

======================================================================
Phase 1 统一规范（供后续 Phase 2/3/4 调用时对齐接口，务必保持一致）
======================================================================

1. 观测编码（Observation Encoding, Phase-1 Contract）
----------------------------------------------------
在本脚本中，所有给 Critic 的观测向量 `obs` 都采用如下 **已归一化** 的 4 维连续编码：

    obs = [nx, ny, nyaw, nspeed]

    其中原始物理量定义为：

        - delta_x_local, delta_y_local:
            车辆当前位置相对于“当前目标路点”的局部坐标偏移（单位：米）。
            先计算世界坐标系差值 target_location - vehicle_location，
            再投影到车辆局部坐标系（车头为 x 正方向，车右为 y 正方向）。

        - yaw_error:
            车辆朝向与目标路点朝向之间的偏差，范围约在 [-pi, pi]（单位：弧度）。
            定义为：target_yaw - vehicle_yaw，并通过加减 2*pi 归一化到 [-pi, pi]。

        - speed:
            当前车速，单位 m/s，由车辆速度向量的模长计算得到。

    归一化规则（Phase 1 与 Phase 3 必须严格一致）：

        nx    = clip(delta_x_local / 50.0, -1.0, 1.0)
        ny    = clip(delta_y_local / 50.0, -1.0, 1.0)
        nyaw  = yaw_error / pi           ∈ [-1, 1]
        nspeed= clip(speed / 30.0, 0.0, 1.0)

    即：
        - 局部前向/横向偏移按 50 米尺度缩放到 [-1, 1] 再截断；
        - 航向误差按 [-pi, pi] 线性缩放到 [-1, 1]；
        - 车速按 30 m/s 尺度缩放到 [0, 1] 并截断到该区间。

后续 Phase 3 在构造 RLlib 环境并调用 Critic 时，**必须使用完全相同的归一化公式**，
否则虽然张量维度相同，但数值语义会错位，导致预训练权重失效。


2. Critic / 安全 Q 的定义（Safety-Q Definition）
----------------------------------------------
本脚本中导出的 `CriticModule` 不再是传统意义上“仅依赖状态的 V(s)”，
而是一个“将路点跟随任务的长期回报/安全性压缩为标量评分的函数”，
在 Phase 3 中将被用作“物理拦截器（Safety Filter）”：

    critic:  R^4  →  R
    v = critic(obs)

其中：
    - 输入：上述编码的 obs（delta_x_local, delta_y_local, yaw_error, speed）
    - 输出：一个标量 v（越大一般表示轨迹越好 / 越安全 / 越接近轨迹目标）

在 Phase 1 中，我们用标准的 RL 回报（跟随路点的奖励函数）训练该网络。
在 Phase 3 中，你可以把 v 当作“安全评分 / 可行性评分”使用，例如：

    if v < threshold:
        认为当前高层动作物理上不可行，执行惩罚 + 提前终止；
    else:
        放行该动作，由底层控制器或 Actor 执行。


3. 权重保存与加载约定（Checkpoint Contract）
-------------------------------------------
本脚本训练完成后输出的是 **RLlib checkpoint**（同时包含 Actor 与 Critic）：

  - 输出目录示例：`carlacola_critic_tf_local/checkpoint_XXX/checkpoint-XXX`
  - Phase 2 导出方式：
      1) 使用与本脚本一致的 PPO 配置构造 `PPOTrainer`；
      2) 调用 `trainer.restore(checkpoint_path)`；
      3) 导出 value function 权重为 `critic_weights.npz + critic_meta.json`；
      4) Phase 3 通过纯 NumPy 推理链路调用 critic，不再依赖 PyTorch。

请务必在后续 MACAD-Gym / RLlib 环境中保持：
    - 观测编码（obs 4 维含义与单位）一致；
    - 加载 checkpoint 时不对 obs 做额外乱序或错误缩放；
    - policy/value 的调用链与训练时的模型结构一致。

这样可以保证 Phase 1 生成的“物理考官 / 安全 Critic”在 Phase 3 中可预测、可复用。


依赖：
  - CARLA 0.9.13 Python API
  - gym
  - Ray RLlib (TensorFlow 后端，与 macad-gym 主栈保持一致)
  - numpy

使用前请确保：
  1. 已经启动 CARLA 服务器（例如：./CarlaUE4.sh -carla-server ...）
  2. Python 能 import carla 模块
"""

import math
import random
import threading
import time
import datetime
import argparse
import json
from typing import Optional, Tuple, Dict, Any, List
import os
import csv
import gym
import numpy as np
from gym import spaces

import ray
from ray.tune import register_env
from ray.rllib.agents import ppo
import carla


# ===============================
# 1. 自定义 CARLA 路点跟随环境
# ===============================
class CarlaWaypointFollowEnv(gym.Env):
    """
    在 CARLA Town03 中控制一辆车做路点跟随的 Gym 环境。

    观测空间：Box(shape=(4,), dtype=np.float32)
        [delta_x_local, delta_y_local, yaw_error, current_speed]
        - delta_x_local, delta_y_local：车辆当前位置相对「下一个目标路点」在车辆局部坐标系下的偏移（单位：米）
        - yaw_error：车辆朝向与目标路点朝向之间的偏差（单位：弧度，范围约 [-pi, pi]）
        - current_speed：当前车速（单位：m/s）

    动作空间：Box(shape=(2,), low=[-1, -1], high=[1, 1])
        [steer, throttle_brake]
        - steer：方向盘转角，范围 [-1, 1]
        - throttle_brake：>0 表示油门，<0 表示刹车；在下发给 CARLA 时转换为 VehicleControl 的 throttle/brake

    奖励：
        - 路径收敛采用势能差值奖励，避免目标切换带来的奖励跳变
        - 速度项采用 [Speed-Floor Rule]：只惩罚低于 target_speed 的状态，不奖励超速
        - 航向误差越小：惩罚越小
        - 碰撞 / 严重偏离道路：-100，并且 done=True
    """

    metadata = {"render.modes": []}

    def __init__(
        self,
        host: str = "localhost",
        port: int = 2000,
        town: str = "Town03",
        vehicle_bp_name: str = "vehicle.carlamotors.carlacola",
        dt: float = 0.05,
        max_episode_steps: int = 1000,
        waypoint_separation: float = 10.0,
        distance_threshold: float = 4.0,
        scenario_file: Optional[str] = None,
        route_goal_tolerance: float = 3.0,
        route_max_points: int = 250,
        carla_timeout_s: float = 60.0,
        no_rendering_mode: bool = True,
        enable_debug_draw: bool = False,
    ):
        super().__init__()

        self.host = host
        self.port = port
        self.town = town
        self.vehicle_bp_name = vehicle_bp_name
        self.dt = dt
        self.max_episode_steps = max_episode_steps
        self.waypoint_separation = waypoint_separation
        self.distance_threshold = distance_threshold
        self.scenario_file = scenario_file
        self.route_goal_tolerance = route_goal_tolerance
        self.route_max_points = route_max_points
        self.carla_timeout_s = float(carla_timeout_s)
        self.no_rendering_mode = bool(no_rendering_mode)
        self.enable_debug_draw = bool(enable_debug_draw)

        # === Gym 空间定义 ===
        # 观测空间（已归一化）：[nx, ny, nyaw, nspeed]
        #   nx, ny   ∈ [-1, 1]
        #   nyaw     ∈ [-1, 1]
        #   nspeed   ∈ [ 0, 1]
        obs_low = np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float32)
        obs_high = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        # 动作空间：steer, throttle_brake
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # === CARLA 相关句柄 ===
        self.client: Optional[carla.Client] = None
        self.world: Optional[carla.World] = None
        self.map: Optional[carla.Map] = None
        self.original_settings: Optional[carla.WorldSettings] = None

        self.vehicle: Optional[carla.Vehicle] = None
        self.collision_sensor: Optional[carla.Sensor] = None
        self.lane_invasion_sensor: Optional[carla.Sensor] = None

        self.collision_history: List[carla.Actor] = []
        self.offroad: bool = False
        self._sensor_lock = threading.Lock()

        self.current_waypoint: Optional[carla.Waypoint] = None
        self.target_waypoint: Optional[carla.Waypoint] = None
        self.route_waypoints: List[carla.Waypoint] = []
        self.route_index: int = 0
        self.active_scenario: Dict[str, Any] = {}
        self.last_dist_to_target_m: Optional[float] = None
        self.scenario_pool: List[Dict[str, Any]] = self._load_scenario_pool()

        self.episode_steps: int = 0

        # G-G 日志（横纵向加速度散点）：覆盖写入表头
        # 注意：日志文件与本脚本放在同一目录下，方便后续 plot_firetruck_gg.py 读取
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self._gg_log_path = os.path.join(base_dir, "carlacola_gg_log.csv")
        with open(self._gg_log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "step", "ax", "ay", "speed"])
        self._episode_index: int = 0

        # 初始化 CARLA 连接与世界设置
        self._connect_to_carla()

    # ===============================
    #   CARLA 初始化与清理
    # ===============================

    def _connect_to_carla(self) -> None:
        """
        连接 CARLA，并设置为同步模式。

        重要：避免频繁调用 `client.load_world()`。
        RLlib 在初始化/重启 worker 时可能多次构造 Env；如果每次 __init__ 都强制 load_world，
        CARLA 0.9.13 在某些驱动/渲染后端下很容易触发 VK_ERROR_DEVICE_LOST/Segfault。

        策略：
        - 优先复用当前 world（client.get_world）；
        - 仅当当前地图不是目标 town 时，才调用 load_world(town) 切图；
        - 然后开启 synchronous_mode 与 fixed_delta_seconds。
        """
        self.client = carla.Client(self.host, self.port)
        # 首次连接/切图可能较慢，给足 timeout
        self.client.set_timeout(self.carla_timeout_s)

        # 尽量不切图：先拿当前 world 的 map 名称
        world = self.client.get_world()
        current_map_name = ""
        try:
            current_map_name = world.get_map().name or ""
        except Exception:
            current_map_name = ""

        # CARLA map name 通常是 "/Game/Carla/Maps/Town03"
        if self.town not in current_map_name:
            world = self.client.load_world(self.town)

        self.world = world
        self.map = self.world.get_map()

        # 记录原始设置，便于结束时恢复
        self.original_settings = self.world.get_settings()

        # 设置同步模式，固定时间步长
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.dt
        settings.no_rendering_mode = self.no_rendering_mode
        self.world.apply_settings(settings)

        # 提前 tick 一下，确保设置生效
        self.world.tick()

        # 训练期间保持稳定 timeout，减少偶发超时中断
        self.client.set_timeout(self.carla_timeout_s)

    def _restore_world_settings(self) -> None:
        """在 close() 时恢复 CARLA 世界的原有设置。"""
        if self.world is not None and self.original_settings is not None:
            self.world.apply_settings(self.original_settings)
            self.world.tick()

    @staticmethod
    def _location_from_xyz(coords: List[float]) -> carla.Location:
        if len(coords) < 3:
            raise ValueError(f"坐标至少需要 3 个值 [x, y, z]，收到：{coords}")
        return carla.Location(x=float(coords[0]), y=float(coords[1]), z=float(coords[2]))

    @staticmethod
    def _distance_location(a: carla.Location, b: carla.Location) -> float:
        dx = a.x - b.x
        dy = a.y - b.y
        dz = a.z - b.z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    @staticmethod
    def _speed_floor_reward(real_speed: float, target_speed: float) -> float:
        """
        [Speed-Floor Rule]
        `target_speed` 是探索压迫下限，不是最优速度峰值。
        低于它说明策略不够激进；高于它不额外奖励，也不额外惩罚，
        是否继续加速由真实物理结果（碰撞、越界、失稳）裁决。
        """
        target_speed = max(float(target_speed), 1e-6)
        if real_speed < target_speed:
            return float(-1.0 * (target_speed - real_speed) / target_speed)
        return 0.0

    def _default_hard_scenarios(self) -> List[Dict[str, Any]]:
        """四个高难度预训练场景（转弯 + 急刹车）默认配置。"""
        return [
            {
                "name": "left_turn_intersection",
                "start": [170.5, 78.0, 0.4],
                "end": [131.2, 56.0, 0.0],
                "target_speed": 9.0,
            },
            {
                "name": "right_turn_crossing",
                "start": [188.0, 59.0, 0.4],
                "end": [163.4, 90.8, 0.13],
                "target_speed": 9.0,
            },
            {
                "name": "sharp_turn_merge",
                "start": [147.6, 62.6, 0.4],
                "end": [167.2, 85.4, 0.0],
                "target_speed": 8.0,
            },
            {
                "name": "turn_then_emergency_brake",
                "start": [-62.0, -140.0, 0.5],
                "end": [-89.0, -109.0, 0.5],
                "target_speed": 10.0,
            },
        ]

    def _load_scenario_pool(self) -> List[Dict[str, Any]]:
        """
        读取手工场景配置：
          1) 优先读取 --scenario-file 指定 JSON；
          2) 否则读取同目录 carlacola_hard_scenarios.json（如果存在）；
          3) 若无则回退读取 tesla_hard_scenarios.json（兼容现有配置）；
          4) 都不存在则使用内置 4 个困难场景。
        """
        base_dir = os.path.dirname(os.path.abspath(__file__))
        default_paths = [
            os.path.join(base_dir, "carlacola_hard_scenarios.json"),
            os.path.join(base_dir, "tesla_hard_scenarios.json"),
        ]
        candidate_paths = []
        if self.scenario_file:
            if os.path.isabs(self.scenario_file):
                candidate_paths.append(self.scenario_file)
            else:
                candidate_paths.append(os.path.abspath(os.path.join(base_dir, self.scenario_file)))
        candidate_paths.extend(default_paths)

        for path in candidate_paths:
            if not path or not os.path.exists(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    scenarios = json.load(f)
                if isinstance(scenarios, list) and scenarios:
                    print(f"[INFO] 已加载场景配置：{path}，共 {len(scenarios)} 条")
                    return scenarios
            except Exception as e:
                print(f"[WARN] 读取场景配置失败：{path}, 错误：{e}")

        print("[INFO] 未发现外部场景配置，使用内置困难场景集合。")
        return self._default_hard_scenarios()

    def _build_spawn_transform_from_scenario(self, scenario: Dict[str, Any]) -> carla.Transform:
        """根据场景 start 点构造 spawn transform。"""
        assert self.map is not None
        start = scenario.get("start")
        if not isinstance(start, list):
            raise ValueError(f"场景缺少合法的 start 字段：{scenario}")
        location = self._location_from_xyz(start)

        # 若场景给了 yaw 则优先用，否则沿道路方向自动对齐
        yaw = float(start[3]) if len(start) >= 4 else None
        if yaw is None:
            wp = self.map.get_waypoint(
                location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if wp is None:
                raise RuntimeError(f"start 点无法投影到可驾驶车道：{start}")
            return wp.transform

        return carla.Transform(location, carla.Rotation(yaw=yaw))

    def _build_route_from_locations(
        self, start_location: carla.Location, end_location: carla.Location
    ) -> List[carla.Waypoint]:
        """
        通过 start/end 生成一条“手工可控”的 waypoint 序列：
        在每个分叉口总是选择更靠近 end 的分支，实现稳定复现实验路线。
        """
        assert self.map is not None
        start_wp = self.map.get_waypoint(
            start_location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        end_wp = self.map.get_waypoint(
            end_location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if start_wp is None or end_wp is None:
            return []

        route = [start_wp]
        current_wp = start_wp
        last_goal_dist = self._distance_location(
            current_wp.transform.location, end_wp.transform.location
        )
        no_progress_steps = 0

        for _ in range(self.route_max_points):
            candidates = current_wp.next(self.waypoint_separation)
            if not candidates:
                break

            chosen_wp = min(
                candidates,
                key=lambda wp: self._distance_location(
                    wp.transform.location, end_wp.transform.location
                ),
            )
            route.append(chosen_wp)
            current_wp = chosen_wp

            goal_dist = self._distance_location(
                current_wp.transform.location, end_wp.transform.location
            )
            if goal_dist < self.route_goal_tolerance:
                break

            if goal_dist >= last_goal_dist - 0.05:
                no_progress_steps += 1
            else:
                no_progress_steps = 0
            last_goal_dist = goal_dist

            if no_progress_steps >= 25:
                break

        return route

    def _spawn_vehicle(self, spawn_transform: Optional[carla.Transform] = None) -> None:
        """优先使用给定 transform 生成车辆；失败时回退到随机 spawn point。"""
        assert self.world is not None and self.map is not None

        blueprint_library = self.world.get_blueprint_library()
        bp = blueprint_library.find(self.vehicle_bp_name)
        # 若找不到指定蓝图，可以退化到任意四轮车
        if bp is None:
            print(f"[WARN] 找不到蓝图 {self.vehicle_bp_name}，改用默认 vehicle.tesla.model3")
            bp = blueprint_library.filter("vehicle.*")[0]

        bp.set_attribute("role_name", "ego")

        spawn_points = self.map.get_spawn_points()
        random.shuffle(spawn_points)

        spawn_candidates: List[carla.Transform] = []
        if spawn_transform is not None:
            spawn_candidates.append(spawn_transform)
        spawn_candidates.extend(spawn_points)

        self.vehicle = None
        for spawn_point in spawn_candidates[:20]:
            self.vehicle = self.world.try_spawn_actor(bp, spawn_point)
            if self.vehicle is not None:
                break

        if self.vehicle is None:
            raise RuntimeError("无法成功生成车辆，请检查 CARLA 状态或蓝图配置。")

        # 确保车辆不在自动驾驶模式
        self.vehicle.set_autopilot(False)

        # 同步一次世界，确保车辆成功加入
        self.world.tick()

        # 初始化一次观战相机视角：跟随 ego 车辆
        self._update_spectator_follow()

    def _update_spectator_follow(self) -> None:
        """
        将观战相机设置为跟随当前车辆的“第三人称追尾视角”。

        说明：
            - 仅在本地启用渲染且有可见窗口时生效；
            - 如果使用 `-RenderOffScreen` 启动 CARLA，这个函数不会影响训练，
              但在你不加 `-RenderOffScreen` 时，可以直观看到车辆翻车/失控的过程。
        """
        if self.world is None or self.vehicle is None or self.no_rendering_mode:
            return
        try:
            spectator = self.world.get_spectator()
            vehicle_transform = self.vehicle.get_transform()
            forward_vec = vehicle_transform.get_forward_vector()
            # 相机放在车辆后方 10 米、上方 4 米附近
            cam_location = vehicle_transform.location - 10.0 * carla.Location(
                x=forward_vec.x, y=forward_vec.y, z=forward_vec.z
            )
            cam_location.z += 4.0
            cam_rotation = carla.Rotation(
                pitch=-10.0,
                yaw=vehicle_transform.rotation.yaw,
                roll=0.0,
            )
            spectator.set_transform(carla.Transform(cam_location, cam_rotation))
        except Exception:
            # 相机更新失败不应影响训练过程
            pass

    def _attach_sensors(self) -> None:
        """在车辆上挂载碰撞传感器和车道入侵传感器。"""
        assert self.world is not None
        assert self.vehicle is not None

        blueprint_library = self.world.get_blueprint_library()

        # 碰撞传感器
        collision_bp = blueprint_library.find("sensor.other.collision")
        collision_transform = carla.Transform(carla.Location(x=0.0, z=2.0))
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, collision_transform, attach_to=self.vehicle
        )

        with self._sensor_lock:
            self.collision_history = []
            self.offroad = False

        def _on_collision(event):
            with self._sensor_lock:
                self.collision_history.append(event.other_actor)

        self.collision_sensor.listen(_on_collision)

        # 车道入侵传感器（用于检测 Off-road）
        lane_bp = blueprint_library.find("sensor.other.lane_invasion")
        lane_transform = carla.Transform(carla.Location(x=0.0, z=2.0))
        self.lane_invasion_sensor = self.world.spawn_actor(
            lane_bp, lane_transform, attach_to=self.vehicle
        )

        def _on_lane_invasion(event):
            with self._sensor_lock:
                self.offroad = True

        self.lane_invasion_sensor.listen(_on_lane_invasion)

        self.world.tick()

    def _destroy_actors(self) -> None:
        """销毁车辆和所有传感器，防止 CARLA 内存 / Actor 泄漏。"""
        actors = []
        if self.collision_sensor is not None:
            actors.append(self.collision_sensor)
            self.collision_sensor = None
        if self.lane_invasion_sensor is not None:
            actors.append(self.lane_invasion_sensor)
            self.lane_invasion_sensor = None
        if self.vehicle is not None:
            actors.append(self.vehicle)
            self.vehicle = None

        if actors:
            try:
                for actor in actors:
                    actor.destroy()
            except Exception as e:
                print(f"[WARN] 销毁 Actor 时发生异常：{e}")

        # 最后 tick 一下世界，确保销毁生效
        if self.world is not None:
            self.world.tick()

    # ===============================
    #   Gym 接口：reset / step / close
    # ===============================

    def reset(self) -> np.ndarray:
        """
        重置环境：
          - 销毁旧的车辆和传感器
          - 重新生成车辆和传感器
          - 设置新的目标路点
        返回：
          - 初始观测 obs
        """
        # 新 episode 开始
        self._episode_index += 1
        self.episode_steps = 0
        self.last_dist_to_target_m = None

        # 确保旧演员被正确销毁
        self._destroy_actors()

        # 采样一个困难场景，并按手工 start 点生成车辆
        self.active_scenario = random.choice(self.scenario_pool)
        spawn_transform = self._build_spawn_transform_from_scenario(self.active_scenario)
        self._spawn_vehicle(spawn_transform=spawn_transform)
        self._attach_sensors()

        # 从手工 start/end 生成整条路线，不再使用“纯 next() 直行推进”
        assert self.map is not None and self.vehicle is not None

        end_coords = self.active_scenario.get("end")
        if not isinstance(end_coords, list):
            print(f"[WARN] 场景缺少 end 字段，重新采样：{self.active_scenario}")
            return self.reset()

        end_location = self._location_from_xyz(end_coords)
        self.route_waypoints = self._build_route_from_locations(
            self.vehicle.get_location(), end_location
        )
        if len(self.route_waypoints) < 2:
            print(f"[WARN] 路线生成失败，重新采样场景：{self.active_scenario.get('name', 'unknown')}")
            return self.reset()

        self.route_index = 1
        self.current_waypoint = self.route_waypoints[0]
        self.target_waypoint = self.route_waypoints[self.route_index]

        obs = self._get_observation()
        return obs

    def _get_observation(self) -> np.ndarray:
        """
        从 CARLA 取出当前状态，并转换为 **已归一化** 的 Gym 观测向量。

        归一化后的 obs 定义为：
            obs = [nx, ny, nyaw, nspeed]

        归一化规则：
            nx    = clip(delta_x_local / 50.0, -1.0, 1.0)
            ny    = clip(delta_y_local / 50.0, -1.0, 1.0)
            nyaw  = yaw_error / pi           ∈ [-1, 1]
            nspeed= clip(speed / 30.0, 0.0, 1.0)

        其中 delta_x_local, delta_y_local, yaw_error, speed 的物理含义见文件头部的 Phase 1 规范。
        """
        assert self.vehicle is not None
        assert self.target_waypoint is not None

        # 车辆与路点的位置差（先在世界坐标系计算，再投影到车辆局部坐标系）
        vehicle_transform: carla.Transform = self.vehicle.get_transform()
        vehicle_location: carla.Location = vehicle_transform.location
        vehicle_yaw = math.radians(vehicle_transform.rotation.yaw)

        target_transform: carla.Transform = self.target_waypoint.transform
        target_location: carla.Location = target_transform.location
        target_yaw = math.radians(target_transform.rotation.yaw)

        dx_world = target_location.x - vehicle_location.x  # 米
        dy_world = target_location.y - vehicle_location.y  # 米

        cos_y = math.cos(vehicle_yaw)
        sin_y = math.sin(vehicle_yaw)
        dx_local = dx_world * cos_y + dy_world * sin_y
        dy_local = -dx_world * sin_y + dy_world * cos_y

        # 航向误差：目标朝向 - 车辆朝向，归一化到 [-pi, pi]
        yaw_error = target_yaw - vehicle_yaw
        yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi

        # 当前速度（m/s）
        vel = self.vehicle.get_velocity()
        speed = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)

        # 归一化到 [-1, 1] 或 [0, 1]
        nx = float(np.clip(dx_local / 50.0, -1.0, 1.0))
        ny = float(np.clip(dy_local / 50.0, -1.0, 1.0))
        nyaw = float(yaw_error / math.pi)  # 理论上已在 [-1, 1]
        # 速度通常 0~30m/s，按 30 缩放并截断
        nspeed = float(np.clip(speed / 30.0, 0.0, 1.0))

        obs = np.array([nx, ny, nyaw, nspeed], dtype=np.float32)
        return obs

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        执行动作：
          - 将 [steer, throttle_brake] 转换为 CARLA 的 VehicleControl
          - 执行一步仿真（world.tick）
          - 计算新的观测、奖励和终止信号
        """
        self.episode_steps += 1
        assert self.vehicle is not None
        assert self.world is not None
        assert self.map is not None
        assert self.target_waypoint is not None

        if self.enable_debug_draw:
            # 可选调试开关：默认关闭，避免训练主循环额外开销
            debug = self.world.debug
            debug.draw_point(
                self.target_waypoint.transform.location,
                size=0.2,
                color=carla.Color(255, 0, 0),
                life_time=0.1,
            )

        # ========== 1. 解析动作 ==========
        steer = float(np.clip(action[0], -1.0, 1.0))
        tb = float(np.clip(action[1], -1.0, 1.0))

        if tb >= 0.0:
            throttle = tb
            brake = 0.0
        else:
            throttle = 0.0
            brake = -tb  # tb 为负，取反变正

        control = carla.VehicleControl()
        control.steer = steer
        control.throttle = float(np.clip(throttle, 0.0, 1.0))
        control.brake = float(np.clip(brake, 0.0, 1.0))
        control.hand_brake = False
        control.reverse = False

        self.vehicle.apply_control(control)

        # ========== 2. 进行一步仿真（同步 tick） ==========
        self.world.tick()

        # 更新观战相机，使其跟随车辆移动（仅在有可见窗口时有效）
        self._update_spectator_follow()

        # ========== 3. 计算到当前目标路点的距离（用于奖励和路点切换判定） ==========
        obs = self._get_observation()
        nx, ny, yaw_error_norm, speed_norm = obs

        # 注意：距离切换应使用米制距离，而不是归一化坐标
        vehicle_loc = self.vehicle.get_location()
        target_loc = self.target_waypoint.transform.location
        dist_to_wp = self._distance_location(vehicle_loc, target_loc)
        yaw_error = float(yaw_error_norm) * math.pi

        # 真实物理速度（m/s），用于激进型奖励中的目标速度项
        vel_vec = self.vehicle.get_velocity()
        real_speed = math.sqrt(
            vel_vec.x ** 2 + vel_vec.y ** 2 + vel_vec.z ** 2
        )

        # === G-G 日志数据：将世界坐标加速度投影到车辆局部坐标系 ===
        # CARLA 的 get_acceleration() 返回世界坐标；G-G 图需要车体坐标：
        #   ax_local: 纵向（车头方向）
        #   ay_local: 横向（车身右侧方向）
        acc_vec = self.vehicle.get_acceleration()
        transform = self.vehicle.get_transform()
        forward_vec = transform.get_forward_vector()
        right_vec = transform.get_right_vector()

        ax_local = (
            acc_vec.x * forward_vec.x
            + acc_vec.y * forward_vec.y
            + acc_vec.z * forward_vec.z
        )
        ay_local = (
            acc_vec.x * right_vec.x
            + acc_vec.y * right_vec.y
            + acc_vec.z * right_vec.z
        )

        # 每一步追加记录 (episode, step, ax, ay, speed)
        with open(self._gg_log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [self._episode_index, self.episode_steps, ax_local, ay_local, real_speed]
            )

        # ========== 4. 激进型奖励函数 (Aggressive Reward Shaping) ==========
        reward = 0.0
        info: Dict[str, Any] = {
            "scenario": self.active_scenario.get("name", "unknown"),
            "route_index": self.route_index,
            "route_length": len(self.route_waypoints),
        }

        # 1. 路径收敛奖励
        # [Transition-Baseline Rule]
        # 势能差值项跨时间步缓存的是“当前目标路点”的距离基准。
        # 只要 target_waypoint 发生切换，就必须立刻清空该基准，
        # 否则下一步会把“新目标天然更远”误判为突然倒退。
        if self.last_dist_to_target_m is not None:
            reward += 0.40 * (self.last_dist_to_target_m - dist_to_wp)
        self.last_dist_to_target_m = dist_to_wp

        # 2. 航向惩罚（保持不变，防止原地打转）
        reward += -0.5 * abs(yaw_error)

        # 3. 速度压迫项
        # [Speed-Floor Rule]
        # `target_speed` 是最小探索压迫线，不是最优速度或巡航目标。
        target_speed = float(self.active_scenario.get("target_speed", 9.0))
        speed_reward = self._speed_floor_reward(real_speed, target_speed)
        reward += speed_reward

        # 4. 存活时间惩罚：每一步都在扣分，逼迫尽快吃掉路点
        reward += -0.1

        info["target_speed"] = target_speed
        info["real_speed"] = real_speed
        info["speed_reward"] = speed_reward

        done = False

        # 如果距离目标路点足够近，则切换到下一个路点
        if dist_to_wp < self.distance_threshold:
            if self.route_index + 1 < len(self.route_waypoints):
                self.current_waypoint = self.target_waypoint
                self.route_index += 1
                self.target_waypoint = self.route_waypoints[self.route_index]
                reward += 10.0
                # [Transition-Baseline Rule]
                # 路点切换后先重算观测，再清空旧目标的势能基准。
                obs = self._get_observation()
                self.last_dist_to_target_m = None
            else:
                reward += 20.0
                done = True
                info["reason"] = "route_end"

        # ========== 5. 碰撞和 Off-road 终止条件 ==========
        nearest_wp = self.map.get_waypoint(
            self.vehicle.get_location(),
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        lateral_dist = self._lateral_distance_to_waypoint(
            self.vehicle.get_location(), nearest_wp
        )

        # 在锁保护下读取传感器回调写入的状态
        with self._sensor_lock:
            collision_happened = len(self.collision_history) > 0
            offroad_flag = self.offroad

        offroad_now = abs(lateral_dist) > 4.0 or offroad_flag

        if collision_happened:
            reward -= 100.0
            done = True
            info["reason"] = "collision"

        if offroad_now and not done:
            reward -= 100.0
            done = True
            info["reason"] = "offroad"

        # ========== 6. 限制最大步数 ==========
        if self.episode_steps >= self.max_episode_steps and not done:
            done = True
            info["reason"] = "max_steps_reached"

        info["route_progress"] = self.route_index / max(1, len(self.route_waypoints) - 1)

        return obs, float(reward), done, info

    @staticmethod
    def _lateral_distance_to_waypoint(
        location: carla.Location, waypoint: carla.Waypoint
    ) -> float:
        """
        计算当前位置相对路点朝向的横向偏移（正负号表示左右）。
        用于判断车辆是否严重偏离车道中心。
        """
        wp_loc = waypoint.transform.location
        wp_forward = waypoint.transform.get_forward_vector()

        # 向量：路点 -> 车辆
        v = np.array(
            [location.x - wp_loc.x, location.y - wp_loc.y], dtype=np.float32
        )
        forward = np.array([wp_forward.x, wp_forward.y], dtype=np.float32)

        # 构造垂直向量（左侧法向）
        left = np.array([-forward[1], forward[0]], dtype=np.float32)
        left_norm = left / (np.linalg.norm(left) + 1e-6)

        # 横向距离 = 在 left 方向上的投影
        lateral = float(np.dot(v, left_norm))
        return lateral

    def close(self) -> None:
        """环境关闭时，销毁所有 Actor，并恢复世界设置。"""
        self._destroy_actors()
        self._restore_world_settings()
        super().close()

# ===============================
# 2. 训练函数与 Critic 权重保存
# ===============================

def train_carlacola_waypoint_ppo(
    scenario_file: Optional[str] = None,
    target_timesteps: int = 1_000_000,
    num_gpus: int = 1,
    checkpoint_interval_iters: int = 50,
    carla_timeout_s: float = 60.0,
    no_rendering_mode: bool = True,
    enable_debug_draw: bool = False,
    restore_checkpoint: Optional[str] = None,
):
    """
    使用 Ray RLlib (TensorFlow 后端) 的 PPO 训练 Carlacola 在 Town03 中进行路点跟随，
    并在训练结束后保存完整的 RLlib checkpoint（其中同时包含 Actor 和 Critic）。

    该 checkpoint 的主要用途是给 Phase 2 的 `critic_export.py` 提供上游输入，
    由后者导出纯 NumPy critic 权重，供 Phase 3 在 TensorFlow 环境中直接调用。
    """

    # === 注册单车 Gym 环境到 RLlib ===
    env_name = "CarlaWaypointFollowEnv-v0"

    def env_creator(env_config):
        env_config = env_config or {}
        return CarlaWaypointFollowEnv(
            host="localhost",
            port=2000,
            town="Town03",
            vehicle_bp_name="vehicle.carlamotors.carlacola",
            dt=0.05,
            max_episode_steps=1000,
            waypoint_separation=10.0,
            distance_threshold=4.0,
            scenario_file=env_config.get("scenario_file", scenario_file),
            route_goal_tolerance=float(env_config.get("route_goal_tolerance", 3.0)),
            route_max_points=int(env_config.get("route_max_points", 250)),
            carla_timeout_s=float(env_config.get("carla_timeout_s", carla_timeout_s)),
            no_rendering_mode=bool(env_config.get("no_rendering_mode", no_rendering_mode)),
            enable_debug_draw=bool(env_config.get("enable_debug_draw", enable_debug_draw)),
        )

    register_env(env_name, lambda config: env_creator(config))

    # === 初始化 Ray（复用 macad-gym 栈，使用 TF 后端） ===
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    # === 配置 RLlib PPOTrainer ===
    # 注意：当前 macad-gym 绑定的 RLlib 版本不支持 "framework"、"tf_session_args" 等新字段，
    # 因此这里只使用老版本兼容的配置键。
    config = ppo.DEFAULT_CONFIG.copy()
    config.update(
        {
            "env": env_name,
            "num_workers": 1,
            # 在具备 GPU 的环境中可以设为 1；如需仅 CPU，可改为 0
            "num_gpus": 1,
            "env_config": {
                "scenario_file": scenario_file,
                "route_goal_tolerance": 3.0,
                "route_max_points": 250,
                "carla_timeout_s": carla_timeout_s,
                "no_rendering_mode": no_rendering_mode,
                "enable_debug_draw": enable_debug_draw,
            },
            "model": {
                # 使用默认 MLP 结构即可；观测已在 Env 内完成归一化
            },
            "observation_filter": "NoFilter",
            "log_level": "INFO",
            # 连续动作空间下的合理初始熵正则化系数
            "entropy_coeff": 0.1,
            # 熵退火调度表：从充分探索到绝对收敛
            "entropy_coeff_schedule": [
                [0, 0.1],
                [250000, 0.05],
                [500000, 0.01],
                [800000, 0.0],
            ],
        }
    )

    trainer = ppo.PPOTrainer(config=config, env=env_name)

    # === 训练循环 ===
    timesteps = 0
    iteration = 0
    if restore_checkpoint:
        restore_checkpoint = os.path.abspath(restore_checkpoint)
        print(f"[INFO] 从 checkpoint 恢复训练：{restore_checkpoint}")
        trainer.restore(restore_checkpoint)

        checkpoint_dirname = os.path.basename(os.path.dirname(restore_checkpoint))
        if checkpoint_dirname.startswith("checkpoint_"):
            try:
                iteration = int(checkpoint_dirname.split("_")[-1])
            except ValueError:
                iteration = 0

        checkpoint_basename = os.path.basename(restore_checkpoint)
        if checkpoint_basename.startswith("checkpoint-"):
            try:
                timesteps = int(checkpoint_basename.split("-")[-1]) * 4000
            except ValueError:
                timesteps = 0

        print(
            f"[INFO] 恢复后继续训练：start_iteration={iteration}, "
            f"start_timesteps={timesteps}"
        )
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = os.path.abspath(f"./carlacola_critic_tf_local_{timestamp}")
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"[INFO] 开始训练，总步数目标：{target_timesteps}")
    while timesteps < target_timesteps:
        result = trainer.train()
        iteration += 1
        timesteps = result.get("timesteps_total", 0)
        episode_reward_mean = result.get("episode_reward_mean", float("nan"))
        print(
            f"[INFO] iter={iteration}, timesteps_total={timesteps}, "
            f"episode_reward_mean={episode_reward_mean}"
        )
        if checkpoint_interval_iters > 0 and iteration % checkpoint_interval_iters == 0:
            checkpoint_path = trainer.save(checkpoint_dir)
            print(
                f"[INFO] 周期保存 checkpoint：iter={iteration}, "
                f"path={checkpoint_path}"
            )

    print("[INFO] 训练完成。")

    # === 保存 RLlib Checkpoint（包含 Actor + Critic） ===
    checkpoint_path = trainer.save(checkpoint_dir)
    print(f"[INFO] RLlib Checkpoint 已保存到：{checkpoint_path}")

    # 后续请使用 critic_export.py 从该 checkpoint 导出纯 NumPy critic，
    # Phase 3 不再直接 restore RLlib checkpoint 来做安全评分。


# ===============================
# 3. 脚本入口
# ===============================
if __name__ == "__main__":
    """
    运行本脚本前，请先启动 CARLA 服务器，例如：
        ./CarlaUE4.sh -carla-server -quality-level=Low -RenderOffScreen -world-port=2000
    然后执行：
        python train_carlacola_waypoint_ppo.py
    """
    parser = argparse.ArgumentParser(description="CarlaCola waypoint PPO pretrain with hard scenarios")
    parser.add_argument(
        "--scenario-file",
        type=str,
        default=None,
        help="手工场景 JSON 文件路径（默认自动读取同目录 carlacola_hard_scenarios.json）",
    )
    parser.add_argument(
        "--target-timesteps",
        type=int,
        default=1_000_000,
        help="总训练步数",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="RLlib num_gpus",
    )
    parser.add_argument(
        "--checkpoint-interval-iters",
        type=int,
        default=50,
        help="每隔多少个 train iteration 保存一次 checkpoint（<=0 表示关闭周期保存）",
    )
    parser.add_argument(
        "--carla-timeout-s",
        type=float,
        default=60.0,
        help="CARLA 客户端超时秒数（默认 60）",
    )
    parser.add_argument(
        "--enable-rendering",
        action="store_true",
        help="启用渲染（默认关闭，最小稳定方案推荐无渲染）",
    )
    parser.add_argument(
        "--enable-debug-draw",
        action="store_true",
        help="启用 debug.draw_point（默认关闭）",
    )
    parser.add_argument(
        "--restore-checkpoint",
        type=str,
        default=None,
        help="从指定 RLlib checkpoint 恢复继续训练，例如 checkpoint_250/checkpoint-250",
    )
    args = parser.parse_args()

    start = time.time()
    try:
        train_carlacola_waypoint_ppo(
            scenario_file=args.scenario_file,
            target_timesteps=args.target_timesteps,
            num_gpus=args.num_gpus,
            checkpoint_interval_iters=args.checkpoint_interval_iters,
            carla_timeout_s=args.carla_timeout_s,
            no_rendering_mode=not args.enable_rendering,
            enable_debug_draw=args.enable_debug_draw,
            restore_checkpoint=args.restore_checkpoint,
        )
    except KeyboardInterrupt:
        print("[INFO] 捕获到 Ctrl+C，中断训练。")
    finally:
        end = time.time()
        print(f"[INFO] 总耗时：{end - start:.1f} 秒")
