# 共享动力学条件 PPO 价值 Critic

本实验与旧信号化 E1–E4、旧 5 维 MAPPO 动力学输入及旧 Critic 权重隔离。旧
`legacy_per_vehicle`、9 维 `unified` 回报回归 Critic 和 `disabled` 仍可读取；二分类
`vehicle_specific_v3` / `unified_ensemble` 已从训练 CLI 与 Router 中移除。

## 数据协议

- 单车 Town03 空场，交通灯冻结为绿灯；不读取车道、offroad 或交通法规。
- 七类显式 waypoint 路线，每类 4/1/1 个训练/验证/测试模板，三档难度。
- 冻结 8/2/4 车型划分。每回合从训练车型均匀抽取一辆，回合内车型固定。
- 物理步长 0.025 秒，PPO 每 0.1 秒决策一次，动作保持四个 tick。
- 奖励仅为 `1.5 - 跟踪距离`；误差超过 1.5 m 终止；静态碰撞或侧翻奖励
  `-1.5` 并终止。

## 输入和网络

原始输入为 90 维：状态 4 维、未来 20×4 轨迹、动力学 6 维。状态包含真实
`current_steer`。Actor 与 Critic 各自拥有完全独立的三分支编码器，分支输出
32、128、32 维，拼接为 192 维后经过 `192→256→256` 主干。

MAPPO 在线候选仍为 96 点。Critic 只取前 80 点，并使用零基索引
`3,7,…,79`，对应未来 0.1–2.0 秒。在线输入由车辆真实状态和全局 candidate
waypoints 重新计算，不使用旧 `candidate_obs4`。

## 执行顺序

1. 校准至少 14 个 CARLA 蓝图的动力学，并冻结 8/2/4 车型划分：

   ```bash
   python -m research.offline_critic_pretrain.freeze_vehicle_split \
     --dynamics-manifest <vehicle_dynamics.json> --output <vehicle_split.json>
   ```

2. 准备完整 waypoint 场景库。正式训练前先运行固定 200k pilot：

   ```bash
   python -m research.offline_critic_pretrain.train_shared_waypoint_ppo \
     --scenario-bank <routes.json> \
     --vehicle-split-manifest <vehicle_split.json> \
     --vehicle-dynamics-manifest <vehicle_dynamics.json> \
     --output-dir <shared_ppo_pilot> --pilot --device cuda
   ```

3. Pilot 通过后把 `--pilot` 改为 `--total-timesteps 2000000`。脚本每 100k
   在两辆验证车型上评估，并保存 Actor、Critic、优化器和未校准 manifest。
   无动力学消融使用完全相同命令并增加 `--no-dynamics-conditioning`。

4. 用两辆验证车型和 BehaviorAgent 真实执行候选，CSV 至少包含
   `episode_id,blueprint,value,behavior_score,feasible`，再校准温度与门控：

   ```bash
   python -m research.offline_critic_pretrain.calibrate_shared_ppo_critic \
     --manifest <shared_ppo_manifest.json> \
     --validation-csv <behavior_validation.csv> \
     --output <shared_ppo_calibrated.json>
   ```

   校准不满足错误放行率 ≤5% 和可行覆盖率 ≥80% 时会直接失败。未校准 manifest
   也会被在线 Router 拒绝。

5. 下游运行使用 `scripts/run_unified_critic_downstream.py`，候选维持 96 点，
   MAPPO 预算 600k、seed=1。共享 Critic 在整个 MAPPO 训练期间冻结。

完整 MAPPO 前运行 `check_shared_ppo_acceptance.py`。它同时检查共享条件模型优于
无动力学模型、价值与真实回报正相关、镜像轨迹转向相反、当前转向一致性排序、
强/弱制动车型急停排序，以及 5%/80% 门控要求；任何一项失败都会终止。

## 2M curriculum

All eight training blueprints are active from step zero.  Vehicle selection
prioritizes the blueprint with the fewest accumulated PPO decision steps, so
different episode lengths cannot bias the shared update stream.

- L0 (0--400k): nominal=100%.
- L1 (400k--1.2M): linearly transition from 100/0/0 to
  nominal/challenging/boundary=30/50/20%.
- L2 (1.2M--2M): linearly transition to 20/40/40%.

Earlier tasks remain in every later stage to prevent forgetting.  Each
checkpoint manifest stores return, completion rate and decision-step counts by
vehicle, trajectory family, difficulty and curriculum stage.

## Router

Router 使用

`B/T_B + (V_norm - max(V_norm))/T_V`。

低于验证车型确定的 `V_min` 的候选被屏蔽；训练阶段 softmax 采样，评估阶段
argmax；全部屏蔽时回退到中心/规划参考候选。Critic 值不被解释成概率，论文中
应称为 “PPO-derived feasibility value proxy”。
