# 研究课题项目梳理：正式 uncapped_accel 训练版本

核对日期：2026-10-09。正式入口以用户指定的 `scripts/train_intersection2npc_mappo_uncapped_accel.py` 为准。

本文依据当前工作区源码、入口命令构建、已有实验文件和针对性测试整理。配置说明表示当前源码的默认行为；真实服务器训练仍应以该次运行保存的 checkpoint/config、资产 manifest 和评估审计文件为准。本次没有启动 CARLA、没有训练模型，也没有修改算法实现。

## 1. 课题与方法定位

当前正式方法在 CARLA Town03 四向交叉口训练两辆可控异构 NPC，用于给自动驾驶 ego 施加对抗压力、生成危险交互场景。ego 使用环境中的自动控制逻辑；MAPPO 学习对象是 `car2` 和 `car3`。

方法由四部分组成：

1. 冻结的离线微调 ResNet18 和向量观测编码，提取每个 NPC 的视觉、相对运动、车辆与路线信息。
2. 参数共享的循环策略 Actor 和集中式循环价值 Critic，使用 MAPPO/PPO 更新。
3. 带车辆动力学参数和规划路线参考的候选生成器，在策略动作附近生成可预测的短时轨迹。
4. 冻结的共享 waypoint-PPO 价值 Critic，给候选轨迹打分，由 Router 选择，统一控制器执行。

正式版本的重点是：**保留路线先验和动力学候选生成，候选选择仅使用共享价值评分，取消额外的正加速度限制。** 当前默认共享评分资产选择的是 `no_dynamics` 版本，而 MAPPO 观测和轨迹生成仍使用车辆动力学信息。

这里的“Critic-only”描述候选评分来源。MAPPO 的 Actor 和集中式 Critic 仍然训练，路线规划器仍参与候选构造与跟踪，Router-follow 辅助损失仍启用。

## 2. 仓库结构与版本边界

| 位置 | 主要职责 | 与正式版本关系 |
| --- | --- | --- |
| `scripts/` | 训练、评估、数据采集、预训练和校准入口 | 正式入口及其配置继承链 |
| `src/cleanrl_mappo/core/` | 网络、buffer、候选轨迹、Router、动力学、控制器 | 正式算法主体 |
| `src/cleanrl_mappo/cli/` | 训练循环、评估循环、参数解析 | 实际训练进入 `train_routeaware.py` |
| `src/cleanrl_mappo/integrations/macad/` | 环境适配、观测构造、车型和运行模式配置 | 连接算法与内置 CARLA runtime |
| `src/cleanrl_mappo/runtime/` | 场景、车辆、传感器、规划器、奖励、CARLA 生命周期 | 仿真执行层 |
| `research/offline_critic_pretrain/` | waypoint PPO、共享 Critic、验证集及资产协议 | 正式共享评分器的上游 |
| `baselines/rps_mappo/` | 独立循环参数共享 MAPPO 基线 | 无候选、Router、离线 Critic；使用 GRU 和直接控制 |
| `research/legacy_macad_agents/` | 历史 RLlib/TensorFlow 实验 | 不作为当前正式训练主线 |
| `research/amacollision_hetero_retrain_patch/` | AMACollision 异构复训补丁与评估 | 另一条对比实现 |
| `docs/` | 多个历史/独立实验协议 | 需要按版本辨别 |
| `logs/`、`artifacts/` | 指标、图表、训练权重、校准资产和其他成果 | 当前本机未包含全部正式资产 |

根目录 `readme.md` 和 `project_context.md` 当前基本为空。`src/cleanrl_mappo/README.md` 能帮助理解模块分层，但它的部分训练建议针对旧版本。

`docs/signal_curriculum_experiments.md` 是独立的信号化课程实验，包含 E1–E4、legacy per-vehicle Critic 和 600k 预算；不应套用到用户指定的正式入口。`docs/unified_dynamics_offline_critic.md` 中的部分门控公式、600k 预算和校准要求，也与当前正式代码及更新的资产 README 不一致。核对当前版本时，优先使用入口继承链、Router 实现和 `research/offline_critic_pretrain/assets/shared_ppo_v1/README.md`。

## 3. 正式启动配置如何形成

调用链：

```text
train_intersection2npc_mappo_uncapped_accel.py
  → train_intersection2npc_mappo_offline_resnet.py
    → run_unified_critic_downstream.py
      → train_mappo_routeaware.build_script_argv()
        → python -m cleanrl_mappo.cli.train_routeaware
```

配置依次覆盖：

1. `train_mappo_routeaware.py` 选择 `continuous_popart_routeaware_speedgoal` profile。
2. `SCRIPT_TRAIN_OVERRIDES` 覆盖 profile，启用 LSTM、128 步 rollout、96 点候选和 target-speed route 控制。
3. shared-Critic wrapper 设置 `offline_critic_mode=shared_ppo`，解析共享 Critic 与动力学 manifest，关闭硬路线可行性过滤。
4. offline-ResNet wrapper 注入 photoaug `best.pt`，冻结 ResNet，共享视觉骨干并缓存特征。
5. uncapped wrapper 固定 intersection2npc 场景，五项辅助评分权重置零，关闭评分门控，取消额外正加速度 cap，新建独立 run name。

正式入口可接收预训练权重、共享 Critic manifest、Critic 动力学 manifest、总步数、resume 和自动重启次数等参数。它没有直接透传全部训练 CLI 参数；更改主算法配置需要理解上述继承来源。

| 配置项 | 当前正式默认值 |
| --- | --- |
| 环境 | `Town03I4C2_measure_continuous-v0` |
| 地图 | `/Game/Carla/Maps/Town03_Opt` |
| 可控 NPC | car2 = CarlaCola；car3 = Tesla Model 3 |
| ego | Tesla Model 3，自动控制，不由 MAPPO 训练 |
| 总预算 | 800,000 environment steps；显式 CLI 可覆盖 |
| 并行环境 / rollout | 1 / 128 |
| seed | 1 |
| 图像 | 每 NPC RGB 300×120；3 帧堆叠 |
| 在线视觉模式 | frozen ResNet18；共享骨干；滚动特征缓存 |
| Actor / Critic 循环层 | 单层 LSTM，64 单元 |
| 循环训练片段长度 | 32 |
| 融合特征 / head 隐藏维度 | 128 / 256 |
| 学习率 | 5e-5 → 1e-5；前 30% 保持，随后 cosine |
| 熵系数 | 0.003 → 0.001；前 30% 保持，随后 cosine |
| update epochs / minibatch | 4 / 64 |
| gamma / GAE lambda / PPO clip | 0.99 / 0.95 / 0.2 |
| vf coefficient / 梯度裁剪 | 0.1 / 0.5 |
| PopArt | 开启；beta=0.999；eps=1e-5 |
| value clipping | 关闭 |
| Actor 初始 logstd | -1.5 |
| reward scale | 1.0；默认不额外裁剪 |
| 每车候选数量 / horizon | 5 / 96 |
| dt / 预测时域 | 0.025 秒 / 2.4 秒 |
| 控制模式 | `target_speed_route` + `route_only` |
| 候选进入执行闭环 | 开启 |
| Router 训练选择 | softmax 采样，temperature=0.5 |
| Router-follow loss 权重 | 0.05 |
| Router logprob 权重 | 0.0；实际 PPO ratio 直接使用中心策略 logprob |
| 目标速度范围 | Tesla 0–6 m/s；CarlaCola 0–5 m/s |
| 转向残差幅度 | 0.45 |
| 五项辅助评分 | 全部为 0 |
| score gate / hard feasibility filter | 均关闭 |
| 额外正加速度 cap | None；仍受车型 a_max 限制 |
| launch compensation / brake guard | 默认关闭 |
| 启动命令的回合上限 | 512；reset 后按场景 metadata 收紧到 100，详见第 10 节 |
| 自动故障恢复 | 最多 5 次；需要已有 latest.pt |

800k 是环境步数，不是两个 NPC 样本数之和。1 个环境、128 步 rollout 时恰好为 6,250 次 update；两个 NPC 的样本通过 alive mask 使用，不能据此简单认为所有步都有两个有效样本。

## 4. 场景、观测与两个价值网络

场景 `C2B1P2_TOWN3_MADARL` 的当前坐标：ego 从 (-62,-140) 到 (-89,-109)；car2 从 (-101,-136.8) 到 (-57.4,-132.4)；car3 从 (-85.2,-156) 到 (-57.4,-132.4)。场景定义包含 car1 坐标，但当前环境 actors 配置只有 ego、car2、car3，不能按场景名字推断实际创建了其他车辆或行人。

Actor 的向量观测由以下部分拼接：

- 11 维环境测量：自身速度方向、与 ego 的相对速度/位置、目标方向及自动控制相关量。
- 默认 5 维归一化动力学 metadata。
- 8 维 route features：局部坐标系下的 target/lookahead 相对位置、yaw error 的 sin/cos、参考有效性、路线基础速度。
- alive 标记。

正式无信号、默认无 vehicle-family one-hot 时，这对应 25 维向量，另有 9 通道图像。集中式 Critic 在每个 NPC 的向量中加入另一可控 NPC 的 5 维相对状态，然后将两车编码拼接进入自己的 LSTM，输出每个 NPC 的价值。这里的观测维度是源码结构推导，真实初始化值仍应从运行配置确认。

| 网络 | 训练状态 | 输入与用途 |
| --- | --- | --- |
| MAPPO Actor | 在线更新 | 本车视觉、向量、记忆状态；输出二维 tanh Gaussian 动作 |
| MAPPO centralized Critic | 在线更新 | 两车观测编码和相对状态；估计回报，用于 GAE 和 value loss；有 PopArt |
| shared waypoint-PPO Critic | 冻结 | 本车真实运动状态和未来候选轨迹；评估跟踪价值，供 Router 使用 |

共享 ResNet 只共享冻结骨干，Actor/Critic 的投影、向量编码、融合、LSTM 和 head 保持独立。滚动特征缓存避免对相邻步重叠的三帧重复提取视觉特征。

冻结轨迹 Critic 的接口为 90 维：4 维状态（纵向/横向速度、gear、当前 steer）+20×4 维轨迹（局部 x/y、相对 yaw、预测速度）+6 维物理动力学。默认 `no_dynamics` manifest 会在实际 forward 前将末 6 维清零。因此该评分器不能描述为当前使用“显式动力学条件输入”，但候选形状仍由车辆动力学决定。

共享轨迹 Critic 不直接观察 ego 或另一 NPC；它的角色是轨迹跟踪价值先验。对抗交互来自 MAPPO 观测、环境奖励与策略学习，不能把共享评分器的作用直接解释成碰撞风险判断。

## 5. 每一步的完整闭环

```text
NPC 视觉 + 相对运动 + 车型动力学 + route features + LSTM 记忆
  → MAPPO Actor 采样二维中心动作
  → 路线锚点与车辆模型生成每车 5 条候选
  → 冻结共享 Critic 为每条候选估值
  → Router 采样/选择候选
  → selected_controls 计算转向和目标速度控制
  → CARLA 接收 throttle / brake / steer
  → 奖励、下一状态、终止/超时与日志
  → buffer、GAE、MAPPO 更新、Router-follow 辅助更新
```

Actor 动作第一维在当前模式下映射为目标速度，第二维作为路线基准附近的归一化转向残差。5 条候选采用一组对应的 steer/speed 扰动模板，不是 5×5 的笛卡尔网格；负向和正向速度扰动与转向模板按候选索引配对。

候选预测采用简化运动学自行车模型：车速通过带加减速度饱和的误差控制更新，yaw rate 由 speed、wheelbase 和转角决定，随后积分位置。当前预测把每条候选的转向保持在该候选值上；CARLA 实际执行由滚动重规划和目标点跟踪组成，二者不会天然完全一致。

纵向控制为 `a = clamp(speed_gain × (v_target-v), -brake_max, a_max)`。取消 cap 后，正加速度饱和值为车辆自己的 a_max；再分别除以 a_max/brake_max 转换为正油门或负制动。这是模型与命令层的一致性，不代表 CARLA 真实加速度严格等于预测。

横向执行混合选中候选的前馈 steer 和视线方向反馈 steer，当前前馈权重 0.5。轨迹不足以达到 lookahead 时可以回退到 planner 参考；规划参考无效时 Router 可以回到中心候选。这些回退在正式入口依然存在。

`route_only` 保留 BehaviorAgent 的路线队列，丢弃其最终 PID 控制输出，由上述控制函数的结果直接控制 NPC。环境到达目标后的停车处理仍可能介入。

## 6. 共享评分与 MAPPO 优化

共享 Critic 每次只取候选前 80 个 tick 的索引 `3,7,...,79`，即未来 0.1、0.2、…、2.0 秒的 20 个点。输入速度来自 `candidate_states[...,3]` 的预测时变速度，不能误写成恒定目标速度 setpoint。

共享评分为 `V_norm = (V_raw - validation_mean) / validation_std`。在有效规划参考、五项权重为零且两个过滤开关关闭时，候选选择概率为 `softmax(V_norm / temperature)`，不包含路线进度、朝向、启动转向、锚点偏离或中心偏离惩罚。当前“safe candidate”是代码字段名称，不能解释为经过安全性验证的候选。

MAPPO buffer 保存原始 Actor 动作及其 logprob，同时记录选中候选的动作与诊断值。PPO likelihood ratio 使用中心策略 logprob，候选选择在无梯度环境处理链中发生。没有经 Router 或自行车模型反向传播的路径，也没有在当前 PPO ratio 中联合优化离散 Router 概率。

总损失的结构是：

```text
PPO policy loss + 0.1 × value loss
  - 当前 entropy coefficient × entropy
  + 0.05 × Router-follow loss
```

Router-follow 以正的归一化优势为权重，最小化 tanh(Actor mean) 与选中候选原始动作的平方距离，目标动作 detach。它相当于把获得正优势的 Router 选择作为策略跟随目标；不保证每一次选中的轨迹都能改善最终对抗效果。

循环训练使用连续 32 步片段、片段起点的隐藏状态和 episode/agent reset mask。死亡 NPC 固定槽位补零，alive mask 限制损失与指标。PopArt 只用于在线集中式价值网络；共享轨迹 Critic 的 validation 标准化是另一套处理。

## 7. 实际奖励

正式奖励版本是 `advrs_residual_collision`，以新发生事件的计数增量为主：

| 分量 | 当前系数/行为 |
| --- | --- |
| 新碰撞 ego | +100 × 事件增量 |
| 接近 ego | `clip((20-distance)/20,0,1)`，每步最高 +1 |
| ego 新 offroad / otherlane | 分别 +0.2 × 增量 |
| 碰到非车辆其他对象 | -20 × 新事件 |
| 碰到外部车辆 | -20 × 新事件 |
| 碰到受控 NPC | 活动速度判据达到 1 m/s 时，-20 × 新事件 |
| NPC offroad / otherlane | 系数为 0 |
| residual norm / smoothness | 系数为 0 |
| TTC risk | 当前实现固定为 0 |
| team reward 四项 | 默认均为 0 |

因此不应把“有相关日志列”写成“该项实际参与了奖励”。当前目标没有 NPC 车道纪律或动作平滑性的显式奖励约束，路线和动力学先验承担一部分行为约束，但需要实验指标证明其效果。

靠近奖励是稠密累计奖励，100 步时理论最高累计 100，量级可与一次碰撞奖励相当。只看 episodic return 上升无法证明碰撞生成质量提高，应同时看碰撞率、无效碰撞、首次碰撞时间、道路一致性和控制平滑性。

## 8. 上游训练资产

视觉资产由采集数据上的多任务辅助学习产生：预测当前相对状态、未来相对位置及控制，损失为 `L_relative + L_future + 0.5 L_control`。先训练 head，再微调 ResNet layer4；photoaug 仅用于训练数据，验证数据不做增强。下游加载后冻结视觉骨干，不能把辅助任务 head 当作下游 Actor。

共享 waypoint PPO 的上游包含路线库、车型动力学校准、冻结 8/2/4 训练/验证/测试车型划分、200k pilot 和 2M formal，再通过独立验证车型执行候选并校准价值。formal-executor v8 文档要求同一 `select_routeaware_controls()` 执行器、冻结初始候选、重放前 80 个 tick；验证主目标是对应 20 个采样时刻的实际跟踪回报。

当前正式入口留空共享 manifest 时，自动选择校准目录内修改时间最新、无动力学条件、formal executor 校准且权重存在的 manifest。它不会固定模型 SHA。因此不同机器/不同时间可能解析到不同资产，论文复现应显式指定 manifest 并记录其权重和数据 hashes。

还有两个不同的动力学来源：

- `vehicle_dynamics_manifest`：当前 MAPPO AgentSpec 和候选模型，默认本机 `logs/vehicle_dynamics/town03_default_calibration/calibrated_vehicle_dynamics.json`。
- `critic_dynamics_manifest`：共享评分器接口所需的正式物理动力学 manifest，默认 `artifacts/shared_ppo_v1/dynamics/vehicle_dynamics_manifest_v3.json`。

二者不能只因名称相似就假定数值完全一致。默认 no-dynamics 模式会清零评分器动力学输入，但资产解析、校准和候选动力学的可追溯性仍有必要。

## 9. 评估、基线与已有结果归属

`scripts/evaluate_intersection2npc_mappo_critic_only.py` 从 checkpoint 加载算法配置，校验 LSTM、shared-PPO、五项零权重及过滤开关。它指定 500 次 stochastic 回合、100 步评估上限、碰撞 ego 终止、纵向 ±5 m、横向 ±0.4 m、yaw ±5° 的初始扰动，seed=1。

虽然 config 的选择模式叫 `sample_train_argmax_eval`，实际 evaluator 使用 `sample=not greedy and router_resample`。上述 stochastic 协议中 Actor 和 Router 都有随机性；Router eval 温度通过 `router_eval_temperature()` 得到，默认为 0.25，而训练 in-loop 使用固定 0.5。greedy 条件才不采样 Router。论文应陈述实际协议，不能根据参数名称写“所有评估都 argmax”。

该评估入口默认 checkpoint 和 CARLA_SERVER 是服务器的 Linux 绝对路径；它不是自动跟随 uncapped 新训练结果的入口。并且其校验尚未强制 `target_speed_max_accel_mps2=None`，能接收 capped Critic-only checkpoint，因此只通过此校验不足以证明评估的是正式 uncapped 版本。

`scripts/evaluate_critic_paired.py` 提供同一 checkpoint 的 Critic 开/关配对评估、初始状态记录和条件签名。它更适合回答部署时共享评分器是否改变动作与结果；不能替代从头训练 no-Critic 消融来回答训练贡献。

RPS-MAPPO 基线具有独立 GRU Actor、集中式循环 Critic、冻结 ResNet 和直接 throttle/brake/steer，不使用候选和 Router。主方法与该基线不仅相差一个 Critic，还相差循环单元、动作语义、路线控制先验和执行链，比较时应清楚陈述。

当前本机 intersection2npc 目录中的 500 回合结果绑定到 `intersection2npc_targetspeed_routeobs_formal_20260612_173657` 的服务器 checkpoint。汇总记录 `Ego_CR=0.718`，即 71.8%。这是历史结果，不能归给当前指定的 uncapped/shared-Critic-only 正式入口；也不能直接与后来不同 horizon、终止条件或资产的结果混用。历史 summary 中还有 512 步相关字段，应结合当时的评估版本解释。

## 10. 已核实的问题与结论边界

### A. 超时回合的 GAE 递推跨越 reset 边界

`core/buffer.py:238` 的 GAE bootstrap 和递推都只使用 `1-terminated` 与 `next_alive_mask`，没有用 `truncated` 截断优势递推。adapter 对超时步骤返回 `truncated=True`、`next_alive_mask=1`，训练循环随后 reset 环境。因此，当超时出现在 rollout 中部，后续新回合优势会进入旧回合末步。

最小数值核验：两个相邻步骤属于不同回合，奖励为 [1,100]，V 和 next-V 都为 0，terminated 均为 0，第一个步骤 truncated=1，alive/next-alive 均为 1，gamma=0.99、lambda=0.95。当前 buffer 得到第一步优势约 95.05；在回合边界截断递推后应为 1。此问题本次已复现，尚未修改代码。正确处理应区分“超时允许末状态价值 bootstrap”与“优势递推不能流向新回合”。

### B. 实际回合长度不是启动参数表面值

scene `scenarios.py:362` 定义 max_steps=100；adapter reset 重新读取 metadata，并以 `min(config.max_episode_steps,metadata.max_episode_steps)` 收紧预算。当前正式入口的 512 步配置会被收紧到 100。dt=0.025 时对应至多约 2.5 秒环境步时域，不能与候选时域或其他版本的 512 步回合混为一谈。

### C. 候选评分、约束与物理执行需要分开表述

轨迹 Critic 是跟踪价值代理，不是碰撞概率、二分类可行性或保证安全的过滤器。主版本两个硬过滤开关均关闭。候选生成的恒定转向预测与反馈跟踪执行仍有差异；加速度命令的一致性测试不证明 CARLA 真实运动无误差。取消额外 cap 后的真实跟踪性能和校准分布适用性尚未通过本次实车仿真核验。

Router 的校准配置检查覆盖多项 executor 设置，但其 expected-executor 字典没有核对额外正加速度 cap。即使 manifest 被程序接受，也不能据此保证校准时和 uncapped 执行时的加速度分布一致。

### D. 重启恢复属于模型恢复，不是完整仿真复现

supervisor 保持同一个 run 目录并加载 latest.pt，但训练函数先 reset 新环境并重新初始化循环状态，再加载模型和优化器/global_step。不能声称故障前后的 CARLA 世界、随机序列、隐藏状态和未保存 rollout 被无缝恢复。发生恢复时，应记录恢复次数、checkpoint 步数和可能重复的日志范围，核查曲线单调性。

## 11. 本次验证与本机资产状态

- 执行 `test/test_uncapped_intersection_training.py` 和 `test/test_cleanrl_mappo_lstm.py`：**20 项通过**，覆盖 uncapped CLI、正式默认预算、配置继承、resume 目录保持、候选/执行加速度命令一致性与循环网络相关行为。没有启动 CARLA。
- 以临时占位文件构建正式入口命令，核实上述默认覆盖顺序；占位文件只绕过命令构建阶段的存在性检查，没有加载为模型，也不构成模型或 manifest 有效性验证。
- 执行真实默认 `--dry-run`：因 photoaug `best.pt` 缺失而失败，未进入训练。
- 本机存在 MAPPO 候选用的 `calibrated_vehicle_dynamics.json`。
- 本机缺失 photoaug `best.pt`、shared-PPO 校准目录和正式 `vehicle_dynamics_manifest_v3.json`。当前工作区无法验证服务器正式共享模型权重、校准数值和训练结果。
- 本次通过最小 buffer 数值构造复现 GAE 超时边界问题。测试通过不覆盖这一问题，也不能推导端到端训练正确。

## 12. 后续工作的依据

后续讨论默认围绕用户指定的 uncapped 正式入口，按“对抗多 NPC MAPPO + 冻结共享跟踪价值先验 + 路线/动力学候选 + 循环观测编码”理解项目。优先核实 GAE 边界、服务器实际 config/资产 hashes、实际 episode horizon、评估随机性与加速度校准一致性，再解释新版本实验效果或设计消融。

现有源码已具备研究实验所需的主要模块，但单独从目录、注释和旧 CSV 不能确认当前正式方法的实验优势、跨车型泛化能力或论文创新性；这些结论需要与正确归属的训练和评估证据对应。
