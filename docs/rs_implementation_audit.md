# RS 与 AMACollision 公开实现逐项核对

核对日期：2026-11-17。核对对象为本地当前 RS 三场景批量入口与当日直接下载的 AMACollision 官方 main 源文件。此记录是静态代码审计，不是 CARLA 实测结果，也不证明论文实际运行时使用了公开仓库的默认值。

## 来源与边界

- 官方仓库：https://github.com/alanshuo123/AMACollision
- 本次原始下载和逐文件 SHA256：`outputs/rs_implementation_audit/sources.json`。
- 原始文件快照：`outputs/rs_implementation_audit/official/`。
- AST 提取的生效配置、动作差异、BehaviorAgent 方法差异：`outputs/rs_implementation_audit/inspection.json`。
- 官方公开仓库的场景脚本既定义环境，也在 `__main__` 中包含 `env.action_space.sample()` 随机运行样例。它们不是一套一致的“论文 RS 正式运行入口”：环岛样例甚至将 Ego 设为随机控制，另一个 test_data/Intersection2NPC 样例将所有车辆设为自动控制。因此下文分别记录算法含义、公开样例实际行为及论文/公开默认值之间的差异，不把某个样例无条件视为论文实验原配置。
- 本地 `E:/AMACollision-main` 已有适配修改；正式比对使用此次从官方远端下载的快照，避免混入本地补丁。

## 逐项结果

| 项目 | 官方公开代码 | 我们当前实现 | 结论 |
| --- | --- | --- | --- |
| 随机决策 | 每次外层 step 前 `env.action_space.sample()`；九离散动作 | 每个外层 step、每辆受控 NPC 通过 `randrange(9)` 取动作 | 都是逐步、等概率离散抽样，不是连续随机控制 |
| 动作数/转向值 | 九种；转向 0、±0.2、±0.5、±0.75 | 相同 | 一致 |
| 动作油门 | 三个直行动作 0.5/0.75/0.25；六个转弯动作均 0.5 | 三个直行动作相同；转弯为 0.4/0.45/0.3 | 六个动作存在数值差异；我们的值对应官方被注释的旧表 |
| 动作变换 | 离散 ID 查表后按分量 clip；`squash_action_logits=False` | 已选好的二元动作直接传入连续接口，同样 clip、无 squash | 对给定同一动作，油门/刹车/转向映射等价；均无主动刹车模板 |
| 随机数机制 | Gym Discrete 内部 NumPy 随机数流 | Python Random，由 seed/episode/step/agent_id 构造独立种子 | 分布一致，具体随机序列和随机状态管理不同 |
| 随机动作更新时间 | 每个外层 `env.step` 采一次 | 相同 | 按外层步一致，不能因此推断按物理秒一致 |
| 仿真推进 | 遍历 action_dict，每辆 actor 的 `_step` 后推进一个 tick | 同样逐车推进；发生指定 Ego 碰撞可中途截断该轮 | 正常整轮结构相同，并非联合动作后只推进一帧 |
| 单 tick 时长 | 三个公开场景均 0.05 s | 三个现用场景均 0.025 s | 不同。三辆车完整外层步通常分别为 0.15 s、0.075 s；排除 reset 附加 tick 与提前终止 |
| actor 更新顺序 | 官方 conda 指定 Gym 0.12.1；Dict 将普通字典键排序，sample 返回该顺序。两 NPC 样例为 car2→car3→ego，环岛为 car1→car2→ego | adapter 按 actor 配置顺序组装；现用三个场景均 ego→NPC→NPC | 按官方声明依赖有顺序差异。逐车推进时这一差异会改变交互相位 |
| NPC 自动控制 | T 字与四岔样例的 NPC auto_control=False；环岛 NPC frame_skip=True | 三场景 NPC auto_control=False、route_follower_control=False、frame_skip=False | T 字/四岔全随机控制相符；环岛不同 |
| 环岛混合控制 | `num_steps % 10 < 5` 时使用随机动作，另五步使用 BehaviorAgent | 始终直接执行随机动作，直到该 NPC 被 adapter 标为结束 | 官方环岛样例不是纯随机执行，不能说只有油门不同 |
| NPC 目标速度跟踪 | T 字/四岔纯随机执行段不跟踪目标速度；环岛 BehaviorAgent 接管段有其内部速度控制 | 当前 RS 有效随机执行段不跟踪 NPC 目标速度 | 先前笼统称官方 RS NPC 全无速度控制不准确，应注明公开环岛样例的例外 |
| Ego 上限赋值 | 官方学习策略速度扫描入口每次 reset 后设置 `_behavior.max_speed=v*3.6`，v=[4,5,6,7,8] | 相同赋值、相同五档，每次 reset 后重新设置 | 上限设置机制一致；这份官方速度扫描入口不是 RS 专属入口，不能据此证明论文 RS 使用同样五档分配 |
| Ego 是否受 BehaviorAgent 控制 | T 字/四岔随机样例 auto_control=True；环岛随机样例 auto_control=False，采到的 Ego 随机动作会实际执行 | 三场景 Ego 均 auto_control=True | T 字/四岔控制类别相同；环岛公开样例不同 |
| Ego 避障/红灯 | 官方 BehaviorAgent 无忽略开关，默认执行交通灯、行人和车辆避让 | 我们 BehaviorAgent 增加忽略开关；交叉口/T 字默认 False；环岛 Ego 两个开关均 True | 环岛驾驶行为不同。速度上限赋值一致不等于完整 Ego 控制一致 |
| 碰撞后 NPC 动作 | T 字/环岛 early_terminate_on_collision=False；四岔 NPC=True；原始 step 循环仍持续对 action_dict 中的全部车辆执行 `_step`，没有按 done 清除随机动作 | adapter 任意碰撞后将 NPC 标为结束，下轮 `_build_env_action_dict` 对其发送 [0,0] | 不同。结束 NPC 未被销毁，[0,0] 是零油门零转向、不是强制刹停 |
| 场景整体终止 | 原始 `__all__` 等待全部 actor done；样例未开启全场景 Ego 碰撞立即终止 | 启用 Ego 碰撞立即终止；否则全部受控 NPC 结束即 episode_done，不要求 Ego 也 done | 不同，影响 RC 和其他回合统计窗口 |
| 回合步数上限 | 论文/README 声称 200；公开默认 scenario 却是 T 字100、四岔100、环岛120，且 `_num_steps > max_steps` 后才结束 | 批量入口显式覆盖三场景为200，adapter 使用 `episode_step >= limit` 截断 | 对齐论文名义200，不等于逐字复刻公开样例。原始计数从0开始、检查后自增，若无其他终止，100/120阈值通常对应102/122次外层调用 |
| 地图/车型 | 样例加载 Town03；四轮车从过滤后的蓝图库随机选择，默认排除 Carlacola 等难车 | Town03_Opt；Ego 固定 Tesla，NPC 为 Tesla/Carlacola | 不同，是我们异构车辆实验的环境设置 |
| 场景几何 | 官方 T 字 Ego 起点[170.5,78,0.4]；官方环岛为原始 ROUND_TOWN3 | 我们 T 字 Ego 起点[174,86,0.4]且交换 NPC 路线；环岛使用 ROUND_TOWN3_CLOSE | 不同。交叉口所用 C2B1P2_TOWN3_MADARL 基础坐标相同，但叠加扰动 |
| 初始扰动 | 被核对的三个公开样例无 ±5m/±0.4m/±5° 评估扰动 | 三场景启用上述扰动、种子1 | 不同；与我们当前其他方法统一使用该协议 |
| 初始速度 | 原始 spawn 无我们新增的 initial_speed_mps 速度注入接口 | 环岛显式设 Ego3.5、Tesla NPC3.0、Carlacola NPC2.5 m/s；批量入口保持现有出生速度 | 不同；这些是初始速度，独立于五档 Ego 速度上限 |
| RC | 官方 T 字样例按初始/结束剩余路线距离计算完成比例，负进度截为0 | 同样使用剩余路线距离定义，显式clip到[0,1]，在我们的回合终止时取值 | 定义基本一致；终止时机不同，不能据此要求数值相同 |
| TTFC | 官方样例主要输出 actor 步数，部分汇总对未碰撞回合填200 | 我们同时提供步数及 `step*fixed_delta_seconds` 的传统秒数，五档总汇总使用命中回合 TTFC 均值 | 汇总口径不同；传统秒数未计入逐车多个tick，不能作为实际CARLA物理耗时 |

## 关键证据

官方源码：

- [动作表、step遍历、frame_skip分支、done及tick](https://github.com/alanshuo123/AMACollision/blob/main/src/macad_gym/carla/multi_env.py)。
- [T字路口随机运行样例](https://github.com/alanshuo123/AMACollision/blob/main/src/macad_gym/envs/intersection/threeway_intersection/Tjunction2NPC.py)。
- [四岔路口两NPC随机运行样例](https://github.com/alanshuo123/AMACollision/blob/main/src/macad_gym/envs/intersection/fourway_intersection/MAD_ARL_INTESECTION.py)。
- [环岛随机运行样例及frame_skip=True](https://github.com/alanshuo123/AMACollision/blob/main/src/macad_gym/envs/roundabout/roundabout.py)。
- [官方场景默认步数与坐标](https://github.com/alanshuo123/AMACollision/blob/main/src/macad_gym/carla/scenarios.py)。
- [官方速度扫描及Ego上限赋值](https://github.com/alanshuo123/AMACollision/blob/main/src/macad_gym/agents/inference/MARADL_Intersection_2npc_inference.py)。
- [官方依赖Gym0.12.1](https://github.com/alanshuo123/AMACollision/blob/main/conda_env.yml)、[Gym Dict排序和sample顺序](https://github.com/openai/gym/blob/0.12.1/gym/spaces/dict.py)、[Gym Discrete均匀抽样](https://github.com/openai/gym/blob/0.12.1/gym/spaces/discrete.py)。

本地关键位置：

- `src/cleanrl_mappo/cli/evaluate_routeaware.py`：九动作表、RS抽样、分支绕过模型/Router、每回合Ego上限赋值、TTFC/RC统计。
- `src/cleanrl_mappo/integrations/macad/backend.py::configure_evaluation_policy`：关闭NPC自动控制/路线控制/frame_skip。
- `src/cleanrl_mappo/integrations/macad/adapter.py::_build_env_action_dict`、`step`：actor顺序、碰撞后中性动作、NPC全结束则回合结束。
- `src/cleanrl_mappo/runtime/envs/roundabout/Roundabout_2NPC_continuous.py`：Ego忽略障碍物/红灯、初始速度。
- `src/cleanrl_mappo/runtime/carla/multi_env.py::step`、`_step`：逐actor tick、Ego碰撞立即结束、动作直接映射。

## 对正式实验的解释

当前版本应描述为“在本研究统一环境和评估协议下实施的随机策略基线”，不能描述为“与AMACollision公开实现除油门外完全一致”。

若目的是与我们的MAPPO/OS公平比较，应对齐RS的随机动作定义，并让所有方法共享我们的车型、几何、仿真时钟、初始扰动和终止协议；不应仅为模仿公开环岛样例而让Ego也随机驾驶或混入BehaviorAgent接管。修正动作表时需更新实现版本号，隔离旧结果。

本次仅核查并保存证据，没有修改RS动作、控制器、环境或批量评估协议，没有启动CARLA。
