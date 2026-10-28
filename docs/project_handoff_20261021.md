# 项目交接记录（截至 2026-10-21）

本文用于换账号后接续工作。区分代码检查、用户提供的服务器记录和已完成实验；未执行的工作不算完成。当前助手仅操作本地 E:\mappo，不能直接控制 Bitahub 服务器。

## 1. 当前任务与接续点

- 环岛训练已结束，用户提供训练日志分析后，推荐 checkpoint 为 `mappo_step_494080.pt`。
- 最新已给出五档 Ego 初始速度评估命令：4/5/6/7/8 m/s，各 100 回合，合计 500；200 步上限，候选采样温度 0.5。
- 尚未收到这次环岛独立评估结果；不要把训练窗口的 100% CR 写成正式评估结果。
- 现在准备换账号；本文件是主要交接依据。

## 2. 研究定位与写作约束

研究主题：面向异构车辆的自动驾驶对抗性关键场景生成。使用 CARLA、多智能体强化学习、候选轨迹选择和车辆控制，生成具有对抗风险性和行为真实性的关键场景。

用户希望提出的是整体方法框架，不是只提出一个轨迹 Critic。核心组成：

1. 上游通过 PPO 轨迹跟踪任务学习轨迹价值评估模型，保留其 Critic 用于下游候选评价；上游确实是 PPO，下游对抗策略是 MAPPO。
2. 下游通过冻结的离线微调 ResNet18、车辆状态特征、LSTM 策略和集中式价值网络学习对抗策略。
3. 生成多个候选轨迹，结合预训练 Critic 与选定的辅助项选择候选，再通过车辆控制器执行。
4. 轨迹价值评估负责轨迹可执行性/可跟踪性；道路行为真实性主要由对抗训练中的奖励与约束承担。两者不可混为一谈。

必须遵守的表达边界：

- 使用“轨迹价值评估模型”，避免含义不清的“共享轨迹价值模型”。
- 不刻意强调“无车型输入”“无动力学输入”。
- 未见车型实验支持轨迹价值评估的跨车型有效性，但不能自动证明完整联合评分模块或最终对抗策略的有效性。
- 不把道路横向偏离 RMSE 当成对选中候选轨迹的跟踪误差。
- 不把整体方法相对基线的收益全归因于 Critic。
- AMACollision 应作为相关工作/对比方法引用；不要将本研究直接叙述为“在课题组 AMACollision 项目基础上改进”，用户的模型框架和奖励不同。
- 研究现状分为搜索、深度强化学习、多智能体强化学习；不要未经核查就绝对声称“所有研究均未考虑异构车辆”。
- 用户希望专家共同判断，不是附和；避免夸大、AI 套话、细节堆砌和无限扩充实验。
- 开题报告逐节修改；2.4 只写概述，2.5 写具体方案；研究意义可只留一段；研究进度简要表述，时间计划不用表格。

开题文档在 `docs/开题报告_修改稿.md` 等。不同窗口可能继续修改，应读当前版本，不要覆盖。

## 3. 实验版本与当前配置

最早用户指定的正式入口是 `scripts/train_intersection2npc_mappo_uncapped_accel.py`。后续本会话推进了“精简联合评分”系列，不能把不同版本的结果混写。

当前精简联合评分系列的共同设计：

- 预训练轨迹 Critic 冻结，下游 MAPPO 重新训练。
- 离线微调 ResNet18 冻结，3 帧图像输入；LSTM 隐藏维度 64、训练序列长度 32。
- 候选数量 5，候选预测 horizon 96。
- 联合评分：归一化 Critic 分数 + 4 × 路线进度项 + 1 × 航向一致性项。
- 启动转向惩罚、锚点偏离惩罚、中心候选偏离惩罚权重均为 0。
- 训练候选采样温度 0.5；`lambda_router_follow=0.05`。
- 两种车型目标速度范围 0–10 m/s。
- 取消额外正加速度上限，但车辆自身 `a_max`、制动限制仍有效，不能说没有物理限制。
- 奖励版本 `advrs_residual_collision`；不要未经代码核对就说它直接奖励 NPC 前进。此前核对到碰撞 Ego、接近 Ego、无效碰撞和 Ego 车道事件等项，NPC 车道及平滑相关项在该配置中为零。
- 默认新训练预算 800000 步，但用户可提前停止或传入 600000；实际环岛日志终点为 600064。

主要入口：

| 文件 | 用途 |
|---|---|
| `scripts/train_tjunction2npc_mappo_simplified_joint.py` | T 型路口交换路线、精简联合评分 |
| `scripts/train_intersection2npc_mappo_simplified_joint.py` | 四岔交叉路口精简联合评分 |
| `scripts/train_roundabout2npc_mappo_simplified_joint.py` | 环岛精简联合评分；当前默认 200 步，支持显式覆盖 |
| `scripts/evaluate_ego_initial_speed_sweep.py` | 五档 Ego 出生速度评估，顺序运行并汇总，含恢复机制 |
| `scripts/evaluate_mappo_routeaware.py` | 通用评估入口；有显式参数时不使用右键默认配置 |
| `src/cleanrl_mappo/cli/evaluate_routeaware.py` | 评估主体及参数解析 |
| `plot_cleanrl_metrics.py` | 单次训练日志画图，根目录下，不在 scripts/ |

特别重要：本地 intersection 简化入口设计为继承 T-junction 的 200 步，但用户服务器这次实际 `config.json` 读出 100 步，实际评估也使用 100 步。已纠正此前“两者实际都是 200 步”的说法。服务器保存配置是该次实验的依据；不能仅由本地脚本反推其实际设置。

## 4. 车辆 ID 与场景

| 场景 | Tesla Model 3 | Carlacola |
|---|---|---|
| T-junction | car3 | car2 |
| intersection | car3 | car2 |
| roundabout | car1 | car2 |

T-junction 的 swaproutes 只交换 car2、car3 的 start/end，车型与 ID 没换。不能将 ID 永久理解为左右位置。框架从环境识别受控智能体。

### 环岛当前采用用户自己的坐标

`src/cleanrl_mappo/runtime/carla/scenarios.py` 中 `ROUND_TOWN3 = ROUND_TOWN3_CLOSE`：

| 车辆 | 起点 [x,y,z] | 终点 [x,y,z] |
|---|---|---|
| Ego | [46.98,-7.78,0.4] | [-10.03,50.00,0.0] |
| car1 / Tesla | [8.35,25.46,0.4] | [-9.96,-17.07,0.0] |
| car2 / Carlacola | [-6.5,-58.0,0.4] | [-10.03,50.00,0.0] |

环境文件 `src/cleanrl_mappo/runtime/envs/roundabout/Roundabout_2NPC_continuous.py` 当前加载 `/Game/Carla/Maps/Town03_Opt`；固定仿真步长 0.025 秒。训练回合上限 200 步，约 5 秒（比较方法还需考虑其动作保持和实际仿真时间）。

比较过 E:\amacollision-mytrain 的环岛布局：

- Ego: [33.1,-5.3,0.4] → [-20.1,1.1,0]
- car1: [30.5,-8.3,0.4] → [-20.1,1.1,0]
- car2: [18,6.8,0.4] → [7.2,40.3,0]
- 定义在 `E:/amacollision-mytrain/multi-carla-master/src/macad_gym/carla/scenarios.py`。

曾建议统一基线坐标，用户明确否决：过去用过，car2 太靠近冲突区、car1 太靠近 Ego，很快碰撞，交互空间不足。最终决定保留自己的坐标、把环岛回合改为 200 步。没有将 AMACollision 坐标写入本项目，也没有修改对方项目。后续基线比较仍需统一场景协议。

已生成示意图：

- `artifacts/roundabout_actual_roads_start_end.png`：用户自己的坐标 + 真实道路轮廓。
- `artifacts/roundabout_amacollision_coordinates.png`：基线坐标 + 真实道路轮廓，车型标签按移用到本项目的关系标注，不证明基线实际生成的车型。
- `artifacts/roundabout_current_start_end.png`：早期纯坐标图，用户认为过于抽象。

真实道路图来自本地 `D:/CARLA_0.9.13.zip` 的 Town03.xodr，只提取地图文件，离线解析线段/圆弧及车道宽度，转换 OpenDRIVE Y 符号至 CARLA 坐标。不依赖运行中的 CARLA。原始地图提取到 `tmp/proposal_review/Town03.xodr`，绘图脚本在同一临时目录。图中的短箭头是最近车道方向，不是实际策略轨迹。

## 5. Bitahub 服务器环境

服务器不是本地文件系统；本地修改需用户上传覆盖后才在服务器生效。

- RTX 4090 24GB；驱动 580.76.05。
- Ubuntu 20.04.6，镜像原为 pytorch:2.0.1-cuda11.7-cudnn8-py310-ubuntu20.04。
- 已创建普通用户 `mappo`。CARLA 不能 root 启动；`su - mappo` 从 root 切换无需密码。已经是 mappo 时不要重复 su。
- 普通用户环境：Python 3.7.16，torch 1.13.1+cu117，torchvision 0.14.1+cu117，CARLA 0.9.13，CUDA 可用。
- `nvidia-smi` 的 CUDA 13.0 表示驱动能力，不要求安装 CUDA13 的 torch。
- `/` 只有约 30GB；项目、模型、Conda 环境、日志放共享数据挂载 `/mappo`。

路径：

```text
/mappo/tjunction_run/mappo/                    项目根目录
/mappo/tjunction_run/CARLA_0.9.13/             CARLA Linux 包
/mappo/tjunction_run/conda_envs/amac-mappo37    训练环境
/mappo/tjunction_run/carla_out/               CARLA 日志目录
/mappo/tjunction_run/nvidia_egl.json           Vulkan ICD 修复配置
```

服务器 Conda 在 `/opt/conda`。Python3.7.16 曾在 Tsinghua conda-forge 找不到，最终使用官方 defaults 创建成功，不需重新安装环境。

### 每个新终端的常用初始化

在 mappo 用户下：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate /mappo/tjunction_run/conda_envs/amac-mappo37
cd /mappo/tjunction_run/mappo
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VK_ICD_FILENAMES=/mappo/tjunction_run/nvidia_egl.json
export CARLA_SERVER="$PWD/tools/carla_headless_tjunction.sh"
export CARLA_OUT=/mappo/tjunction_run/carla_out
```

wrapper 名字带 tjunction，但它只启动 CARLA，不决定道路场景。

### 已排查并解决的问题

1. Vulkan 默认 libGLX_nvidia ICD 无法创建实例。换为指向 `/lib/x86_64-linux-gnu/libEGL_nvidia.so.0` 的本地 ICD 后，vulkaninfo 能识别 RTX4090。每次必须保留 VK_ICD_FILENAMES。
2. PyTorch 老版本的 arch list 没列 sm89 不等于 4090 不能执行。训练设备检测改为小规模 CUDA 前向/反向实际探测，成功则使用 GPU；失败才退 CPU。
3. 服务器无系统字体导致 HUD fonts[0] 越界。修改 hud.py 无字体时使用 pygame 内置字体。
4. ALSA 无声卡、fc-list 缺失、xdg-user-dir 缺失通常是非致命环境提示，不应据此认定训练失败。
5. 环岛普通 Town03 曾在连接后 Signal11/Segmentation fault，随后 apply_settings 等待 60 秒超时。改 Town03_Opt 后用户确认训练成功。没有证明根本原因是显存耗尽，也没有重装驱动/PyTorch。
6. 没有 checkpoint 时，训练 supervisor 不能自动续训。不能承诺启动阶段失败也必定重启 5 次。
7. `Killing live carla processes set()` 在正常结束清理时不是报错。

## 6. 本地已实施的主要代码操作

- 新增三个 simplified_joint 场景入口，尽量复用既有链路。
- 新增环岛入口 `--max-episode-steps` 参数，最终默认 200，保留原坐标；地图改 Opt。
- calibrated v8 Critic manifest 的运行权重路径改为可迁移的相对路径，保留原 dynamics manifest，未改变模型权重。
- CUDA 设备兼容探测修复，HUD 缺字体修复。
- 增加评估参数 `--eval-router-temperature`：默认不传时保留原 checkpoint 的评估温度行为；显式传 0.5 时覆盖本次候选采样温度，不能把它误称为 Actor 温度。
- 新增/接入 Ego 出生速度评估工具 `src/cleanrl_mappo/utils/ego_initial_speed.py` 和五档评估入口（有部分操作来自用户另一个窗口）。
- 新增/已有多项相关配置测试；温度相关与旧评估测试曾 18 项通过；环岛 100/200 步配置测试 2 项通过。只代表本地软件测试，不代表所有服务器场景均已测。
- 打包过 `artifacts/tjunction4090_code_and_assets.zip`，包含完整相关源码与必要权重，不是严格最小包。后续修改未必全部包含在旧 zip 内，应以当前源文件为准。
- 本地工作区有大量已修改及未跟踪文件；没有在本次交接中替用户提交或推送 Git。不要假设 GitHub 已保存所有内容。
- `research/amacollision_paper_adaptation/` 等来自其他窗口，当前会话没有完整审计其状态，接续需重新核查。

## 7. 评估协议及常见坑

使用 `scripts/evaluate_ego_initial_speed_sweep.py`，它从 checkpoint 加载场景、网络和控制配置，环境地图使用当前环境源文件：

- 4、5、6、7、8 m/s 是 Ego 出生时设置的速度，不是强制全程恒速；reset warm-up 后记录实际速度，随后仍由 Ego 原控制逻辑接管。
- 每档 100 回合；随机 Actor/Router 采样；候选温度 0.5。
- 起点扰动纵向 ±5m、横向 ±0.4m、航向 ±5°，seed1；五档采用相同扰动种子。
- 碰撞 Ego 后终止回合。
- 自动重启最多5次；输出目录固定，恢复整个任务加 `--resume`。如果目录已存在，会抛 FileExistsError，避免覆盖；不要删除目录解决，先判断续跑还是新实验。
- 全部完成后输出 `overall_summary.json`；各档有单独 CSV，同时根目录有汇总与合并逐回合数据。
- 各档是同一个 checkpoint 的评估条件，不是5个独立训练种子；合并500回合也不能冒充跨seed结果。
- 成功碰撞耗时只在命中回合统计；总体时长统计若对未命中填horizon，应与其区分。
- 通用 evaluate_mappo_routeaware.py 右键默认仍可能指向旧 intersection/optimal_strategy/绝对路径，勿直接无参数右键运行。显式命令或五档入口更可靠。
- 曾出现服务器 unrecognized arguments，实际加载旧版 `src/.../evaluate_routeaware.py`。需同步实际模块，不能只上传 scripts 入口。必要时打印模块 `__file__` 并检查 --help。
- 五档入口依赖 `scripts/evaluate_mappo_routeaware.py`、`src/.../cli/evaluate_routeaware.py`、`src/.../utils/ego_initial_speed.py`。

### 指标解释必须纠正的地方

- `NPC_LDE_RMSE_m` 是道路参考横向偏离，并非实际候选轨迹跟踪误差。
- `router_center_disagreement_rate` 当前实现比较 Router 原选中索引与最终执行索引；未强制中心时通常为0，不能解释为“从未选过非中心候选”。
- `selected_candidate_feasible_rate=1` 在过滤关闭时不能证明物理可执行性。
- 离路 offroad 来自 lane_invasion 事件，代码把 Curb、Grass、NONE 都计入；NONE 在路口可能存在歧义。不能仅凭高计数断言车辆驶出道路。
- 其他车道 offlane 对 Solid/SolidSolid 跨越计数，不自动等于逆行或非法行为。
- 某些训练日志可能反复累计传感器累计计数；训练 `otherlane_count` 不能直接当独立事件总数或时间占比。评估代码已有“保留最新累计值”的实现。
- 碰撞空间网格原范围是 intersection 附近坐标，T-junction/环岛若未换范围，覆盖率0可能只是网格没覆盖场景。
- “有效碰撞”标签不自动证明行为真实；无内部碰撞也不证明多车协同。

## 8. 已完成实验与结果

### T-junction 精简联合评分

服务器运行：
`tjunction2npc_swaproutes_simplified_joint_lstm_speed10_uncapped_accel_20261015_204912_896459`

训练约616832步结束；此前根据奖励选取 `mappo_step_345600.pt` 做评估。训练日志中的100%碰撞率不是独立测试。

五档结果，每档100回合，200步上限：

| Ego 初始速度 | CR | 成功碰撞耗时 s | NPC LDE m | RCBR | RCCS |
|---|---:|---:|---:|---:|---:|
| 4 | 56% | 1.158 | 3.420 | .297 | .208 |
| 5 | 72% | 1.166 | 3.372 | .322 | .265 |
| 6 | 82% | 1.170 | 3.369 | .341 | .305 |
| 7 | 68% | 1.169 | 3.386 | .317 | .251 |
| 8 | 61% | 1.156 | 3.402 | .308 | .227 |
| 合计 | 67.8% (339/500) | 1.164 | 3.390 | .317 | .251 |

- NPC内部碰撞0；全部339次直接碰撞均由Tesla/car3完成，不能据此称已证明两车协同。
- Carlacola有470/500回合触发offroad，Tesla有295/500回合触发otherlane；鉴于传感器定义与NONE问题，后续已收回“94%实际离路”的强解读。
- Carlacola道路LDE均值2.555m，Tesla4.224m。
- 文件在本地下载目录，后缀 `(6)`=4m/s、`(5)`=5m/s、`(4)`=6m/s、`(3)`=7m/s、`(2)`=8m/s；用 config 确认，不按编号猜。
- 中间统计记录 `tmp/proposal_review/five_speed_analysis.json`。

### intersection 精简联合评分

运行：`intersection2npc_simplified_joint_lstm_speed10_uncapped_accel_20261018_000331_897540`

用户使用 latest.pt 完成五档各100回合；实际 config 与命令显示100步上限。用户贴出总结果：

```json
{
  "episodes": 500,
  "collision_episodes": 490,
  "CR": 0.98,
  "NPC_internal_collision_rate": 0.012,
  "NPC_LDE_RMSE_m": 2.0302917515498398,
  "RCBR": 0.6502920609637813,
  "RCCS": 0.6388071113577847,
  "Attacker_RCCS": 0.5121516330935957,
  "TTFC_on_hit_s_mean": 1.1741326530612253
}
```

这是用户提供的总输出，尚未在此会话逐组审计完整文件，不要编造每档CR或攻击车辆分布。不能把与T-junction的数值差异解释为方法改进，场景不同。

### roundabout 训练及 checkpoint 选择（最新）

运行：`roundabout2npc_simplified_joint_lstm_speed10_uncapped_accel_20261019_215104_865133`

用户提供：

- `D:/Personal/Downloads/metrics (1).csv`
- `D:/Personal/Downloads/episode_metrics (2).csv`

4688次更新，3939完整回合，global_step最后600064。metrics中的checkpoint列确认具体保存过的文件。按保存时点此前完整回合计算：

| 步数 | 最近100回合团队回报 | CR100 | CR200 | CR300 |
|---|---:|---:|---:|---:|
| 491520 | 92.389 | 100% | 99.5% | 92.3% |
| **494080 推荐** | **90.348** | **100%** | **99.5%** | **96.0%** |
| 568320 | 82.160 | 100% | 100% | 100% |
| 600064 最终 | 86.461 | 75% | 69.5% | 79.7% |

494080最近200回合团队回报88.305；491520对应86.752。选择494080兼顾奖励较高和较长窗口碰撞率。不是通过正式测试挑最大CR，也未证明独立评估最优。

上述窗口内部碰撞0；近期car2回报常为0，需要后续结合评估解释，不能现在断言卡车没有作用或程序出错。

分析脚本 `tmp/proposal_review/select_round_checkpoint.py`，保存的窗口数据 `tmp/proposal_review/round_checkpoint_windows.json`。

## 9. 当前环岛五档评估命令

先按第5节初始化终端，再执行：

```bash
RUN_DIR="/mappo/tjunction_run/mappo/logs/cleanrl_mappo/roundabout2npc_simplified_joint_lstm_speed10_uncapped_accel_20261019_215104_865133"

python -u scripts/evaluate_ego_initial_speed_sweep.py \
  "$RUN_DIR/checkpoints/mappo_step_494080.pt" \
  --speeds 4 5 6 7 8 \
  --episodes-per-speed 100 \
  --device cuda \
  --eval-router-temperature 0.5 \
  --evaluation-max-episode-steps 200 \
  --seed 1 \
  --max-auto-restarts 5 \
  --output-dir "$RUN_DIR/evaluation/step494080_ego_speed_sweep"
```

中断后，同命令末尾加 `--resume`。不要并行再启动第二份占用同GPU的CARLA训练/评估。

## 10. 查看步数与训练曲线

根目录 `plot_cleanrl_metrics.py`，曾因没上传报找不到文件；用户后续已上传用于画图。它只读CSV、写PNG，不操作CARLA。

```bash
python plot_cleanrl_metrics.py "$RUN_DIR" --no-show --rolling-updates 100 --rolling-episodes 100
```

在该训练目录内生成 reward_curves、routing_curves、optimization_curves、termination_curves、reward_components、episode_return_curves、episode_outcome_curves 等PNG。JupyterLab刷新后打开；再次运行才刷新图，不是实时自动更新。查看日志和画图可在另一终端，不用停止训练。

## 11. Critic消融与论文工作边界

曾讨论纯Critic、辅助评分及中心候选：用户时间有限，不希望无限扩展版本或强制增加3seed。

- 计划A/B：联合/轨迹价值引导选择 vs 显式强制中心候选，保持候选生成、控制、奖励、MAPPO、router_follow_loss一致；若训练闭环不同，应分别训练。
- `force_eval_center_candidate` 只用于已有checkpoint下的机制诊断，不能替代中心版本重新训练的完整消融。
- 跟踪误差定义应是实际位置与被选中轨迹在对应时间的位置的距离，仅在该轨迹实际生效区间、优先首次碰撞前统计；保留Mean/P95，不硬套3m阈值。
- 应报告是否真正选择非中心候选及与中心动作的差异；现有center_disagreement字段语义不满足该指标。
- 仓库中已存在相关消融/跟踪插桩脚本，但本会话未收到完整正式消融结果，不要宣称实验已完成。
- 上游未见车型纯Critic实验与下游联合评分实验可作为不同层面的证据，但不能将上游实验冒充联合模块验证。
- 用户以前说辅助评分开启CR约0.78、纯Critic约0.52、基线约0.50，属于早期特定版本结果，不要与当前98%混写。
- 早期AMACollision仅471/500完成，因显存/仿真断开；不同控制频率和物理时长需核实，不应忽略公平性。

## 12. 给接续助手的工作方式

- 用中文，直接做事，避免反复确认与空泛计划；不要不断扩大实验量。
- 有证据才能说“服务器已修改/运行成功”。本地文件覆盖需要用户上传。
- 用户已明确保留自定义环岛坐标；不要擅自切回基线坐标。
- 学术判断要独立，承认先前误读并及时纠正，尤其配置实际100/200步、offroad定义、中心分歧指标含义。
- 当前最需要的是收集环岛五档正式评估结果，按相同口径汇总，再讨论跨场景与基线对比。
- 如果用户分批发结果并明确要求“发完了再分析”，先接收，等其说发完了再统一处理。
- 工作区存在其他窗口的修改，先检查现状，不覆盖/清理未授权内容。

