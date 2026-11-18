# TrajMAS Intersection 三组模块消融

本次任务按用户 2026-11-18 附件更新 RQ3：完整方法、去除联合轨迹评价、去除候选生成、去除驾驶任务视觉微调。此次不实现去除 LSTM，四组均保留现有 LSTM 和三帧视觉输入。本文记录实现和可运行协议，不代表模型已训练或正式结果已产生。

## 审查依据与修改范围

本地实际分支为 `codex/add-lstm`。找到的正式配置副本为 `logs/cleanrl_mappo/intersection2npc-final/config (1).json`，已原样保存为 `configs/trajmas_intersection_formal_saved.json`。其 run_name 为 `intersection2npc_simplified_joint_lstm_speed10_uncapped_accel_20261018_000331_897540`，训练预算 600000 环境步，seed=1，单环境，rollout=128，LSTM=64，三帧 RGB，冻结共享 ResNet18，联合评分道路权重 4.0/1.0，五条候选，horizon=96，dt=0.025。车型为 CarlaCola 与 Tesla；目标速度范围为 0–10 m/s，目标速度正加速度上限为 null（仍受各车型 a_max 限制）。

本地没有该完整 MAPPO checkpoint，不能证明服务器某个 checkpoint 与这份配置对应。训练必须显式指定实际完整模型保存的 config.json；统一评估会以完整 checkpoint 内 config 为参照，检查三个消融 checkpoint 的参数及实际 global_step。如果服务器正式 checkpoint 的配置不同，请使用其真实配置重新派生，不能拿当前入口的默认值替代。

| 实际代码入口 | 审查结论 / 改动 |
| --- | --- |
| `scripts/train_intersection2npc_mappo_offline_resnet.py` → `run_unified_critic_downstream.py` → `train_mappo_routeaware.py` → `cli/train_routeaware.py` | 原正式训练调用链；当前入口默认预算与保存配置不同，消融直接读取保存配置，复用原 train()、检查点与崩溃恢复机制 |
| `core/candidate_generator_routeaware.py`、`core/candidate_generator.py` | 五候选、动作偏移、运动学展开、道路锚点和控制逻辑；保持原实现 |
| `core/dynamics_router_routeaware.py` | 完整组继续原联合评分；中心组和直接执行组提前返回，不加载或推理共享轨迹价值网络，不计算道路评分 |
| `core/module_ablation.py`（新增） | 共用执行批次入口、无评分记录、直接动作映射 |
| `core/route_control.py` | 直接执行组提前返回实际控制，绕过所选轨迹跟踪 |
| `core/config.py` | 新增 `candidate_generation_enabled` 和 `resnet_backbone_source`，并校验直接执行、视觉冻结约束 |
| `core/networks.py`、原 `core/pretrained_feature_extractor.py` | 复用原 ImageNet ResNet18 构造及预处理；按来源选择是否加载离线主干，保持离线投影层加载 |
| `cli/train_routeaware.py`、`cli/evaluate_routeaware.py` | 两者使用同一个执行适配入口；集中式 MAPPO Critic 保留 |
| `utils/module_ablation.py`（新增） | 配置派生、公平性比较、资源迁移、来源记录和串行锁 |
| `scripts/train_intersection2npc_module_ablation.py`（新增） | 一次只训练一组，强制显式参考配置，默认无 MAPPO 权重恢复 |
| `scripts/train_intersection2npc_mappo_center_ablation.py` | 转发新入口并固定 no_evaluation，删除 critic_only 默认继承 |
| `utils/trajectory_ablation.py`、`scripts/evaluate_intersection2npc_mappo_trajectory_ablation.py` | 旧两组诊断入口改为识别联合评分基准；保留旧纯价值校验函数供历史工具使用 |
| `scripts/evaluate_intersection2npc_module_ablation.py`（新增） | 正式四模型串行评估，直接复用主评估指标，不安装旧跟踪插桩 |
| `test/test_module_ablation.py`（新增）、`test/test_trajectory_selection_ablation.py` | 模块契约、公平性、初始化/权重加载、路由与启动参数测试 |

表中 `core/`、`cli/`、`utils/` 均位于 `src/cleanrl_mappo/`。

## 各组唯一实验差异

| 组 | 相对完整组的设置差异 | 执行行为 |
| --- | --- | --- |
| 完整 | 无 | 五候选、共享轨迹价值和道路联合评分、原选择与跟踪 |
| no_evaluation | `router_selection_mode=center_candidate` | 仍生成五候选，固定索引 2；完全跳过轨迹价值和道路评分计算；保留运动学和轨迹控制器 |
| no_candidates | `candidate_generation_enabled=false`；`lambda_router_follow=0.0` | 不调用候选生成器的 generate()，不展开预测、不评分、不选择、不执行候选跟踪；直接执行原动作语义的映射 |
| imagenet | `resnet_backbone_source=imagenet` | 主干使用 torchvision `ResNet18_Weights.IMAGENET1K_V1`，保持冻结、RGB/尺寸/归一化、投影、融合、LSTM、Actor/Critic 不变 |

输出标识、日志目录、checkpoint 目录和恢复路径属于运行身份差异。跨机器仅允许资源的完整项目相对路径后缀相同，不能仅以文件名相同放行；训练记录实际可用资产 SHA256。

直接执行的动作语义依据：Actor 使用 tanh，动作范围 [-1,1]。第一维由原 `_target_speed_from_actions()` 线性映射到车型目标速度区间，原 `target_speed_normalized_forward()` 使用 speed_gain、a_max、brake_max 和已有起步/加速度设置转为有符号油门/制动。第二维沿用生成器 `_anchored_macro_steer()` 的零残差道路锚点，再加 `raw_steer * rl_steer_residual_span` 并裁剪 [-1,1]；保留原失效道路参考的上一有效锚点/零锚点回退。CARLA 原 route_only 控制接口负责最终 throttle/brake/steer。没有把目标速度动作直接解释成油门。

no_candidates 的辅助损失差异是移除候选选择所必需：完整方法的 `lambda_router_follow=0.05` 用于拟合所选候选后端动作；直接执行不存在这一目标，因此权重置零。MAPPO 奖励、集中式 Critic、PPO/GAE、优化器与学习率保持不变。这是整个候选生成与筛选层的消融，结果不能只归因于“五条候选的数量”。

离线 ResNet 资产实际包含 `image_encoder`、`backbone`、`proj` 等键。视觉组仍读取同一文件的 proj，跳过其中所有驾驶微调 backbone 权重；共享与非共享骨干路径均有测试。仅清空 `resnet_pretrained_checkpoint` 会同时丢失投影初始化，因此本实现不这么做。ImageNet 权重由 torchvision 缓存提供；服务器需已有缓存或能下载官方权重，不能用随机权重替代。

## 三条训练命令（按顺序，逐条等待结束）

在仓库根目录、具备 CARLA/gym/torch/torchvision 的原训练环境运行。以下参考配置是此次找到的正式保存副本；如完整 checkpoint 内配置另有差异，改用对应 config.json。

```bash
python scripts/train_intersection2npc_module_ablation.py --variant no_evaluation --reference-config configs/trajmas_intersection_formal_saved.json --run-name no_evaluation_seed1
python scripts/train_intersection2npc_module_ablation.py --variant no_candidates --reference-config configs/trajmas_intersection_formal_saved.json --run-name no_candidates_seed1
python scripts/train_intersection2npc_module_ablation.py --variant imagenet --reference-config configs/trajmas_intersection_formal_saved.json --run-name imagenet_seed1
```

没有给三个命令加后台运行符或并行调度。每次启动只执行一组。可分别附加 `--dry-run` 检查配置而不启动模拟器。可用原环境变量 `CARLA_SERVER` 或显式 `--carla-server /absolute/path/CarlaUE4.sh`。共同锁 `.trajmas_carla.lock` 防止本组新训练/评估入口同时运行；它不能阻止外部手工启动的 CARLA/旧入口。进程异常终止后若锁残留，先核实没有训练/评估进程，再手动移除锁。

训练目录分别为：

```text
logs/trajmas_ablation/no_evaluation_seed1/
logs/trajmas_ablation/no_candidates_seed1/
logs/trajmas_ablation/imagenet_seed1/
```

各目录保留 `module_ablation_protocol.json`（原始参考配置、来源哈希、Git commit/dirty 状态、训练设置、实际资产哈希）、`resolved_training_config.json`、训练器生成的 `config.json`、`metrics.csv`、`episode_metrics.csv`，以及 `checkpoints/latest.pt` 和周期性 checkpoint。保存周期继承正式配置（20 updates）。已有目录默认拒绝覆盖。

手动恢复时，在对应原命令后附加：

```text
--resume logs/trajmas_ablation/no_candidates_seed1/checkpoints/latest.pt
```

必须是同一组、同一 run_name、同一目录且配置匹配的 checkpoint；不接受完整模型初始化消融。保留原训练协议，另存带时间戳的 resume_protocol。自动恢复也只使用该组同一目录的 latest.pt。恢复沿用原训练器的模型/优化器/global_step 行为；原训练器不保存完整 CARLA 世界和随机流状态，不能声称中断恢复与不中断训练逐步相同。

## 一条统一评估命令

先完成以上三次训练；完整组也必须使用相同实际 global_step 和预算的最终 latest checkpoint。以下 FULL_CHECKPOINT 替换为真实完整模型路径。

```bash
python scripts/evaluate_intersection2npc_module_ablation.py \
  --full-checkpoint FULL_CHECKPOINT \
  --no-evaluation-checkpoint logs/trajmas_ablation/no_evaluation_seed1/checkpoints/latest.pt \
  --no-candidates-checkpoint logs/trajmas_ablation/no_candidates_seed1/checkpoints/latest.pt \
  --imagenet-checkpoint logs/trajmas_ablation/imagenet_seed1/checkpoints/latest.pt \
  --episodes 500 --base-seed 1 --max-episode-steps 100 \
  --output-dir logs/trajmas_ablation/evaluation_seed1
```

该命令在任何 CARLA 启动之前检查四组 checkpoint 的保存配置、训练 seed、预算和 global_step，拒绝目标模块以外的差异。训练步数可能因 rollout 边界落在 599936 等值，四组必须实际相同，并处于最终预算边界内。依次运行 full、no_evaluation、no_candidates、imagenet，始终等待前一进程结束。重评估完整组，避免拿不同协议的历史汇总直接比较。

四组均为 stochastic MAPPO，同样的 episode 数、种子、初始扰动范围（纵向 5m、横向 0.4m、yaw 5°）、最大步数及对 Ego 碰撞终止条件。每个 episode 对 Python/NumPy/Torch 使用同一个派生 seed；Router 使用独立 Torch 随机流，跳过其计算不会改变 Actor 的随机流。实际轨迹会因策略行为不同而分化，这不等于初始场景不一致。

评估输出位于 `evaluation_seed1/{full,no_evaluation,no_candidates,imagenet}/`，保留正式 `eval_episode_metrics.csv`、`paper_metrics.csv`、`paper_metrics_summary.csv` 和原评估恢复文件。每组另存 `module_ablation_summary.json`；根目录保存四组总汇总和协议（checkpoint 路径/哈希、完整训练配置、训练/评估 seed、Git 信息）。均值、总体标准差及有效回合数是现有逐 episode 数值列的描述统计；正式 CR、碰撞率、NPC LDE、RCBR、RCCS、命中 TTFC 等定义和主表值仍以原 `paper_metrics_summary.csv` 为准，未发明新指标或把未命中 TTFC 当零。

中心组及直接组的评分字段没有物理含义，协议通过 `score_diagnostics_applicable=false` 标注。直接执行仅为复用训练日志接口保留无效的张量记录（五槽、一个无效时间槽、NaN 位置），没有生成任何一条预测轨迹；不能将这些占位记录作为实验候选或安全分数。P95-TTE 已随代码提交：完整组、中心候选组和视觉组都采用实际 execution_routing 及真实 CARLA 帧严格对齐，episode 内合并 NPC 误差取 P95，主表取有效 episode P95 均值。直接组没有所选候选参考，禁用 TTE 采样并报告 N/A（`tte_applicable=false`，空值/零样本），不能用中心候选或重新生成轨迹补出数值。每组及总 `module_ablation_summary.json` 的 `p95_tte` 字段保留完整指标与覆盖统计；逐 episode CSV、正式汇总 CSV 及 `p95_tte_summary.json` 同步输出。详细口径见 `docs/p95_tte_evaluation.md`。

旧 `evaluate_intersection2npc_mappo_trajectory_ablation.py` 仍是两组插桩诊断工具，其旧跟踪口径不用于本次正式四组结果。新统一脚本复用当前正式主评估链路，不导入旧插桩。

## 验证与限制

本次本地 CPU 契约测试 50 项通过，覆盖：三组 dry-run 配置、完整联合评分识别、禁止额外参数差异、中心固定选择及跳过资产/评分、直接执行不调用候选生成/跟踪、原速度控制与转向缩放、共享/独立视觉骨干投影保留及冻结、模型 state_dict 回载、四组 checkpoint dry-run、预算差异拒绝、恢复子进程参数、串行锁、P95-TTE 严格对齐以及四组适用性和统一汇总。视觉测试使用确定性小骨干隔离权重来源，以验证所有非主干参数逐张量一致。

本机基础 Python 缺少 gym，较大的 `test_cleanrl_mappo.py` 在收集阶段被依赖阻止；本地也没有缓存的官方 ImageNet ResNet18 权重，未触发下载，因此没有完成真实骨干前向及 CARLA 端到端 smoke。扩展检查历史 shared-PPO 资产测试时，发现原测试仍期待 return_aligned_validation_v1，但原实现已为 v2；另一原测试样例缺少原校验要求的 waypoint_hit_rate_1p0m 等字段，且一次完整运行在 NumPy 相关系数计算中原生终止。本次未修改这些历史校准实现和样例，不宣称全仓库测试通过。正式 checkpoint 不在本地，未验证其实际权重或执行真实 checkpoint 的闭环评估。本次没有启动训练、CARLA 或正式评估，没有生成新的消融实验结果。服务器仍须在原训练环境完成三组短程启动检查，再依次运行正式任务。

用户随后要求将此前 P95-TTE 实现一并提交，并用于本次消融，已纳入正式评估及统一汇总。其他本地研究文件仍保持原状。
