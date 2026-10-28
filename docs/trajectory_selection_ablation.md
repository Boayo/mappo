# 轨迹价值选择消融：运行说明

本实现对应单 seed 的 intersection 消融。A 为辅助评分全部关闭的轨迹价值选择，B 为显式固定中间候选。原训练入口、原训练损失和原评测默认行为保持不变。

## 新入口

- `scripts/train_intersection2npc_mappo_center_ablation.py`：直接复用 `train_intersection2npc_mappo_critic_only.py` 的配置构建，重新初始化并训练 B，无需 A 检查点。
- `scripts/evaluate_intersection2npc_mappo_trajectory_ablation.py`：预检／正式 A/B 评测，并自动生成配对报告。
- 核心新增可选 `router_selection_mode="center_candidate"`。只有显式选用时生效，其他选择模式沿用原逻辑。

B 仍计算冻结轨迹模型的分数以保持既有调用链和诊断，但选择完全不使用这些分数。因此这项消融验证价值引导选择的作用，不是删除推理计算的效率实验。集中式 Critic、`router_follow_loss`、候选生成、奖励、控制器都保留。中心候选按模板中间索引确定，避免动作裁剪造成零偏移并列时误选第一个候选。

## 运行前确定 A

使用同一训练环境中的 Python。将下面的 `A.pt` 换成正式纯 Critic 检查点；不要使用仍启用了辅助评分的检查点。全部路径指向执行服务器上的实际文件。

### 右键直接启动 B 训练

右键直接运行 `train_intersection2npc_mappo_center_ablation.py`。代码显式导入 `train_intersection2npc_mappo_critic_only.py` 并复用它的 `parse_args([])` 和 `build_command()`，无需填写或查找 A 检查点。只将候选选择改成 `center_candidate` 并设置新的训练名称，原 MAPPO 参数、损失、种子、训练预算和控制设置均沿用配置来源脚本。

CARLA 路径由顶部 `RIGHT_CLICK_CARLA_SERVER` 指定，默认 `/home/simplexity/CARLA_0.9.13/CarlaUE4.sh`，重启次数沿用纯 Critic 训练入口的当前默认值。命令行仍可覆盖训练预算、离线 ResNet 资产、Critic manifest、日志目录和 CARLA 路径。`--pretrained-checkpoint` 指离线 ResNet 资产，不是 A 的 MAPPO 检查点。

新训练入口继承纯 Critic 配置来源脚本当前的加速度上限、速度范围、随机种子、训练预算、车型和资源路径。`--dry-run` 打印配置来源和实际命令。若 A 已经训练完成而来源脚本后来有改动，应先确认当前配置仍与正式 A 一致；正式评测仍严格校验 A/B 检查点保存的配置。

预检和正式评测默认使用不同的案例种子：202610140 和 202610141。两组使用相同起点扰动配置，并保存实际起始位置、旋转、速度和车型检查配对，不仅比较 seed。

## 1. 预检

先检查命令和 A 的配置，不启动 CARLA：

```bash
python scripts/evaluate_intersection2npc_mappo_trajectory_ablation.py --stage preflight --critic-checkpoint A.pt --dry-run
```

建议先做 5 个案例的运行检查，然后以独立输出目录完成 100 个预检案例：

```bash
python scripts/evaluate_intersection2npc_mappo_trajectory_ablation.py --stage preflight --critic-checkpoint A.pt --episodes 5 --output-dir analysis/trajectory_ablation_smoke --carla-server /home/simplexity/CARLA_0.9.13/CarlaUE4.sh
python scripts/evaluate_intersection2npc_mappo_trajectory_ablation.py --stage preflight --critic-checkpoint A.pt --episodes 100 --output-dir analysis/trajectory_ablation_preflight --carla-server /home/simplexity/CARLA_0.9.13/CarlaUE4.sh
```

这两个条件使用同一个 A 检查点，分别执行 Critic 选择和强制中心选择，只能说明已训练策略下的执行差异。原评测配置从检查点读取，Actor 使用随机评测；Router 保留原评测规则。新入口将 Actor 和 Router 的随机流按案例／控制步独立设定，避免中心组不消耗候选采样随机数而改变后续 Actor 抽样。

预检查看：

- B 的非中心选择率、候选动作差异必须为零。
- Mean/P95 是否为合理量级；原始轨迹点的第一个时间是 `candidate_dt`，不是零时刻。
- `tracking_cases/case_*_trace.jsonl` 是否包含实际执行后的样本，使用最终执行索引。
- 首次场景碰撞所在帧及之后是否全部无效。
- 实际 CARLA 时间间隔、有效统计时长是否合理。日志按控制步末端采样，不声称覆盖全部物理帧。
- `paired_case_manifest.csv` 是否全部有效；起点／速度不匹配时不能直接当配对结果使用。

预检不要求出现性能提升。不要根据预检结果挑选对 A 有利的阈值。本轮不添加超限率。

## 2. 新增一次 B 训练

先打印配置：

```bash
python scripts/train_intersection2npc_mappo_center_ablation.py --run-name intersection2npc_center_ablation_seed1 --dry-run
```

确认配置来源脚本的 seed、训练预算、上限和资产路径后执行，或者直接右键运行：

```bash
python scripts/train_intersection2npc_mappo_center_ablation.py --run-name intersection2npc_center_ablation_seed1 --carla-server /home/simplexity/CARLA_0.9.13/CarlaUE4.sh
```

默认输出 `logs/cleanrl_mappo/<run-name>/`，可用 `--log-dir` 指定新的日志根目录。已有同名目录会拒绝启动，防止覆盖。默认支持 5 次进程崩溃重启；恢复时仅加载新 B 目录中的 `checkpoints/latest.pt`。

在 `center_ablation_protocol.json` 中保存配置来源脚本路径、来源训练命令和 B 训练命令；实际完整 B 配置仍由现有 trainer 保存到 `config.json` 和检查点。B 使用同一个现有训练模块，`router_follow_loss` 仍跟随实际选中动作；中心候选概率为 1、选择 logprob 和熵为 0。

## 3. 正式对照

选择训练步数和检查点选择规则与 A 对应的 B 检查点。正式运行前检查两者一致性：

```bash
python scripts/evaluate_intersection2npc_mappo_trajectory_ablation.py --stage formal --critic-checkpoint A.pt --center-checkpoint B.pt --dry-run
```

正式评测：

```bash
python scripts/evaluate_intersection2npc_mappo_trajectory_ablation.py --stage formal --critic-checkpoint A.pt --center-checkpoint B.pt --episodes 500 --output-dir analysis/trajectory_ablation_formal --carla-server /home/simplexity/CARLA_0.9.13/CarlaUE4.sh
```

工具拒绝辅助评分非零、训练配置差异、检查点 `global_step` 不匹配或 B 未保存中心候选模式的情况。允许不同的输出目录、运行名和训练恢复路径。两组控制步上限默认 100，可用 `--max-episode-steps` 同时修改；配置中的仿真 dt 保持继承，实际物理时长另外记录，真实预检时需要核查。

已有 A 的旧汇总表不能补算新跟踪指标，A/B 都需要用新入口重新评测。输出目录要求全新；子进程崩溃时原 supervisor 自动按已持久化回合恢复，未完成案例会重新执行并覆盖该案例的日志。

## 指标定义

`e(t) = ||p_actual(t) - p_selected(t)||_2`，采用世界坐标平面位置，按 CARLA 时间插值。

每条候选只评价其真正生效的控制区间，区间末端的执行后状态归属于旧候选，之后再开始新候选。记录原始起点、候选 dt、完整预测长度及覆盖该执行区间所需的轨迹前缀，足以离线复算，不保存已被替换的无用预测尾段。

以首次场景碰撞为统一截止点。优先使用碰撞传感器帧号，回合提交前再次读取历史，对延迟到达的碰撞事件重新过滤；如果 info 已报告碰撞但尚无传感器帧，使用首次观测到碰撞的控制步末帧保守截断，并记录来源。

- Mean：每车每回合按有效执行时间加权平均误差。
- P95：每车每回合按时间权重的经验分布逆 CDF，不是线性插值的样本分位数。
- 主表：先对回合内 NPC 等权平均，再对回合等权平均。
- 某辆车无有效跟踪样本时该回合团队跟踪指标记为缺失；不填零，也不把剩下一辆车偷偷当作完整团队。
- 非中心选择率与动作差异按每车／回合计算，再等权汇总，同时保留决策计数。
- `forward` 差异是候选 backend 归一化动作差，单位无量纲；实际最终控制另存，不能把它称为加速度差。
- 平均速度统计于同一有效跟踪区间；有效时长和样本数同时输出。

仍保留原 evaluator 的 CR、NPC 内部碰撞率、道路偏离 RMSE 和 RCCS。它们的定义没有改动。场景评测表与执行误差表均以案例 ID 连接。

## 结果文件

- `ablation_protocol.json`：配置、检查点、种子、运行命令。
- `critic/`、`center/`：原评测文件和新增 `tracking_cases/`。
- `paired_case_manifest.csv`：500 个计划案例是否完成且配对有效。
- `paired_episode_metrics.csv`：有效配对案例的 A/B 指标和差值。
- `ablation_main_table.csv`：Mean、P95、CR、内部碰撞、道路偏离、RCCS，以及机制诊断与缺失数。
- `ablation_vehicle_metrics.csv`、`ablation_vehicle_summary.csv`：逐回合逐车型和车型汇总。
- `ablation_summary.json`：配对案例数、差值与 5000 次配对 bootstrap 区间。

无需启动 CARLA即可重新汇总：

```bash
python scripts/evaluate_intersection2npc_mappo_trajectory_ablation.py --stage formal --critic-checkpoint A.pt --center-checkpoint B.pt --output-dir analysis/trajectory_ablation_formal --analyze-only
```

报告不会自动给出“有效／无效”的论文结论。测试置信区间仅描述固定检查点的案例表现，不代表跨训练 seed 稳定性。正式运行存在无效配对时会报错并保留诊断文件；先解决配对问题，不能挑选有利案例报告。
