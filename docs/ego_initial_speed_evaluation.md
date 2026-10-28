# Ego 初速度五档评测

使用已有 MAPPO 检查点，不重新训练。默认 Ego 出生速度为 4、5、6、7、8 m/s，每档 100 回合，共 500 回合。

本实验改变车辆生成时沿车头方向的实际速度，不修改 Ego 的 BehaviorAgent 目标速度/最大速度，不修改 NPC 速度、候选评分或加速度限制。它与 AMACollision 现有的 Ego 目标速度分档属于不同实验；不能直接把二者当作同条件比较。

## 运行

在现有 MAPPO Python 环境、项目根目录中执行，将检查点参数换成服务器上的实际路径：

```bash
python scripts/evaluate_ego_initial_speed_sweep.py /path/to/mappo_step_345600.pt --carla-server /path/to/CarlaUE4.sh
```

不传检查点时使用脚本顶部 `RIGHT_CLICK_CHECKPOINT`，默认指向本次提供结果对应的 345600 步精简联合版本。可修改该常量后使用 IDE 右键运行。

只检查生成的五条评测命令，不创建输出、不启动 CARLA：

```bash
python scripts/evaluate_ego_initial_speed_sweep.py /path/to/checkpoint.pt --dry-run
```

默认设置与本次结果保持一致：随机 Actor/候选选择、候选温度 0.5、200 步上限、碰撞 Ego 后结束，起点扰动纵向 ±5 m、横向 ±0.4 m、航向 ±5°。各速度档使用相同扰动种子。模型、环境和控制配置从检查点读取，场景由检查点确定。

指定固定输出目录便于断点恢复：

```bash
python scripts/evaluate_ego_initial_speed_sweep.py /path/to/checkpoint.pt --output-dir logs/ego_speed_sweep
python scripts/evaluate_ego_initial_speed_sweep.py /path/to/checkpoint.pt --output-dir logs/ego_speed_sweep --resume
```

已有目录不会被默认覆盖。中断后可继续完成当前档及剩余档，已完成档会跳过；恢复时校验协议。可用 `--speeds 4 5 6 7 8`、`--episodes-per-speed 100` 修改分档和数量。

## 结果

每档独立子目录保留原评测器的四个 CSV、配置文件及恢复状态。总目录输出：

- `by_speed_eval_summary.csv`：按初速度分档的完整评测汇总。
- `by_speed_paper_metrics_summary.csv`：按初速度分档的论文指标。
- `eval_episode_metrics.csv`、`paper_metrics.csv`：所有速度档合并的逐回合结果，含档内与全局回合编号。
- `overall_summary.json`：全体案例的 CR、内部碰撞率、道路偏离、RCBR、RCCS 及仅成功碰撞回合的平均碰撞时间。
- `ego_initial_speed_protocol.json`：固定检查点、速度档、案例数、扰动种子和速度设置语义。

新增逐回合字段：

- `ego_initial_speed_requested_mps`：配置的出生速度。
- `ego_initial_speed_observed_mps`：复位完成、首次决策前的实测速度大小。
- `ego_initial_forward_speed_observed_mps`：同一时刻沿实际车头方向的实测速度。
- `ego_behavior_max_speed_kmh`：复位后的 Ego 行为控制器最大速度，供检查其是否保持不变。

出生后的物理推进和相机预热可能让首次决策前的实测速度与设定值不同。应检查这两个值的偏差后解释结果，不把设定值、首次决策前速度、整回合平均速度混用。

单档也可直接调用底层评测器：

```bash
python -m cleanrl_mappo.cli.evaluate_routeaware /path/to/checkpoint.pt --ego-initial-speed-mps 4 --episodes 100
```

底层参数默认不启用，原有评测行为保持不变。本地只验证配置、速度设置路径和汇总逻辑，真实 CARLA 速度及交互效果需在服务器运行核验。
