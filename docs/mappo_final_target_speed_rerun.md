# 三个 final MAPPO 模型的目标速度重新评估

状态：2026-11-18 已核对目录、旧协议及启动命令；尚未重新运行 CARLA。本地可用 Python 缺少 torch/CARLA，项目 .venv 来自 Linux。

## checkpoint 与默认回合上限

- 交叉口：intersection2npc-final/checkpoints/latest.pt，100 步。
- 环岛：roundabout2npc-final/checkpoints/mappo_step_494080.pt，200 步。
- T 字路口：tjunction2npc-final/checkpoints/mappo_step_345600.pt，200 步。

文件名与各 final/evaluation/ego_initial_speed_protocol.json 对应。旁边的训练配置名为 config (1).json；尚未读取 .pt 内配置，不能将旁边 JSON 等同于 checkpoint 实际保存配置。正式评估器读取 checkpoint 内配置。已只读扫描三个 checkpoint 内嵌的四条旧资源路径，且相应本地文件均齐全。评估加载器会保留仍存在的绝对资源路径；旧路径失效时，按相同 artifacts/research/logs/configs 后缀在当前项目中定位。找不到时明确报错，不按文件名猜测替换，不修改原始 checkpoint。

## 运行

在有 torch、CARLA 和模型资源的项目根目录运行：

    python scripts/evaluate_mappo_final_three_scenes.py --dry-run
    python scripts/evaluate_mappo_final_three_scenes.py --device cuda --output-root outputs/evaluation/mappo_final_target_speed_rerun

恢复时使用原参数并增加 --resume。
统一为 200 步可增加 --evaluation-max-episode-steps 200。
单场景使用 --scenes intersection2npc；试跑使用 --episodes-per-speed 1，并单独设置输出目录。
CARLA 路径可通过 --carla-server 或原 CARLA_SERVER 环境变量指定。

入口复用 evaluate_ego_initial_speed_sweep.py，默认五档 4/5/6/7/8 m/s，每档 100 回合，总计 1500 回合；stochastic MAPPO/Router，温度 0.5，起点扰动纵向 ±5 m、横向 ±0.4 m、航向 ±5°，seed=1，Ego 碰撞终止。每次 reset 后只改 Ego BehaviorAgent.max_speed，出生速度保持原设置。结果保存到新的独立目录。

## 从哪里看 Ego 速度

- scripts/evaluate_ego_initial_speed_sweep.py：五档 --speeds，以及 --ego-target-speed-mps 传参。
- src/cleanrl_mappo/utils/ego_target_speed.py：behavior.max_speed = speed * 3.6，从 m/s 转 km/h。
- src/cleanrl_mappo/cli/evaluate_routeaware.py：每回合 reset 后应用设置，并从 forward_speed 统计实际速度。

每个新速度组目录：

| 文件 | 字段 | 含义 |
| --- | --- | --- |
| eval_run_config.json | ego_target_speed_mps | 请求的目标上限，m/s |
| eval_episode_metrics.csv | ego_target_speed_requested_mps | 每回合请求目标上限，m/s |
| eval_episode_metrics.csv | ego_behavior_max_speed_kmh | reset 后设置并读取的控制器上限，km/h |
| eval_episode_metrics.csv | ego_mean_forward_speed_mps | 每回合采样平均实际前向速度，m/s |
| eval_episode_metrics.csv | ego_min_speed | 每回合最低实际前向速度，m/s |
| eval_summary.csv | ego_mean_speed | 回合平均速度的均值，m/s |

场景输出根目录的 eval_episode_metrics.csv 合并五档回合数据；episode_within_speed 保留档内回合号。这是回合统计，未保存逐时刻速度轨迹。

max_speed 是上限；道路限速、跟车、转弯和避障仍可能使实际速度更低，不能从设定值推断已达到目标。五档对应 14.4/18/21.6/25.2/28.8 km/h。

旧协议写明 ego_spawn_speed_sweep，ego_target_speed 为 unchanged，确认旧实验改的是出生速度。旧 eval_episode_metrics (7).csv 可看 ego_mean_forward_speed_mps；ego_initial_speed_observed_mps 只是 reset 预热后的初始速度。

当前 scripts/evaluate_mappo_routeaware.py 直接运行默认策略为 optimal_strategy，本次使用新入口明确评估 MAPPO。

## 上传到新服务器

上传项目时保留相对目录结构。本轮评估至少需要：

- src/、scripts/、research/（评估器包含 research 模块导入）、setup.py、requirements.txt 及已有环境配置。
- logs/cleanrl_mappo/intersection2npc-final/checkpoints/latest.pt。
- logs/cleanrl_mappo/roundabout2npc-final/checkpoints/mappo_step_494080.pt。
- logs/cleanrl_mappo/tjunction2npc-final/checkpoints/mappo_step_345600.pt。
- artifacts/resnet_finetune/intersection2npc_resnet18_photoaug/best.pt。
- artifacts/shared_ppo_v1/（保留 calibration/、dynamics/、对应 Critic 权重及其他依赖）。
- logs/vehicle_dynamics/town03_default_calibration/calibrated_vehicle_dynamics.json。

不要把本地 .venv 作为服务器环境直接复用；在服务器准备兼容的 torch/CARLA 等依赖。无需使用旧机器的项目绝对目录。

在服务器项目根目录先检查资源，再运行：

    python scripts/evaluate_mappo_final_three_scenes.py --check-assets
    python scripts/evaluate_mappo_final_three_scenes.py --device cuda

--check-assets 只读扫描 checkpoint 中的资源路径并检查清单中的权重文件，不需要 torch/CARLA；它不等价于模型完整加载或仿真验证。
CARLA 安装目录属于项目外依赖：可一次性设置 CARLA_SERVER 环境变量指向实际 CarlaUE4.sh，或传 --carla-server。默认位置为 ~/CARLA_0.9.13/CarlaUE4.sh。
本次处理覆盖这条三模型评估链路；其他旧训练、诊断脚本中的手工绝对路径默认配置仍存在，不能据此声称整个仓库已全部移除绝对路径。
