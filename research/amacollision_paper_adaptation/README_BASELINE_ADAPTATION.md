# AMACollision 三场景适配版

这是一套以 JSS 论文主要方法为依据、以官方 AMACollision CARLA 运行时为基础的异构车辆比较基线。
独立入口和模块不修改原始 `src`，不覆盖旧 `multi-carla-master` 的实验。
名称为 `amacollision-paper-adapted-v1`，不能把此前 `madarl` checkpoint 改名当作本版本。

## 场景与共同条件

| 场景参数 | 车辆与路线 |
| --- | --- |
| `tjunction` | Ego=Tesla，car2=Carlacola 使用原左侧路线，car3=Tesla 使用原右侧路线；沿用当前 MAPPO 的交换路线场景 |
| `intersection` | Ego=Tesla，car2=Carlacola、car3=Tesla，沿用 intersection 原位置，不交换 |
| `roundabout` | 当前 MAPPO CLOSE 几何，Ego=Tesla，car1=Tesla，car2=Carlacola；初速分别 3.5、3、2.5 m/s |

出生点和终点冻结在 `amacollision_baseline/scenes.json`，附导出时 MAPPO 场景源文件 SHA256。
T 型路口 Ego 起点为 `[174,86,0.4]`，不沿用官方旧起点 `[170.5,78,0.4]`。
每个联合步对三车施加控制后只调用一次 `world.tick()`；固定步长 0.025 秒、每回合最多 200 步，即 5 秒。
训练阶段持续到时限；正式评估在受控 NPC 与 Ego 首次碰撞后结束。
Ego 为 cautious BehaviorAgent，最大目标速度 15 km/h；环岛沿用当前 MAPPO 的忽略障碍和交通灯设置。
NPC 由各自独立 PPO 策略直接输出连续油门/制动、转向，不加入 MAPPO、轨迹 Critic、候选选择或速度 PID。
奖励中的 10 m/s 是软奖励约束，不是直接把车辆物理速度截断为 10 m/s。

## 两阶段奖励

第一阶段 `paper_cooperative`：

`R = Δ目的地进度 + 0.5*Δ速度 - 5*新增碰撞次数 - 2*新增车道偏离事件`

碰撞包括 Ego、其他 NPC、静态物体和行人。

第二阶段 `paper_adversarial`：

`R = 0.5*速度评分 + 0.2*Δ目的地进度 + 100*新增撞击Ego次数 - 10*新增NPC碰撞次数 + 0.2*Ego当前车道偏离状态`

速度评分在 `v<=10` 时为 `(v-1)/9`，超过 10 时为 `(10-v)/9`。
没有套用 `madarl` 或官方默认 `advrs(v5)` 分支。
第二阶段静态物体/行人碰撞默认无事件奖励，论文未给出相应项；此选择明确记录在配置中。
车道状态采用与 MAPPO RCBR 相同的地图车身覆盖与航向判定，路口内部检查车辆中心；
第一阶段取偏离状态的 0→1 变化，第二阶段对 Ego 偏离状态逐步给 0.2。
不把累计 `NONE`/Curb 传感器次数当作每帧车道偏离状态。

## 模型与公开信息的边界

语义分割图像 200×88、10 维车辆状态，8 层 CNN、状态 MLP 128/128/64、双层 LSTM 64/64、
共享全连接层 512/256/256、各自 64 维动作/价值头。动作均值 tanh、Gaussian 随机探索；两车独立参数。
车辆状态不含 BehaviorAgent 的油门、制动或转向提示，采用显式归一化（30 m/s、50 m）和投影车身间距。

论文表1的中间尺寸与200×88输入不完全一致：若第七卷积按表中stride=2，最后一个valid 3×3卷积无法应用。
本版本第七层采用官方可运行编码器的stride=1，并在每次配置输出中记录；不声称逐层完全复刻表1。
不使用官方冻结的模仿学习checkpoint，CNN随两阶段PPO共同训练。
论文“探索率0.3”和“目标更新间隔50”没有明确的RLlib PPO对应配置，本版不擅自把熵系数改成0.3、
也不把保存checkpoint间隔解释成策略目标网络更新；沿用公开PPO的随机探索及熵系数0.1。
这些属于明确披露的实现选择，版本名称必须带“适配”。

## 环境与启动

在独立的旧版基线环境中使用 Python 3.6/3.7、TensorFlow 1.15、Ray 0.8.4、Gym 0.12.1、CARLA 0.9.13。
不要在现有 MAPPO Python 3.7/PyTorch 环境里覆盖依赖。README 与原 conda_env.yml 版本冲突时，
本适配明确要求 Ray 0.8.4 的 TFModelV2 接口；启动时会检查版本。
GPU 默认0，可通过 `--num-gpus 1` 明确启用；TensorFlow session 允许按需增长。

在官方仓库根目录：

```bash
python check_amacollision_baseline.py
python check_amacollision_baseline.py --model
python train_amacollision_baseline.py --scene tjunction --dry-run
python train_amacollision_baseline.py --scene intersection --dry-run
python train_amacollision_baseline.py --scene roundabout --dry-run
```

`--model` 在CPU上检查真实TF模型的前向、双层LSTM状态、padding和反向更新，不启动CARLA。
代码检查通过不等于服务器已完成CARLA联调；正式长训练前应完成一次短预算运行。

默认直接启动 `/home/simplexity/CARLA_0.9.13/CarlaUE4.sh`，显示 CARLA 窗口，
忽略旧 `CARLA_SERVER` 环境变量中的包装脚本，自动清除 dummy/offscreen 显示驱动。
其他机器用 `--carla-server /实际路径/CarlaUE4.sh` 指定原始入口，不接受包装脚本。
不需要设置启动环境变量。以下包装脚本仅供直接启动 CARLA 时使用：

```bash
export CARLA_ROOT=/实际路径/CARLA_0.9.13
chmod +x carla_windowed_baseline.sh
unset SDL_VIDEODRIVER
export CARLA_SERVER="$PWD/carla_windowed_baseline.sh"
```

以上在服务器图形桌面的终端中显示 CARLA 窗口，需有有效的 DISPLAY。
为兼容旧部署，`carla_headless_baseline.sh` 虽保留原文件名，也改为窗口启动。

默认两阶段为第一阶段3000回合、第二阶段额外1200回合，依据论文描述的训练规模：

```bash
python -u train_amacollision_baseline.py --scene tjunction --output-dir ray_results/tjunction_paper_v1
```

也可采用固定步数预算；以下总计约80万联合环境步（采样批次结束时可能少量超出）：

```bash
python -u train_amacollision_baseline.py --scene tjunction \
  --stage1-timesteps 280000 --stage2-timesteps 520000 \
  --output-dir ray_results/tjunction_paper_v1
```

注意第二阶段520000是新增步数，绝非累计终点。其他场景只改 `--scene` 和输出目录。
Ray 实际的 `timesteps_total`、`agent_timesteps_total`、回合数均保存，避免把智能体步数混作环境步数。
每50个训练迭代保存checkpoint；有可恢复checkpoint时最多自动恢复5次；可 `--max-auto-restarts 0` 关闭。
中断后使用原参数、原输出目录并追加 `--resume`。恢复会核验协议与适配源代码hash。
第一阶段到第二阶段恢复完整trainer checkpoint，保留网络与优化器；旧MAD-ARL或跨场景checkpoint会被拒绝。

## 评估

训练输出含 `baseline_protocol.json`、`source_hashes.json`、各阶段JSONL、`stage1_final.json`、`stage2_final.json`。
`stage2_final.json` 的 `checkpoint` 为正式评估模型路径。

```bash
python -u evaluate_amacollision_baseline.py /实际路径/checkpoint-N \
  --speeds 4 5 6 7 8 --episodes-per-speed 100 \
  --seed 1 --output-dir ray_results/tjunction_paper_v1/evaluation
```

默认随机采样；五档是出生时Ego初始速度，Ego后续15 km/h目标速度不随档位改变。
各档使用同样案例索引、同样起点扰动：纵向±5m、横向±0.4m、航向±5°，与当前MAPPO的随机数生成约定一致。
每回合保存观测到的初速、物理时长、CR、内部碰撞、道路LDE、RCBR、RCCS、攻击者与车道事件。
LDE按道路参考计算，不叫“候选轨迹跟踪误差”；RCCS/RCBR与MAPPO采用同一地图判定。
每组单独输出CSV，根目录输出500回合合表与按速度汇总。
评估中断可追加 `--resume` 保留已完成回合；TF采样随机状态不会精确恢复，已明确写入评估协议。
旧MAD-ARL checkpoint没有本适配元数据，评估入口会直接拒绝。

参考：JSS论文第4–5页、第10页；官方 `alanshuo123/AMACollision`；Ray 0.8.4 TFModelV2接口。
