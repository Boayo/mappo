# Bitahub T 型路口迁移：固定目录

```text
/mappo/tjunction_run/
  CARLA_0.9.13/CarlaUE4.sh
  mappo/
    scripts/train_tjunction2npc_mappo_simplified_joint.py
    tools/carla_headless_tjunction.sh
    src/
    research/
    requirements.txt
    artifacts/resnet_finetune/intersection2npc_resnet18_photoaug/best.pt
    artifacts/shared_ppo_v1/calibration/shared_ppo_no_dynamics_manifest_formal_executor_v8_calibrated.json
    artifacts/shared_ppo_v1/shared_ppo_no_dynamics_formal_v2_seed1_20260727_220526/shared_ppo_step_2000000.pt
    artifacts/shared_ppo_v1/dynamics/vehicle_dynamics_manifest_v3.json
    logs/vehicle_dynamics/town03_default_calibration/calibrated_vehicle_dynamics.json
```

新入口默认调用项目 tools/ 下的离屏包装脚本；包装脚本默认查找上述 CARLA 目录。ResNet、Critic 清单、动力学与日志位置按当前项目根目录生成。Critic 清单里的权重路径已改为相对于清单的路径；历史训练/校准来源地址保留作记录，不影响本次加载。

本次入口固定使用 v8 校准清单，避免文件上传时间变化导致自动选择其他模型。原来的纯 Critic 与其他场景入口保留旧行为，不作为此次迁移的启动入口。

先传项目和上述资产，CARLA 可以稍后放入指定目录。从旧服务器打包的压缩包若包含 CARLA_0.9.13 顶层目录，解压到 /mappo/tjunction_run；不要再多套一层目录。

上传后使用普通 mappo 用户执行：

```bash
cd /mappo/tjunction_run/mappo
chmod +x tools/carla_headless_tjunction.sh
```

后续安装项目环境时使用镜像 /opt/conda，在数据盘保存新环境和包缓存（先核对普通用户有读取 /opt/conda 的权限）：

```bash
source /opt/conda/etc/profile.d/conda.sh
export CONDA_ENVS_PATH=/mappo/tjunction_run/conda_envs
export CONDA_PKGS_DIRS=/mappo/tjunction_run/conda_pkgs
export PIP_CACHE_DIR=/mappo/tjunction_run/pip_cache
cd /mappo/tjunction_run/mappo
bash tools/setup_cleanrl_mappo_server.sh amac-mappo37
conda activate amac-mappo37
```

每次新终端/tmux 都需要重新设置 Conda 路径并激活，或者使用完整前缀激活：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate /mappo/tjunction_run/conda_envs/amac-mappo37
cd /mappo/tjunction_run/mappo
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CARLA_OUT=/mappo/tjunction_run/carla_out
# 清除可能从旧终端继承的 CARLA_SERVER，让新入口使用项目离屏脚本。
unset CARLA_SERVER
```

CARLA 尚未传完时可先检查训练命令（需要模型资产和 Python 依赖已到位）：

```bash
python scripts/train_tjunction2npc_mappo_simplified_joint.py --dry-run
```

CARLA 传完并验证 CUDA/Vulkan/相机后正式启动：

```bash
python -u scripts/train_tjunction2npc_mappo_simplified_joint.py
```

如需临时换 CARLA 目录，用 `export TJ_CARLA_DIR=/实际安装目录`；无需编辑训练脚本。也可使用 `--carla-server` 显式指定其他启动脚本。

最终设置：交换 NPC 路线、两车 0–10 m/s、无额外加速度上限、800000 训练步、200 步回合、Critic+4×前进量+航向一致性、其余三项惩罚为 0。原始资产不要更换或重新校准。
