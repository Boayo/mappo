# RTX 4090：T 型路口精简联合评分迁移教程

适用镜像：`pytorch:2.0.1-cuda11.7-cudnn8-py310-ubuntu20.04`。

镜像自带环境保留。另建 `amac-mappo37`：Python 3.7.16、PyTorch 1.13.1/cu117、torchvision 0.14.1、CARLA 0.9.13。不要重装宿主机 NVIDIA 驱动。

下面采用普通用户 `mappo`，项目目录 `/home/mappo/work/mappo`，模拟器目录 `/home/mappo/work/CARLA_0.9.13`。如使用其他普通用户，命令中的 `$HOME/work` 会随之变化；需要替换的固定路径均另行说明。先用 `df -h` 确认该目录所在磁盘有足够空间；若平台提供独立持久数据盘，应将 `work` 放在数据盘并授予运行用户访问权限，不要盲目将大型文件放进小容量系统盘。

**1. 检查机器并安装系统库（管理员终端）**

```bash
whoami
nvidia-smi
cat /etc/os-release
df -h
```

确认 NVIDIA 驱动能看到 RTX 4090。`nvidia-smi` 显示的 CUDA Version 是驱动支持上限，不要求与 `torch.version.cuda` 完全相同。

以下安装命令以 root 执行；若已是具有 sudo 权限的普通用户，在 apt-get 前加 sudo。

```bash
apt-get update
apt-get install -y wget ca-certificates bzip2 unzip tar git tmux \
  libvulkan1 vulkan-tools libomp5 libgl1 libglib2.0-0 \
  libsm6 libxext6 libxrender1 libxrandr2 libxi6 libxcursor1 \
  libxinerama1 libasound2 libsdl2-2.0-0
```

如果当前登录者是 root，创建普通用户并切换：

```bash
id mappo >/dev/null 2>&1 || useradd -m -s /bin/bash mappo
su - mappo
```

如果本来就是普通用户，继续用原用户，不必创建 mappo。后续训练与 CARLA 均使用普通用户。不要通过修改 Unreal 二进制绕过 root 限制。

```bash
whoami
nvidia-smi
mkdir -p "$HOME/work"
```

普通用户也应能访问 GPU。若 root 能看到 GPU而该用户不能，应先处理设备访问权限。

**2. 下载 CARLA 0.9.13（普通用户终端）**

使用官方发行包，不需要编译 Unreal Engine。

```bash
cd "$HOME/work"
wget -c -O CARLA_0.9.13.tar.gz https://tiny.carla.org/carla-0-9-13-linux
mkdir -p CARLA_0.9.13
tar -xzf CARLA_0.9.13.tar.gz -C CARLA_0.9.13
chmod +x CARLA_0.9.13/CarlaUE4.sh
test -f CARLA_0.9.13/CarlaUE4.sh
```

若服务器下载慢，在电脑上从官方页面下载 Ubuntu 版本，再上传压缩包执行解压。不要下载 Windows zip 或 RSS 特殊版本：
https://github.com/carla-simulator/carla/releases/tag/0.9.13

先检查 Vulkan：

```bash
vulkaninfo --summary
```

应识别 NVIDIA GPU；只有软件渲染器（如 llvmpipe）不算通过。无 DISPLAY 的提示不一定代表失败，重点看物理设备与 Vulkan 初始化结果。如果缺少 NVIDIA Vulkan ICD 或平台没有开放 graphics 能力，联系平台提供支持 Vulkan 的实例/容器配置；不要在容器里随意替换宿主机驱动。

**3. 上传项目和真实训练资产**

使用 WinSCP、SFTP 或平台上传功能，将项目放至：

```text
/home/mappo/work/mappo/
    scripts/
    src/
    research/
    tools/
    requirements.txt
    setup.py
    artifacts/...
    logs/vehicle_dynamics/...
```

必须携带最新新增/修改的文件：

```text
scripts/train_tjunction2npc_mappo_simplified_joint.py
scripts/train_tjunction2npc_mappo_critic_only.py
scripts/train_intersection2npc_mappo_critic_only.py
scripts/train_intersection2npc_mappo_offline_resnet.py
scripts/run_unified_critic_downstream.py
scripts/train_mappo_routeaware.py
src/cleanrl_mappo/cli/train_routeaware.py
```

不能只上传这些入口；它们依赖其余 src/research 文件。最简单的是上传完整源代码目录，再选择上传必要资产。

必须上传的资产：

```text
artifacts/resnet_finetune/intersection2npc_resnet18_photoaug/best.pt
artifacts/shared_ppo_v1/calibration/原实验使用的校准清单.json
该清单引用的 Critic 权重文件（通常是 .pt）
artifacts/shared_ppo_v1/dynamics/vehicle_dynamics_manifest_v3.json
logs/vehicle_dynamics/town03_default_calibration/calibrated_vehicle_dynamics.json
```

这次从头训练 MAPPO，不需要旧 MAPPO 检查点，但需要上述预训练 ResNet 和轨迹 Critic。不要因为忽略 logs/artifacts 的 SFTP 规则而漏掉这些资产。只 git clone 也不一定会包含未提交脚本、被忽略的权重和 JSON。

如果上传账号是 root，先把项目上传到管理员可写目录，再由管理员将项目复制到 `/home/mappo/work/mappo`；最后只对该项目目录修正所有者：

```bash
chown -R mappo:mappo /home/mappo/work/mappo
```

此命令由管理员执行，并先确认目标路径正确。不要对整个 /home 或数据盘递归修改权限。

**4. 准备独立 Conda 环境**

以下回到普通用户终端。先执行：

```bash
command -v conda
conda info --base
```

如果镜像提供的 Conda 可以由该用户正常使用，直接沿用。如果 Conda 位于不可访问的 `/root/...`，或找不到 conda，为当前用户单独安装 Miniconda：

```bash
cd "$HOME/work"
wget -c -O Miniconda3.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
```

仅在 `$HOME/miniconda3` 尚未安装时执行安装器。若 conda 提示渠道服务条款，按实际提示阅读处理；若镜像限制渠道访问，使用平台提供的 Conda 镜像源。

然后执行项目现有安装脚本：

```bash
cd "$HOME/work/mappo"
bash tools/setup_cleanrl_mappo_server.sh amac-mappo37
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate amac-mappo37
export PYTHONPATH="$HOME/work/mappo/src:$HOME/work/mappo${PYTHONPATH:+:$PYTHONPATH}"
python -m pip check
```

脚本会创建 Python 3.7.16 环境，安装 requirements，单独安装 PyTorch 1.13.1/cu117、torchvision 0.14.1 和 carla 0.9.13。镜像自带的 Python 3.10/PyTorch 2.0.1 不会被卸载。

安装脚本里的旧 train_mappo.py 启动提示不适用于本次实验，正式入口以本教程第 9 步为准。

如果 PyPI 无法安装 carla，用 CARLA 包里的 cp37 Linux wheel：

```bash
find "$HOME/work/CARLA_0.9.13/PythonAPI/carla/dist" -name '*cp37*linux*.whl'
```

将输出的真实文件路径传给 `CARLA_WHEEL_PATH`，重跑安装脚本；例如：

```bash
CARLA_WHEEL_PATH=/实际路径/carla-0.9.13-cp37-cp37m-manylinux_2_27_x86_64.whl \
  bash tools/setup_cleanrl_mappo_server.sh amac-mappo37
```

**5. 核对模型清单路径**

项目内默认路径以脚本的项目根目录生成，不必把所有脚本替换成新服务器绝对路径。需要核对的是模型清单内部引用。

```bash
cd "$HOME/work/mappo"
find artifacts/shared_ppo_v1/calibration -maxdepth 1 -name '*.json'
```

确认哪一份是原实验使用的校准清单。用编辑器查看它的 `critic_weights` 或 `weights` 字段。如果指向旧服务器的绝对路径，只修改实际使用的权重路径字段。

推荐改为相对于该 JSON 所在目录的路径。例如，清单在 calibration/，权重在 calibration/ 的同级目录 checkpoints/，可以填写：

```json
"critic_weights": "../checkpoints/真实权重文件名.pt"
```

这只是路径格式示例，按上传后的真实目录填写。保留网络配置、归一化参数、校准数据和 SHA 等内容。不要批量替换整个 JSON 中所有路径，也不要重新格式化动力学清单；模型校验可能使用文件哈希。

之后明确指定清单，不依赖“自动选择最新文件”。在终端定义：

```bash
export TJ_CRITIC_MANIFEST="$HOME/work/mappo/artifacts/shared_ppo_v1/calibration/实际清单文件名.json"
test -f "$TJ_CRITIC_MANIFEST"
```

**6. 设置 CARLA 离屏启动包装脚本**

项目的自动启动逻辑没有默认传入 `-RenderOffScreen`。建立包装脚本，供训练启动器调用：

```bash
cat > "$HOME/work/carla_headless.sh" <<'SH'
#!/usr/bin/env bash
set -e
exec "$HOME/work/CARLA_0.9.13/CarlaUE4.sh" -RenderOffScreen "$@"
SH
chmod +x "$HOME/work/carla_headless.sh"
export CARLA_SERVER="$HOME/work/carla_headless.sh"
```

如果模拟器装在其他目录，只改包装脚本中的 CarlaUE4.sh 地址。之后不要再让训练入口使用旧的 `/home/simplexity/...`。

离屏渲染保留 RGB 相机图像；不要开启 `no_rendering_mode=True`，该模式会让相机返回空数据。
官方说明：https://carla.readthedocs.io/en/0.9.13/adv_rendering_options/

**7. 验证 CUDA 与 CARLA 相机**

在激活的项目环境中验证真实 GPU 计算：

```bash
python - <<'PY'
import sys
import torch
import torchvision
from types import SimpleNamespace
from cleanrl_mappo.cli.train_routeaware import _resolve_training_device
print('Python:', sys.version)
print('torch:', torch.__version__, 'torchvision:', torchvision.__version__)
print('CUDA runtime:', torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:', torch.cuda.get_device_name(0))
device = _resolve_training_device(SimpleNamespace(cuda=True))
assert device.type == 'cuda', 'Training would fall back to CPU'
x = torch.randn(16, 16, device=device, requires_grad=True)
(x @ x).square().mean().backward()
torch.cuda.synchronize()
print('CUDA training check passed')
PY
```

启动一个独立 tmux 会话用于模拟器检查：

```bash
tmux new -s carla-check
"$HOME/work/carla_headless.sh" -quality-level=Low -carla-rpc-port=2000 -nosound
```

模拟器正常启动后，按 Ctrl+B，再按 D，分离终端。回到激活 amac-mappo37 的终端，执行：

```bash
python - <<'PY'
import queue
import carla
import numpy as np
client = carla.Client('127.0.0.1', 2000)
client.set_timeout(60.0)
print('Client:', client.get_client_version())
print('Server:', client.get_server_version())
print('Town03 maps:', [m for m in client.get_available_maps() if 'Town03' in m])
world = client.get_world()
settings = world.get_settings()
settings.synchronous_mode = False
settings.no_rendering_mode = False
world.apply_settings(settings)
bp = world.get_blueprint_library().find('sensor.camera.rgb')
bp.set_attribute('image_size_x', '320')
bp.set_attribute('image_size_y', '180')
spawn = world.get_map().get_spawn_points()[0]
transform = carla.Transform(spawn.location + carla.Location(z=3.0),
                           carla.Rotation(pitch=-15, yaw=spawn.rotation.yaw))
camera = world.spawn_actor(bp, transform)
images = queue.Queue()
try:
    camera.listen(images.put)
    image = images.get(timeout=30)
    pixels = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    print('RGB size:', image.width, image.height, 'mean:', float(pixels[:, :, :3].mean()))
    assert len(image.raw_data) == image.width * image.height * 4
    print('Camera data received; inspect black-image problems if mean is near zero')
finally:
    camera.stop()
    camera.destroy()
PY
```

确认服务端和客户端均为 0.9.13，Town03 地图存在，RGB 图像有有效内容。然后回到测试会话，用 Ctrl+C 停止该测试模拟器：

```bash
tmux attach -t carla-check
```

正式训练会自动启动自己的 CARLA，不需要提前一直开着这个检查实例。

**8. 核对正式训练命令**

```bash
cd "$HOME/work/mappo"
python scripts/train_tjunction2npc_mappo_simplified_joint.py \
  --carla-server "$HOME/work/carla_headless.sh" \
  --shared-ppo-critic-manifest "$TJ_CRITIC_MANIFEST" \
  --dry-run
```

检查输出：

- 环境：Town03I3C2_swaproutes_measure_continuous-v0；
- 训练 800000 步，回合上限 200 步；
- 两车目标速度 0–10 m/s；`--target-speed-uncapped-accel`；
- 前进量权重 4，航向权重 1，其余三项辅助权重 0；
- 冻结 ResNet、LSTM 64、序列长度 32；
- `lambda_router_follow=0.05`；
- Critic/ResNet/动力学路径指向新服务器且实际存在；
- 无旧 MAPPO resume 路径；输出使用新的 simplified_joint 运行目录。

dry-run 只构建命令并检查部分资产，不替代上一步的运行验证。

**9. 使用 tmux 启动正式训练**

```bash
tmux new -s tjoint
```

tmux 中重新激活环境并设置变量（不要假定上一个终端的 export 会在新登录中永久保留）：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate amac-mappo37
cd "$HOME/work/mappo"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CARLA_SERVER="$HOME/work/carla_headless.sh"
export CARLA_OUT="$HOME/work/carla_out"
export TJ_CRITIC_MANIFEST="$PWD/artifacts/shared_ppo_v1/calibration/实际清单文件名.json"
python -u scripts/train_tjunction2npc_mappo_simplified_joint.py \
  --carla-server "$CARLA_SERVER" \
  --shared-ppo-critic-manifest "$TJ_CRITIC_MANIFEST"
```

先观察完成初始化、开始采样/更新，并生成检查点；确认使用 cuda 而非 CPU。按 Ctrl+B 再按 D 分离，之后可断开 SSH。重新连接使用：

```bash
tmux attach -t tjoint
```

若只是想先验证完整训练链，可在正式训练前使用 `--total-timesteps 128` 跑一个独立短运行；它会生成独立日志，不作为正式结果。这一步可选，不是增加实验版本。不要在运行中编辑评分或权重。

**10. 常见问题**

- `Refusing to run ... root`：切换普通用户运行训练与模拟器。
- `VK_ERROR...` / 找不到物理设备：检查 NVIDIA 图形能力、Vulkan ICD 和平台容器配置；CUDA 可用不代表 Vulkan 可用。
- 找不到 calibrated no-dynamics manifest：资产未上传或清单权重路径仍指向旧服务器。使用原实验清单及原权重，不要随便选别的模型。
- 动力学哈希不匹配：应复制原清单的原始字节，不重新导出或改写参数。
- ResNet 路径不存在：上传 best.pt，或传入 `--pretrained-checkpoint /实际路径/best.pt`。
- CUDA 架构警告后使用 CPU：确认上传了本次修正的 train_routeaware.py，并执行第 7 步，检查实际错误。
- 依赖安装冲突：确认当前 Python 是 3.7.16，使用项目脚本设置的 pip/setuptools/wheel，不在镜像原 Python 3.10 环境混装。
- 不要直接使用旧迁移文档最后的 train_mappo.py 或 run_cleanrl_mappo_server_fresh.sh；它们针对旧实验。本次始终使用 train_tjunction2npc_mappo_simplified_joint.py。

本文依据仓库代码整理，服务器网络、GPU 图形权限及模型资产仍须按上述步骤在实际实例验证。
