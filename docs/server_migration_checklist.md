# Server Migration Checklist

This checklist is for the current `cleanrl_mappo` fresh-training path on the lab server:

- `env_id = Town03I3C2_measure_continuous-v0`
- `npc_reward_version = advrs_hybrid`
- `image_encoder_variant = resnet18_frozen`
- `frame_stack = 3`
- `torch==1.13.1`
- `torchvision==0.14.1`
- `carla==0.9.13`
- bootstrap install tools pinned for legacy gym:
  - `pip==23.2.1`
  - `setuptools==65.5.0`
  - `wheel==0.38.4`

Important:

- `scripts/train_mappo.py` already defaults to `advrs_hybrid + resnet18_frozen + frame_stack=3`.
- Do not use `logs/cleanrl_mappo/tjunction2npc_advrs_hybrid_mappo_20260405_231153/checkpoints/latest.pt` for this migration path.
- That historical checkpoint is an older `scratch_cnn` run, not a ResNet checkpoint.

## 1. Upload the repo

Use the current SFTP setup. Large training artifacts are already excluded in:

- [sftp.json](/home/ubuntu22/mappo/.vscode/sftp.json)

Upload at least:

- `src/`
- `scripts/`
- `tools/`
- `research/offline_critic_pretrain/`
- `requirements.txt`
- `setup.py`
- `docs/`

Do not upload old `logs/**`, `checkpoints/**`, or `*.pt` files as the active training input.

## 2. Create the environment

From the repo root on the server:

```bash
cd /home/simplexity/zxr/mappo
bash tools/setup_cleanrl_mappo_server.sh amac-mappo37
```

If the server cannot fetch CARLA from PyPI, upload the CARLA cp37 wheel first and run:

```bash
cd /home/simplexity/zxr/mappo
CARLA_WHEEL_PATH=/path/to/carla-0.9.13-cp37-cp37m-manylinux_2_27_x86_64.whl \
bash tools/setup_cleanrl_mappo_server.sh amac-mappo37
```

## 3. Configure the runtime

Recommended in every new shell or `tmux` session:

```bash
cd /home/simplexity/zxr/mappo
source tools/enter_cleanrl_mappo_server_env.sh /abs/path/CARLA_0.9.13/CarlaUE4.sh
```

That one command activates `amac-mappo37`, switches to the repo root, and exports `CARLA_SERVER`, `CARLA_OUT`, and `PYTHONPATH`.

## 4. Warm the ResNet cache

```bash
cd /home/simplexity/zxr/mappo
bash tools/warm_resnet18_cache.sh amac-mappo37
```

If this step fails, fix network access or pre-populate the torch model cache before training.

## 5. Smoke-test the server environment

```bash
cd /home/simplexity/zxr/mappo
bash tools/smoke_test_cleanrl_mappo_server.sh amac-mappo37 "$CARLA_SERVER"
```

This script checks:

- `scripts/train_mappo.py` and `scripts/evaluate_mappo.py` compile
- `python -m cleanrl_mappo.cli.train --help` works
- `python scripts/train_mappo.py --help` works
- the resolved default argv includes:
  - `--npc-reward-version advrs_hybrid`
  - `--image-encoder-variant resnet18_frozen`
  - `--frame-stack 3`

## 6. Start a fresh ResNet run

Recommended flow:

```bash
tmux new -s cleanrl_mappo
cd /home/simplexity/zxr/mappo
source tools/enter_cleanrl_mappo_server_env.sh /abs/path/CARLA_0.9.13/CarlaUE4.sh
bash tools/run_cleanrl_mappo_server_fresh.sh
```

That helper activates the conda env, injects `PYTHONPATH`, prints the resolved training argv, and launches:

```bash
python scripts/train_mappo.py
```

## 7. Validate the first server run

Once the first `latest.pt` exists, validate the latest ResNet run:

```bash
cd /home/simplexity/zxr/mappo
source tools/enter_cleanrl_mappo_server_env.sh /abs/path/CARLA_0.9.13/CarlaUE4.sh
PYTHONPATH=src python -m cleanrl_mappo.cli.validate_server_run
```

The validator looks for the newest directory matching:

```text
tjunction2npc_advrs_hybrid_resnet18_frozen_fs3_mappo_*
```

and verifies both `config.json` and `checkpoints/latest.pt` contain:

- `env_id = Town03I3C2_measure_continuous-v0`
- `npc_reward_version = advrs_hybrid`
- `image_encoder_variant = resnet18_frozen`
- `frame_stack = 3`

## Common migration pitfalls

- `torchvision` missing:
  - install `torchvision==0.14.1`
- `carla` missing:
  - install `carla==0.9.13`
- `gym==0.19.0` fails during metadata generation:
  - use the updated setup script, which pins compatible `pip/setuptools/wheel` before installing requirements
- ResNet weights cannot download:
  - run `bash tools/warm_resnet18_cache.sh ...` on a machine with internet, or sync the torch cache
- `CARLA_SERVER` not set:
  - source `tools/enter_cleanrl_mappo_server_env.sh /abs/path/CARLA_0.9.13/CarlaUE4.sh`
- CARLA starts but training cannot connect:
  - verify the server machine can launch CARLA with the expected X11/display setup
- checkpoint confusion:
  - the old `20260405_231153` run is `scratch_cnn`, so it is not the resume source for this ResNet migration
