#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-amac-mappo37}"
REPO_ROOT="${CLEANRL_MAPPO_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export REPO_ROOT
PIP_VERSION="${CLEANRL_MAPPO_PIP_VERSION:-23.2.1}"
SETUPTOOLS_VERSION="${CLEANRL_MAPPO_SETUPTOOLS_VERSION:-65.5.0}"
WHEEL_VERSION="${CLEANRL_MAPPO_WHEEL_VERSION:-0.38.4}"

# Optional: point this to a locally uploaded CARLA wheel when the server
# cannot access PyPI or when you want an exact cp37 wheel match.
CARLA_WHEEL_PATH="${CARLA_WHEEL_PATH:-}"

CONDA_BASE="$(conda info --base)"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  set -u
  echo "Conda env ${ENV_NAME} already exists."
else
  set -u
  conda create -n "${ENV_NAME}" python=3.7.16 -y
fi

set +u
conda activate "${ENV_NAME}"
set -u

# Gym 0.19.0 metadata generation is incompatible with newer setuptools.
# Keep the build toolchain on a known-good combination before installing requirements.
python -m pip install --upgrade \
  "pip==${PIP_VERSION}" \
  "setuptools==${SETUPTOOLS_VERSION}" \
  "wheel==${WHEEL_VERSION}"

REQ_FILE="$(mktemp)"
trap 'rm -f "${REQ_FILE}"' EXIT
grep -Ev '^(carla|torch|torchvision)==.*$' "${REPO_ROOT}/requirements.txt" > "${REQ_FILE}"
python -m pip install -r "${REQ_FILE}"

# Re-pin torch/torchvision to the versions used by the current mainline.
python -m pip install --force-reinstall \
  torch==1.13.1 \
  torchvision==0.14.1 \
  --index-url https://download.pytorch.org/whl/cu117

if [[ -n "${CARLA_WHEEL_PATH}" ]]; then
  echo "Installing CARLA from local wheel: ${CARLA_WHEEL_PATH}"
  python -m pip install --force-reinstall "${CARLA_WHEEL_PATH}"
else
  echo "Installing CARLA from package index"
  python -m pip install --force-reinstall carla==0.9.13
fi

echo
echo "Verifying imports..."
python - <<'PY'
import os
import sys
from pathlib import Path

repo_root = Path(os.environ["REPO_ROOT"])
src_root = repo_root / "src"
for path in (str(repo_root), str(src_root)):
    if path not in sys.path:
        sys.path.insert(0, path)

import gym
import torch
import torchvision
import carla
import pygame
import cv2
import shapely
import py_trees
from research.offline_critic_pretrain.phase2_common import DEFAULT_VEHICLE_DYNAMICS

print("python ok")
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("carla import: ok")
print("offline critic assets import: ok", sorted(DEFAULT_VEHICLE_DYNAMICS))
PY

echo
echo "Environment ready: ${ENV_NAME}"
echo "Next steps:"
echo "  source tools/enter_cleanrl_mappo_server_env.sh /abs/path/CARLA_0.9.13/CarlaUE4.sh ${ENV_NAME} ${REPO_ROOT}"
echo "  bash tools/warm_resnet18_cache.sh ${ENV_NAME}"
echo "  bash tools/smoke_test_cleanrl_mappo_server.sh ${ENV_NAME} \"\$CARLA_SERVER\""
echo "  bash tools/run_cleanrl_mappo_server_fresh.sh"
echo
echo "Pinned bootstrap tooling for gym==0.19.0:"
echo "  pip==${PIP_VERSION}"
echo "  setuptools==${SETUPTOOLS_VERSION}"
echo "  wheel==${WHEEL_VERSION}"
echo
echo "If the server cannot download CARLA from PyPI, upload the wheel and run:"
echo "  CARLA_WHEEL_PATH=/path/to/carla-0.9.13-cp37-cp37m-manylinux_2_27_x86_64.whl bash tools/setup_cleanrl_mappo_server.sh ${ENV_NAME}"
