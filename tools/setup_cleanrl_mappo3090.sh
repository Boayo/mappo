#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-cleanrl-mappo3090}"
REPO_ROOT="${CLEANRL_MAPPO_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PIP_VERSION="${CLEANRL_MAPPO_PIP_VERSION:-23.2.1}"
SETUPTOOLS_VERSION="${CLEANRL_MAPPO_SETUPTOOLS_VERSION:-65.5.0}"
WHEEL_VERSION="${CLEANRL_MAPPO_WHEEL_VERSION:-0.38.4}"

CONDA_BASE="$(conda info --base)"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
set -u
conda create -n "${ENV_NAME}" python=3.8 -y

set +u
conda activate "${ENV_NAME}"
set -u

python -m pip install --upgrade \
  "pip==${PIP_VERSION}" \
  "setuptools==${SETUPTOOLS_VERSION}" \
  "wheel==${WHEEL_VERSION}"

REQ_FILE="$(mktemp)"
trap 'rm -f "${REQ_FILE}"' EXIT
grep -Ev '^(carla|torch|torchvision)==.*$' "${REPO_ROOT}/requirements.txt" > "${REQ_FILE}"
python -m pip install -r "${REQ_FILE}"
python -m pip install --force-reinstall \
  torch==1.13.1 \
  torchvision==0.14.1 \
  torchaudio==0.13.1 \
  --index-url https://download.pytorch.org/whl/cu117
python -m pip install carla==0.9.13

echo "Environment ready: ${ENV_NAME}"
echo "Next step:"
echo "  cd ${REPO_ROOT}"
echo "  conda activate ${ENV_NAME}"
echo "  PYTHONPATH=src python -m cleanrl_mappo.cli.check_3090_env"
