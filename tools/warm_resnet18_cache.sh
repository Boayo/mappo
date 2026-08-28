#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${CLEANRL_MAPPO_ENV_NAME:-${1:-amac-mappo37}}"
REPO_ROOT="${CLEANRL_MAPPO_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

CONDA_BASE="$(conda info --base)"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
set -u

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

python - <<'PY'
from torchvision.models import ResNet18_Weights, resnet18

resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
print("resnet18 weights cached")
PY
