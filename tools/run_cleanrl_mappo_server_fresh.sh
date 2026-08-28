#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${CLEANRL_MAPPO_ENV_NAME:-amac-mappo37}"
REPO_ROOT="${CLEANRL_MAPPO_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CARLA_SERVER_PATH="${CARLA_SERVER:-}"

if [[ -z "${CARLA_SERVER_PATH}" ]]; then
  echo "Set CARLA_SERVER before running this script." >&2
  exit 1
fi
if [[ ! -e "${CARLA_SERVER_PATH}" ]]; then
  echo "CARLA_SERVER does not exist: ${CARLA_SERVER_PATH}" >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
set -u

cd "${REPO_ROOT}"
export CARLA_SERVER="${CARLA_SERVER_PATH}"
export CARLA_OUT="${CARLA_OUT:-$HOME/carla_out}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

python - <<'PY'
import importlib

module = importlib.import_module("scripts.train_mappo")
argv = module.build_script_argv(["scripts/train_mappo.py"])
print("Launching fresh ResNet training with:")
print("\n".join(argv))
PY

exec python scripts/train_mappo.py
