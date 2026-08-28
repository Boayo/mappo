#!/usr/bin/env bash

# Source this file from an interactive shell:
#   source tools/enter_cleanrl_mappo_server_env.sh /abs/path/CARLA_0.9.13/CarlaUE4.sh
#
# Optional:
#   source tools/enter_cleanrl_mappo_server_env.sh /abs/path/CARLA_0.9.13/CarlaUE4.sh amac-mappo37 /custom/repo/root

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Source this script instead of executing it:" >&2
  echo "  source tools/enter_cleanrl_mappo_server_env.sh /abs/path/CARLA_0.9.13/CarlaUE4.sh" >&2
  exit 1
fi

set -euo pipefail

CARLA_SERVER_PATH="${1:-${CARLA_SERVER:-}}"
ENV_NAME="${2:-${CLEANRL_MAPPO_ENV_NAME:-amac-mappo37}}"
REPO_ROOT="${3:-${CLEANRL_MAPPO_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"

if [[ -z "${CARLA_SERVER_PATH}" ]]; then
  echo "Pass the absolute CarlaUE4.sh path as the first argument, or pre-set CARLA_SERVER." >&2
  return 1
fi
if [[ ! -e "${CARLA_SERVER_PATH}" ]]; then
  echo "CARLA_SERVER does not exist: ${CARLA_SERVER_PATH}" >&2
  return 1
fi

CONDA_BASE="$(conda info --base)"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
set -u

cd "${REPO_ROOT}"
export CLEANRL_MAPPO_REPO_ROOT="${REPO_ROOT}"
export CLEANRL_MAPPO_ENV_NAME="${ENV_NAME}"
export CARLA_SERVER="${CARLA_SERVER_PATH}"
export CARLA_OUT="${CARLA_OUT:-$HOME/carla_out}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "Activated ${ENV_NAME}"
echo "Repo root: ${REPO_ROOT}"
echo "CARLA_SERVER: ${CARLA_SERVER}"
echo "CARLA_OUT: ${CARLA_OUT}"
