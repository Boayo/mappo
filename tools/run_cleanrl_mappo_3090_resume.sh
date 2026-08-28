#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${CLEANRL_MAPPO_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ENV_NAME="${CLEANRL_MAPPO_ENV_NAME:-cleanrl-mappo3090}"
CHECKPOINT="${CLEANRL_MAPPO_RESUME:-}"
ENV_ID="${CLEANRL_MAPPO_ENV_ID:-Town03I3C2_measure_continuous-v0}"
NPC_REWARD_VERSION="${CLEANRL_MAPPO_NPC_REWARD_VERSION:-advrs_hybrid}"
TOTAL_TIMESTEPS="${CLEANRL_MAPPO_TOTAL_TIMESTEPS:-200000}"

if [[ -z "${CHECKPOINT}" ]]; then
  echo "Set CLEANRL_MAPPO_RESUME to an explicit checkpoint before using this resume helper." >&2
  echo "The historical 20260405_231153 checkpoint is an older scratch_cnn run and is not the default resume source for the fresh ResNet migration path." >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
set -u

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
python -m cleanrl_mappo.cli.train \
  --resume "${CHECKPOINT}" \
  --env-id "${ENV_ID}" \
  --npc-reward-version "${NPC_REWARD_VERSION}" \
  --cuda \
  --total-timesteps "${TOTAL_TIMESTEPS}" \
  "$@"
