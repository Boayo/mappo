#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${CLEANRL_MAPPO_ENV_NAME:-${1:-amac-mappo37}}"
REPO_ROOT="${CLEANRL_MAPPO_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CARLA_SERVER_PATH="${CARLA_SERVER:-${2:-}}"

if [[ -z "${CARLA_SERVER_PATH}" ]]; then
  echo "Set CARLA_SERVER or pass the CarlaUE4.sh path as the second argument." >&2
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

python -m py_compile scripts/train_mappo.py scripts/evaluate_mappo.py
python -m cleanrl_mappo.cli.train --help
python scripts/train_mappo.py --help
python - <<'PY'
import importlib

module = importlib.import_module("scripts.train_mappo")
argv = module.build_script_argv(["scripts/train_mappo.py"])
print("\n".join(argv))

required_pairs = {
    "--npc-reward-version": "advrs_hybrid",
    "--image-encoder-variant": "resnet18_frozen",
    "--frame-stack": "3",
}
for flag, expected in required_pairs.items():
    if flag not in argv:
        raise SystemExit(f"missing expected flag: {flag}")
    actual = argv[argv.index(flag) + 1]
    if actual != expected:
        raise SystemExit(f"{flag} expected {expected!r}, got {actual!r}")

print("Resolved argv checks passed")
PY
