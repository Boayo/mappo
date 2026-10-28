#!/usr/bin/env bash
# Called by the existing CARLA supervisor; forward its port/quality flags.
set -euo pipefail

TJ_CARLA_DIR="${TJ_CARLA_DIR:-/mappo/tjunction_run/CARLA_0.9.13}"
TJ_CARLA_BINARY="${TJ_CARLA_DIR}/CarlaUE4.sh"
if [[ ! -f "${TJ_CARLA_BINARY}" ]]; then
  echo "CARLA not installed at ${TJ_CARLA_BINARY}. Finish the transfer or set TJ_CARLA_DIR." >&2
  exit 1
fi
if [[ "$(id -u)" == "0" ]]; then
  echo "Run training as the ordinary mappo user; CARLA must not run as root." >&2
  exit 1
fi
exec bash "${TJ_CARLA_BINARY}" -RenderOffScreen "$@"
