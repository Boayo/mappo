#!/usr/bin/env bash
set -euo pipefail
: "${CARLA_ROOT:?Set CARLA_ROOT to the installed CARLA_0.9.13 directory}"
if [[ "$(id -u)" == "0" ]]; then
  echo "CARLA must run as an ordinary user." >&2
  exit 1
fi
# Legacy filename retained for existing deployments; launch visibly.
exec bash "${CARLA_ROOT}/CarlaUE4.sh" -windowed -nosound "$@"
