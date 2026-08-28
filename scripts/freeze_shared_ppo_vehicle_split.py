from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from research.offline_critic_pretrain.freeze_vehicle_split import main


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.extend(
            [
                "--dynamics-manifest",
                str(_REPO_ROOT / "artifacts/shared_ppo_v1/dynamics/vehicle_dynamics_manifest_v3.json"),
                "--route-bank",
                str(_REPO_ROOT / "research/offline_critic_pretrain/assets/shared_ppo_v1/town03_route_bank_v1.json"),
                "--output",
                str(_REPO_ROOT / "artifacts/shared_ppo_v1/vehicle_split_8_2_4_v1.json"),
            ]
        )
    main()
