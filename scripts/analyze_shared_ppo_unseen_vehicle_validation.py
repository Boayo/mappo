"""Generate paper-ready paired unseen-vehicle Critic statistics."""
from __future__ import annotations

import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from research.offline_critic_pretrain.unseen_vehicle_paired_validation import (
    analysis_main,
)


if __name__ == "__main__":
    analysis_main()
