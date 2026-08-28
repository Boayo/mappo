#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
for _path in (str(ROOT), str(SRC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cleanrl_mappo.cli.scene_sweep import main


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.extend(["--plot", "--export-paper", "--skip-existing"])
    main()
