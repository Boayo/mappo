"""Evaluate checkpoints created by train_amacollision_baseline.py."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for location in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(location))
# Ray workers must resolve the same checkout as the driver process.
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(ROOT / "src"), str(ROOT)] +
    ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))

from amacollision_baseline.evaluation import main

if __name__ == "__main__":
    main()
