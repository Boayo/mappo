"""Train the paper-adapted baseline; --dry-run needs no CARLA/TensorFlow."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for location in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(location))
# Ray workers start fresh interpreters; sys.path changes alone are not inherited.
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(ROOT / "src"), str(ROOT)] +
    ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))

from amacollision_baseline.training import main

if __name__ == "__main__":
    main()
