"""Right-click entry point for the A2-photo offline ResNet pre-training run."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from pretrain_resnet18_intersection2npc import parse_args, train  # noqa: E402


if __name__ == "__main__":
    # Keep the raw A2 launcher untouched.  This entry point defaults to A2-photo and
    # writes to a separate directory, while still allowing any CLI override.
    if not any(argument == "--augmentation" or argument.startswith("--augmentation=") for argument in sys.argv[1:]):
        sys.argv.extend(["--augmentation", "photo"])
    if not any(argument == "--output-dir" or argument.startswith("--output-dir=") for argument in sys.argv[1:]):
        sys.argv.extend(["--output-dir", "artifacts/resnet_finetune/intersection2npc_resnet18_photoaug"])
    train(parse_args())
