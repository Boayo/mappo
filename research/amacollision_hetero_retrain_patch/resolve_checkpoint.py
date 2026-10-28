#!/usr/bin/env python
"""Print the checkpoint path recorded by a training run."""
from __future__ import print_function

import json
import sys


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: resolve_checkpoint.py final_checkpoint.json")
    with open(sys.argv[1], "r") as handle:
        metadata = json.load(handle)
    checkpoint_path = metadata.get("checkpoint_path")
    if not checkpoint_path:
        raise SystemExit("checkpoint_path is missing from %s" % sys.argv[1])
    print(checkpoint_path)


if __name__ == "__main__":
    main()
