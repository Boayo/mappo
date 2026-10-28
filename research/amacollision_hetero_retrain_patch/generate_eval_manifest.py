#!/usr/bin/env python
"""Create the paired 500-case evaluation manifest for both systems."""
from __future__ import print_function

import argparse
import csv


def write_manifest(path, seed_start=202700):
    case_id = 0
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "ego_target_speed", "repeat_id", "evaluation_seed"])
        for speed in (4, 5, 6, 7, 8):
            for repeat_id in range(100):
                writer.writerow([case_id, speed, repeat_id, seed_start + case_id])
                case_id += 1
    return case_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_csv")
    parser.add_argument("--seed-start", type=int, default=202700)
    args = parser.parse_args()
    rows = write_manifest(args.output_csv, args.seed_start)
    if rows != 500:
        raise RuntimeError("expected 500 cases, wrote %d" % rows)
    print("wrote %d cases to %s" % (rows, args.output_csv))
