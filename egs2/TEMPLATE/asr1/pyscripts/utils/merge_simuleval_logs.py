#!/usr/bin/env python3
"""Merge the instances.log files of a split SimulEval run into one file."""

import argparse
import json
from pathlib import Path


def merge_logs(src: Path, nj: int, dst: Path) -> int:
    """Write the instances of src/out.1 ... src/out.nj to dst.

    Each job counts its instances from 0. SimulEval stores the instances by
    index when it scores a log, so they are numbered again here.

    Args:
        src: Directory with the output directories of the jobs.
        nj: Number of jobs.
        dst: The merged log.

    Returns:
        The number of instances.

    Raises:
        RuntimeError: If a job did not finish all sentences of its split.
    """
    instances = []
    for job in range(1, nj + 1):
        with open(src / f"out.{job}" / "instances.log", encoding="utf-8") as f:
            logs = [json.loads(line) for line in f]
        with open(src / f"split{nj}" / f"source.{job}", encoding="utf-8") as f:
            n_source = sum(1 for _ in f)
        if len(logs) != n_source:
            raise RuntimeError(f"job {job}: {len(logs)} of {n_source} sentences")
        instances.extend(logs)

    with open(dst, "w", encoding="utf-8") as f:
        for index, instance in enumerate(instances):
            instance["index"] = index
            f.write(json.dumps(instance) + "\n")
    return len(instances)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--nj", type=int, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    print(f"{merge_logs(args.src, args.nj, args.dst)} sentences")


if __name__ == "__main__":
    main()
