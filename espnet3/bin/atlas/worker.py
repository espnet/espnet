"""Internal entry point for graph-node worker jobs."""

from __future__ import annotations

import argparse

from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime


def main() -> int:
    """Run one graph node as a submitted job and map its result to an exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-dir", required=True)
    parser.add_argument("--recipe-dir", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--trial-id")
    parser.add_argument("--attempt-id", default="attempt_000000")
    args = parser.parse_args()
    runtime = AtlasGraphRuntime.load(args.study_dir, args.recipe_dir)
    result = runtime.run_worker_node(
        node_name=args.node,
        run_id=args.run_id,
        trial_id=args.trial_id,
        attempt_id=args.attempt_id,
    )
    return 0 if result.status not in {"failure", "timeout"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
