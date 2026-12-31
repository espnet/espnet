#!/usr/bin/env python3
"""Get a released OWSM model for fine-tuning.

Links the checkpoint and the feature statistics into ``out_dir``, and the BPE
model and the token list into ``token_dir``, where ``s2t.sh`` looks for them.
"""

import argparse
from pathlib import Path

FILES = ("valid.*.pth", "feats_stats.npz", "bpe.model", "tokens.txt")


def find_one(root: Path, pattern: str) -> Path:
    """Return the only file under ``root`` that matches ``pattern``."""
    found = sorted(root.rglob(pattern))
    if len(found) != 1:
        raise RuntimeError(f"Expected one {pattern} under {root}, found {found}")
    return found[0]


def prepare(model_dir: Path, out_dir: Path, token_dir: Path) -> None:
    """Link the files of ``model_dir``, replacing older links."""
    for pattern, dst_dir in zip(FILES, (out_dir, out_dir, token_dir, token_dir)):
        src = find_one(model_dir, pattern)
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        dst.unlink(missing_ok=True)
        dst.symlink_to(src.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo_id", required=True, help="Hugging Face model")
    parser.add_argument("--revision", required=True, help="Commit of the model")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--token_dir", type=Path, required=True)
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        allow_patterns=[f"*/{pattern}" for pattern in FILES],
    )
    prepare(Path(model_dir), args.out_dir, args.token_dir)


if __name__ == "__main__":
    main()
