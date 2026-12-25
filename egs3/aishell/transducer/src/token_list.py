"""Write the character token list of AISHELL-1 from the training transcripts."""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

from egs3.aishell.transducer.dataset.dataset import AishellDataset


def write_token_list(path: Path, dump_root: str | None = None) -> int:
    """Write ``tokens.txt`` in ESPnet's order and return the number of tokens.

    Args:
        path: Output file.
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.
    """
    dataset = AishellDataset(split="train", dump_root=dump_root)
    counts = collections.Counter()
    for text in dataset.iter_field("text"):
        counts.update(text)
    characters = sorted(counts, key=lambda c: (-counts[c], c))
    tokens = ["<blank>", "<unk>", *characters, "<sos/eos>"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{token}\n" for token in tokens), encoding="utf-8")
    return len(tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/char/tokens.txt"))
    args = parser.parse_args()
    print(f"{args.output}: {write_token_list(args.output)} tokens")
