"""Tokenizer training text of the Mini AN4 transducer recipe."""

from __future__ import annotations

from pathlib import Path


def gather_training_text(manifest_path: str | Path) -> list[str]:
    """Return the transcripts of a ``utt_id<TAB>wav_path<TAB>text`` manifest."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    texts = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        columns = line.split("\t", maxsplit=2)
        if len(columns) != 3:
            raise ValueError(f"Invalid manifest line: {line}")
        texts.append(columns[2])
    if not texts:
        raise RuntimeError(f"No text found in manifest: {manifest_path}")
    return texts
