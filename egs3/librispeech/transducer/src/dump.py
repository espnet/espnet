"""Dump the raw LibriSpeech corpus to the omniio layout the recipe reads.

``python -m egs3.librispeech.transducer.src.dump --source_dir <LibriSpeech>``
writes ``audio/librispeech/<split>`` and ``text/librispeech/<split>`` under the
dump root, with the options of the LibriSpeech 100h builder. Splits already
dumped are skipped.
"""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from egs3.librispeech_100.esp2_asr.dataset.dataset import _scan_split
from egs3.librispeech_100.esp2_asr.dataset.omniio.builder import _CFG, CORPUS
from espnet3.components.data.omniio_dataset import (
    dump_blob,
    get_blob_dir,
    is_blob_dumped,
    resolve_dump_root,
)

SPLITS = (
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
    "dev-clean",
    "dev-other",
    "test-clean",
    "test-other",
)


def dump(
    source_dir: str,
    dump_root: Optional[str] = None,
    splits: Sequence[str] = SPLITS,
    num_workers: int = 8,
) -> None:
    """Dump the audio and transcripts of each split.

    Args:
        source_dir: The ``LibriSpeech`` directory holding one directory a split.
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.
        splits: Splits to dump.
        num_workers: ``Blob.append`` worker processes; 0 runs in-process.

    Raises:
        RuntimeError: If a split has no utterance under ``source_dir``.

    """
    root = resolve_dump_root(dump_root)
    options = _CFG["dump"]
    for split in splits:
        audio_dir = get_blob_dir(root, "audio", CORPUS, split)
        text_dir = get_blob_dir(root, "text", CORPUS, split)
        if is_blob_dumped(audio_dir) and is_blob_dumped(text_dir):
            continue
        examples = _scan_split(Path(source_dir) / split)
        ids = [example.utt_id for example in examples]
        dump_blob(
            audio_dir,
            "audio",
            [str(example.audio_path) for example in examples],
            ids,
            num_workers=num_workers,
            **dict(options["audio"] or {}),
        )
        dump_blob(
            text_dir,
            "text",
            [example.text for example in examples],
            ids,
            num_workers=num_workers,
            **dict(options["text"] or {}),
        )


def main(argv=None) -> None:
    """Run :func:`dump` from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", required=True, help="LibriSpeech directory")
    parser.add_argument("--dump_root", help="Default: $OMNIIO_DUMP_ROOT")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--num_workers", type=int, default=8)
    dump(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
