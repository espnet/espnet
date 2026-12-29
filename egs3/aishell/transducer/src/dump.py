"""Dump the raw AISHELL-1 corpus to the omniio layout the recipe reads.

``python -m egs3.aishell.transducer.src.dump --source_dir <dir>`` expects
``<dir>/data_aishell`` with the per-speaker archives of ``wav/`` extracted into
``wav/{train,dev,test}/<speaker>/*.wav``. It writes the audio to
``audio/aishell_1`` under the dump root and copies the transcript next to it.
The ID of an utterance is its path under ``<dir>``, which names its split.
"""

import argparse
import shutil
from pathlib import Path
from typing import Optional

from espnet3.components.data.omniio_dataset import (
    dump_blob,
    get_blob_dir,
    resolve_dump_root,
)

TRANSCRIPT = "aishell_transcript_v0.8.txt"


def dump(
    source_dir: str, dump_root: Optional[str] = None, num_workers: int = 8
) -> None:
    """Dump every waveform and copy the transcript.

    Args:
        source_dir: Directory holding ``data_aishell``.
        dump_root: omniio dump root; defaults to ``$OMNIIO_DUMP_ROOT``.
        num_workers: ``Blob.append`` worker processes; 0 runs in-process.

    Raises:
        FileNotFoundError: If there is no waveform or no transcript.

    """
    source = Path(source_dir)
    corpus = source / "data_aishell"
    waves = sorted(corpus.glob("wav/*/*/*.wav"))
    if not waves:
        raise FileNotFoundError(f"No wav/<split>/<speaker>/*.wav under {corpus}")
    transcript = corpus / "transcript" / TRANSCRIPT
    if not transcript.is_file():
        raise FileNotFoundError(transcript)
    output = get_blob_dir(resolve_dump_root(dump_root), "audio", "aishell_1")
    dump_blob(
        output,
        "audio",
        [str(path) for path in waves],
        [path.relative_to(source).as_posix() for path in waves],
        num_workers=num_workers,
    )
    shutil.copyfile(transcript, output / TRANSCRIPT)


def main(argv=None) -> None:
    """Run :func:`dump` from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", required=True, help="Holds data_aishell")
    parser.add_argument("--dump_root", help="Default: $OMNIIO_DUMP_ROOT")
    parser.add_argument("--num_workers", type=int, default=8)
    dump(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
