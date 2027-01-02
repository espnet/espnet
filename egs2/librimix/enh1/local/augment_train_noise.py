#!/usr/bin/env python3
"""Make the 0.8x and 1.2x speed copies of the WHAM! training noise for LibriMix.

This does the same as scripts/augment_train_noise.py in
https://github.com/JorisCos/LibriMix but calls sox directly. The original
script uses pysndfx, which fails with NumPy >= 2.3.
"""

import argparse
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm.contrib.concurrent import process_map

SPEEDS = {"sp08": 0.8, "sp12": 1.2}
# The input and output rates are equal, so only the speed factor changes the
# signal. 44100 is the rate used by pysndfx.
SOX_FORMAT = ["-t", "f64", "-r", "44100", "-c", "1", "-"]


def change_speed(path, suffix):
    out = path.with_name(f"{path.stem}{suffix}.wav")
    if out.exists():
        return
    audio, rate = sf.read(path, always_2d=True)
    command = ["sox", "-N", "-V1", *SOX_FORMAT, *SOX_FORMAT]
    result = subprocess.run(
        command + ["speed", str(SPEEDS[suffix])],
        input=audio[:, 0].tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    # Rename at the end so that an interrupted run leaves no partial file
    tmp = out.with_suffix(".tmp")
    sf.write(tmp, np.frombuffer(result.stdout), rate, format="WAV")
    tmp.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wham_dir", type=Path, required=True)
    args = parser.parse_args()

    paths = sorted(
        p
        for p in (args.wham_dir / "tr").rglob("*.wav")
        if not p.stem.endswith(tuple(SPEEDS))
    )
    if not paths:
        raise RuntimeError(f"No wav files in {args.wham_dir / 'tr'}")
    for suffix in SPEEDS:
        process_map(partial(change_speed, suffix=suffix), paths, chunksize=10)


if __name__ == "__main__":
    main()
