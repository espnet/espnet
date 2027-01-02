#!/usr/bin/env python3
r"""Make a spectrogram video with a moving cursor and labeled transcript rows.

The video shows the spectrogram of one audio clip, a cursor that moves with
the audio, and N transcript rows under it (for example the reference and the
output of one or more models). Words of rows 2..N that differ from the first
row are highlighted: a word is highlighted when a word-level Levenshtein
alignment to row 1 marks it as substituted or inserted, and a ``·`` marks the
place of a row-1 word that the row leaves out. Nothing is decoded here: the
transcripts are given as text.

The figure is drawn with matplotlib; ffmpeg adds the cursor and the audio
and writes an H.264/AAC MP4. ffmpeg must be on PATH (or pass ``--ffmpeg``).

Usage (from the recipe directory)::

    python src/make_clip_video.py --audio clip.wav \\
        --row "Reference=ekinhonhi kili mu ibbanga" \\
        --row "Model=ekinhonhi kili mwibbanga" \\
        --out clip.mp4

    # Only the first 8.28 s of the audio, with a footer line:
    python src/make_clip_video.py --audio clip.wav --end 8.28 \\
        --row "Reference=..." --row "Joint decoding=..." \\
        --footer "Corpus name, licence" --out clip_8s.mp4

``--audio`` is any file soundfile can read (WAV, FLAC, MP3). Use one
``--row`` per transcript, ``LABEL=TEXT``; the first row is the one the others
are compared with. When the audio is cut with ``--start``/``--end``, give
only the words spoken in that span (word times can be obtained with ESPnet's
CTC segmentation, ``espnet2.bin.asr_align``).

Do not publish a video of a corpus clip unless the corpus licence allows it,
and credit the corpus as the licence requires (``--footer``).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

#: Okabe-Ito colours: label and text of row 1, of the other rows, highlight.
FIRST_COLOR = "#222222"
OTHER_COLOR = "#0072B2"
HIGHLIGHT = "#D55E00"


def align_words(first: list[str], other: list[str]) -> list[tuple[str, str | None]]:
    """Align ``other`` to ``first`` word by word (Levenshtein, unit costs).

    Args:
        first: Words of the row everything is compared with.
        other: Words of another row.

    Returns:
        One ``(tag, word)`` per alignment step, in order: ``("same", w)``,
        ``("sub", w)`` and ``("ins", w)`` carry a word of ``other``;
        ``("del", None)`` marks a word of ``first`` missing from ``other``.

    Examples:
        >>> align_words("a b c".split(), "a x c d".split())
        [('same', 'a'), ('sub', 'x'), ('same', 'c'), ('ins', 'd')]
        >>> align_words("a b c".split(), "a c".split())
        [('same', 'a'), ('del', None), ('same', 'c')]
    """
    n, m = len(first), len(other)
    cost = np.zeros((n + 1, m + 1), dtype=np.int64)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(
                cost[i - 1, j - 1] + (first[i - 1] != other[j - 1]),
                cost[i - 1, j] + 1,
                cost[i, j - 1] + 1,
            )
    steps = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and cost[i, j] == cost[i - 1, j - 1] + (first[i - 1] != other[j - 1])
        ):
            tag = "same" if first[i - 1] == other[j - 1] else "sub"
            steps.append((tag, other[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i, j] == cost[i - 1, j] + 1:
            steps.append(("del", None))
            i -= 1
        else:
            steps.append(("ins", other[j - 1]))
            j -= 1
    return steps[::-1]


def parse_row(value: str) -> tuple[str, str]:
    """Split a ``LABEL=TEXT`` command-line value."""
    label, sep, text = value.partition("=")
    if not sep or not label.strip():
        raise argparse.ArgumentTypeError(f"--row must be LABEL=TEXT, got {value!r}")
    return label.strip(), " ".join(text.split())


def load_audio(path: Path, start: float, end: float | None) -> tuple[np.ndarray, int]:
    """Read ``path`` as mono float32 and cut it to ``[start, end)`` seconds."""
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    first = int(round(start * rate))
    last = len(audio) if end is None else int(round(end * rate))
    if not 0 <= first < last <= len(audio):
        length = len(audio) / rate
        raise ValueError(
            f"--start/--end {start}/{end} s outside the audio (0-{length:.2f} s)"
        )
    return audio[first:last], rate


def draw_background(audio, rate, rows, footer, png, width=1280, height=720, dpi=100):
    """Draw the spectrogram and the transcript rows; return the plot's x/y pixels.

    Returns:
        ``(x0, x1, y0, y1)``: the spectrogram's left/right edges and top/bottom
        edges in pixels from the top-left corner, for the cursor.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    left, right, bottom, top = 0.04, 0.96, 0.55, 0.96
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    ax.specgram(audio, NFFT=512, Fs=rate, noverlap=384, cmap="magma", vmin=-120)
    ax.set_xlim(0, len(audio) / rate)
    ax.set_ylim(0, min(8000, rate / 2))
    ax.axis("off")

    renderer = fig.canvas.get_renderer()
    first_words = rows[0][1].split()
    y = bottom - 0.035
    line_h, size = 0.045, 17
    for k, (label, text) in enumerate(rows):
        color = FIRST_COLOR if k == 0 else OTHER_COLOR
        fig.text(left, y, label, fontsize=12, color=color, fontweight="bold", va="top")
        y -= 0.035
        if k == 0:
            tokens = [("same", w) for w in first_words]
        else:
            tokens = align_words(first_words, text.split())
        x = left
        for tag, word in tokens:
            shown = "·" if tag == "del" else word
            style = dict(fontsize=size, va="top", color=color)
            if tag != "same":
                style.update(color=HIGHLIGHT, fontweight="bold")
            t = fig.text(x, y, shown, **style)
            w = t.get_window_extent(renderer).width / (width)
            if x + w > right and x > left:  # wrap before this word
                x, y = left, y - line_h
                t.set_position((x, y))
            x += w + 0.006
        y -= line_h + 0.01
    if footer:
        fig.text(0.5, 0.02, footer, ha="center", fontsize=12, color="#666666")
    if y < 0.05:
        raise ValueError("The rows do not fit under the spectrogram; shorten them.")
    fig.savefig(png, dpi=dpi)
    plt.close(fig)
    return (
        round(left * width),
        round(right * width),
        round((1 - top) * height),
        round((1 - bottom) * height),
    )


def make_video(audio, rate, png, box, out, ffmpeg="ffmpeg", fps=25):
    """Overlay a moving white cursor on ``png`` and mux the audio into ``out``."""
    x0, x1, y0, y1 = box
    duration = len(audio) / rate
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        sf.write(str(wav), audio, rate)
        cursor = f"color=c=white:s=4x{y1 - y0}:r={fps}"
        x = f"{x0}+({x1}-{x0})*t/{duration:.6f}"
        graph = f"[0:v][1:v]overlay=x='{x}':y={y0}:shortest=1[v]"
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-i",
            str(png),
            "-f",
            "lavfi",
            "-t",
            f"{duration:.6f}",
            "-i",
            cursor,
            "-i",
            str(wav),
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-t",
            f"{duration:.6f}",
            str(out),
        ]
        subprocess.run(cmd, check=True)


def main(argv=None) -> None:
    """Parse the command line and write the video."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audio", type=Path, required=True, help="audio file")
    ap.add_argument(
        "--row",
        type=parse_row,
        action="append",
        required=True,
        help="LABEL=TEXT; repeat; the first row is the reference",
    )
    ap.add_argument("--out", type=Path, required=True, help="output .mp4")
    ap.add_argument("--start", type=float, default=0.0, help="cut start (s)")
    ap.add_argument("--end", type=float, default=None, help="cut end (s)")
    ap.add_argument("--footer", default="", help="line at the bottom, e.g. credit")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable")
    ap.add_argument("--keep-png", action="store_true", help="also write <out>.png")
    a = ap.parse_args(argv)
    if shutil.which(a.ffmpeg) is None:
        raise SystemExit(f"ffmpeg not found: {a.ffmpeg} (install it or pass --ffmpeg)")

    audio, rate = load_audio(a.audio, a.start, a.end)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        png = a.out.with_suffix(".png") if a.keep_png else Path(tmp) / "frame.png"
        box = draw_background(audio, rate, a.row, a.footer, png)
        make_video(audio, rate, png, box, a.out, ffmpeg=a.ffmpeg)
    print(f"wrote {a.out} ({len(audio) / rate:.2f} s, {len(a.row)} rows)")


if __name__ == "__main__":
    main()
