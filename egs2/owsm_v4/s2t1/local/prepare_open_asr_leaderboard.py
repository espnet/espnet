#!/usr/bin/env python3
"""Prepare the public Open ASR Leaderboard English test sets in Kaldi format.

Downloads the 7 public English short-form datasets averaged by the Hugging Face
Open ASR Leaderboard and writes standard ESPnet s2t1 Kaldi directories under
``<output_dir>/openasr_<name>`` (``wav.scp``, ``text``, ``text.prev``,
``text.ctc``, ``utt2spk``, ``spk2utt``).

Audio columns are kept undecoded in ``datasets`` and read with ``soundfile``
(resampled to 16 kHz mono with ``librosa``) to avoid ``torchcodec`` build
mismatches. For chunked datasets with session-level references
(``Earnings22-Cleaned-AA-chunked``), each chunk is written as an utterance and
``utt2session`` / ``session_text`` are written alongside it so ``local/score.sh``
merges chunk hypotheses per session before computing corpus WER.
"""

import argparse
import io
import re
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile

# (short_name, hf_repo, hf_config, split, is_chunked)
DATASETS: List[Tuple[str, str, str, str, bool]] = [
    ("ami_cleaned", "hf-audio/open-asr-leaderboard", "ami_cleaned", "test", False),
    (
        "earnings22_chunked",
        "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked",
        "",
        "test",
        True,
    ),
    (
        "gigaspeech_cleaned",
        "hf-audio/open-asr-leaderboard",
        "gigaspeech_cleaned",
        "test",
        False,
    ),
    ("monsoon_en_in", "VoiceArena/Monsoon_en_IN_test", "", "test", False),
    ("spgispeech", "hf-audio/open-asr-leaderboard", "spgispeech", "test", False),
    ("urgent2024", "hf-audio/open-asr-leaderboard", "urgent2024", "test", False),
    (
        "voxpopuli_cleaned_aa",
        "hf-audio/open-asr-leaderboard",
        "voxpopuli_cleaned_aa",
        "test",
        False,
    ),
]


def sanitize_id(text: str) -> str:
    """Replace characters unsafe in Kaldi utterance/speaker IDs."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "utt"


def read_audio_16k(audio: dict) -> np.ndarray:
    """Decode an undecoded Hugging Face Audio dict into a 16 kHz mono float32 array."""
    src = io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"]
    wav, sr = soundfile.read(src, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav.astype(np.float32)


def get_text_field(row: dict) -> str:
    """Extract the reference transcript string from a leaderboard dataset row."""
    for key in ("text", "transcription", "sentence", "normalized_text"):
        val = row.get(key)
        if isinstance(val, str):
            return " ".join(val.split())
    return ""


def prepare_dataset(
    name: str,
    repo: str,
    config: str,
    split: str,
    is_chunked: bool,
    output_dir: Path,
    audio_dir: Path,
    normalizer=None,
) -> None:
    """Prepare one Open ASR Leaderboard dataset in Kaldi format."""
    from datasets import Audio, load_dataset

    data_dir = output_dir / f"openasr_{name}"
    wav_dir = audio_dir / f"openasr_{name}"
    data_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    load_kwargs = {"split": split}
    if config:
        ds = load_dataset(repo, config, **load_kwargs)
    else:
        ds = load_dataset(repo, **load_kwargs)
    ds = ds.cast_column("audio", Audio(decode=False))

    entries: List[Tuple[str, Path, str]] = []
    utt2session: List[Tuple[str, str, int]] = []
    session_text: Dict[str, str] = {}

    for idx, row in enumerate(ds):
        ref = get_text_field(row)
        if not ref:
            continue
        if normalizer is not None and not normalizer(ref).strip():
            continue

        if is_chunked:
            session_id = sanitize_id(
                row.get("file_id", row.get("session_id", f"session_{idx}"))
            )
            chunk_idx = int(row.get("chunk_index", row.get("chunk_id", idx)))
            utt_id = f"{session_id}_{chunk_idx:05d}"
            utt2session.append((utt_id, session_id, chunk_idx))
            session_text.setdefault(session_id, ref)
        else:
            utt_id = f"{name}_{idx:06d}"

        wav_path = (wav_dir / f"{utt_id}.flac").resolve()
        if not wav_path.is_file():
            wav = read_audio_16k(row["audio"])
            soundfile.write(str(wav_path), wav, 16000, format="FLAC")
        entries.append((utt_id, wav_path, ref))

    entries.sort(key=lambda x: x[0])

    with (
        (data_dir / "wav.scp").open("w", encoding="utf-8") as f_wav,
        (data_dir / "text").open("w", encoding="utf-8") as f_text,
        (data_dir / "text.prev").open("w", encoding="utf-8") as f_prev,
        (data_dir / "text.ctc").open("w", encoding="utf-8") as f_ctc,
        (data_dir / "utt2spk").open("w", encoding="utf-8") as f_u2s,
        (data_dir / "spk2utt").open("w", encoding="utf-8") as f_s2u,
    ):
        for utt_id, wav_path, ref in entries:
            f_wav.write(f"{utt_id} {wav_path}\n")
            f_text.write(f"{utt_id} {ref}\n")
            f_prev.write(f"{utt_id} <na>\n")
            f_ctc.write(f"{utt_id} {ref}\n")
            f_u2s.write(f"{utt_id} {utt_id}\n")
            f_s2u.write(f"{utt_id} {utt_id}\n")

    if is_chunked:
        utt2session.sort(key=lambda x: (x[1], x[2], x[0]))
        with (data_dir / "utt2session").open("w", encoding="utf-8") as f_u2sess:
            for utt_id, session_id, chunk_idx in utt2session:
                f_u2sess.write(f"{utt_id} {session_id} {chunk_idx}\n")
        with (data_dir / "session_text").open("w", encoding="utf-8") as f_stext:
            for session_id in sorted(session_text):
                f_stext.write(f"{session_id} {session_text[session_id]}\n")

    print(f"Prepared {data_dir}: {len(entries)} utterances", flush=True)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data"),
        help="Root directory for Kaldi data directories (default: data)",
    )
    parser.add_argument(
        "--audio_dir",
        type=Path,
        default=Path("downloads/open_asr_leaderboard_audio"),
        help="Directory to store extracted 16 kHz FLAC files",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[d[0] for d in DATASETS],
        choices=[d[0] for d in DATASETS],
        help="Subset of Open ASR Leaderboard datasets to prepare",
    )
    return parser


def main() -> None:
    args = get_parser().parse_args()
    normalizer = None
    try:
        from whisper.normalizers import EnglishTextNormalizer

        normalizer = EnglishTextNormalizer()
    except ImportError:
        pass

    selected = set(args.datasets)
    for name, repo, config, split, is_chunked in DATASETS:
        if name in selected:
            prepare_dataset(
                name=name,
                repo=repo,
                config=config,
                split=split,
                is_chunked=is_chunked,
                output_dir=args.output_dir,
                audio_dir=args.audio_dir,
                normalizer=normalizer,
            )


if __name__ == "__main__":
    main()
