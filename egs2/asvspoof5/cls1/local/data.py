#!/usr/bin/env python3
##### ASVSPOOF5: task-specific Track 1 TSV/FLAC parser, retained from our original recipe. #####
# Not copied from MELD local/data_prep.py (which reads emotion CSV/video).
# Output contract follows official CLS: wav.scp, text, utt2spk and spk2utt.
"""Prepare ASVspoof 5 Track 1 data without copying audio."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path


def main():
    ##### INPUTS: roots, split names and optional per-class smoke limit. #####
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--protocol-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "eval"])
    parser.add_argument("--limit-per-class", type=int, default=0)
    args = parser.parse_args()
    ##### PROTOCOL MAPPING: ASVspoof5 train/dev/eval filenames and FLAC directories. #####
    all_ids = set()
    for split in args.splits:
        name = (
            "ASVspoof5.train.tsv"
            if split == "train"
            else f"ASVspoof5.{split}.track_1.tsv"
        )
        folder = {"train": "flac_T", "dev": "flac_D", "eval": "flac_E_eval"}[split]
        candidates = [args.audio_root / folder, args.audio_root / folder / folder]
        if split == "eval":
            candidates.append(args.audio_root / "flac_E")
        rows, counts, seen = [], Counter(), set()
        ##### READ TRACK 1: 10 columns; speaker=1, utterance=2, bonafide/spoof label=9. #####
        for line in (args.protocol_root / name).read_text().splitlines():
            fields = line.split()
            if len(fields) != 10:
                raise ValueError(f"Expected public-release 10-column protocol: {line}")
            speaker, uid, label = fields[0], fields[1], fields[8]
            if label not in ("bonafide", "spoof") or uid in seen or uid in all_ids:
                raise ValueError(f"Invalid label or duplicate ID: {uid}")
            seen.add(uid)
            ##### OPTIONAL SUBSET AND AUDIO LOOKUP #####
            if args.limit_per_class and counts[label] >= args.limit_per_class:
                continue
            audio = next(
                (
                    p / f"{uid}.flac"
                    for p in candidates
                    if (p / f"{uid}.flac").is_file()
                ),
                None,
            )
            if audio is None:
                raise FileNotFoundError(uid)
            rows.append((uid, speaker, label, audio.resolve()))
            counts[label] += 1
        all_ids.update(seen)
        ##### ESPNET OUTPUTS: sorted wav.scp, text, utt2spk and spk2utt. #####
        out = args.output / split
        out.mkdir(parents=True, exist_ok=True)
        speakers = defaultdict(list)
        with (
            (out / "wav.scp").open("w") as wav,
            (out / "text").open("w") as text,
            (out / "utt2spk").open("w") as utt,
        ):
            for uid, speaker, label, audio in sorted(rows):
                wav.write(f"{uid} {audio}\n")
                text.write(f"{uid} {label}\n")
                ##### COMPATIBILITY: retain one pseudo-speaker per utterance, not protocol speaker ID. #####
                utt.write(f"{uid} {uid}\n")
                speakers[uid].append(uid)
        with (out / "spk2utt").open("w") as f:
            for speaker, ids in sorted(speakers.items()):
                f.write(f"{speaker} {' '.join(ids)}\n")
        print(f"{split}: {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
##### END ASVSPOOF5 DATA PREPARATION. #####
