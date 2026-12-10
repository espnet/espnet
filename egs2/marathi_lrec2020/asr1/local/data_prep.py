#!/usr/bin/env python3
import argparse
import glob
import os


# Broken recording: 0.04 s (752 bytes) for a full sentence. ESPnet returns an
# empty result for it, and the RTF step of asr.sh stage 12 then fails.
SKIP_FILES = {"Urban-Low-Income-Workers/0603_12_1.3gp"}


def parse_file_id(file_id):
    # file_id like "0248_02_1" → sentence "0248", speaker "02", take "1"
    sentence, speaker, take = file_id.split("_")
    return sentence, speaker, take


def write_lines(path, lines):
    """Write sorted unique lines with Unix newlines"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for line in sorted(set(lines)):
            f.write(line.strip() + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d", "--datadir", required=True, help="Path to Marathi dataset root"
    )
    parser.add_argument(
        "-o", "--outdir", default="data/marathi_all", help="Output data directory"
    )
    parser.add_argument("--sr", type=int, default=16000, help="Target sample rate")
    args = parser.parse_args()

    # Collect all .3gp files recursively across all subfolders
    audio_files = glob.glob(os.path.join(args.datadir, "**", "*.3gp"), recursive=True)

    os.makedirs(args.outdir, exist_ok=True)
    wav_scp, text, utt2spk, spk2utt = [], [], [], {}
    seen_utts = set()

    for audio_path in sorted(audio_files):
        base = os.path.splitext(os.path.basename(audio_path))[0]  # e.g. 0248_02_1
        txt_path = audio_path.replace(".3gp", ".txt")
        if not os.path.exists(txt_path):
            continue

        # Speaker numbers restart in each folder, so the folder is part
        # of the speaker ID; utt_id starts with the speaker ID
        folder = os.path.basename(os.path.dirname(audio_path))
        if f"{folder}/{os.path.basename(audio_path)}" in SKIP_FILES:
            continue
        sentence, speaker, take = parse_file_id(base)
        spk = f"{folder}_{speaker}"
        utt_id = f"{spk}-{sentence}_{take}"

        if utt_id in seen_utts:
            continue
        seen_utts.add(utt_id)

        # ffmpeg decode command
        cmd = f"ffmpeg -i {audio_path} -f wav -ar {args.sr} -ac 1 - |"

        # read transcript
        with open(txt_path, "r", encoding="utf-8") as f:
            transcript = f.read().strip()

        wav_scp.append(f"{utt_id} {cmd}")
        text.append(f"{utt_id} {transcript}")
        utt2spk.append(f"{utt_id} {spk}")
        spk2utt.setdefault(spk, []).append(utt_id)

    # Write all files
    write_lines(os.path.join(args.outdir, "wav.scp"), wav_scp)
    write_lines(os.path.join(args.outdir, "text"), text)
    write_lines(os.path.join(args.outdir, "utt2spk"), utt2spk)
    with open(
        os.path.join(args.outdir, "spk2utt"), "w", encoding="utf-8", newline="\n"
    ) as f:
        for spk, utts in sorted(spk2utt.items()):
            f.write(f"{spk} {' '.join(sorted(set(utts)))}\n")
