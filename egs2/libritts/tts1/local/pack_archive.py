#!/usr/bin/env python3
"""Pack one LibriTTS tar.gz into Omni-IO and write its data directory.

The archive is read once from start to end and no file is extracted. The data
directory has the files that local/data_prep.sh writes, and utt2num_samples.
"""

import argparse
import io
import tarfile
from pathlib import Path

import soundfile as sf

from espnet2.fileio.omniio_audio import OmniIOAudioWriter

RATE = 24000
TEXT = ".normalized.txt"


def read_genders(data):
    """Return {reader: m or f} from the content of SPEAKERS.txt."""
    rows = (r.split("|") for r in data.decode("utf-8").splitlines() if r[:1] != ";")
    return {r[0].strip(): r[1].strip().lower() for r in rows if len(r) > 2}


def pack(archive, out, data, rate=RATE):
    """Write the audio of archive to out and the data directory to data."""
    data.mkdir(parents=True, exist_ok=True)
    texts, lengths, genders = {}, {}, {}
    with (
        tarfile.open(archive, "r|gz") as tar,
        OmniIOAudioWriter(out, out / "wav.scp", max_bin_size=4 << 30) as writer,
    ):
        for member in tar:
            name = Path(member.name).name
            if not member.isfile():
                continue
            if name == "SPEAKERS.txt":
                genders = read_genders(tar.extractfile(member).read())
            elif name.endswith(TEXT):
                text = tar.extractfile(member).read().decode("utf-8")
                texts[name.removesuffix(TEXT)] = " ".join(text.split())
            elif name.endswith(".wav"):
                with sf.SoundFile(io.BytesIO(tar.extractfile(member).read())) as f:
                    if (f.samplerate, f.channels, f.subtype) != (rate, 1, "PCM_16"):
                        raise ValueError(f"{member.name}: {f}")
                    wav = f.read()
                utt = name.removesuffix(".wav")
                writer[utt] = rate, wav
                lengths[utt] = len(wav)
    if not lengths or set(lengths) != set(texts):
        raise RuntimeError(f"{archive}: {len(lengths)} wavs, {len(texts)} texts")

    refs = dict(r.split(maxsplit=1) for r in open(out / "wav.scp", encoding="utf-8"))
    # As in local/data_prep.sh, each chapter of a reader is one speaker.
    utt2spk = {utt: "_".join(utt.split("_")[:2]) for utt in sorted(lengths)}
    spk2utt = {}
    for utt, spk in utt2spk.items():
        spk2utt.setdefault(spk, []).append(utt)
    rows = {
        "wav.scp": {utt: refs[utt].strip() for utt in utt2spk},
        "text": {utt: texts[utt] for utt in utt2spk},
        "utt2spk": utt2spk,
        "utt2num_samples": {utt: lengths[utt] for utt in utt2spk},
        "spk2utt": {spk: " ".join(utts) for spk, utts in sorted(spk2utt.items())},
        "spk2gender": {spk: genders[spk.split("_")[0]] for spk in sorted(spk2utt)},
    }
    for name, table in rows.items():
        with open(data / name, "w", encoding="utf-8") as f:
            f.writelines(f"{key} {value}\n" for key, value in table.items())
    print(f"{archive}: {len(lengths)} utterances, {len(spk2utt)} speakers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives_dir", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", required=True, help="e.g. dev-clean")
    parser.add_argument("--index", type=int, required=True, help="part to pack, from 1")
    parser.add_argument("--out", type=Path, required=True, help="Omni-IO directories")
    parser.add_argument("--data", type=Path, required=True, help="data directories")
    args = parser.parse_args()
    part = args.parts[args.index - 1]
    pack(args.archives_dir / f"{part}.tar.gz", args.out / part, args.data / part)
