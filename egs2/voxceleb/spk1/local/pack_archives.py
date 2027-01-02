"""Pack the VoxCeleb1/2 zip archives into Omni-IO with 0.9/1.0/1.1 speed copies.

``shard`` decodes one slice of the archives without extracting them; ``merge``
checks the counts and writes data/voxceleb12_devs_sp and data/voxceleb1_test.
"""

import argparse
import io
import os
import subprocess
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000


class Concat(io.RawIOBase):
    """Read-only view of split files as one seekable stream."""

    def __init__(self, paths):
        self.parts = [(open(p, "rb"), os.path.getsize(p)) for p in paths]
        self.size = sum(n for _, n in self.parts)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buf):
        start = self.pos
        for handle, size in self.parts:
            if start < size:
                handle.seek(start)
                data = handle.read(min(len(buf), size - start))
                buf[: len(data)] = data
                self.pos += len(data)
                return len(data)
            start -= size
        return 0


def open_zips(src):
    parts = sorted((src / "vox2").glob("vox2_dev_aac_part*"))
    return {
        "vox1_dev": zipfile.ZipFile(src / "vox1/vox1_dev_wav.zip"),
        "vox1_test": zipfile.ZipFile(src / "vox1/vox1_test_wav.zip"),
        "vox2_dev": zipfile.ZipFile(io.BufferedReader(Concat(parts), 1 << 20)),
    }


def run(cmd, data):
    res = subprocess.run(cmd, input=data, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"{cmd}: exit {res.returncode}: {res.stderr.decode()}")
    return np.frombuffer(res.stdout, dtype="<i2")


def decode(item):
    """Return [(prefix, samples)] for the original and, for train, 2 speeds."""
    name, data, train = item
    if name.endswith(".m4a"):  # the mp4 index may be at the end: needs a seekable file
        with tempfile.NamedTemporaryFile(suffix=".m4a") as f:
            f.write(data)
            f.flush()
            raw = ["-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"]
            pcm = run(["ffmpeg", "-v", "error", "-i", f.name, *raw], None)
    else:
        pcm, rate = sf.read(io.BytesIO(data), dtype="int16")
        if rate != RATE or pcm.ndim != 1:
            raise ValueError(f"{name}: rate {rate}, shape {pcm.shape}")
    if len(pcm) < RATE:
        raise ValueError(f"{name}: only {len(pcm)} samples")
    out = [("", pcm)]
    fmt = ["-t", "raw", "-r", str(RATE), "-e", "signed", "-b", "16", "-c", "1", "-"]
    for factor in ("0.9", "1.1") if train else ():
        fast = run(["sox", *fmt, *fmt, "speed", factor], pcm.tobytes())
        if abs(len(fast) - len(pcm) / float(factor)) > 0.01 * len(pcm):
            raise ValueError(f"{name}: speed {factor} gave {len(fast)}/{len(pcm)}")
        out.append((f"sp{factor}-", fast))
    return out


def shard(args):
    from espnet2.fileio.omniio_audio import OmniIOAudioWriter

    zips = open_zips(args.src)
    items = [
        (part, i)
        for part, z in zips.items()
        for i in z.infolist()
        if i.filename.endswith((".wav", ".m4a"))
    ][args.index - 1 :: args.shards]
    out = args.out / str(args.index)
    (out / "DONE").unlink(missing_ok=True)
    writers = {
        s: OmniIOAudioWriter(out / s, out / f"{s}.scp", max_bin_size=4 << 30)
        for s in ("train", "test")
    }
    with ProcessPoolExecutor(args.workers) as pool, open(out / "len", "w") as flen:
        for b in range(0, len(items), 512):
            block = items[b : b + 512]
            jobs = [(i.filename, zips[p].read(i), p != "vox1_test") for p, i in block]
            for (part, info), res in zip(block, pool.map(decode, jobs, chunksize=4)):
                key = "/".join(info.filename.rsplit(".", 1)[0].split("/")[-3:])
                split = "test" if part == "vox1_test" else "train"
                for prefix, pcm in res:
                    # floats: the FLAC writer clips integers to +-1 without scaling
                    writers[split][prefix + key] = RATE, pcm / 32768.0
                    flen.write(f"{split} {prefix}{key} {len(pcm)}\n")
            print(f"{b + len(block)}/{len(items)}", flush=True)
    for w in writers.values():
        w.close()
    (out / "DONE").write_text(f"{len(items)}\n")


def merge(args):
    scp, length = {"train": {}, "test": {}}, {"train": {}, "test": {}}
    for k in range(1, args.shards + 1):
        d = args.out / str(k)
        if not (d / "DONE").exists():
            raise RuntimeError(f"shard {k} is not finished")
        for split in scp:
            for line in open(d / f"{split}.scp"):
                key, ref = line.split()
                scp[split][key] = ref
        for line in open(d / "len"):
            split, key, n = line.split()
            length[split][key] = n
    utt2spk = {k: k.split("/")[0] for k in sorted(scp["train"])}
    spk2utt = {}
    for utt, spk in utt2spk.items():
        spk2utt.setdefault(spk, []).append(utt)
    got = (len(scp["train"]), len(scp["test"]), len(spk2utt))
    print("train utts, test utts, train speakers:", got)
    if got != tuple(args.expect):
        raise RuntimeError(f"expected {args.expect}")
    if any(set(scp[s]) != set(length[s]) for s in scp):
        raise RuntimeError("scp and length keys differ")

    def write(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{r}\n" for r in rows))

    train, test = args.data / "voxceleb12_devs_sp", args.data / "voxceleb1_test"
    write(train / "wav.scp", (f"{u} {scp['train'][u]}" for u in utt2spk))
    write(train / "utt2spk", (f"{u} {s}" for u, s in utt2spk.items()))
    write(train / "utt2num_samples", (f"{u} {length['train'][u]}" for u in utt2spk))
    write(train / "spk2utt", (f"{s} {' '.join(u)}" for s, u in sorted(spk2utt.items())))

    test_spk2utt = {}
    for utt in sorted(scp["test"]):
        test_spk2utt.setdefault(utt.split("/")[0], []).append(utt)
    write(test / "wav.scp", (f"{u} {r}" for u, r in sorted(scp["test"].items())))
    write(test / "utt2spk", (f"{u} {u.split('/')[0]}" for u in sorted(scp["test"])))
    write(test / "spk2utt", (f"{s} {' '.join(u)}" for s, u in test_spk2utt.items()))
    trials = []
    for line in open(args.trials):
        label, a, b = line.split()
        trials.append((label, a[:-4], b[:-4]))
    write(test / "trial.scp", (f"{a}*{b} {scp['test'][a]}" for _, a, b in trials))
    write(test / "trial2.scp", (f"{a}*{b} {scp['test'][b]}" for _, a, b in trials))
    write(test / "trial_label", (f"{a}*{b} {y}" for y, a, b in trials))
    print("trials:", len(trials))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["shard", "merge"])
    p.add_argument("--src", type=Path)
    p.add_argument("--out", type=Path, required=True, help="Omni-IO directory")
    p.add_argument("--data", type=Path, help="data/ directory written by merge")
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--index", type=int)
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--trials", type=Path)
    p.add_argument(
        "--expect",
        type=int,
        nargs=3,
        default=[3721953, 4874, 21615],
        help="number of train utterances, test utterances and train speakers",
    )
    a = p.parse_args()
    {"shard": shard, "merge": merge}[a.mode](a)
