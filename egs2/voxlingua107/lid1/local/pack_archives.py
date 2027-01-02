"""Pack the VoxLingua107 zip archives into Omni-IO without extracting them.

``shard`` packs some slices of the archives; ``merge`` checks the counts and writes
wav.scp, utt2lang and utt2num_samples, with the keys of prepare_voxlingua107.py.
"""

import argparse
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf
from prepare_voxlingua107 import convert_voxlingua107_lang

RATE = 16000


def list_items(src):
    """Return [(split, zip path, member)]; dev files are left out of train."""

    def wavs(path):
        with zipfile.ZipFile(path) as z:
            return [n for n in z.namelist() if n.endswith(".wav")]

    dev = wavs(src / "dev.zip")
    dev_names = {n.split("/")[-1] for n in dev}
    items = [("dev", src / "dev.zip", n) for n in dev]
    for path in sorted(src.glob("*.zip")):
        if path.name != "dev.zip":
            items += [
                ("train", path, n)
                for n in wavs(path)
                if n.split("/")[-1] not in dev_names
            ]
    return items


def pack(src, out, index, num_shards):
    from espnet2.fileio.omniio_audio import OmniIOAudioWriter

    items = list_items(src)[index::num_shards]
    out = out / str(index)
    done = out / "DONE"
    if done.exists():
        num_files, previous = map(int, done.read_text().split())
        if previous == num_shards:
            return num_files
        done.unlink()  # packed with another number of slices
    lang2_to_iso3 = convert_voxlingua107_lang()
    writers = {
        s: OmniIOAudioWriter(out / s, out / f"{s}.scp", max_bin_size=4 << 30)
        for s in ("train", "dev")
    }
    zips = {}
    with open(out / "info", "w") as f:
        for split, path, name in items:
            if path not in zips:
                zips[path] = zipfile.ZipFile(path)
            wav, rate = sf.read(io.BytesIO(zips[path].read(name)), dtype="float32")
            if rate != RATE or wav.ndim != 1 or len(wav) == 0:
                raise ValueError(f"{path}:{name}: rate {rate}, shape {wav.shape}")
            lang = lang2_to_iso3[name.split("/")[-2]]
            key = f"{lang}_{name.split('/')[-1]}"
            writers[split][key] = rate, wav
            f.write(f"{split} {key} {lang} {len(wav)}\n")
    for w in writers.values():
        w.close()
    done.write_text(f"{len(items)} {num_shards}\n")
    return len(items)


def shard(args):
    """Pack the slices of job ``--index``: one per worker process."""
    first = (args.index - 1) * args.workers
    num_shards = args.nj * args.workers
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(pack, args.src, args.out, i, num_shards)
            for i in range(first, first + args.workers)
        ]
        for job in jobs:
            print(job.result(), "files packed", flush=True)


def merge(args):
    scp, info = {"train": {}, "dev": {}}, {"train": {}, "dev": {}}
    num_files = 0
    for i in range(args.nj * args.workers):
        d = args.out / str(i)
        packed, num_shards = map(int, (d / "DONE").read_text().split())
        if num_shards != args.nj * args.workers:
            raise RuntimeError(f"slice {i} was packed with {num_shards} slices")
        num_files += packed
        for split in scp:
            for line in open(d / f"{split}.scp"):
                key, ref = line.split()
                scp[split][key] = ref
        for line in open(d / "info"):
            split, key, lang, length = line.split()
            info[split][key] = lang, int(length)
    items = list_items(args.src)
    if num_files != len(items):
        raise RuntimeError(f"packed {num_files} files, expected {len(items)}")
    # ha.zip also contains files of haw.zip. Such copies count once, as when the
    # archives are extracted to one directory.
    if len({(s, n) for s, _, n in items}) != sum(len(x) for x in scp.values()):
        raise RuntimeError("some files have the same key")
    if any(set(scp[s]) != set(info[s]) for s in scp):
        raise RuntimeError("scp and info keys differ")
    for split in scp:
        out = args.data / f"{split}_voxlingua107"
        out.mkdir(parents=True, exist_ok=True)
        keys = sorted(scp[split])
        rows = {
            "wav.scp": (f"{k} {scp[split][k]}" for k in keys),
            "utt2lang": (f"{k} {info[split][k][0]}" for k in keys),
            "utt2num_samples": (f"{k} {info[split][k][1]}" for k in keys),
        }
        for name, lines in rows.items():
            (out / name).write_text("".join(f"{x}\n" for x in lines))
        hours = sum(x[1] for x in info[split].values()) / RATE / 3600
        langs = len({x[0] for x in info[split].values()})
        print(f"{split}: {len(keys)} utterances, {langs} languages, {hours:.1f} h")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["shard", "merge"])
    p.add_argument("--src", type=Path, required=True, help="directory of the zips")
    p.add_argument("--out", type=Path, required=True, help="Omni-IO directory")
    p.add_argument("--data", type=Path, help="data/ directory written by merge")
    p.add_argument("--nj", type=int, required=True)
    p.add_argument("--index", type=int)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    {"shard": shard, "merge": merge}[a.mode](a)
