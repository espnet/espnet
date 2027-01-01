"""VoxCeleb local/pack_archives.py packs the archives without extracting them."""

import importlib.util
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from espnet2.fileio.omniio_audio import OmniIOAudioScpReader

LOCAL = Path(__file__).resolve().parents[3] / "egs2/voxceleb/spk1/local"
RATE = 16000


def load_script():
    spec = importlib.util.spec_from_file_location(
        "voxceleb_pack_archives", LOCAL / "pack_archives.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(*args):
    """Run it as local/data.sh does; its worker processes import the script."""
    return subprocess.run(
        [sys.executable, LOCAL / "pack_archives.py", *map(str, args)],
        capture_output=True,
        text=True,
    )


def wav_bytes(seconds, seed):
    wav = np.random.default_rng(seed).integers(-9000, 9000, int(seconds * RATE))
    buf = io.BytesIO()
    sf.write(buf, wav.astype(np.int16), RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_concat_reads_split_files_as_one(tmp_path):
    data = bytes(range(256)) * 4
    paths = []
    for i, (start, end) in enumerate([(0, 100), (100, 101), (101, 1024)]):
        paths.append(tmp_path / f"part{i}")
        paths[-1].write_bytes(data[start:end])
    stream = io.BufferedReader(load_script().Concat(paths), 64)
    assert stream.read() == data
    for start, size in ((0, 5), (98, 10), (100, 1), (1000, 100)):
        stream.seek(start)
        assert stream.read(size) == data[start : start + size]
    stream.seek(-10, io.SEEK_END)
    assert stream.read() == data[-10:]


@pytest.fixture
def archives(tmp_path):
    """VoxCeleb1 wav zips and a VoxCeleb2 m4a zip that is split into two files."""
    for command in (["ffmpeg", "-version"], ["sox", "--version"]):
        # An installed ffmpeg can still fail to start without its libraries.
        if (
            shutil.which(command[0]) is None
            or subprocess.run(command, capture_output=True).returncode != 0
        ):
            pytest.skip(f"{command[0]} does not run")
    src = tmp_path / "archives"
    (src / "vox1").mkdir(parents=True)
    (src / "vox2").mkdir()
    wavs = {
        "id10001/a/00001": wav_bytes(1.5, 1),
        "id10270/b/00001": wav_bytes(1.2, 2),
        "id10271/c/00001": wav_bytes(1.3, 3),
    }
    with zipfile.ZipFile(src / "vox1/vox1_dev_wav.zip", "w") as z:
        z.writestr("wav/id10001/a/00001.wav", wavs["id10001/a/00001"])
    with zipfile.ZipFile(src / "vox1/vox1_test_wav.zip", "w") as z:
        for key in ("id10270/b/00001", "id10271/c/00001"):
            z.writestr(f"wav/{key}.wav", wavs[key])
    (tmp_path / "x.wav").write_bytes(wav_bytes(2.0, 4))
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", tmp_path / "x.wav", tmp_path / "x.m4a"],
        check=True,
    )
    joined = io.BytesIO()
    with zipfile.ZipFile(joined, "w") as z:
        z.write(tmp_path / "x.m4a", "dev/aac/id00012/d/00001.m4a")
    data = joined.getvalue()
    (src / "vox2/vox2_dev_aac_partaa").write_bytes(data[: len(data) // 3])
    (src / "vox2/vox2_dev_aac_partab").write_bytes(data[len(data) // 3 :])
    (tmp_path / "trials").write_text(
        "1 id10270/b/00001.wav id10270/b/00001.wav\n"
        "0 id10270/b/00001.wav id10271/c/00001.wav\n"
    )
    return src, wavs


def shard(src, out, index):
    args = ("--src", src, "--out", out, "--shards", 2, "--index", index)
    result = run_script("shard", *args, "--workers", 1)
    assert result.returncode == 0, result.stderr


def merge(tmp_path, *expect):
    args = ("--out", tmp_path / "omniio", "--data", tmp_path / "data", "--shards", 2)
    trials = ("--trials", tmp_path / "trials")
    return run_script("merge", *args, *trials, "--expect", *expect)


def test_shard_and_merge(tmp_path, archives):
    src, wavs = archives
    data = tmp_path / "data"
    shard(src, tmp_path / "omniio", 1)
    result = merge(tmp_path, 6, 2, 6)
    assert result.returncode != 0 and "shard 2 is not finished" in result.stderr
    shard(src, tmp_path / "omniio", 2)
    result = merge(tmp_path, 7, 2, 6)
    assert result.returncode != 0 and "expected [7, 2, 6]" in result.stderr
    result = merge(tmp_path, 6, 2, 6)
    assert result.returncode == 0, result.stderr

    def rows(path):
        return dict(line.split(maxsplit=1) for line in path.read_text().splitlines())

    train = data / "voxceleb12_devs_sp"
    base = ("id00012/d/00001", "id10001/a/00001")
    keys = sorted(p + k for p in ("", "sp0.9-", "sp1.1-") for k in base)
    assert list(rows(train / "wav.scp")) == keys
    assert rows(train / "utt2spk") == {k: k.split("/")[0] for k in keys}

    reader = OmniIOAudioScpReader(str(train / "wav.scp"))
    lengths = {k: int(n) for k, n in rows(train / "utt2num_samples").items()}
    assert all(len(reader[k][1]) == lengths[k] for k in keys)
    for key in base:
        for factor in (0.9, 1.1):
            expected = lengths[key] / factor
            assert lengths[f"sp{factor}-{key}"] == pytest.approx(expected, rel=0.01)

    # Without a speed change, a packed wav file is bit-exact.
    test = data / "voxceleb1_test"
    for split, key in ((train, "id10001/a/00001"), (test, "id10271/c/00001")):
        rate, wav = OmniIOAudioScpReader(str(split / "wav.scp"))[key]
        original, _ = sf.read(io.BytesIO(wavs[key]), dtype="int16")
        assert rate == RATE
        if np.issubdtype(wav.dtype, np.floating):
            wav = np.round(wav * 32768)
        np.testing.assert_array_equal(wav, original)

    second = "id10270/b/00001*id10271/c/00001"
    assert rows(test / "trial_label")[second] == "0"
    wav_scp = rows(test / "wav.scp")
    assert rows(test / "trial.scp")[second] == wav_scp["id10270/b/00001"]
    assert rows(test / "trial2.scp")[second] == wav_scp["id10271/c/00001"]
