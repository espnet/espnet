"""VoxLingua107 local/pack_archives.py packs the zips without extracting them."""

import importlib.util
import io
import zipfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from espnet2.fileio.omniio_audio import OmniIOAudioScpReader

LOCAL = Path(__file__).resolve().parents[3] / "egs2/voxlingua107/lid1/local"
RATE = 16000


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(LOCAL))
    spec = importlib.util.spec_from_file_location(
        "voxlingua107_pack_archives", LOCAL / "pack_archives.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The real table needs pycountry.
    languages = {"ha": "hau", "haw": "haw"}
    monkeypatch.setattr(module, "convert_voxlingua107_lang", lambda: languages)
    return module


@pytest.fixture
def src(tmp_path):
    """The dev utterance is also in ha.zip; ha.zip repeats a file of haw.zip."""
    members = {
        "dev.zip": ["ha/dev1.wav"],
        "ha.zip": ["ha/dev1.wav", "ha/h1.wav", "ha/h2.wav", "haw/w1.wav"],
        "haw.zip": ["haw/w1.wav", "haw/w2.wav"],
    }
    src = tmp_path / "zips"
    src.mkdir()
    for zip_name, names in members.items():
        with zipfile.ZipFile(src / zip_name, "w") as z:
            for name in names:
                z.writestr(name, wav_bytes(name))
    return src


def samples(name):
    seed = sum(name.encode())
    return np.random.default_rng(seed).integers(-9000, 9000, 800 + seed, np.int16)


def wav_bytes(name):
    buf = io.BytesIO()
    sf.write(buf, samples(name), RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def rows(path):
    return dict(line.split(maxsplit=1) for line in path.read_text().splitlines())


def pack_all(script, src, out, num_shards):
    return [script.pack(src, out, i, num_shards) for i in range(num_shards)]


def test_pack_and_merge(tmp_path, script, src):
    out, data = tmp_path / "omniio", tmp_path / "data"
    assert sum(pack_all(script, src, out, 2)) == 6
    script.merge(Namespace(src=src, out=out, data=data, nj=2, workers=1))

    train, dev = data / "train_voxlingua107", data / "dev_voxlingua107"
    names = {
        "hau_h1.wav": "ha/h1.wav",
        "hau_h2.wav": "ha/h2.wav",
        "haw_w1.wav": "haw/w1.wav",
        "haw_w2.wav": "haw/w2.wav",
    }
    assert rows(train / "utt2lang") == {k: k[:3] for k in names}
    assert rows(dev / "utt2lang") == {"hau_dev1.wav": "hau"}
    reader = OmniIOAudioScpReader(str(train / "wav.scp"))
    for key, name in names.items():
        rate, wav = reader[key]
        if np.issubdtype(wav.dtype, np.floating):
            wav = np.round(wav * 32768)
        assert rate == RATE
        np.testing.assert_array_equal(wav, samples(name))
        assert int(rows(train / "utt2num_samples")[key]) == len(samples(name))


def test_finished_slices_are_kept_only_for_the_same_split(tmp_path, script, src):
    out = tmp_path / "omniio"
    counts = pack_all(script, src, out, 2)
    before = (out / "0/train.scp").stat().st_mtime_ns
    assert pack_all(script, src, out, 2) == counts
    assert (out / "0/train.scp").stat().st_mtime_ns == before

    # One slice packed again with another split: merging the mix must stop.
    script.pack(src, out, 0, 3)
    args = Namespace(src=src, out=out, data=tmp_path / "data", nj=2, workers=1)
    with pytest.raises(RuntimeError, match="packed with 3 slices"):
        script.merge(args)
    assert sum(pack_all(script, src, out, 3)) == 6
    args.nj = 3
    script.merge(args)
