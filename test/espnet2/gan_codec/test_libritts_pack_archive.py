"""LibriTTS local/pack_archive.py packs an archive without extracting it."""

import importlib.util
import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from espnet2.fileio.omniio_audio import OmniIOAudioScpReader

SCRIPT = (
    Path(__file__).resolve().parents[3] / "egs2/libritts/tts1/local/pack_archive.py"
)
SPEAKERS = (
    ";ID  |SEX| SUBSET |MINUTES| NAME\n84 | F | dev-clean | 8.0 | A\n"
    "174| M | dev-clean | 8.0 | B | C\n"
)


@pytest.fixture
def pack():
    spec = importlib.util.spec_from_file_location("libritts_pack_archive", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pack


def write_archive(path, utts, rate=24000, skip_text=None):
    """Write a tar.gz with the layout of LibriTTS and return the samples."""
    wavs = {}
    with tarfile.open(path, "w:gz") as tar:

        def add(name, content):
            info = tarfile.TarInfo(f"./LibriTTS/{name}")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))

        for i, utt in enumerate(utts):
            reader, chapter = utt.split("_")[:2]
            base = f"dev-clean/{reader}/{chapter}/{utt}"
            rng = np.random.default_rng(i)
            wavs[utt] = rng.integers(-32768, 32768, 3000 + i).astype(np.int16)
            buf = io.BytesIO()
            sf.write(buf, wavs[utt], rate, format="WAV", subtype="PCM_16")
            add(f"{base}.wav", buf.getvalue())
            add(f"{base}.original.txt", b"Not used 1.")
            if utt != skip_text:
                add(f"{base}.normalized.txt", f"Caf\u00e9  number {i}.\n".encode())
        add("SPEAKERS.txt", SPEAKERS.encode())
    return wavs


def test_pack(tmp_path, pack):
    utts = ["84_2_000001_000000", "174_5_000001_000001", "84_1_000002_000000"]
    wavs = write_archive(tmp_path / "a.tar.gz", utts)
    data = tmp_path / "data"
    pack(tmp_path / "a.tar.gz", tmp_path / "omniio", data)

    def rows(name):
        lines = (data / name).read_text(encoding="utf-8").splitlines()
        return dict(line.split(maxsplit=1) for line in lines)

    assert list(rows("text")) == list(rows("wav.scp")) == sorted(utts)
    assert rows("text")[utts[1]] == "Caf\u00e9 number 1."
    assert rows("utt2spk")[utts[0]] == "84_2"
    assert rows("spk2utt") == {"174_5": utts[1], "84_1": utts[2], "84_2": utts[0]}
    assert rows("spk2gender") == {"174_5": "m", "84_1": "f", "84_2": "f"}
    reader = OmniIOAudioScpReader(str(data / "wav.scp"))
    for utt, expected in wavs.items():
        rate, wav = reader[utt]
        if np.issubdtype(wav.dtype, np.floating):
            wav = np.round(wav * 32768)
        assert rate == 24000
        assert int(rows("utt2num_samples")[utt]) == len(expected)
        np.testing.assert_array_equal(wav, expected)


def test_pack_rejects_missing_text_and_other_rates(tmp_path, pack):
    utts = ["84_2_000001_000000", "174_5_000001_000001"]
    write_archive(tmp_path / "a.tar.gz", utts, skip_text=utts[0])
    with pytest.raises(RuntimeError, match="2 wavs, 1 texts"):
        pack(tmp_path / "a.tar.gz", tmp_path / "omniio", tmp_path / "data")
    write_archive(tmp_path / "b.tar.gz", utts, rate=16000)
    with pytest.raises(ValueError, match="16000"):
        pack(tmp_path / "b.tar.gz", tmp_path / "omniio", tmp_path / "data")
