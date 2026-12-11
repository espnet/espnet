"""Unit tests for `espnet3.systems.speechlm.src.dataloader.multimodal_loader`."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from espnet3.systems.speechlm.src.dataloader.multimodal_loader import (
    DialogueReader,
    KaldiAudioReader,
    LhotseAudioReader,
    OmniIOAudioReader,
    OmniIODialogueLoader,
    OmniIOTextReader,
    TextReader,
    audio_loader,
    text_loader,
)


def _write_parquet(tmp_path, rows):
    path = tmp_path / "manifest.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return str(path)


def test_text_reader_plain_and_jsonl(tmp_path):
    txt = tmp_path / "text.txt"
    txt.write_text("\nu1 hello world\njust_id\nu2 second line\n\n", encoding="utf-8")
    reader = TextReader(str(txt), valid_ids=["u2"])
    assert list(reader.keys()) == ["u2"]
    assert list(reader.values()) == ["second line"]
    assert list(reader.items()) == [("u2", "second line")]
    assert "u2" in reader and "u1" not in reader
    assert len(reader) == 1
    assert reader["u2"] == "second line"

    jsonl = tmp_path / "text.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                "",
                json.dumps({"id": "j1", "text": "alpha"}),
                json.dumps({"only_id": "j_bad"}),
                json.dumps({"id": "j2", "text": "beta"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    jreader = TextReader(str(jsonl))
    assert len(jreader) == 2
    assert jreader["j1"] == "alpha"
    assert jreader["j2"] == "beta"
    jfiltered = TextReader(str(jsonl), valid_ids=["j1"])
    assert list(jfiltered.keys()) == ["j1"]


def test_omniio_text_reader_parquet_and_import_guard(tmp_path, monkeypatch):
    parquet_path = _write_parquet(
        tmp_path,
        [
            {
                "utt_id": "t1",
                "path": "a.bin",
                "start_byte_offset": 0,
                "file_size_bytes": 5,
            },
            {
                "utt_id": "t2",
                "path": "b.bin",
                "start_byte_offset": 5,
                "file_size_bytes": 5,
            },
        ],
    )
    monkeypatch.setattr(text_loader, "text_read_local", None)
    with pytest.raises(ImportError, match="omniio"):
        OmniIOTextReader(parquet_path)

    monkeypatch.setattr(
        text_loader,
        "text_read_local",
        lambda path, offset, size: SimpleNamespace(text=f"txt:{path}:{offset}"),
    )
    reader = OmniIOTextReader(parquet_path)
    assert len(reader) == 2
    assert "t1" in reader and "missing" not in reader
    assert list(reader.keys()) == ["t1", "t2"]
    assert reader["t1"] == "txt:a.bin:0"
    assert list(reader.values()) == ["txt:a.bin:0", "txt:b.bin:5"]
    assert list(reader.items()) == [("t1", "txt:a.bin:0"), ("t2", "txt:b.bin:5")]

    filtered = OmniIOTextReader(parquet_path, valid_ids=["t2"])
    assert list(filtered.keys()) == ["t2"]


def test_dialogue_reader_loads_text_and_mono_audio(tmp_path):
    wav = tmp_path / "clip.wav"
    sf.write(wav, np.zeros(32, dtype=np.float32), 16000)
    jsonl = tmp_path / "dialogues.jsonl"
    jsonl.write_text(
        json.dumps(
            {
                "example_id": "d1",
                "messages": [["user", "audio", str(wav)], ["user", "text", "describe"]],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    reader = DialogueReader(str(jsonl))
    assert "d1" in reader
    assert len(reader) == 1
    assert list(reader.keys()) == ["d1"]
    turns = reader["d1"]
    assert turns[0][0] == "user" and turns[0][1] == "audio"
    audio_array, rate = turns[0][2]
    assert audio_array.shape == (1, 32)
    assert rate == 16000
    assert turns[1] == ("user", "text", "describe")


def test_omniio_dialogue_loader_values_and_items_return_dialogues(monkeypatch):
    """Verify values() and items() iterate keys() rather than yielding raw keys."""
    rows = [
        {"path": "p1", "start_byte_offset": 0, "file_size_bytes": 10},
        {"path": "p2", "start_byte_offset": 10, "file_size_bytes": 10},
    ]
    payloads = {
        "p1": json.dumps([["user", "text", "hi"]]),
        "p2": json.dumps([["assistant", "text", "yo"]]),
    }

    class _FakeTable:
        def row(self, idx, named=True):
            assert named is True
            return rows[idx]

    monkeypatch.setattr(
        text_loader,
        "text_read_local",
        lambda path, offset, size: SimpleNamespace(text=payloads[path]),
    )

    loader = OmniIODialogueLoader.__new__(OmniIODialogueLoader)
    loader.index = {"u1": 0, "u2": 1}
    loader.data = _FakeTable()
    vals = list(loader.values())
    assert vals == [[("user", "text", "hi")], [("assistant", "text", "yo")]]
    items = list(loader.items())
    assert items == [
        ("u1", [("user", "text", "hi")]),
        ("u2", [("assistant", "text", "yo")]),
    ]


def test_omniio_audio_reader_parquet_and_mono_promotion(tmp_path, monkeypatch):
    """Verify OmniIOAudioReader reads parquet, filters IDs, and returns [C, T]."""
    parquet_path = _write_parquet(
        tmp_path,
        [
            {
                "utt_id": "utt1",
                "path": "fake1.ark",
                "start_byte_offset": 0,
                "file_size_bytes": 32,
            },
            {
                "utt_id": "utt2",
                "path": "fake2.ark",
                "start_byte_offset": 32,
                "file_size_bytes": 32,
            },
        ],
    )
    monkeypatch.setattr(audio_loader, "audio_read", None)
    with pytest.raises(ImportError, match="omniio"):
        OmniIOAudioReader(parquet_path)

    monkeypatch.setattr(
        audio_loader,
        "audio_read",
        lambda path, **kwargs: SimpleNamespace(
            array=np.zeros(16, dtype=np.float32), sample_rate=16000
        ),
    )

    reader = OmniIOAudioReader(parquet_path)
    assert len(reader) == 2
    assert "utt1" in reader
    assert list(reader.keys()) == ["utt1", "utt2"]
    audio, sr = reader["utt1"]
    assert audio.shape == (1, 16)
    assert sr == 16000
    assert len(list(reader.values())) == 2
    assert [k for k, _ in reader.items()] == ["utt1", "utt2"]

    filtered = OmniIOAudioReader(parquet_path, valid_ids=["utt2"])
    assert list(filtered.keys()) == ["utt2"]


def test_lhotse_audio_reader_recordings_cuts_and_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="No manifest files found"):
        LhotseAudioReader(str(tmp_path))

    # Recordings manifest with 1D mono and 2D stereo
    (tmp_path / "recordings.jsonl.gz").touch()
    mono = MagicMock(id="r1", sampling_rate=16000)
    mono.load_audio.return_value = np.zeros(160, dtype=np.float32)
    stereo = MagicMock(id="r2", sampling_rate=16000)
    stereo.load_audio.return_value = np.zeros((2, 160), dtype=np.float32)
    bad = MagicMock(id="r3", sampling_rate=16000)
    bad.load_audio.return_value = np.zeros((1, 2, 3), dtype=np.float32)

    items_map = {"r1": mono, "r2": stereo, "r3": bad}
    fake_rs = MagicMock()
    fake_rs.__iter__.side_effect = lambda: iter(items_map.values())
    fake_rs.__len__.side_effect = lambda: len(items_map)
    fake_rs.__contains__.side_effect = lambda k: k in items_map
    fake_rs.__getitem__.side_effect = lambda k: items_map[k]
    fake_rs.ids = list(items_map.keys())

    with patch.object(audio_loader, "RecordingSet") as mock_rs:
        mock_rs.from_file.return_value = fake_rs
        mock_rs.from_recordings.return_value = fake_rs
        reader = LhotseAudioReader(str(tmp_path), valid_ids=["r1", "r2", "r3"])

    assert len(reader) == 3
    assert "r1" in reader
    assert list(reader.keys()) == ["r1", "r2", "r3"]
    assert len(list(reader.values())) == 3
    assert [k for k, _ in reader.items()] == ["r1", "r2", "r3"]
    assert reader["r1"][0].shape == (1, 160)
    assert reader["r2"][0].shape == (2, 160)
    with pytest.raises(ValueError, match="Unexpected audio shape"):
        _ = reader["r3"]

    # Cuts manifest takes precedence over recordings
    (tmp_path / "cuts.jsonl.gz").touch()

    class _FakeCutSet:
        def __init__(self, items):
            self._items = list(items)
            self._map = {it.id: it for it in self._items}

        def __iter__(self):
            return iter(self._items)

        def __len__(self):
            return len(self._items)

        def __getitem__(self, k):
            return self._map[k]

        @classmethod
        def from_file(cls, _path):
            return cls([mono])

        @classmethod
        def from_cuts(cls, items):
            return cls(items)

    with patch.object(audio_loader, "CutSet", _FakeCutSet):
        cut_reader = LhotseAudioReader(str(tmp_path))
    assert len(cut_reader) == 1
    assert cut_reader["r1"][0].shape == (1, 160)


def test_kaldi_audio_reader_reads_filters_and_validates(tmp_path, monkeypatch):
    index_file = tmp_path / "index.scp"
    index_file.write_text("\nutt1 /fake/ark:0\nutt2 /fake/ark:100\n", encoding="utf-8")

    monkeypatch.setattr(audio_loader, "kaldi_io", None)
    with pytest.raises(ImportError, match="omniio"):
        KaldiAudioReader(str(index_file))

    fake_kaldi = SimpleNamespace(
        load_mat=lambda ark: (16000, np.zeros(80, dtype=np.float32))
    )
    monkeypatch.setattr(audio_loader, "kaldi_io", fake_kaldi)

    reader = KaldiAudioReader(str(index_file))
    assert len(reader) == 2
    assert "utt1" in reader and "missing" not in reader
    assert set(reader.keys()) == {"utt1", "utt2"}
    audio, sr = reader["utt1"]
    assert audio.shape == (1, 80)
    assert sr == 16000
    assert len(list(reader.values())) == 2
    assert [k for k, _ in reader.items()] == ["utt1", "utt2"]

    with pytest.raises(KeyError, match="missing"):
        _ = reader["missing"]

    filtered = KaldiAudioReader(str(index_file), valid_ids=["utt1"])
    assert list(filtered.keys()) == ["utt1"]

    bad_index = tmp_path / "bad.scp"
    bad_index.write_text("malformed_line_only\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid index line format"):
        KaldiAudioReader(str(bad_index))
