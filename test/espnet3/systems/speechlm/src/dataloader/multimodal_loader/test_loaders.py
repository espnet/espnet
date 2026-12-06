"""Unit tests for `espnet3.systems.speechlm.src.dataloader.multimodal_loader`."""

import json

import numpy as np
import soundfile as sf

from espnet3.systems.speechlm.src.dataloader.multimodal_loader import (
    DialogueReader,
    OmniIOAudioReader,
    OmniIODialogueLoader,
    TextReader,
)


def test_text_reader_reads_and_filters_valid_ids(tmp_path):
    txt = tmp_path / "text.txt"
    txt.write_text("u1 hello world\nu2 second line\n", encoding="utf-8")
    reader = TextReader(str(txt), valid_ids=["u2"])
    assert list(reader.keys()) == ["u2"]
    assert reader["u2"] == "second line"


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
    turns = reader["d1"]
    assert turns[0][0] == "user" and turns[0][1] == "audio"
    audio_array, rate = turns[0][2]
    assert audio_array.shape == (1, 32)
    assert rate == 16000
    assert turns[1] == ("user", "text", "describe")


def test_omniio_dialogue_loader_values_and_items_return_dialogues(monkeypatch):
    """Verify values() and items() iterate keys() rather than yielding raw keys."""
    from types import SimpleNamespace

    from espnet3.systems.speechlm.src.dataloader.multimodal_loader import text_loader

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


def test_omniio_audio_reader_promotes_mono_1d_to_2d(monkeypatch):
    """Verify OmniIOAudioReader always returns [num_channels, num_samples]."""
    from types import SimpleNamespace

    from espnet3.systems.speechlm.src.dataloader.multimodal_loader import audio_loader

    class _FakeTable:
        def row(self, idx, named=True):
            assert idx == 0 and named is True
            return {
                "path": "fake.ark",
                "start_byte_offset": 0,
                "file_size_bytes": 32,
            }

    monkeypatch.setattr(
        audio_loader,
        "audio_read",
        lambda *args, **kwargs: SimpleNamespace(
            array=np.zeros(16, dtype=np.float32), sample_rate=16000
        ),
    )

    reader = OmniIOAudioReader.__new__(OmniIOAudioReader)
    reader.index = {"utt1": 0}
    reader.data = _FakeTable()
    audio, sr = reader["utt1"]
    assert audio.shape == (1, 16)
    assert sr == 16000
