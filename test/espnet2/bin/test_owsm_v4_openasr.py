import importlib.util
import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile

RECIPE_LOCAL = (
    Path(__file__).resolve().parents[3] / "egs2" / "owsm_v4" / "s2t1" / "local"
)


def _load_local_module(name: str):
    path = RECIPE_LOCAL / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeDataset(list):
    """Minimal list-backed stand-in supporting column indexing and cast_column."""

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self]
        return super().__getitem__(key)

    def cast_column(self, col, feature):
        assert col == "audio"
        assert feature == ("Audio", False)
        return self


def test_prepare_standard_dataset_decodes_audio_and_filters_ignored(
    tmp_path, monkeypatch
):
    """Standard dataset prep reads bytes/path audio via soundfile and filters refs."""
    prep = _load_local_module("prepare_open_asr_leaderboard")

    buf = io.BytesIO()
    soundfile.write(buf, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    wav_on_disk = tmp_path / "sample.wav"
    soundfile.write(wav_on_disk, np.zeros((800, 2), dtype=np.float32), 8000)

    rows = _FakeDataset(
        [
            {"audio": {"bytes": buf.getvalue(), "path": None}, "text": "Hello   world"},
            {
                "audio": {"bytes": None, "path": str(wav_on_disk)},
                "text": "ignore time segment in scoring",
            },
            {"audio": {"bytes": None, "path": str(wav_on_disk)}, "text": "   "},
            {
                "audio": {"bytes": None, "path": str(wav_on_disk)},
                "text": "Second utterance",
            },
        ]
    )

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Audio = lambda decode=True: ("Audio", decode)
    fake_datasets.load_dataset = lambda repo, cfg, split: rows
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    out_data = tmp_path / "data"
    out_audio = tmp_path / "audio"
    prep.prepare_dataset(
        name="ami_cleaned",
        repo="hf-audio/open-asr-leaderboard",
        config="ami_cleaned",
        split="test",
        output_dir=out_data,
        audio_dir=out_audio,
    )

    dset_dir = out_data / "openasr_ami_cleaned"
    text_lines = (dset_dir / "text").read_text(encoding="utf-8").splitlines()
    assert text_lines == [
        "ami_cleaned_000000 Hello world",
        "ami_cleaned_000003 Second utterance",
    ]
    wav_lines = (dset_dir / "wav.scp").read_text(encoding="utf-8").splitlines()
    assert len(wav_lines) == 2
    for line in wav_lines:
        wav, sr = soundfile.read(line.split()[1])
        assert sr == 16000
        assert wav.ndim == 1
    assert not (dset_dir / "utt2session").exists()


def test_prepare_chunked_dataset_and_session_scoring(tmp_path, monkeypatch):
    """Chunked Earnings22 prep fetches audio/*, links parent transcripts, and scores."""
    prep = _load_local_module("prepare_open_asr_leaderboard")
    scorer = _load_local_module("score_open_asr")

    snapshot_dir = tmp_path / "snapshot"
    audio_subdir = snapshot_dir / "audio"
    audio_subdir.mkdir(parents=True)
    # Write one 16 kHz file and one 8 kHz file (to verify resampling to 16 kHz)
    soundfile.write(
        audio_subdir / "callA_0.wav",
        np.zeros(1600, dtype=np.float32),
        16000,
    )
    soundfile.write(
        audio_subdir / "callA_1.wav",
        np.zeros(800, dtype=np.float32),
        8000,
    )

    parent_rows = _FakeDataset(
        [{"id": "callA", "transcript": "Hello world from earnings call"}]
    )
    chunk_rows = _FakeDataset(
        [
            # Deliberately out of chunk_index order, with no audio or text columns
            {
                "id": "chunk_1",
                "parent_id": "callA",
                "chunk_index": 1,
                "file_name": "callA_1.wav",
            },
            {
                "id": "chunk_0",
                "parent_id": "callA",
                "chunk_index": 0,
                "file_name": "callA_0.wav",
            },
        ]
    )

    def fake_load_dataset(repo, *args, **kwargs):
        if repo == "ArtificialAnalysis/Earnings22-Cleaned-AA":
            return parent_rows
        if repo == "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked":
            return chunk_rows
        raise AssertionError(f"Unexpected repo: {repo}")

    def fake_snapshot_download(repo_id, repo_type, allow_patterns):
        assert repo_id == "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
        assert repo_type == "dataset"
        assert allow_patterns == ["audio/*"]
        return str(snapshot_dir)

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = fake_load_dataset
    fake_hf_hub = types.ModuleType("huggingface_hub")
    fake_hf_hub.snapshot_download = fake_snapshot_download
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)

    out_data = tmp_path / "data"
    out_audio = tmp_path / "audio"
    prep.prepare_dataset(
        name="earnings22_chunked",
        repo="ArtificialAnalysis/Earnings22-Cleaned-AA-chunked",
        config="",
        split="test",
        output_dir=out_data,
        audio_dir=out_audio,
    )

    dset_dir = out_data / "openasr_earnings22_chunked"
    wav_lines = (dset_dir / "wav.scp").read_text(encoding="utf-8").splitlines()
    assert [line.split()[0] for line in wav_lines] == ["callA_00000", "callA_00001"]
    for line in wav_lines:
        wav, sr = soundfile.read(line.split()[1])
        assert sr == 16000
        assert wav.ndim == 1

    u2s_lines = (dset_dir / "utt2session").read_text(encoding="utf-8").splitlines()
    assert u2s_lines == ["callA_00000 callA 0", "callA_00001 callA 1"]
    stext_lines = (dset_dir / "session_text").read_text(encoding="utf-8").splitlines()
    assert stext_lines == ["callA Hello world from earnings call"]

    # Verify session-merged scoring produces 0% WER on matching chunk hypotheses
    hyp_file = tmp_path / "text_nospecial"
    hyp_file.write_text(
        "callA_00001 from earnings call\ncallA_00000 hello world\n",
        encoding="utf-8",
    )
    res = scorer.score_set(
        dset_dir / "text",
        hyp_file,
        lambda s: s.lower(),
        session_files=(dset_dir / "utt2session", dset_dir / "session_text"),
    )
    assert res["wer"] == 0.0
    assert res["utts"] == 1
    assert res["words"] == 5


def test_prepare_chunked_dataset_missing_parent_raises(tmp_path, monkeypatch):
    """Missing parent transcript raises ValueError instead of silently dropping data."""
    prep = _load_local_module("prepare_open_asr_leaderboard")

    def fake_load_dataset(repo, *args, **kwargs):
        if repo == "ArtificialAnalysis/Earnings22-Cleaned-AA":
            return _FakeDataset([{"id": "other_call", "transcript": "text"}])
        return _FakeDataset(
            [{"parent_id": "missing_call", "chunk_index": 0, "file_name": "a.wav"}]
        )

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = fake_load_dataset
    fake_hf_hub = types.ModuleType("huggingface_hub")
    fake_hf_hub.snapshot_download = lambda **kwargs: str(tmp_path)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)

    with pytest.raises(ValueError, match="missing_call"):
        prep.prepare_dataset(
            name="earnings22_chunked",
            repo="ArtificialAnalysis/Earnings22-Cleaned-AA-chunked",
            config="",
            split="test",
            output_dir=tmp_path / "data",
            audio_dir=tmp_path / "audio",
        )


def test_score_open_asr_skips_non_openasr_sets_by_default(tmp_path, monkeypatch):
    """score_open_asr.py scores only OPENASR_PUBLIC_SETS by default, skipping dev."""
    scorer = _load_local_module("score_open_asr")

    data_feats = tmp_path / "dump" / "raw"
    exp_dir = tmp_path / "exp"
    for dset, ref, hyp in [
        ("dev", "bonjour le monde", "bonjour"),
        ("openasr_ami_cleaned", "hello world", "hello world"),
    ]:
        (data_feats / dset).mkdir(parents=True)
        (data_feats / dset / "text").write_text(f"u1 {ref}\n", encoding="utf-8")
        dec_dir = exp_dir / "decode_openasr" / dset
        dec_dir.mkdir(parents=True)
        (dec_dir / "text_nospecial").write_text(f"u1 {hyp}\n", encoding="utf-8")

    fake_whisper = types.ModuleType("whisper")
    fake_norm = types.ModuleType("whisper.normalizers")
    fake_norm.EnglishTextNormalizer = lambda: (lambda s: s.lower())
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    monkeypatch.setitem(sys.modules, "whisper.normalizers", fake_norm)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_open_asr.py",
            "--exp",
            str(exp_dir),
            "--data_feats",
            str(data_feats),
            "--data_dir",
            str(tmp_path / "data"),
        ],
    )

    scorer.main()

    report = (exp_dir / "RESULTS_open_asr.md").read_text(encoding="utf-8")
    assert "openasr_ami_cleaned" in report
    assert "|dev|" not in report
    assert not (exp_dir / "decode_openasr" / "dev" / "score_open_asr").exists()
    assert (
        exp_dir
        / "decode_openasr"
        / "openasr_ami_cleaned"
        / "score_open_asr"
        / "result.txt"
    ).is_file()


def test_word_edits_matches_fallback(monkeypatch):
    """C++ editdistance fast path and pure-Python DP fallback agree."""
    scorer = _load_local_module("score_open_asr")
    pairs = [
        (["a", "b", "c"], ["a", "x", "c", "d"]),
        ([], ["a", "b"]),
        (["hello", "world"], ["hello", "world"]),
    ]
    fast = [scorer.word_edits(r, h) for r, h in pairs]
    monkeypatch.setattr(scorer, "editdistance", None)
    slow = [scorer.word_edits(r, h) for r, h in pairs]
    assert fast == slow == [2, 2, 0]
