"""Tests for the x-vector runner used by compute_xvectors."""

import json
from test.espnet3.systems.esp2_gan_tts._xvector_helpers import (
    make_provider,
    write_wav,
)

import numpy as np
import pytest
import soundfile as sf
import torch

from espnet3.systems.esp2_gan_tts.src.xvector_provider import XVectorProvider
from espnet3.systems.esp2_gan_tts.src.xvector_runner import XVectorRunner

# ===============================================================
# Test Case Summary
# ===============================================================
#
# extraction and persistence
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_forward_writes_embedding               | forward() saves <utt>.pt and |
# |                                             | reports status 'ok'.         |
# | test_forward_skips_existing                 | An existing .pt is skipped   |
# |                                             | without re-reading audio.    |
# | test_forward_accepts_iterable               | An iterable index yields a   |
# |                                             | list of status dicts.        |
# | test_forward_converts_embedding_types       | ndarray/tensor/list are all  |
# |                                             | stored as float32 tensors.   |
# | test_load_audio_mixes_stereo_to_mono        | Multi-channel input is mixed |
# |                                             | down to mono float32.        |
# | test_load_audio_keeps_mono_untouched        | Mono input keeps its shape,  |
# |                                             | dtype and native rate.       |
# | test_extract_embedding_dispatches_toolkit   | Each toolkit reaches its own |
# |                                             | extractor; unknown raises.   |
# | test_extract_speechbrain_uses_encode_batch  | The speechbrain path batches |
# |                          | the signal and returns a 1-D embedding.          |
# | test_extract_espnet_resamples_and_mixes     | The espnet path resamples    |
# |                                             | and mixes down to mono.      |
# | test_extract_rawnet_pads_short_audio        | RawNet pads short clips into |
# |                                             | ten 3-second segments.       |
# | test_extract_rawnet_resamples               | Non-16 kHz input is          |
# |                                             | resampled before segmenting. |
#
# shard results
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_shard_results_merge_in_manifest_order  | Records written to two       |
# |                          | shards come back from merge() sorted by idx.     |
# | test_open_writers_starts_a_shard_empty      | Re-opening a shard drops the |
# |                                             | records of its earlier run.  |
# | test_merge_skips_shards_without_results     | A shard with no results file |
# |                          | and blank lines contribute nothing.              |


def test_forward_writes_embedding(manifest, tmp_path, stub_model):
    """One index writes its .pt file and reports status ok."""
    env = make_provider(manifest, tmp_path).build_env_local()

    result = XVectorRunner.forward(0, **env)

    assert result == {"idx": 0, "utt_id": "u1", "status": "ok"}
    saved = torch.load(str(env["xvector_dir"] / "u1.pt"))
    assert saved.dtype == torch.float32
    assert saved.shape == (192,)


def test_forward_skips_existing(manifest, tmp_path, stub_model, monkeypatch):
    """An existing .pt file is kept without re-reading the audio."""
    env = make_provider(manifest, tmp_path).build_env_local()
    XVectorRunner.forward(0, **env)

    def _fail(*args, **kwargs):
        raise AssertionError("audio must not be re-read for an existing .pt")

    monkeypatch.setattr(XVectorRunner, "_load_audio", staticmethod(_fail))

    assert XVectorRunner.forward(0, **env) == {
        "idx": 0,
        "utt_id": "u1",
        "status": "skipped",
    }


def test_forward_accepts_iterable(manifest, tmp_path, stub_model):
    """An iterable of indices yields one status per utterance."""
    env = make_provider(manifest, tmp_path).build_env_local()

    results = XVectorRunner.forward(range(3), **env)

    assert [r["utt_id"] for r in results] == ["u1", "u2", "u3"]
    assert {r["status"] for r in results} == {"ok"}


@pytest.mark.parametrize(
    "embedding",
    [
        np.zeros(4, dtype=np.float64),
        torch.zeros(4, dtype=torch.float64),
        [0.0, 0.0, 0.0, 0.0],
    ],
)
def test_forward_converts_embedding_types(manifest, tmp_path, monkeypatch, embedding):
    """Tensors, arrays and lists are all persisted as a 1-D float tensor."""
    monkeypatch.setattr(
        XVectorProvider, "_build_model", staticmethod(lambda *a, **k: "MODEL")
    )
    monkeypatch.setattr(
        XVectorRunner,
        "_extract_embedding",
        staticmethod(lambda wav, sr, model, toolkit, device: embedding),
    )
    env = make_provider(manifest, tmp_path).build_env_local()

    XVectorRunner.forward(0, **env)

    saved = torch.load(str(env["xvector_dir"] / "u1.pt"))
    assert saved.dtype == torch.float32
    assert saved.shape == (4,)


def test_load_audio_mixes_stereo_to_mono(tmp_path):
    """_load_audio owns the mono mix-down that librosa.load used to provide."""
    path = tmp_path / "stereo.wav"
    stereo = np.stack(
        [np.full(16, 1.0, dtype=np.float32), np.full(16, -0.5, dtype=np.float32)],
        axis=-1,
    )
    sf.write(path, stereo, 16000)

    wav, in_sr = XVectorRunner._load_audio(path)

    assert in_sr == 16000
    assert wav.ndim == 1
    assert wav.shape == (16,)
    assert wav.dtype == np.float32
    np.testing.assert_allclose(wav, 0.25, atol=1e-4)


def test_load_audio_keeps_mono_untouched(tmp_path):
    """Mono audio is returned as float32 at its own rate."""
    wav, in_sr = XVectorRunner._load_audio(write_wav(tmp_path, seconds=0.5, sr=8000))

    assert (wav.ndim, in_sr, wav.shape) == (1, 8000, (4000,))
    assert wav.dtype == np.float32


def test_extract_embedding_dispatches_toolkit(monkeypatch):
    """``_extract_embedding`` dispatches on the toolkit name."""
    seen = []
    for name in ("espnet", "speechbrain", "rawnet"):
        monkeypatch.setattr(
            XVectorRunner,
            f"_extract_{name}",
            staticmethod(lambda wav, sr, model, device, n=name: seen.append(n)),
        )

    wav = np.zeros(16, dtype=np.float32)
    for name in ("espnet", "speechbrain", "rawnet"):
        XVectorRunner._extract_embedding(wav, 16000, "MODEL", name, "cpu")
    assert seen == ["espnet", "speechbrain", "rawnet"]

    with pytest.raises(ValueError, match="Unknown toolkit: nope"):
        XVectorRunner._extract_embedding(wav, 16000, "MODEL", "nope", "cpu")


def test_extract_speechbrain_uses_encode_batch(fake_speechbrain):
    """The speechbrain path adds the batch axis and flattens (batch, 1, emb).

    The runner must add the batch axis and flatten the result so the default
    toolkit persists the same 1-D shape as the espnet and rawnet paths.
    """

    class _Model:
        def __init__(self):
            self.seen_shapes = []

        def encode_batch(self, wav_tensor):
            self.seen_shapes.append(tuple(wav_tensor.shape))
            return torch.zeros(1, 1, 192)

    model = _Model()
    out = XVectorRunner._extract_speechbrain(
        np.zeros(16000, dtype=np.float32), 16000, model, "cpu"
    )

    assert model.seen_shapes == [(1, 16000)]
    assert out.shape == (192,)


def test_extract_espnet_resamples_and_mixes():
    """The espnet path resamples to 16 kHz and mixes to mono first."""
    seen = {}

    def _model(wav_tensor):
        seen["shape"] = tuple(wav_tensor.shape)
        return torch.zeros(192)

    # 8 kHz stereo input must arrive as mono at the espnet default of 16 kHz.
    out = XVectorRunner._extract_espnet(
        np.zeros((2, 8000), dtype=np.float32), 8000, _model, "cpu"
    )

    assert len(seen["shape"]) == 1
    assert seen["shape"][0] == 16000
    assert out.shape == (192,)


def test_extract_rawnet_pads_short_audio():
    """The rawnet path pads audio shorter than its window."""
    seen = {}

    def _model(audios):
        seen["shape"] = tuple(audios.shape)
        return torch.zeros(10, 256)

    # A 0.5 s clip is shorter than RawNet3's 3 s window and must be padded.
    out = XVectorRunner._extract_rawnet(
        np.zeros(8000, dtype=np.float32), 16000, _model, "cpu"
    )

    assert seen["shape"] == (10, 48000)
    assert out.shape == (256,)


def test_extract_rawnet_resamples():
    """The rawnet path resamples to 16 kHz before extracting."""
    seen = {}

    def _model(audios):
        seen["shape"] = tuple(audios.shape)
        return torch.zeros(10, 256)

    # 8 kHz in must be resampled to 16 kHz before the 3 s windows are cut.
    out = XVectorRunner._extract_rawnet(
        np.zeros(80000, dtype=np.float32), 8000, _model, "cpu"
    )

    assert seen["shape"] == (10, 48000)
    assert out.shape == (256,)


def test_forward_persists_a_1d_vector_whatever_the_toolkit_returns(
    manifest, tmp_path, stub_model, monkeypatch
):
    """The espnet path flattens Speech2Embedding's (1, D) to the (D,) it stores."""
    monkeypatch.setattr(
        XVectorRunner,
        "_extract_embedding",
        staticmethod(lambda *a, **k: torch.ones(1, 192)),
    )
    env = make_provider(manifest, tmp_path).build_env_local()
    XVectorRunner.forward(0, **env)
    saved = torch.load(str(env["xvector_dir"] / "u1.pt"))
    assert tuple(saved.shape) == (192,)


# ---------------------------------------------------------------
# shard results
# ---------------------------------------------------------------


def _write_shard(shard_dir, results):
    """Write ``results`` to one shard the way the base runner's shard loop does."""
    shard_dir.mkdir(parents=True)
    writers = XVectorRunner.open_writers(shard_dir)
    for result in results:
        XVectorRunner.write_record(writers, result, state={})
    XVectorRunner.close_writers(writers, state={})


def test_shard_results_merge_in_manifest_order(manifest, tmp_path, stub_model):
    """Records written to two shards come back from ``merge`` sorted by ``idx``."""
    provider = make_provider(manifest, tmp_path)
    env = provider.build_env_local()
    shards = [tmp_path / "shards" / "split.0", tmp_path / "shards" / "split.1"]

    # The first shard holds the last utterance and a batched call that already
    # found its embedding on disk; the second holds the remaining utterance.
    XVectorRunner.forward(1, **env)
    _write_shard(
        shards[0],
        [XVectorRunner.forward(2, **env), XVectorRunner.forward([1], **env)],
    )
    _write_shard(shards[1], [XVectorRunner.forward(0, **env)])

    # One JSON object per line, in the order each shard produced them.
    lines = (shards[0] / "results.jsonl").read_text().splitlines()
    assert [json.loads(line)["idx"] for line in lines] == [2, 1]

    runner = XVectorRunner(provider=provider, output_dir=tmp_path / "shards")
    assert runner.merge(shards) == [
        {"idx": 0, "utt_id": "u1", "status": "ok"},
        {"idx": 1, "utt_id": "u2", "status": "skipped"},
        {"idx": 2, "utt_id": "u3", "status": "ok"},
    ]


def test_open_writers_starts_a_shard_empty(manifest, tmp_path):
    """A shard that runs again does not keep the records of its earlier run."""
    shard = tmp_path / "split.0"
    _write_shard(shard, [{"idx": 5, "utt_id": "old", "status": "ok"}])

    writers = XVectorRunner.open_writers(shard)
    assert sorted(writers) == ["results"]
    XVectorRunner.write_record(
        writers, {"idx": 0, "utt_id": "u1", "status": "skipped"}, state={}
    )
    XVectorRunner.close_writers(writers, state={})

    runner = XVectorRunner(provider=make_provider(manifest, tmp_path))
    assert runner.merge([shard]) == [{"idx": 0, "utt_id": "u1", "status": "skipped"}]


def test_merge_skips_shards_without_results(manifest, tmp_path):
    """A shard without ``results.jsonl``, and blank lines, contribute nothing."""
    written = tmp_path / "split.0"
    _write_shard(written, [{"idx": 0, "utt_id": "u1", "status": "ok"}])
    with (written / "results.jsonl").open("a", encoding="utf-8") as results_file:
        results_file.write("\n")
    unfinished = tmp_path / "split.1"
    unfinished.mkdir()

    runner = XVectorRunner(provider=make_provider(manifest, tmp_path))

    assert runner.merge([unfinished, written]) == [
        {"idx": 0, "utt_id": "u1", "status": "ok"}
    ]
    assert runner.merge([unfinished]) == []
