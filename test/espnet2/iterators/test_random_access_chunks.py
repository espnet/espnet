"""--chunk_random_access: chunks read on their own (Omni-IO entries, RTTM labels)."""

import argparse
import itertools
import logging

import numpy as np
import pytest

from espnet2.fileio.omniio_audio import OmniIOAudioScpReader, OmniIOAudioWriter
from espnet2.fileio.rttm import RttmReader
from espnet2.samplers.unsorted_batch_sampler import UnsortedBatchSampler
from espnet2.tasks.abs_task import IteratorOptions
from espnet2.tasks.diar import DiarizationTask
from espnet2.train.collate_fn import CommonCollateFn
from espnet2.train.dataset import ESPnetDataset

RATE = 16000


def _recordings():
    rng = np.random.default_rng(0)
    # values on the 16-bit grid, so FLAC stores them exactly
    return {
        "recA": rng.integers(-2000, 2000, 10500) / 32768.0,
        "recB": rng.integers(-2000, 2000, 4000) / 32768.0,
        "recC": rng.integers(-2000, 2000, 1500) / 32768.0,  # shorter than a chunk
    }


TURNS = {  # espnet RTTM: samples, end inclusive; two speakers each, as collate needs
    "recA": [("s1", 100, 1999), ("s1", 1500, 2599), ("s2", 2400, 3999)],
    "recB": [("s3", 0, 999), ("s4", 3000, 3999)],
    "recC": [("s1", 0, 999), ("s2", 1000, 1499)],
}


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    sigs = _recordings()
    with OmniIOAudioWriter(tmp_path / "arc", d / "wav.scp", format="flac") as w:
        for rec, sig in sigs.items():
            w[rec] = RATE, sig
    with (d / "espnet_rttm").open("w") as f:
        for rec, turns in TURNS.items():
            for spk, s, e in turns:
                f.write(f"SPEAKER {rec} 1 {s} {e} <NA> <NA> {spk} <NA>\n")
            f.write(f"END {rec} <NA> <NA> {len(sigs[rec])} <NA> <NA> <NA> <NA>\n")
    (d / "speech_shape").write_text(
        "".join(f"{rec} {len(sig)}\n" for rec, sig in sigs.items())
    )
    return d, sigs


@pytest.mark.parametrize("start, end", [(0, 1), (0, 4096), (4095, 4097), (100, 10500)])
def test_omniio_read_span_equals_the_slice(data, start, end):
    d, sigs = data
    reader = OmniIOAudioScpReader(d / "wav.scp")
    rate, span = reader.read_span("recA", start, end)
    assert rate == RATE
    np.testing.assert_array_equal(span, reader["recA"][1][start:end])
    np.testing.assert_array_equal(span, sigs["recA"][start:end].astype(np.float32))


@pytest.mark.parametrize("start, end", [(-1, 10), (5, 5), (0, 10501)])
def test_omniio_read_span_outside_raises(data, start, end):
    d, _ = data
    with pytest.raises(ValueError):
        OmniIOAudioScpReader(d / "wav.scp").read_span("recA", start, end)


@pytest.mark.parametrize("start, end", [(0, 2000), (2000, 4000), (4000, 6000), (5, 9)])
def test_rttm_read_span_equals_the_slice(data, start, end):
    d, _ = data
    reader = RttmReader(str(d / "espnet_rttm"))
    span = reader.read_span("recA", start, end)
    assert span.shape == (end - start, 2)  # every speaker of the recording
    np.testing.assert_array_equal(span, reader["recA"][start:end])
    with pytest.raises(ValueError):
        reader.read_span("recA", 0, 10501)


def test_dataset_item_of_a_span(data):
    d, sigs = data
    dataset = ESPnetDataset(
        [
            (str(d / "wav.scp"), "speech", "omniio"),
            (str(d / "espnet_rttm"), "spk_labels", "rttm"),
        ]
    )
    uid, whole = dataset["recA"]
    cid, span = dataset[("recA", 2000, 4000)]
    assert (uid, cid) == ("recA", "recA-0000002000")
    np.testing.assert_array_equal(span["speech"], whole["speech"][2000:4000])
    np.testing.assert_array_equal(span["spk_labels"], whole["spk_labels"][2000:4000])


def _factory(
    d, chunk_length=2000, shift_ratio=1.0, batch_size=2, train=True, extra=(), args=None
):
    parser = DiarizationTask.get_parser()
    args = args or parser.parse_args(
        list(extra)
        + [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            str(chunk_length),
            "--chunk_shift_ratio",
            str(shift_ratio),
            "--num_spk",
            "2",
        ]
    )
    options = _options(d, batch_size, train)
    return DiarizationTask.build_chunk_iter_factory(args, options, "train")


def _options(d, batch_size, train):
    return IteratorOptions(
        preprocess_fn=None,
        collate_fn=CommonCollateFn(float_pad_value=0.0, int_pad_value=-1),
        data_path_and_name_and_type=[
            (str(d / "wav.scp"), "speech", "omniio"),
            (str(d / "espnet_rttm"), "spk_labels", "rttm"),
        ],
        shape_files=[str(d / "speech_shape")],
        batch_size=batch_size,
        batch_bins=0,
        batch_type="unsorted",
        max_cache_size=0.0,
        max_cache_fd=32,
        allow_multi_rates=False,
        distributed=False,
        num_batches=None,
        num_iters_per_epoch=None,
        train=train,
    )


@pytest.mark.parametrize("shift_ratio", [1.0, 0.5])
def test_chunks_cover_each_sequence_from_its_start(data, shift_ratio):
    d, sigs = data
    W, S = 2000, int(2000 * shift_ratio)
    batches = list(_factory(d, shift_ratio=shift_ratio, train=False).build_iter(1))
    ids = list(itertools.chain(*(ids for ids, _ in batches)))
    # recA (10500): the grid, then 8500 for its last 2000 samples; recB (4000):
    # the grid ends at its end; recC (1500) is shorter than a chunk: none
    starts = {
        2000: {"recA": [0, 2000, 4000, 6000, 8000, 8500], "recB": [0, 2000]},
        1000: {"recA": list(range(0, 9000, 1000)) + [8500], "recB": [0, 1000, 2000]},
    }[S]
    want = [f"{rec}-{st:010d}" for rec in sorted(starts) for st in starts[rec]]
    assert ids == want
    for rec, sts in starts.items():  # every sample is in a chunk
        covered = np.zeros(len(sigs[rec]), dtype=bool)
        for st in sts:
            covered[st : st + W] = True
        assert covered.all()
    rttm = RttmReader(str(d / "espnet_rttm"))
    for ids_, batch in batches:
        assert batch["speech"].shape[1] == W
        assert batch["spk_labels"].shape[1:] == (W, 2)
        for i, cid in enumerate(ids_):
            rec, st = cid.rsplit("-", 1)
            st = int(st)
            np.testing.assert_allclose(
                batch["speech"][i].numpy(), sigs[rec][st : st + W], atol=1e-7
            )
            np.testing.assert_array_equal(
                batch["spk_labels"][i].numpy(), rttm[rec][st : st + W]
            )


def test_batches_are_those_of_the_unsorted_sampler(data, tmp_path):
    """Same mini-batches as --batch_type unsorted over a key file of the chunks."""
    d, sigs = data
    starts = {"recA": [0, 2000, 4000, 6000, 8000, 8500], "recB": [0, 2000]}
    keys = [f"{rec}-{st:010d}" for rec in sorted(starts) for st in starts[rec]]
    key_file = tmp_path / "keys"
    key_file.write_text("".join(f"{k} 2000\n" for k in keys))
    want = [list(b) for b in UnsortedBatchSampler(batch_size=2, key_file=str(key_file))]
    factory = _factory(d, batch_size=2)
    got = [list(ids) for ids, _ in factory.build_iter(1, shuffle=False)]
    assert got == want
    # shuffled: the same mini-batches in another order, reproducible per epoch
    e1 = [tuple(ids) for ids, _ in factory.build_iter(1)]
    assert sorted(e1) == sorted(tuple(b) for b in want)
    assert e1 == [tuple(ids) for ids, _ in factory.build_iter(1)]


def test_bad_chunk_length(data):
    d, _ = data
    with pytest.raises(ValueError):
        _factory(d, chunk_length="1000,2000")
    with pytest.raises(RuntimeError):
        _factory(d, chunk_length=20000)


def test_parser_default_is_off():
    args = DiarizationTask.get_parser().parse_args([])
    assert isinstance(args, argparse.Namespace) and args.chunk_random_access is False


@pytest.mark.parametrize("context", [500, 2500])
def test_left_context_on_the_speech_only(data, context):
    """--chunk_left_context C on the speech only.

    The speech chunk is [a - C, a + W), zeros before the start of the
    recording; the labels keep [a, a + W).
    """
    d, sigs = data
    W, C = 2000, context
    factory = _factory(d, train=False, extra=["--chunk_left_context", str(C)])
    rttm = RttmReader(str(d / "espnet_rttm"))
    n = 0
    for ids, batch in factory.build_iter(1):
        assert batch["speech"].shape[1] == C + W
        assert batch["spk_labels"].shape[1] == W
        for i, cid in enumerate(ids):
            rec, st = cid.rsplit("-", 1)
            st = int(st)
            sig = sigs[rec].astype(np.float32)
            want = np.concatenate(
                [np.zeros(max(C - st, 0), np.float32), sig[max(st - C, 0) : st + W]]
            )
            np.testing.assert_array_equal(batch["speech"][i].numpy(), want)
            np.testing.assert_array_equal(
                batch["spk_labels"][i].numpy(), rttm[rec][st : st + W]
            )
            n += 1
    assert n == 8  # recA: 5 chunks and its last 2000 samples, recB: 2 chunks


def test_left_context_needs_fixed_rate(data):
    d, _ = data
    with pytest.raises(ValueError):
        _factory(
            d, extra=["--chunk_left_context", "500", "--chunk_default_fs", "16000"]
        )


@pytest.mark.parametrize("train", [True, False])
def test_model_on_the_speech_after_its_context(data, train):
    """Chunk iterator to diar model with the context removed from the speech.

    Once the C samples of context are removed from the speech (as
    BatchWavAugment(context=C) does), the frames match the labels, in
    training and in validation.
    """
    import torch

    d, _ = data
    W, C = 2000, 512
    parser = DiarizationTask.get_parser()
    args = parser.parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            str(W),
            "--chunk_shift_ratio",
            "1.0",
            "--chunk_left_context",
            str(C),
            "--num_spk",
            "2",
            "--encoder",
            "transformer",
            "--encoder_conf",
            "input_layer=linear",
            "--encoder_conf",
            "num_blocks=1",
            "--encoder_conf",
            "linear_units=16",
            "--encoder_conf",
            "output_size=8",
            "--encoder_conf",
            "attention_heads=2",
            "--decoder",
            "linear",
            "--frontend_conf",
            "fs=16k",
        ]
    )
    model = DiarizationTask.build_model(args)
    model.train(train)
    factory = _factory(d, train=train, args=args)
    for _, batch in factory.build_iter(1):
        speech = batch["speech"][:, C:]  # the model's crop of the context
        assert speech.shape[1] == batch["spk_labels"].shape[1] == W
        with torch.set_grad_enabled(train):
            loss, stats, _ = model(
                speech=speech,
                speech_lengths=torch.full((speech.shape[0],), W),
                spk_labels=batch["spk_labels"],
                spk_labels_lengths=torch.full((speech.shape[0],), W),
            )
        assert torch.isfinite(loss)


def _write_recording(tmp_path, rate, length):
    """One recording `rec` of `length` samples at `rate` and its two-speaker label."""
    rng = np.random.default_rng(rate + length)
    sig = rng.integers(-2000, 2000, length) / 32768.0
    d = tmp_path / "data"
    with OmniIOAudioWriter(tmp_path / "arc", d / "wav.scp", format="flac") as w:
        w["rec"] = rate, sig
    a, b = length // 5, length // 2
    (d / "espnet_rttm").write_text(
        f"SPEAKER rec 1 {a} {b} <NA> <NA> s1 <NA>\n"
        f"SPEAKER rec 1 {b // 2} {length - 1} <NA> <NA> s2 <NA>\n"
        f"END rec <NA> <NA> {length} <NA> <NA> <NA> <NA>\n"
    )
    (d / "speech_shape").write_text(f"rec {length}\n")
    return d, sig.astype(np.float32)


@pytest.mark.parametrize(
    "rate, chunk_length, shift_ratio, context",
    [
        # every rate: overlapping chunks with left context
        (8000, 1000, 0.5, 300),
        (22050, 1000, 0.5, 300),
        (44100, 1000, 0.5, 300),
        (48000, 1000, 0.5, 300),
        # chunk lengths, at 16 kHz
        (16000, 1, 1.0, 0),  # one sample
        (16000, 4096, 1.0, 0),  # one FLAC block (4096 samples)
        (16000, 4097, 0.25, 5000),  # across blocks, context longer than a start
        (16000, 10500, 1.0, 0),  # the whole recording
    ],
)
def test_chunks_at_any_rate_and_length(
    tmp_path, rate, chunk_length, shift_ratio, context
):
    """Chunk positions, audio and labels at 8-48 kHz and chunk lengths.

    Chunk lengths go from one sample to the whole recording; each run has one
    fixed sampling rate.
    """
    L, W, S = 10500, chunk_length, int(chunk_length * shift_ratio)
    d, sig = _write_recording(tmp_path, rate, L)
    extra = ["--chunk_left_context", str(context)] if context else []
    factory = _factory(
        d, chunk_length=W, shift_ratio=shift_ratio, batch_size=3, train=False,
        extra=extra + ["--num_workers", "0"],
    )  # fmt: skip
    rttm = RttmReader(str(d / "espnet_rttm"))
    starts = []
    for ids, batch in factory.build_iter(1):
        for i, cid in enumerate(ids):
            st = int(cid.rsplit("-", 1)[1])
            starts.append(st)
            want = np.concatenate(
                [
                    np.zeros(max(context - st, 0), np.float32),
                    sig[max(st - context, 0) : st + W],
                ]
            )
            np.testing.assert_array_equal(batch["speech"][i].numpy(), want)
            np.testing.assert_array_equal(
                batch["spk_labels"][i].numpy(), rttm["rec"][st : st + W]
            )
    grid = list(range(0, L - W + 1, S))
    assert starts == grid + ([L - W] if grid[-1] != L - W else [])


def _with_categories(
    d, beta, train=True, batch_size=2, max_repeat=None, dataset_beta=None
):
    (d / "utt2category").write_text("recA big\nrecB small\nrecC small\n")
    extra = []
    if max_repeat is not None:
        extra += ["--chunk_max_repeat", str(max_repeat)]
    if dataset_beta is not None:
        (d / "utt2dataset").write_text("recA d1\nrecB d1\nrecC d2\n")
        extra += ["--chunk_dataset_upsampling_factor", str(dataset_beta)]
    args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            "1000",
            "--chunk_shift_ratio",
            "1.0",
            "--num_spk",
            "2",
            "--num_workers",
            "0",
            "--chunk_upsampling_factor",
            str(beta),
        ]
        + extra
    )
    return DiarizationTask.build_chunk_iter_factory(
        args, _options(d, batch_size, train), "train"
    )


ALL_BIG = [f"recA-{s:010d}" for s in list(range(0, 10000, 1000)) + [9500]]
ALL_SMALL = [f"recB-{s:010d}" for s in range(0, 4000, 1000)] + [
    "recC-0000000000",
    "recC-0000000500",
]


def test_upsampling_balances_categories_per_epoch(data):
    """recA: 11 chunks (big), recB + recC: 4 + 2 (small); beta 0: 9 + 8 of 17.

    Every small chunk comes in every epoch (8 of 6), and every big chunk within
    epochs 1 and 2 (9 of 11 per epoch, a cycle of 2 epochs).
    """
    d, sigs = data
    factory = _with_categories(d, 0.0)
    big_seen = set()
    for epoch in (1, 2):
        ids = [i for ids, _ in factory.build_iter(epoch) for i in ids]
        assert len(ids) == 17
        big = [i for i in ids if i.startswith("recA-")]
        assert len(big) == 9 and len(set(big)) == 9
        big_seen |= set(big)
        small = [i for i in ids if not i.startswith("recA-")]
        assert len(small) == 8 and set(small) == set(ALL_SMALL)
    assert big_seen == set(ALL_BIG)
    # the chunks still carry their own samples
    for ids, batch in factory.build_iter(1):
        for k, cid in enumerate(ids):
            rec, st = cid.rsplit("-", 1)
            st = int(st)
            np.testing.assert_allclose(
                batch["speech"][k].numpy(), sigs[rec][st : st + 1000], atol=1e-7
            )


def test_upsampling_max_repeat_caps_small_category(data):
    """beta 0 gives 9 + 8; cap 1 fixes small at 6 and gives big 11."""
    d, _ = data
    factory = _with_categories(d, 0.0, max_repeat=1.0)
    ids = [i for ids, _ in factory.build_iter(1) for i in ids]
    big = [i for i in ids if i.startswith("recA-")]
    small = [i for i in ids if not i.startswith("recA-")]
    assert len(ids) == 17
    assert len(big) == 11 and set(big) == set(ALL_BIG)
    assert len(small) == 6 and set(small) == set(ALL_SMALL)


def test_two_level_upsampling_cli_builds_sampler(data, caplog):
    d, _ = data
    caplog.set_level(logging.INFO)
    factory = _with_categories(d, 0.0, dataset_beta=0.0)
    ids = [i for batch_ids, _ in factory.build_iter(1) for i in batch_ids]
    assert len(ids) == 17
    assert sum(uid.startswith(("recA-", "recB-")) for uid in ids) == 9
    assert sum(uid.startswith("recC-") for uid in ids) == 8
    assert "dataset upsampling factor 0.0" in caplog.text


def test_upsampling_factor_one_and_validation_keep_every_chunk(data, caplog):
    d, _ = data
    caplog.set_level(logging.INFO)
    want = sorted(ALL_BIG + ALL_SMALL)
    for factory in (_with_categories(d, 1.0), _with_categories(d, 0.0, train=False)):
        ids = [i for ids, _ in factory.build_iter(1) for i in ids]
        assert sorted(ids) == want
    assert "dataset upsampling factor" not in caplog.text


def test_upsampling_needs_utt2category(data):
    d, _ = data
    _with_categories(d, 0.5)
    (d / "utt2category").unlink()
    args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            "1000",
            "--num_spk",
            "2",
            "--chunk_upsampling_factor",
            "0.5",
        ]
    )
    with pytest.raises(RuntimeError):
        DiarizationTask.build_chunk_iter_factory(args, _options(d, 2, True), "train")


def test_recording_without_speech_gets_zero_labels(data):
    """An RTTM recording with only its END line: all-zero num_spk columns."""
    d, sigs = data
    with (d / "espnet_rttm").open("a") as f:
        f.write("END recA2 <NA> <NA> 10500 <NA> <NA> <NA> <NA>\n")
    with OmniIOAudioWriter(d.parent / "arc2", d / "wav2.scp", format="flac") as w:
        w["recA2"] = RATE, sigs["recA"]
    (d / "wav.scp").write_text(
        (d / "wav.scp").read_text() + (d / "wav2.scp").read_text()
    )
    with (d / "speech_shape").open("a") as f:
        f.write("recA2 10500\n")
    args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            "2000",
            "--chunk_shift_ratio",
            "1.0",
            "--num_spk",
            "2",
        ]
    )
    options = _options(d, 2, False)
    options.collate_fn = DiarizationTask.build_collate_fn(args, train=False)
    factory = DiarizationTask.build_chunk_iter_factory(args, options, "valid")
    batches = list(factory.build_iter(1))
    seen = 0
    for ids, batch in batches:
        assert batch["spk_labels"].shape[1:] == (2000, 2)
        for k, cid in enumerate(ids):
            if cid.startswith("recA2-"):
                seen += 1
                assert batch["spk_labels"][k].sum() == 0
    assert seen == 6  # 5 on the grid, and the last 2000 of 10500 samples


def test_short_sequence_is_one_padded_chunk_when_kept(data):
    """A sequence shorter than a chunk is one chunk when kept.

    recC (1500) < W (2000): one chunk [0, 1500) with
    --chunk_discard_short_samples false, padded in its batch, with its length.
    """
    d, sigs = data
    factory = _factory(d, train=False, extra=["--chunk_discard_short_samples", "false"])
    rttm = RttmReader(str(d / "espnet_rttm"))
    found = False
    for ids, batch in factory.build_iter(1):
        for i, cid in enumerate(ids):
            n = int(batch["speech_lengths"][i])
            if cid == "recC-0000000000":
                found = True
                assert n == 1500
                np.testing.assert_allclose(
                    batch["speech"][i, :n].numpy(), sigs["recC"], atol=1e-7
                )
                assert int(batch["spk_labels_lengths"][i]) == 1500
                np.testing.assert_array_equal(
                    batch["spk_labels"][i, :1500].numpy(), rttm["recC"]
                )
            else:
                assert n == 2000
    assert found


def test_random_access_chunks_of_one_sequence():
    from espnet2.tasks.abs_task import random_access_chunks

    assert random_access_chunks("r", 10, 4, 4, False) == [
        ("r", 0, 4),
        ("r", 4, 8),
        ("r", 6, 10),
    ]
    # the grid ends at the end: no extra chunk
    assert random_access_chunks("r", 12, 4, 4, False)[-1] == ("r", 8, 12)
    assert len(random_access_chunks("r", 12, 4, 4, False)) == 3
    assert random_access_chunks("r", 3, 4, 4, False) == []
    assert random_access_chunks("r", 3, 4, 4, True) == [("r", 0, 3)]
    assert random_access_chunks("r", 0, 4, 4, True) == []


def test_upsampling_factor_rejected_without_random_access_chunks(data):
    """--chunk_upsampling_factor raises unless training uses random-access chunks."""
    from espnet2.train.distributed_utils import DistributedOption

    d, _ = data
    # chunk iterator with --chunk_random_access false
    args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "false",
            "--chunk_length",
            "1000",
            "--num_spk",
            "2",
            "--chunk_upsampling_factor",
            "0.5",
        ]
    )
    with pytest.raises(ValueError, match="chunk_random_access"):
        DiarizationTask.build_chunk_iter_factory(args, _options(d, 2, True), "train")
    # validation is unaffected
    DiarizationTask.build_chunk_iter_factory(args, _options(d, 2, False), "valid")

    # non-chunk iterator (sequence)
    seq_args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "sequence",
            "--num_spk",
            "2",
            "--chunk_upsampling_factor",
            "0.5",
            "--train_data_path_and_name_and_type",
            f"{d / 'wav.scp'},speech,omniio",
            "--train_data_path_and_name_and_type",
            f"{d / 'espnet_rttm'},spk_labels,rttm",
            "--train_shape_file",
            str(d / "speech_shape"),
            "--valid_data_path_and_name_and_type",
            f"{d / 'wav.scp'},speech,omniio",
            "--valid_data_path_and_name_and_type",
            f"{d / 'espnet_rttm'},spk_labels,rttm",
            "--valid_shape_file",
            str(d / "speech_shape"),
            "--batch_type",
            "unsorted",
            "--batch_size",
            "2",
        ]
    )
    with pytest.raises(ValueError, match="chunk_upsampling_factor"):
        DiarizationTask.build_iter_factory(seq_args, DistributedOption(), "train")
    DiarizationTask.build_iter_factory(seq_args, DistributedOption(), "valid")


def test_chunk_max_repeat_rejected_without_upsampling_factor(data):
    from espnet2.train.distributed_utils import DistributedOption

    d, _ = data
    args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            "1000",
            "--num_spk",
            "2",
            "--chunk_max_repeat",
            "1.0",
        ]
    )
    with pytest.raises(ValueError, match="needs --chunk_upsampling_factor"):
        DiarizationTask.build_chunk_iter_factory(args, _options(d, 2, True), "train")
    DiarizationTask.build_chunk_iter_factory(args, _options(d, 2, False), "valid")

    seq_args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "sequence",
            "--num_spk",
            "2",
            "--chunk_max_repeat",
            "1.0",
            "--train_data_path_and_name_and_type",
            f"{d / 'wav.scp'},speech,omniio",
            "--train_data_path_and_name_and_type",
            f"{d / 'espnet_rttm'},spk_labels,rttm",
            "--train_shape_file",
            str(d / "speech_shape"),
            "--valid_data_path_and_name_and_type",
            f"{d / 'wav.scp'},speech,omniio",
            "--valid_data_path_and_name_and_type",
            f"{d / 'espnet_rttm'},spk_labels,rttm",
            "--valid_shape_file",
            str(d / "speech_shape"),
            "--batch_type",
            "unsorted",
            "--batch_size",
            "2",
        ]
    )
    with pytest.raises(ValueError, match="needs --chunk_upsampling_factor"):
        DiarizationTask.build_iter_factory(seq_args, DistributedOption(), "train")
    DiarizationTask.build_iter_factory(seq_args, DistributedOption(), "valid")


def test_chunk_max_repeat_rejected_below_one(data):
    d, _ = data
    args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            "1000",
            "--num_spk",
            "2",
            "--chunk_upsampling_factor",
            "0",
            "--chunk_max_repeat",
            "0.5",
        ]
    )
    with pytest.raises(
        ValueError, match=r"--chunk_max_repeat must be a finite number >= 1: 0\.5"
    ):
        DiarizationTask.build_chunk_iter_factory(args, _options(d, 2, True), "train")


def test_chunk_dataset_factor_rejected_without_upsampling_factor(data):
    from espnet2.train.distributed_utils import DistributedOption

    d, _ = data
    args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            "1000",
            "--num_spk",
            "2",
            "--chunk_dataset_upsampling_factor",
            "0.5",
        ]
    )
    with pytest.raises(ValueError, match="needs --chunk_upsampling_factor"):
        DiarizationTask.build_chunk_iter_factory(args, _options(d, 2, True), "train")

    seq_args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "sequence",
            "--num_spk",
            "2",
            "--chunk_dataset_upsampling_factor",
            "0.5",
            "--train_data_path_and_name_and_type",
            f"{d / 'wav.scp'},speech,omniio",
            "--train_data_path_and_name_and_type",
            f"{d / 'espnet_rttm'},spk_labels,rttm",
            "--train_shape_file",
            str(d / "speech_shape"),
            "--batch_type",
            "unsorted",
            "--batch_size",
            "2",
        ]
    )
    with pytest.raises(ValueError, match="needs --chunk_upsampling_factor"):
        DiarizationTask.build_iter_factory(seq_args, DistributedOption(), "train")


@pytest.mark.parametrize("beta", ["-0.1", "1.1", "nan"])
def test_chunk_dataset_factor_rejected_outside_unit_interval(data, beta):
    d, _ = data
    args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            "1000",
            "--num_spk",
            "2",
            "--chunk_upsampling_factor",
            "0.5",
            "--chunk_dataset_upsampling_factor",
            beta,
        ]
    )
    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        DiarizationTask.build_chunk_iter_factory(args, _options(d, 2, True), "train")


def test_chunk_dataset_factor_needs_utt2dataset(data):
    d, _ = data
    (d / "utt2category").write_text("recA a\nrecB b\nrecC c\n")
    args = DiarizationTask.get_parser().parse_args(
        [
            "--iterator_type",
            "chunk",
            "--chunk_random_access",
            "true",
            "--chunk_length",
            "1000",
            "--num_spk",
            "2",
            "--chunk_upsampling_factor",
            "0.5",
            "--chunk_dataset_upsampling_factor",
            "0.5",
        ]
    )
    with pytest.raises(RuntimeError, match="needs .*utt2dataset"):
        DiarizationTask.build_chunk_iter_factory(args, _options(d, 2, True), "train")
