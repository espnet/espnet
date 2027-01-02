import numpy as np
import pytest

from espnet2.train.collate_fn import CommonCollateFn, HuBERTCollateFn, common_collate_fn


@pytest.mark.parametrize(
    "float_pad_value, int_pad_value, not_sequence",
    [(0.0, -1, ()), (3.0, 2, ("a",)), (np.inf, 100, ("a", "b"))],
)
def test_common_collate_fn(float_pad_value, int_pad_value, not_sequence):
    data = [
        ("id", dict(a=np.random.randn(3, 5), b=np.random.randn(4).astype(np.int64))),
        ("id2", dict(a=np.random.randn(2, 5), b=np.random.randn(3).astype(np.int64))),
    ]
    t = common_collate_fn(
        data,
        float_pad_value=float_pad_value,
        int_pad_value=int_pad_value,
        not_sequence=not_sequence,
    )

    desired = dict(
        a=np.stack(
            [
                data[0][1]["a"],
                np.pad(
                    data[1][1]["a"],
                    [(0, 1), (0, 0)],
                    mode="constant",
                    constant_values=float_pad_value,
                ),
            ]
        ),
        b=np.stack(
            [
                data[0][1]["b"],
                np.pad(
                    data[1][1]["b"],
                    [(0, 1)],
                    mode="constant",
                    constant_values=int_pad_value,
                ),
            ]
        ),
        a_lengths=np.array([3, 2], dtype=np.int64),
        b_lengths=np.array([4, 3], dtype=np.int64),
    )

    np.testing.assert_array_equal(t[1]["a"], desired["a"])
    np.testing.assert_array_equal(t[1]["b"], desired["b"])

    if "a" not in not_sequence:
        np.testing.assert_array_equal(t[1]["a_lengths"], desired["a_lengths"])
    if "b" not in not_sequence:
        np.testing.assert_array_equal(t[1]["b_lengths"], desired["b_lengths"])


@pytest.mark.parametrize(
    "float_pad_value, int_pad_value, not_sequence",
    [(0.0, -1, ()), (3.0, 2, ("a",)), (np.inf, 100, ("a", "b"))],
)
def test_(float_pad_value, int_pad_value, not_sequence):
    _common_collate_fn = CommonCollateFn(
        float_pad_value=float_pad_value,
        int_pad_value=int_pad_value,
        not_sequence=not_sequence,
    )
    data = [
        ("id", dict(a=np.random.randn(3, 5), b=np.random.randn(4).astype(np.int64))),
        ("id2", dict(a=np.random.randn(2, 5), b=np.random.randn(3).astype(np.int64))),
    ]
    t = _common_collate_fn(data)

    desired = dict(
        a=np.stack(
            [
                data[0][1]["a"],
                np.pad(
                    data[1][1]["a"],
                    [(0, 1), (0, 0)],
                    mode="constant",
                    constant_values=float_pad_value,
                ),
            ]
        ),
        b=np.stack(
            [
                data[0][1]["b"],
                np.pad(
                    data[1][1]["b"],
                    [(0, 1)],
                    mode="constant",
                    constant_values=int_pad_value,
                ),
            ]
        ),
        a_lengths=np.array([3, 2], dtype=np.int64),
        b_lengths=np.array([4, 3], dtype=np.int64),
    )

    np.testing.assert_array_equal(t[1]["a"], desired["a"])
    np.testing.assert_array_equal(t[1]["b"], desired["b"])

    if "a" not in not_sequence:
        np.testing.assert_array_equal(t[1]["a_lengths"], desired["a_lengths"])
    if "b" not in not_sequence:
        np.testing.assert_array_equal(t[1]["b_lengths"], desired["b_lengths"])


@pytest.mark.parametrize(
    "float_pad_value, int_pad_value, not_sequence",
    [(0.0, -1, ()), (3.0, 2, ("a",)), (np.inf, 100, ("a", "b"))],
)
def test_CommonCollateFn_repr(float_pad_value, int_pad_value, not_sequence):
    text = repr(
        CommonCollateFn(
            float_pad_value=float_pad_value,
            int_pad_value=int_pad_value,
            not_sequence=not_sequence,
        )
    )
    print(text)
    assert f"float_pad_value={float_pad_value}," in text
    assert f"int_pad_value={int_pad_value})" in text


@pytest.mark.parametrize(
    (
        "float_pad_value, int_pad_value, not_sequence, label_downsampling, pad,"
        "rand_crop, window_size, window_shift, sample_rate"
    ),
    [
        (0.0, -1, (), 1, True, True, 25, 20, 16),
        (3.0, 2, ("a",), 1, False, False, 25, 20, 16),
        (np.inf, 100, ("a", "b"), 2, True, False, 25, 20, 16),
    ],
)
def test_HuBERT_(
    float_pad_value,
    int_pad_value,
    not_sequence,
    label_downsampling,
    pad,
    rand_crop,
    window_size,
    window_shift,
    sample_rate,
):
    _hubert_collate_fn = HuBERTCollateFn(
        float_pad_value=float_pad_value,
        int_pad_value=int_pad_value,
        not_sequence=not_sequence,
        label_downsampling=label_downsampling,
        pad=pad,
        rand_crop=rand_crop,
        window_size=window_size,
        window_shift=window_shift,
        sample_rate=sample_rate,
    )
    data = [
        (
            "id",
            dict(
                speech=np.random.randn(16000), text=np.random.randn(49).astype(np.int64)
            ),
        ),
        (
            "id2",
            dict(
                speech=np.random.randn(22000), text=np.random.randn(67).astype(np.int64)
            ),
        ),
    ]
    t = _hubert_collate_fn(data)

    if pad:
        desired = dict(
            speech=np.stack(
                [
                    np.pad(
                        data[0][1]["speech"],
                        (0, 6000),
                        mode="constant",
                        constant_values=float_pad_value,
                    ),
                    data[1][1]["speech"],
                ]
            ),
            text=np.stack(
                [
                    np.pad(
                        data[0][1]["text"],
                        (0, 18),
                        mode="constant",
                        constant_values=int_pad_value,
                    )[::label_downsampling],
                    data[1][1]["text"][::label_downsampling],
                ]
            ),
            speech_lengths=np.array([16000, 22000], dtype=np.int64),
            text_lengths=np.array([49, 67], dtype=np.int64),
        )
    else:
        desired = dict(
            speech=np.stack(
                [
                    data[0][1]["speech"],
                    data[1][1]["speech"][:16000],
                ]
            ),
            text=np.stack(
                [
                    data[0][1]["text"][::label_downsampling],
                    data[1][1]["text"][:49:label_downsampling],
                ]
            ),
            speech_lengths=np.array([16000, 16000], dtype=np.int64),
            text_lengths=np.array([49, 49], dtype=np.int64),
        )

    if label_downsampling > 1:
        desired["text_lengths"] = (
            desired["text_lengths"] + 1 - label_downsampling
        ) // label_downsampling + 1

    np.testing.assert_array_equal(t[1]["speech"], desired["speech"])
    np.testing.assert_array_equal(t[1]["text"], desired["text"])

    if "speech" not in not_sequence:
        np.testing.assert_array_equal(t[1]["speech_lengths"], desired["speech_lengths"])
    if "text" not in not_sequence:
        np.testing.assert_array_equal(t[1]["text_lengths"], desired["text_lengths"])


@pytest.mark.parametrize(
    (
        "float_pad_value, int_pad_value, not_sequence, label_downsampling, pad, "
        "rand_crop, window_size, window_shift, sample_rate"
    ),
    [
        (0.0, -1, (), 1, True, True, 25, 20, 16),
        (3.0, 2, ("a",), 1, False, False, 80, 40, 16),
        (np.inf, 100, ("a", "b"), 2, True, False, 25, 20, 16),
    ],
)
def test_HuBERTCollateFn_repr(
    float_pad_value,
    int_pad_value,
    not_sequence,
    label_downsampling,
    pad,
    rand_crop,
    window_size,
    window_shift,
    sample_rate,
):
    text = repr(
        HuBERTCollateFn(
            float_pad_value=float_pad_value,
            int_pad_value=int_pad_value,
            not_sequence=not_sequence,
            label_downsampling=label_downsampling,
            pad=pad,
            rand_crop=rand_crop,
            window_size=window_size,
            window_shift=window_shift,
            sample_rate=sample_rate,
        )
    )
    print(text)
    assert f"float_pad_value={float_pad_value}," in text
    assert f"int_pad_value={int_pad_value}," in text


def test_diar_collate_fn_widens_labels_to_num_spk():
    from espnet2.train.collate_fn import DiarCollateFn

    data = [
        ("a", {"speech": np.ones(4, np.float32), "spk_labels": np.ones((4, 1))}),
        ("b", {"speech": np.ones(3, np.float32), "spk_labels": np.zeros((3, 0))}),
    ]
    ids, batch = DiarCollateFn(num_spk=1, int_pad_value=-1)(data)
    assert ids == ["a", "b"]
    assert batch["spk_labels"].shape == (2, 4, 1)
    np.testing.assert_array_equal(batch["spk_labels"][1].numpy(), np.zeros((4, 1)))
    np.testing.assert_array_equal(batch["spk_labels_lengths"].numpy(), [4, 3])
    # wider labels are kept
    wide = [("c", {"spk_labels": np.ones((2, 3))})]
    assert DiarCollateFn(num_spk=2)(wide)[1]["spk_labels"].shape == (1, 2, 3)


def test_HuBERTCollateFn_invalid_noise_db_range(tmp_path):
    noise_scp = tmp_path / "noise.scp"
    noise_scp.write_text("n1 dummy.wav\n")
    with pytest.raises(ValueError, match="Format error: '1_2_3'"):
        HuBERTCollateFn(
            train=True,
            mix_speech=True,
            noise_scp=str(noise_scp),
            noise_db_range="1_2_3",
        )
