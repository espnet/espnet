import os
import subprocess
import sys

import numpy as np
import pytest

from espnet2.samplers.category_power_sampler import (
    CategoryDatasetPowerSampler,
    CategoryPowerSampler,
    category_power_weights,
    largest_remainder_counts,
)


@pytest.fixture()
def category2utt_file(tmp_path):
    p = tmp_path / "category2utt"
    with p.open("w") as f:
        f.write("c1 utt1 utt2 utt3\n")
        f.write("c2 utt4 utt5 utt6\n")
        f.write("c3 utt7 utt8 utt9")

    return str(p)


@pytest.fixture()
def dataset2utt_file(tmp_path):
    p = tmp_path / "dataset2utt"
    with p.open("w") as f:
        f.write("d1 utt1 utt2 utt3\n")
        f.write("d2 utt4 utt5 utt6 utt7 utt8\n")
        f.write("d3 utt9")

    return str(p)


@pytest.fixture()
def utt2dataset_file(tmp_path):
    p = tmp_path / "utt2dataset"
    with p.open("w") as f:
        f.write("utt1 d1\n")
        f.write("utt2 d1\n")
        f.write("utt3 d1\n")
        f.write("utt4 d2\n")
        f.write("utt5 d2\n")
        f.write("utt6 d2\n")
        f.write("utt7 d2\n")
        f.write("utt8 d2\n")
        f.write("utt9 d3")

    return str(p)


@pytest.fixture()
def shape_file(tmp_path):
    p = tmp_path / "speech_shape"
    with p.open("w") as f:
        f.write("utt1 500\n")
        f.write("utt2 600\n")
        f.write("utt3 400\n")
        f.write("utt4 500\n")
        f.write("utt5 500\n")
        f.write("utt6 550\n")
        f.write("utt7 700\n")
        f.write("utt8 800\n")
        f.write("utt9 900")

    return str(p)


@pytest.mark.parametrize("drop_last", [True, False])
def test_CategoryPowerSampler(category2utt_file, shape_file, drop_last):
    sampler = CategoryPowerSampler(
        batch_bins=1500,
        shape_files=[shape_file],
        min_batch_size=1,
        max_batch_size=None,
        upsampling_factor=0.5,
        dataset_scaling_factor=1.2,
        drop_last=drop_last,
        category2utt_file=category2utt_file,
        epoch=1,
    )

    assert hasattr(sampler, "__iter__")

    batches = list(sampler)
    assert len(batches) > 0


@pytest.mark.parametrize("drop_last", [True, False])
def test_CategoryDatasetPowerSampler(
    category2utt_file, dataset2utt_file, utt2dataset_file, shape_file, drop_last
):
    sampler = CategoryDatasetPowerSampler(
        batch_bins=1500,
        shape_files=[shape_file],
        min_batch_size=1,
        max_batch_size=None,
        category_upsampling_factor=0.5,
        dataset_upsampling_factor=0.5,
        dataset_scaling_factor=1.2,
        drop_last=drop_last,
        category2utt_file=category2utt_file,
        dataset2utt_file=dataset2utt_file,
        utt2dataset_file=utt2dataset_file,
        epoch=1,
    )

    assert hasattr(sampler, "__iter__")

    batches = list(sampler)
    assert len(batches) > 0


def test_CategoryDatasetPowerSampler_same_batches_in_every_process(tmp_path):
    """Each rank builds the batches itself and keeps batch[rank::world_size].

    The ranks are spawned, so each has its own hash seed, and the batches must not
    depend on it.
    """
    utts = [f"utt{i}" for i in range(40)]
    (tmp_path / "category2utt").write_text(
        f"c1 {' '.join(utts[:20])}\nc2 {' '.join(utts[20:])}\n"
    )
    (tmp_path / "dataset2utt").write_text(
        f"d1 {' '.join(utts[::2])}\nd2 {' '.join(utts[1::2])}\n"
    )
    (tmp_path / "utt2dataset").write_text(
        "".join(f"{utt} d{i % 2 + 1}\n" for i, utt in enumerate(utts))
    )
    (tmp_path / "speech_shape").write_text(
        "".join(f"{utt} {100 + i}\n" for i, utt in enumerate(utts))
    )
    script = """
from espnet2.samplers.category_power_sampler import CategoryDatasetPowerSampler

print(
    list(
        CategoryDatasetPowerSampler(
            batch_bins=500,
            shape_files=["speech_shape"],
            category2utt_file="category2utt",
            dataset2utt_file="dataset2utt",
            utt2dataset_file="utt2dataset",
            epoch=1,
        )
    )
)
"""
    path = os.pathsep.join(p for p in [os.getcwd(), *sys.path] if p)
    batches = [
        subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": path, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for hash_seed in ("1", "2")
    ]
    assert "utt" in batches[0]
    assert batches[0] == batches[1]


def test_category_power_weights_are_the_original_catpow_formula():
    """Bit for bit what CategoryPowerSampler computed before the helper."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        sizes = [int(n) for n in rng.integers(1, 10**7, int(rng.integers(1, 30)))]
        beta = float(rng.random())
        total = sum(sizes)
        original = np.array([(n / total) ** beta for n in sizes])
        original /= original.sum()
        assert np.array_equal(category_power_weights(sizes, beta), original)
    assert category_power_weights([90, 9, 1], 0.0).tolist() == [1 / 3] * 3
    assert category_power_weights([90, 9, 1], 1.0) == pytest.approx([0.9, 0.09, 0.01])


def test_largest_remainder_counts():
    assert largest_remainder_counts([1.5, 1.5, 1.0], 4).tolist() == [2, 1, 1]
    assert largest_remainder_counts([0.2, 0.3, 0.5], 1).tolist() == [0, 0, 1]
    x = np.random.default_rng(0).random(50)
    x = 1000 * x / x.sum()
    c = largest_remainder_counts(x, 1000)
    assert c.sum() == 1000 and np.all(np.abs(c - x) < 1)
