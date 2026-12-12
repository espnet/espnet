from collections import Counter, defaultdict

import numpy as np
import pytest

from espnet2.samplers.category_power_chunk_sampler import (
    CategoryPowerChunkSampler,
    capped_counts,
)
from espnet2.samplers.category_power_sampler import (
    CategoryDatasetPowerSampler,
    CategoryPowerSampler,
    category_power_weights,
    largest_remainder_counts,
)


def _chunks():
    # category a: 90 chunks over two sequences, b: 9, c: 1
    chunks = [("a1", i, i + 10) for i in range(0, 600, 10)]
    chunks += [("a2", i, i + 10) for i in range(0, 300, 10)]
    chunks += [("b1", i, i + 10) for i in range(0, 90, 10)]
    chunks += [("c1", 0, 10)]
    return chunks


UTT2CAT = {"a1": "a", "a2": "a", "b1": "b", "c1": "c"}


def _per_category(batches):
    return Counter(UTT2CAT[uid] for b in batches for uid, _, _ in b)


def _two_level_chunks():
    sizes = {("d1", "a"): 6, ("d1", "b"): 2, ("d2", "a"): 2}
    chunks = []
    utt2category = {}
    utt2dataset = {}
    for (dataset, category), size in sizes.items():
        uid = f"{dataset}-{category}"
        chunks.extend((uid, i, i + 1) for i in range(size))
        utt2category[uid] = category
        utt2dataset[uid] = dataset
    return chunks, utt2category, utt2dataset


def _two_level_sampler(beta_l=0.0, beta_d=0.0, **kwargs):
    chunks, utt2category, utt2dataset = _two_level_chunks()
    return CategoryPowerChunkSampler(
        chunks,
        utt2category,
        2,
        beta_l,
        utt2dataset=utt2dataset,
        dataset_upsampling_factor=beta_d,
        **kwargs,
    )


def test_two_level_shares_are_dataset_times_category_shares():
    # Both betas 0: datasets split 5/5; d1 categories split that share 3/2
    # after largest-remainder rounding, while d2 has one category.
    assert _two_level_sampler().category_counts() == {
        '["d1","a"]': (6, 3),
        '["d1","b"]': (2, 2),
        '["d2","a"]': (2, 5),
    }


def test_two_level_factor_one_keeps_every_chunk_once():
    sampler = _two_level_sampler(beta_l=1.0, beta_d=1.0)
    chunks, _, _ = _two_level_chunks()
    assert sorted(c for batch in sampler.generate(7) for c in batch) == sorted(chunks)


def test_two_level_factor_zero_gives_equal_dataset_totals():
    counts = _two_level_sampler(beta_l=0.3, beta_d=0.0).category_counts()
    assert sum(m for key, (_, m) in counts.items() if key.startswith('["d1"')) == 5
    assert sum(m for key, (_, m) in counts.items() if key.startswith('["d2"')) == 5


def test_two_level_upsamples_tiny_corpus_inside_large_dataset():
    chunks = [("large", i, i + 1) for i in range(90)]
    chunks += [("tiny", i, i + 1) for i in range(10)]
    chunks += [("other", i, i + 1) for i in range(100)]
    utt2dataset = {"large": "d1", "tiny": "d1", "other": "d2"}
    corpora = {"large": "large", "tiny": "tiny", "other": "other"}
    composite = {uid: f"{utt2dataset[uid]}/{corpora[uid]}" for uid in utt2dataset}
    flat = CategoryPowerChunkSampler(chunks, composite, 10, 0.0)
    hierarchical = CategoryPowerChunkSampler(
        chunks,
        corpora,
        10,
        0.0,
        utt2dataset=utt2dataset,
        dataset_upsampling_factor=1.0,
    )
    flat_tiny = sum(c[0] == "tiny" for batch in flat.generate(1) for c in batch)
    hierarchical_tiny = sum(
        c[0] == "tiny" for batch in hierarchical.generate(1) for c in batch
    )
    assert 10 < hierarchical_tiny < flat_tiny
    assert hierarchical_tiny == 50
    assert flat_tiny == 67


@pytest.mark.parametrize(
    "max_repeat,expected_x,expected_y",
    [(1, 1, 49), (2, 2, 48)],
)
def test_two_level_max_repeat_redistributes_inside_dataset_first(
    max_repeat, expected_x, expected_y
):
    sizes = {("d1", "a"): 50, ("d2", "x"): 1, ("d2", "y"): 49}
    chunks = []
    utt2category = {}
    utt2dataset = {}
    for (dataset, category), size in sizes.items():
        uid = f"{dataset}-{category}"
        chunks.extend((uid, i, i + 1) for i in range(size))
        utt2category[uid] = category
        utt2dataset[uid] = dataset
    sampler = CategoryPowerChunkSampler(
        chunks,
        utt2category,
        10,
        0.0,
        max_repeat=max_repeat,
        utt2dataset=utt2dataset,
        dataset_upsampling_factor=0.0,
    )
    assert sampler.category_counts() == {
        '["d1","a"]': (50, 50),
        '["d2","x"]': (1, expected_x),
        '["d2","y"]': (49, expected_y),
    }


def test_two_level_max_repeat_applies_to_pairs():
    assert _two_level_sampler(max_repeat=1).category_counts() == {
        '["d1","a"]': (6, 6),
        '["d1","b"]': (2, 2),
        '["d2","a"]': (2, 2),
    }


@pytest.mark.parametrize(
    "utt2dataset,dataset_beta",
    [(None, 0.5), ({"a1": "d"}, None)],
)
def test_two_level_options_must_be_given_together(utt2dataset, dataset_beta):
    with pytest.raises(ValueError, match="must be supplied together"):
        CategoryPowerChunkSampler(
            _chunks(),
            UTT2CAT,
            8,
            0.5,
            utt2dataset=utt2dataset,
            dataset_upsampling_factor=dataset_beta,
        )


@pytest.mark.parametrize("beta", [-0.1, 1.1, float("nan")])
def test_bad_dataset_factor(beta):
    with pytest.raises(ValueError, match="dataset_upsampling_factor"):
        CategoryPowerChunkSampler(
            _chunks(),
            UTT2CAT,
            8,
            0.5,
            utt2dataset={uid: "d" for uid in UTT2CAT},
            dataset_upsampling_factor=beta,
        )


def test_sequence_without_dataset():
    with pytest.raises(KeyError, match="z is not in utt2dataset"):
        CategoryPowerChunkSampler(
            _chunks() + [("z", 0, 10)],
            {**UTT2CAT, "z": "z"},
            8,
            0.5,
            utt2dataset={uid: "d" for uid in UTT2CAT},
            dataset_upsampling_factor=0.5,
        )


def test_two_level_count_keys_are_collision_safe():
    chunks = [("u1", 0, 1), ("u2", 0, 1)]
    sampler = CategoryPowerChunkSampler(
        chunks,
        {"u1": "b/c", "u2": "c"},
        2,
        1.0,
        utt2dataset={"u1": "a", "u2": "a/b"},
        dataset_upsampling_factor=1.0,
    )
    assert set(sampler.category_counts()) == {'["a","b/c"]', '["a/b","c"]'}


def test_factor_one_keeps_every_chunk_once():
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 1.0)
    drawn = [c for b in s.generate(3) for c in b]
    assert sorted(drawn) == sorted(_chunks())


def test_factor_zero_balances_the_categories():
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.0)
    counts = _per_category(s.generate(1))
    assert sum(counts.values()) == 100
    assert sorted(counts.values()) == [33, 33, 34]
    # the single chunk of c is repeated, a is a subset without repeats
    a = [c for b in s.generate(1) for c in b if UTT2CAT[c[0]] == "a"]
    assert len(set(a)) == len(a)


def test_max_repeat_caps_small_category_and_redistributes_quota():
    # beta 0 starts at 34, 33, 33. c is capped at 10; the remaining 90 is
    # split equally by weight between a and b: a=45, b=45, c=10.
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.0, max_repeat=10)
    assert s.category_counts() == {"a": (90, 45), "b": (9, 45), "c": (1, 10)}
    for epoch in (1, 2, 3):
        assert _per_category(s.generate(epoch)) == Counter(a=45, b=45, c=10)


def test_max_repeat_none_and_nonbinding_cap_preserve_draws():
    plain = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.3)
    uncapped = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.3, max_repeat=None)
    nonbinding = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.3, max_repeat=1000)
    assert plain.num_drawn == uncapped.num_drawn == nonbinding.num_drawn
    for seed in (0, 1, 7):
        assert plain.generate(seed) == uncapped.generate(seed)
        assert plain.generate(seed) == nonbinding.generate(seed)


def test_max_repeat_one_draws_every_chunk_once():
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.0, max_repeat=1)
    assert s.category_counts() == {"a": (90, 90), "b": (9, 9), "c": (1, 1)}
    for epoch in (1, 2, 3):
        drawn = s.generate(epoch)
        assert sorted(c for batch in drawn for c in batch) == sorted(_chunks())


def test_capped_counts_uses_multiple_water_filling_steps():
    # Equal initial shares are 13/3. Fixing cap 2 leaves 11/2; fixing cap 4
    # then leaves 7 for the final category.
    assert capped_counts([1 / 3, 1 / 3, 1 / 3], [1, 2, 10], 13, 2).tolist() == [2, 4, 7]


def test_capped_counts_tolerates_float_product_roundoff():
    # 1.14 * 50 is represented just below 57, but the mathematical cap is 57.
    assert capped_counts([0.9, 0.1], [50, 50], 100, 1.14).tolist() == [57, 43]


def test_capped_counts_does_not_round_a_cap_up():
    # 1.9999999999 * 1 is below 2, so the cap of the 1-chunk category is 1.
    counts = capped_counts([0.9, 0.1], [1, 9], 10, 1.9999999999)
    assert counts.tolist() == [1, 9]


def test_capped_counts_rounding_respects_caps_and_total():
    for sizes in ([1, 2, 10], [3, 7, 11], [1, 1, 1, 20]):
        for beta in (0.0, 0.3, 0.5, 1.0):
            weights = category_power_weights(sizes, beta)
            for max_repeat in (1.0, 1.1, 1.5, 2.0, 1000.0):
                caps = np.floor(max_repeat * np.array(sizes)).astype(int)
                for total in (1, sum(sizes) // 2, sum(sizes)):
                    counts = capped_counts(weights, sizes, total, max_repeat)
                    assert np.all(counts <= caps)
                    assert np.all(counts >= 0)
                    assert counts.sum() == total


@pytest.mark.parametrize("max_repeat", [0.0, 0.99, -1.0, float("nan"), float("inf")])
def test_bad_max_repeat(max_repeat):
    with pytest.raises(ValueError, match="max_repeat must be a finite number >= 1"):
        CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.0, max_repeat=max_repeat)


def test_power_law_shares():
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.5)
    w = {"a": 90**0.5, "b": 9**0.5, "c": 1.0}
    total = sum(w.values())
    counts = s.category_counts()
    for c, (n, m) in counts.items():
        assert abs(m - 100 * w[c] / total) < 1
    assert sum(m for _, m in counts.values()) == 100


def test_epochs_differ_and_repeat():
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.3)
    assert s.generate(1) == s.generate(1)
    assert s.generate(1) != s.generate(2)
    # downsampled category: other chunks in another epoch

    def chunks_of_a(epoch):
        return {c for b in s.generate(epoch) for c in b if UTT2CAT[c[0]] == "a"}

    assert chunks_of_a(1) != chunks_of_a(2)


def test_batches_split_like_unsorted():
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.0)
    batches = s.generate(0)
    assert len(batches) == len(s) == 100 // 8
    assert all(8 <= len(b) <= 9 for b in batches)
    assert (
        len(CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.0, num_batches=3)) == 3
    )


def test_ranks_share_the_draw():
    full = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.0).generate(5)
    parts = [
        CategoryPowerChunkSampler(
            _chunks(), UTT2CAT, 8, 0.0, rank=r, world_size=2
        ).generate(5)
        for r in range(2)
    ]
    for k, b in enumerate(full):
        assert sorted(parts[0][k] + parts[1][k]) == sorted(b)


@pytest.mark.parametrize("beta", [-0.1, 1.5])
def test_bad_factor(beta):
    with pytest.raises(ValueError):
        CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, beta)


def test_sequence_without_category():
    with pytest.raises(KeyError):
        CategoryPowerChunkSampler(_chunks() + [("z", 0, 10)], UTT2CAT, 8, 0.5)


@pytest.mark.parametrize("beta", [0.0, 0.3, 0.5, 1.0])
def test_same_shares_as_category_power_sampler(tmp_path, beta):
    """The chunk sampler gives each category catpow's share P(l), rounded.

    One utterance per category whose size is the number of chunks of that
    category, so that catpow's bins and the chunk counts are the same n_l.
    CategoryDatasetPowerSampler with one dataset gives the same P(l | d).
    """
    sizes = {"a": 90, "b": 9, "c": 1}
    (tmp_path / "category2utt").write_text("".join(f"{c} u{c}\n" for c in sizes))
    (tmp_path / "shape").write_text("".join(f"u{c} {n}\n" for c, n in sizes.items()))
    (tmp_path / "dataset2utt").write_text("d " + " ".join(f"u{c}" for c in sizes))
    (tmp_path / "utt2dataset").write_text("".join(f"u{c} d\n" for c in sizes))
    files = dict(
        batch_bins=1000,
        shape_files=[str(tmp_path / "shape")],
        category2utt_file=str(tmp_path / "category2utt"),
    )
    catpow = CategoryPowerSampler(upsampling_factor=beta, **files)
    by_dataset = CategoryDatasetPowerSampler(
        category_upsampling_factor=beta,
        dataset2utt_file=str(tmp_path / "dataset2utt"),
        utt2dataset_file=str(tmp_path / "utt2dataset"),
        **files,
    )
    chunk = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, beta)

    probs = dict(zip(catpow.categories, catpow.category_probs))
    assert probs == pytest.approx(by_dataset.dataset_category_probs["d"], abs=0)
    expected = largest_remainder_counts(
        100 * np.array([probs[c] for c in chunk.categories]), 100
    )
    assert list(chunk.num_drawn.values()) == expected.tolist()
    assert list(probs.values()) == list(
        category_power_weights(list(sizes.values()), beta)
    )


@pytest.mark.parametrize(
    "beta_l,beta_d", [(0.0, 0.0), (0.0, 1.0), (0.5, 0.3), (1.0, 1.0)]
)
def test_two_level_shares_match_category_dataset_power_sampler(
    tmp_path, beta_l, beta_d
):
    sizes = {
        ("d1", "a"): 600,
        ("d1", "b"): 200,
        ("d2", "a"): 100,
        ("d2", "c"): 300,
    }
    chunks = []
    utt2category = {}
    utt2dataset = {}
    category2utts = defaultdict(list)
    dataset2utts = defaultdict(list)
    for (dataset, category), size in sizes.items():
        uid = f"u-{dataset}-{category}"
        chunks.extend((uid, i, i + 1) for i in range(size))
        utt2category[uid] = category
        utt2dataset[uid] = dataset
        category2utts[category].append(uid)
        dataset2utts[dataset].append(uid)
    (tmp_path / "shape").write_text(
        "".join(f"u-{d}-{c} {n}\n" for (d, c), n in sizes.items())
    )
    (tmp_path / "category2utt").write_text(
        "".join(f"{c} {' '.join(us)}\n" for c, us in category2utts.items())
    )
    (tmp_path / "dataset2utt").write_text(
        "".join(f"{d} {' '.join(us)}\n" for d, us in dataset2utts.items())
    )
    (tmp_path / "utt2dataset").write_text(
        "".join(f"{u} {d}\n" for u, d in utt2dataset.items())
    )
    utterance_sampler = CategoryDatasetPowerSampler(
        batch_bins=1000,
        shape_files=[str(tmp_path / "shape")],
        category_upsampling_factor=beta_l,
        dataset_upsampling_factor=beta_d,
        category2utt_file=str(tmp_path / "category2utt"),
        dataset2utt_file=str(tmp_path / "dataset2utt"),
        utt2dataset_file=str(tmp_path / "utt2dataset"),
    )
    chunk_sampler = CategoryPowerChunkSampler(
        chunks,
        utt2category,
        2,
        beta_l,
        utt2dataset=utt2dataset,
        dataset_upsampling_factor=beta_d,
    )
    expected_probs = {}
    for di, dataset in enumerate(utterance_sampler.datasets):
        for category, category_prob in utterance_sampler.dataset_category_probs[
            dataset
        ].items():
            expected_probs[f'["{dataset}","{category}"]'] = (
                utterance_sampler.dataset_probs[di] * category_prob
            )
    counts = chunk_sampler.category_counts()
    unit_keys = [f'["{d}","{c}"]' for d, c in chunk_sampler.categories]
    dataset_sizes = defaultdict(int)
    for (dataset, _), size in sizes.items():
        dataset_sizes[dataset] += size
    datasets = sorted(dataset_sizes)
    dataset_probs = dict(
        zip(
            datasets,
            category_power_weights(
                [dataset_sizes[dataset] for dataset in datasets], beta_d
            ),
        )
    )
    chunk_probs = {}
    for dataset in datasets:
        units = [unit for unit in chunk_sampler.categories if unit[0] == dataset]
        category_probs = category_power_weights([sizes[unit] for unit in units], beta_l)
        for unit, category_prob in zip(units, category_probs):
            chunk_probs[f'["{unit[0]}","{unit[1]}"]'] = (
                dataset_probs[dataset] * category_prob
            )
    assert chunk_probs == pytest.approx(expected_probs, rel=1e-12)
    actual = np.array([counts[key][1] for key in unit_keys])
    ideal = sum(sizes.values()) * np.array([chunk_probs[key] for key in unit_keys])
    # The chunk sampler rounds dataset totals first, then categories within
    # each dataset. Each final unit remains within one chunk of the unrounded
    # CategoryDatasetPowerSampler share.
    assert np.max(np.abs(actual - ideal)) <= 1
    assert np.all(np.abs(actual - ideal) / ideal < 0.01)
    assert actual.sum() == sum(sizes.values())


def _drawn(s, epoch):
    """The chunks of an epoch (from 1), as the iterator asks for them."""
    return [c for b in s.generate(s.seed + epoch) for c in b]


def test_downsampled_category_is_covered_within_each_cycle():
    """a: 90 chunks, 33 or 34 per epoch at beta 0, so a cycle of 3 epochs.

    Epochs 1-3 and 4-6 each draw every chunk of a; no epoch draws one twice.
    """
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.0, seed=5)
    n, m = s.category_counts()["a"]
    assert n == 90 and m < n and -(-n // m) == 3
    every_a = {c for c in _chunks() if UTT2CAT[c[0]] == "a"}
    for cycle in ((1, 2, 3), (4, 5, 6)):
        seen = set()
        for epoch in cycle:
            a = [c for c in _drawn(s, epoch) if UTT2CAT[c[0]] == "a"]
            assert len(a) == m and len(set(a)) == m
            seen |= set(a)
        assert seen == every_a
    # a new order in each cycle
    first = [c for c in _drawn(s, 1) if UTT2CAT[c[0]] == "a"]
    assert set(first) != {c for c in _drawn(s, 4) if UTT2CAT[c[0]] == "a"}


def test_upsampled_category_repeats_every_chunk():
    """Every chunk of an upsampled category comes q times, the rest walks it.

    b: 9 chunks, 33 or 34 per epoch: every chunk 3 times, and 6 or 7 more
    walking the category, so all of b a 4th time within 2 epochs.
    """
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.0)
    n, m = s.category_counts()["b"]
    q, r = divmod(m, n)
    assert (n, q) == (9, 3) and r > 0
    every_b = [c for c in _chunks() if UTT2CAT[c[0]] == "b"]
    total = Counter()
    for epoch in (1, 2):
        counts = Counter(c for c in _drawn(s, epoch) if UTT2CAT[c[0]] == "b")
        assert sum(counts.values()) == m
        assert all(q <= counts[c] <= q + 1 for c in every_b)
        total += counts
    assert all(total[c] >= 2 * q + 1 for c in every_b)
    # c, one chunk, is drawn m_c times
    assert (
        sum(UTT2CAT[c[0]] == "c" for c in _drawn(s, 1)) == s.category_counts()["c"][1]
    )


@pytest.mark.parametrize("beta", [0.3, 0.5])
def test_drawn_chunks_per_category_are_the_planned_counts(beta):
    """What generate() returns, not only category_counts(), follows n_c^beta."""
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, beta)
    w = {c: n**beta for c, n in {"a": 90, "b": 9, "c": 1}.items()}
    for epoch in (1, 2, 3):
        counts = _per_category(s.generate(s.seed + epoch))
        for c, (n, m) in s.category_counts().items():
            assert counts[c] == m
            assert abs(m - 100 * w[c] / sum(w.values())) < 1


def test_num_batches_draws_its_chunks_with_the_shares():
    """3 mini-batches of 8: 24 chunks per epoch, shared as category_counts()."""
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.5, num_batches=3)
    counts = s.category_counts()
    assert sum(m for _, m in counts.values()) == 24
    full = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 0.5).category_counts()
    for c, (_, m) in counts.items():
        assert abs(m - 24 * full[c][1] / 100) < 1
    for epoch in (1, 2):
        batches = s.generate(s.seed + epoch)
        assert len(batches) == len(s) == 3
        got = _per_category(batches)
        assert {c: got[c] for c in counts} == {c: m for c, (_, m) in counts.items()}


def test_num_batches_respects_max_repeat():
    """24 chunks: c is capped at 2, then a and b get 11 each."""
    s = CategoryPowerChunkSampler(
        _chunks(), UTT2CAT, 8, 0.0, num_batches=3, max_repeat=2
    )
    assert s.category_counts() == {"a": (90, 11), "b": (9, 11), "c": (1, 2)}
    counts = _per_category(s.generate(s.seed + 1))
    assert counts == Counter(a=11, b=11, c=2)
    assert sum(counts.values()) == 3 * 8


def test_a_category_with_a_quota_of_zero_is_skipped():
    """beta 1, one batch of 8: a 7, b 1, c 0 chunks."""
    s = CategoryPowerChunkSampler(_chunks(), UTT2CAT, 8, 1.0, num_batches=1)
    assert s.category_counts()["c"] == (1, 0)
    (batch,) = s.generate(s.seed + 1)
    assert len(batch) == 8
    assert _per_category([batch]) == Counter({"a": 7, "b": 1})


def test_a_batch_smaller_than_world_size_stops_the_draw():
    """One chunk, two ranks: rank 1 would get an empty mini-batch."""
    for rank in (0, 1):
        s = CategoryPowerChunkSampler(
            [("c1", 0, 10)], {"c1": "c"}, 8, 0.5, rank=rank, world_size=2
        )
        with pytest.raises(RuntimeError, match="1 < 2"):
            s.generate(s.seed + 1)


@pytest.mark.parametrize("bad_num_batches", [0, -1])
def test_non_positive_num_batches_is_refused(bad_num_batches):
    with pytest.raises(ValueError, match="num_batches"):
        CategoryPowerChunkSampler(
            _chunks(), UTT2CAT, 8, 0.5, num_batches=bad_num_batches
        )
