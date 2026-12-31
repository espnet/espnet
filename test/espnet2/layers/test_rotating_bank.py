"""Tests of rotating noise and music banks (rotating_bank, BatchWavAugment)."""

import numpy as np
import pytest
import soundfile
import torch

from espnet2.layers.batch_wav_augment import BatchWavAugment
from espnet2.layers.rotating_bank import Pool, parse_caps

HEAD = "id\tpath\tkind\tsource\tlicence\tduration_s\tflagged\n"


def write_pool(tmp_path, rows, name="pool.tsv"):
    p = tmp_path / name
    p.write_text(HEAD + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    return str(p)


def wav(tmp_path, name, seconds, fs=16000, seed=0):
    x = (
        np.random.default_rng(seed)
        .standard_normal(int(seconds * fs))
        .astype(np.float32)
        * 0.1
    )
    path = tmp_path / f"{name}.wav"
    soundfile.write(path, x, fs)
    return str(path)


def test_parse_caps():
    assert parse_caps("noise=150,babble=50") == {"noise": 150.0, "babble": 50.0}
    assert parse_caps({"music": 75}) == {"music": 75.0}


def big_pool(tmp_path):
    rows = [(f"a{i}", "x", "noise", "big", "CC0-1.0", 300, 0) for i in range(100)]
    rows += [(f"b{i}", "x", "noise", "small", "CC-BY-4.0", 300, 0) for i in range(3)]
    rows += [(f"c{i}", "x", "babble", "crowd", "CC-BY-4.0", 300, 1) for i in range(20)]
    return write_pool(tmp_path, rows)


def test_subset_respects_caps_and_draws_sources_in_turn(tmp_path):
    pool = Pool(big_pool(tmp_path), "noise=2,babble=0.5")
    sub = pool.subset((0, 0), 0)
    hours = {
        k: sum(r.duration_s for r in sub if r.kind == k) / 3600
        for k in ("noise", "babble")
    }
    # at the cap, overshooting by at most one file
    assert 2 <= hours["noise"] < 2 + 300 / 3600 + 1e-9
    assert 0.5 <= hours["babble"] < 0.5 + 300 / 3600 + 1e-9
    # the small source is drawn in turn, not crowded out by the big one
    assert sum(r.source == "small" for r in sub) == 3


def test_same_seed_and_k_same_subset_whatever_was_drawn_before(tmp_path):
    pool = Pool(big_pool(tmp_path), "noise=2,babble=0.5")
    a = [r.id for r in pool.subset((7, 1), 3)]
    fresh = Pool(big_pool(tmp_path), "noise=2,babble=0.5")
    for k in range(6):  # drawn after k = 0..5 or directly: the same subset 3
        fresh.subset((7, 1), k)
    assert a == [r.id for r in fresh.subset((7, 1), 3)]
    assert a == [
        r.id for r in Pool(big_pool(tmp_path), "noise=2,babble=0.5").subset((7, 1), 3)
    ]
    assert a != [r.id for r in pool.subset((7, 1), 4)]
    assert a != [r.id for r in pool.subset((7, 2), 3)]  # another rank


def coverage_pool(tmp_path):
    """Two noise sources of 40 and 7 files of 60 s, and 10 babble files."""
    rows = [(f"a{i}", "x", "noise", "big", "CC0-1.0", 60, 0) for i in range(40)]
    rows += [(f"b{i}", "x", "noise", "small", "CC0-1.0", 60, 0) for i in range(7)]
    rows += [(f"c{i}", "x", "babble", "crowd", "CC0-1.0", 60, 1) for i in range(10)]
    return write_pool(tmp_path, rows)


def test_walk_covers_each_source_before_repeating_a_file(tmp_path):
    """Each source comes as one permutation per pass, across subsets.

    Subsets of 10 noise and 3 babble files: in the draws from a source, no file
    repeats until every file of the source has come once.
    """
    pool = Pool(coverage_pool(tmp_path), {"noise": 10 / 60, "babble": 3 / 60})
    by_source = {}
    for k in range(40):
        sub = pool.subset((0, 0), k)
        assert len({r.id for r in sub}) == len(sub)  # no file twice in a subset
        for r in sub:
            by_source.setdefault(r.source, []).append(r.id)
    sizes = {"big": 40, "small": 7, "crowd": 10}
    for source, ids in by_source.items():
        n = sizes[source]
        passes = [ids[i : i + n] for i in range(0, len(ids) - n + 1, n)]
        assert len(passes) >= 2
        for p in passes:  # every whole pass is the whole source
            assert len(set(p)) == n
        assert passes[0] != passes[1]  # a new order for each pass
    # the sources take turns: 5 of each of the two noise sources per subset
    assert len(by_source["big"]) == len(by_source["small"]) == 40 * 5


def test_walk_reaches_the_whole_pool_in_the_fewest_subsets(tmp_path):
    """The independent draws of before needed many subsets to see every file."""
    pool = Pool(coverage_pool(tmp_path), {"noise": 10 / 60, "babble": 3 / 60})
    seen = set()
    for k in range(8):  # 40 big files at 5 per subset
        seen |= {r.id for r in pool.subset((0, 0), k) if r.source == "big"}
    assert len(seen) == 40


def test_a_cap_above_the_pool_takes_every_file_once(tmp_path):
    pool = Pool(coverage_pool(tmp_path), {"noise": 100, "babble": 100})
    for k in range(3):
        assert sorted(r.id for r in pool.subset((0, 0), k)) == sorted(
            r.id for r in pool.rows
        )


@pytest.mark.parametrize("kind", ["noise", "music", "human_nonspeech"])
def test_a_flagged_noise_or_music_row_is_refused(tmp_path, kind):
    rows = [("n1", "x", kind, "s", "CC0-1.0", 30, 1)]
    with pytest.raises(ValueError, match="flagged"):
        Pool(write_pool(tmp_path, rows), {kind: 1})


def test_kind_without_cap_and_missing_columns_are_refused(tmp_path):
    rows = [
        ("n1", "x", "noise", "s", "CC0-1.0", 30, 0),
        ("b1", "x", "babble", "s", "CC0-1.0", 30, 1),
    ]
    with pytest.raises(ValueError, match="no cap"):
        Pool(write_pool(tmp_path, rows), "noise=1")
    p = tmp_path / "bad.tsv"
    p.write_text("id\tpath\n")
    with pytest.raises(ValueError, match="no column"):
        Pool(str(p), "noise=1")


def wav_pool(tmp_path, n=12, seconds=2.0):
    rows = []
    for i in range(n):
        src = "s1" if i % 3 else "s2"
        rows.append(
            (
                f"n{i}",
                wav(tmp_path, f"n{i}", seconds, seed=i),
                "noise",
                src,
                "CC0-1.0",
                seconds,
                0,
            )
        )
    return write_pool(tmp_path, rows)


def rotating(tmp_path, **kw):
    opts = dict(
        noise_pool=wav_pool(tmp_path),
        noise_pool_hours="noise=0.002",
        noise_apply_prob=1.0,
        noise_db_range="0_10",
        rotate_every_steps=2,
        rotate_seed=3,
        rotate_log=str(tmp_path / "rot"),
    )
    opts.update(kw)
    return BatchWavAugment(**opts).train()


def test_rotation_swaps_every_n_steps_keeps_shapes_and_logs(tmp_path):
    torch.manual_seed(0)
    aug = rotating(tmp_path)
    speech = torch.randn(2, 8000) * 0.1
    banks = []
    for step in range(5):
        out, _ = aug(speech, None)
        assert out.shape == speech.shape and out.dtype == speech.dtype
        bank, starts, lengths = aug.bank("noise", torch.device("cpu"))
        assert bank.dtype == torch.int16 and bank.dim() == 1
        assert len(starts) == len(lengths) and int(lengths.sum()) == bank.numel()
        banks.append([r for r in aug._seen["noise"]])
    # subsets 0, 1, 2 at steps 0, 2, 4
    assert [s["k"] for s in aug.rotate_stats] == [0, 1, 2]
    assert int(aug.rotate_step) == 5
    # each subset at the cap: 0.002 h = 7.2 s, i.e. 4 files of 2 s
    assert all(abs(s["noise_hours"] - 8 / 3600) < 1e-9 for s in aug.rotate_stats)
    assert (
        aug.rotate_stats[-1]["noise_coverage"] > aug.rotate_stats[0]["noise_coverage"]
    )
    log = (tmp_path / "rot.rank0.tsv").read_text().splitlines()
    assert log[0].startswith("k\tstep\trank") and len(log) > 3
    # only the current subset is cached: no second bank alongside it
    assert sorted(k for k in aug._cache if k[0] == "noise") == [
        ("noise", "cpu"),
        ("noise", "host"),
    ]


def test_rotation_is_deterministic_and_resumes(tmp_path):
    speech = torch.randn(2, 8000) * 0.1

    def bank_at(aug, steps):
        for _ in range(steps):
            aug(speech, None)
        return aug.bank("noise", torch.device("cpu"))[0].clone()

    a = bank_at(rotating(tmp_path), 5)  # subset 2
    b = bank_at(rotating(tmp_path), 5)
    torch.testing.assert_close(a, b)
    # a module resumed at step 4 (the counter is in the state dict) starts with subset 2
    first = rotating(tmp_path)
    for _ in range(4):
        first(speech, None)
    resumed = rotating(tmp_path)
    resumed.load_state_dict(first.state_dict())
    assert int(resumed.rotate_step) == 4
    torch.testing.assert_close(bank_at(resumed, 1), a)
    assert resumed.rotate_stats[0]["k"] == 2


def test_eval_mode_reads_no_pool_and_options_are_checked(tmp_path):
    aug = BatchWavAugment(
        noise_pool=str(tmp_path / "missing.tsv"),
        noise_pool_hours="noise=1",
        rotate_every_steps=10,
    ).eval()
    x = torch.randn(1, 4000)
    torch.testing.assert_close(aug(x, None)[0], x)
    with pytest.raises(ValueError):
        BatchWavAugment(
            noise_pool="p.tsv", noise_pool_hours="noise=1"
        )  # no rotation step
    with pytest.raises(ValueError):
        BatchWavAugment(noise_pool="p.tsv", noise_scp="n.scp", rotate_every_steps=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_swap_keeps_the_device(tmp_path):
    aug = rotating(tmp_path, keep_on_device=True).cuda()
    speech = torch.randn(2, 8000, device="cuda") * 0.1
    for _ in range(3):
        out, _ = aug(speech, None)
        assert out.device.type == "cuda"
    bank = aug.bank("noise", speech.device)
    assert all(t.device.type == "cuda" for t in bank)
    assert sum(k[0] == "noise" and k[1] != "host" for k in aug._cache) == 1
    # with keep_on_device the host keeps only starts and lengths
    host = aug._cache[("noise", "host")]
    assert host[0].numel() == 0 and int(host[2].sum()) == bank[0].numel()


@pytest.mark.parametrize("cap", ["noise=nan", "noise=inf", "noise=0", "noise=-1"])
def test_a_cap_that_is_not_positive_and_finite_is_refused(tmp_path, cap):
    with pytest.raises(ValueError, match="positive, finite"):
        Pool(coverage_pool(tmp_path), cap + ",babble=1")


def test_a_pool_copies_and_pickles_with_its_walk(tmp_path):
    import copy
    import pickle

    pool = Pool(coverage_pool(tmp_path), {"noise": 10 / 60, "babble": 3 / 60})
    pool.subset((0, 0), 0)
    for clone in (copy.deepcopy(pool), pickle.loads(pickle.dumps(pool))):
        assert clone._lock is not pool._lock
        # the copy continues the walk at subset 1, as the original does
        assert [r.id for r in clone.subset((0, 0), 1)] == [
            r.id for r in Pool(coverage_pool(tmp_path), pool.caps).subset((0, 0), 1)
        ]


def _swapped(tmp_path, keep_on_device):
    """A rotating augmenter after its first swap to the meta device."""
    aug = rotating(tmp_path, keep_on_device=keep_on_device)
    aug._rotate(torch.device("meta"))
    return aug


def test_without_keep_on_device_the_bank_is_not_copied_to_the_device(tmp_path):
    aug = _swapped(tmp_path, keep_on_device=False)
    assert ("noise", "meta") not in aug._cache
    assert aug._cache[("noise", "host")][0].numel() > 0
    aug = _swapped(tmp_path, keep_on_device=True)
    assert ("noise", "meta") in aug._cache


def test_the_host_placeholder_is_never_used_as_a_bank(tmp_path):
    """keep_on_device leaves only starts and lengths on the host."""
    aug = _swapped(tmp_path, keep_on_device=True)
    assert aug._cache[("noise", "host")][0].numel() == 0
    draws = aug.draw(torch.full((2,), 8000))  # reads the lengths from the host
    assert ("noise", "cpu") not in aug._cache and len(draws["noise_which"]) == 2
    with pytest.raises(RuntimeError, match="keep_on_device holds"):
        aug.bank("noise", torch.device("cpu"))


def test_a_dataparallel_replica_refuses_rotating_banks(tmp_path):
    aug = rotating(tmp_path)
    replica = aug._replicate_for_data_parallel()
    with pytest.raises(RuntimeError, match="DataParallel"):
        replica(torch.randn(2, 8000) * 0.1, None)


def test_a_warmed_augmenter_copies_and_pickles(tmp_path):
    import copy
    import pickle

    aug = rotating(tmp_path)
    aug(torch.randn(2, 8000) * 0.1, None)  # reads the pool and loads subset 0
    assert aug._pools is not None
    copy.deepcopy(aug)
    pickle.loads(pickle.dumps(aug))


def test_rotating_pool_refuses_multichannel_file(tmp_path):
    """Rotating pools require mono files so *_pool_hours matches bank size."""
    stereo = np.zeros((16000, 2), dtype=np.float32)
    path = tmp_path / "stereo.wav"
    soundfile.write(path, stereo, 16000)
    pool_tsv = write_pool(
        tmp_path, [("s0", str(path), "noise", "src", "CC0-1.0", 1.0, 0)]
    )
    aug = BatchWavAugment(
        noise_pool=pool_tsv,
        noise_pool_hours="noise=0.001",
        noise_apply_prob=1.0,
        rotate_every_steps=2,
    ).train()
    with pytest.raises(ValueError, match="mono"):
        aug(torch.randn(1, 4000) * 0.1, None)


def test_many_small_sources_exhaust_fast_and_carry_turn(tmp_path):
    """Exhausted small sources are skipped in O(1) without changing walk order."""
    rows = [
        (f"s{si}_{fi}", "x", "noise", f"s{si:03d}", "CC0-1.0", 10, 0)
        for si in range(200)
        for fi in range(2)
    ]
    rows += [
        (f"big_{fi}", "x", "noise", "z_big", "CC0-1.0", 10, 0) for fi in range(2000)
    ]
    pool = Pool(write_pool(tmp_path, rows), {"noise": 1000 * 10 / 3600})
    for k in range(3):
        sub = pool.subset((0, 0), k)
        assert len(sub) == 1000
        assert len({r.id for r in sub}) == 1000
        assert sum(r.source != "z_big" for r in sub) == 400
        assert sum(r.source == "z_big" for r in sub) == 600


@pytest.mark.parametrize("bad_flagged", ["", "y", "t", "1.0", "2"])
def test_unrecognised_flagged_value_is_refused(tmp_path, bad_flagged):
    rows = [("n1", "x", "noise", "s", "CC0-1.0", 30, bad_flagged)]
    with pytest.raises(ValueError, match="flagged"):
        Pool(write_pool(tmp_path, rows), {"noise": 1})


def test_truncated_row_with_missing_flagged_is_refused(tmp_path):
    p = tmp_path / "truncated.tsv"
    p.write_text(HEAD + "n1\tx\tnoise\ts\tCC0-1.0\t30\n")
    with pytest.raises(ValueError, match="flagged"):
        Pool(str(p), {"noise": 1})


@pytest.mark.parametrize("bad_dur", [0, -5, "nan", "inf"])
def test_non_positive_or_non_finite_duration_is_refused(tmp_path, bad_dur):
    rows = [("n1", "x", "noise", "s", "CC0-1.0", bad_dur, 0)]
    with pytest.raises(ValueError, match="duration_s"):
        Pool(write_pool(tmp_path, rows), {"noise": 1})


def test_pool_hours_are_checked_at_init():
    with pytest.raises(ValueError, match="noise_pool_hours"):
        BatchWavAugment(noise_pool="p.tsv", rotate_every_steps=10)
    with pytest.raises(ValueError, match="music_pool_hours"):
        BatchWavAugment(music_pool="p.tsv", rotate_every_steps=10)
    with pytest.raises(ValueError):
        BatchWavAugment(
            noise_pool="p.tsv",
            noise_pool_hours="noise=150,babble",
            rotate_every_steps=10,
        )
    with pytest.raises(ValueError, match="positive, finite"):
        BatchWavAugment(
            noise_pool="p.tsv", noise_pool_hours="noise=0", rotate_every_steps=10
        )


def test_negative_subset_index_is_refused(tmp_path):
    rows = [("n1", "x", "noise", "s", "CC0-1.0", 10.0, 0)]
    pool = Pool(write_pool(tmp_path, rows), {"noise": 1})
    with pytest.raises(ValueError, match="subset index k"):
        pool.subset((0, 0, 0), -1)


def test_rotate_log_creates_missing_parent_directory(tmp_path):
    p = tmp_path / "n.wav"
    soundfile.write(p, np.ones(1600, np.float32) * 0.1, 16000)
    pool_tsv = write_pool(tmp_path, [("n1", str(p), "noise", "s", "CC0-1.0", 0.1, 0)])
    log_prefix = tmp_path / "nested" / "dir" / "rot"
    aug = BatchWavAugment(
        noise_pool=str(pool_tsv),
        noise_pool_hours="noise=1",
        rotate_every_steps=1,
        rotate_log=str(log_prefix),
    )
    aug(torch.randn(1, 1600), torch.tensor([1600]))
    assert (tmp_path / "nested" / "dir" / "rot.rank0.tsv").is_file()
