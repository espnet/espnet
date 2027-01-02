import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import soundfile as sf

from egs3.wham.snoar.dataset import fisher
from egs3.wham.snoar.dataset.fisher import (
    FisherCacheBuilder,
    FisherRemixDataset,
    _compute_active_mask,
    _is_cache_complete,
    _list_shar_shards,
    build_fisher_cache,
    read_noise_list,
)

FS = 16000


def _fake_cache(tmp_path, n, sup=None, dry=True):
    np.save(tmp_path / "speech.000000.npy", (0.1 * np.ones(n)).astype(np.float16))
    np.save(tmp_path / "noise.000000.npy", (0.01 * np.ones(n)).astype(np.float16))
    row = {"id": "m", "offset": 0, "length": n, "ps": 0.01, "pn": 1e-4}
    if dry:
        np.save(tmp_path / "dry.000000.npy", (-0.2 * np.ones(n)).astype(np.float16))
        row["ps_dry"] = 0.04
    if sup is not None:
        row["sup"] = sup
    (tmp_path / "index.000000.jsonl").write_text(json.dumps(row) + "\n")


def test_fisher_remix(tmp_path):
    _fake_cache(tmp_path, 3 * FS)
    ds = FisherRemixDataset(
        str(tmp_path),
        [0],
        segment_seconds=1.0,
        snr_range=[10, 10],
        gain_range=[0, 0],
        num_items=2,
    )
    it = ds[0]
    assert np.allclose(it["speech_mix"], it["speech_ref"] + it["noise_ref"])
    snr = 10 * np.log10(np.mean(it["speech_ref"] ** 2) / np.mean(it["noise_ref"] ** 2))
    assert snr == pytest.approx(10.0, abs=0.1)
    with pytest.raises(FileNotFoundError, match="build_fisher_cache"):
        FisherRemixDataset(str(tmp_path), [7])


def test_fisher_dry_condition_and_noise_files(tmp_path):
    _fake_cache(tmp_path, 3 * FS)
    noise_dir = tmp_path / "noise"
    noise_dir.mkdir()
    paths = []
    for i in range(40):
        f = noise_dir / f"n{i}.wav"
        sf.write(f, 0.05 * np.random.default_rng(i).standard_normal(2 * FS), FS)
        paths.append(str(f))
    lst = tmp_path / "noise.txt"
    lst.write_text("\n".join(paths) + "\n")
    tr = read_noise_list(str(lst), "train", valid_fraction=0.25)
    va = read_noise_list(str(lst), "valid", valid_fraction=0.25)
    assert tr and va and not set(tr) & set(va) and len(tr) + len(va) == 40
    ds = FisherRemixDataset(
        str(tmp_path),
        [0],
        segment_seconds=1.0,
        conditions={"dry": 1.0},
        noise_list=str(lst),
        noise_split="valid",
        noise_valid_fraction=0.25,
        snr_range=[5, 5],
        gain_range=[0, 0],
        num_items=4,
        deterministic=True,
    )
    it = ds[1]
    assert np.allclose(it["speech_ref"], -0.2, atol=1e-3)
    snr = 10 * np.log10(0.04 / np.mean(it["noise_ref"] ** 2))
    assert snr == pytest.approx(5.0, abs=0.1)
    with pytest.raises(ValueError, match="conditions"):
        FisherRemixDataset(str(tmp_path), [0], conditions={"wet": 1.0})


def test_fisher_crops_land_on_speech(tmp_path):
    _fake_cache(tmp_path, 10 * FS, sup=[[8.0, 10.0]])
    ds = FisherRemixDataset(
        str(tmp_path), [0], segment_seconds=1.0, min_active=0.5, num_items=8
    )
    mask = ds._get_active_mask(ds.meetings[0])
    for i in range(8):
        _, st = ds._draw_crop(np.random.default_rng(i))
        assert mask[st : st + FS].mean() >= 0.5


def test_build_fisher_cache_adds_dry(tmp_path, monkeypatch):
    class Sup:
        def __init__(self, a, b):
            self.start, self.end = a, b

    class Cut:
        def __init__(self, cid, n):
            self.id, self.n = cid, n
            self.supervisions = [Sup(0.0, n / FS / 2)]

        def load_custom(self, name):
            v = {"spk_reverb": 0.3, "spk_dry": 0.1, "noise": 0.01}[name]
            return np.full((2, self.n), v, dtype=np.float32)

    cuts = [Cut("a", FS), Cut("b", 2 * FS)]
    fake = types.SimpleNamespace(
        CutSet=types.SimpleNamespace(from_shar=lambda fields: iter(cuts))
    )
    monkeypatch.setitem(sys.modules, "lhotse", fake)
    fields = {"cuts": ["c"], "spk_reverb": ["r"], "spk_dry": ["d"], "noise": ["n"]}
    out = tmp_path / "cache"
    out.mkdir()
    fisher._cache_shard((0, fields, str(out), ("speech", "noise"), FS))
    first = [json.loads(line) for line in open(out / "index.000000.jsonl")]
    assert "ps_dry" not in first[0] and first[1]["offset"] == FS
    msg = fisher._cache_shard((0, fields, str(out), ("speech", "dry", "noise"), FS))
    assert "['dry']" in msg
    rows = [json.loads(line) for line in open(out / "index.000000.jsonl")]
    assert rows[0]["ps"] == first[0]["ps"]
    assert rows[0]["ps_dry"] == pytest.approx(0.04, rel=1e-3)  # (2 * 0.1) ** 2
    dry = np.load(out / "dry.000000.npy")
    assert dry.shape == (3 * FS,) and np.allclose(dry, 0.2, atol=1e-3)
    assert "complete" in fisher._cache_shard((0, fields, str(out), ("dry",), FS))
    with pytest.raises(ValueError, match="unknown cache kinds"):
        fisher.build_fisher_cache(str(tmp_path), str(out), kinds=("wet",))


# ---------------------------------------------------------------------- #
# Cache building with a fake lhotse
# ---------------------------------------------------------------------- #
class _Sup:
    def __init__(self, start, end):
        self.start, self.end = start, end


class _Cut:
    """A FastMSS cut: two speakers (reverberant, dry) and a noise track."""

    def __init__(self, cid, n, scale=1.0):
        self.id, self.n, self.scale = cid, n, scale
        self.supervisions = [_Sup(0.0, n / FS / 2)]

    def load_custom(self, name):
        v = {"spk_reverb": 0.3, "spk_dry": 0.1, "noise": 0.01}[name] * self.scale
        return np.full((2, self.n), v, dtype=np.float32)


def _fake_shar(tmp_path, monkeypatch, n_shards=2, fields=fisher.CACHE_KINDS.values()):
    """Write empty Shar field files and fake lhotse to decode them.

    Shard ``k`` holds two meetings of ``2 * FS`` samples scaled by ``k + 1``.
    The process pool is replaced by threads so the fake module is used.
    """
    shar = tmp_path / "shar"
    shar.mkdir()
    cuts = {}
    for k in range(n_shards):
        (shar / f"cuts.{k:06d}.jsonl.gz").write_bytes(b"")
        for name in fields:
            (shar / f"{name}.{k:06d}.tar").write_bytes(b"")
        cuts[f"{k:06d}"] = [
            _Cut(f"m{k}a", 2 * FS, k + 1),
            _Cut(f"m{k}b", 2 * FS, k + 1),
        ]

    def from_shar(fields):
        return iter(cuts[fields["cuts"][0].split(".")[-3]])

    fake = types.SimpleNamespace(CutSet=types.SimpleNamespace(from_shar=from_shar))
    monkeypatch.setitem(sys.modules, "lhotse", fake)
    monkeypatch.setattr(fisher, "ProcessPoolExecutor", ThreadPoolExecutor)
    return shar


def test_list_shar_shards(tmp_path, monkeypatch):
    shar = _fake_shar(tmp_path, monkeypatch, n_shards=2)
    (shar / "noise.000001.tar").unlink()
    shards = _list_shar_shards(str(shar))
    assert len(shards) == 2
    assert set(shards[0]) == {"cuts", "spk_reverb", "spk_dry", "noise"}
    assert set(shards[1]) == {"cuts", "spk_reverb", "spk_dry"}
    assert shards[1]["cuts"] == [str(shar / "cuts.000001.jsonl.gz")]
    with pytest.raises(FileNotFoundError, match="no cuts"):
        _list_shar_shards(str(tmp_path))


def test_active_mask_clips_intervals():
    mask = _compute_active_mask([[0.5, 0.75], [-1.0, 0.1], [3.0, 9.0]], 40, 40)
    assert mask[:4].all() and not mask[4:20].any() and mask[20:30].all()
    assert not mask[30:].any() and mask.shape == (40,)


def test_build_fisher_cache_writes_every_shard(tmp_path, monkeypatch):
    shar = _fake_shar(tmp_path, monkeypatch, n_shards=2)
    cache = tmp_path / "cache"
    status = build_fisher_cache(str(shar), str(cache), jobs=2)
    assert len(status) == 2 and all("2 meetings" in s for s in status)
    assert _is_cache_complete(cache, [0, 1], ["speech", "dry", "noise"])
    rows = [json.loads(line) for line in open(cache / "index.000001.jsonl")]
    assert [r["offset"] for r in rows] == [0, 2 * FS]
    assert rows[0]["ps"] == pytest.approx((2 * 0.3 * 2) ** 2, rel=1e-3)
    assert rows[0]["pn"] == pytest.approx((0.01 * 2) ** 2, rel=1e-2)
    assert np.load(cache / "speech.000000.npy").shape == (4 * FS,)
    ds = FisherRemixDataset(str(cache), [0, 1], segment_seconds=1.0, num_items=2)
    assert len(ds.meetings) == 4 and ds[0]["speech_mix"].shape == (FS,)
    # rerunning keeps what is there
    assert all("complete" in s for s in build_fisher_cache(str(shar), str(cache)))


def test_build_fisher_cache_needs_the_shar_field(tmp_path, monkeypatch):
    shar = _fake_shar(tmp_path, monkeypatch, n_shards=1, fields=["spk_reverb"])
    with pytest.raises(FileNotFoundError, match=r"Shar has no field for \['noise'\]"):
        build_fisher_cache(str(shar), str(tmp_path / "cache"), kinds=("noise",))


def test_array_without_its_index_power_is_rebuilt(tmp_path, monkeypatch):
    """An interrupted run leaves dry.npy but no ps_dry: not complete."""
    shar = _fake_shar(tmp_path, monkeypatch, n_shards=1)
    cache = tmp_path / "cache"
    build_fisher_cache(str(shar), str(cache), kinds=("speech",), jobs=1)
    np.save(cache / "dry.000000.npy", np.zeros(4 * FS, np.float16))
    assert not _is_cache_complete(cache, [0], ["dry"])
    builder = FisherCacheBuilder()
    assert not builder.is_source_prepared(cache_dir=str(cache), cache_kinds=["dry"])
    (status,) = build_fisher_cache(str(shar), str(cache), kinds=("dry",), jobs=1)
    assert "wrote ['dry']" in status
    assert builder.is_source_prepared(
        cache_dir=str(cache), cache_kinds=["speech", "dry"]
    )
    assert np.allclose(np.load(cache / "dry.000000.npy"), 0.2, atol=1e-3)


def test_fisher_cache_builder(tmp_path, monkeypatch):
    shar = _fake_shar(tmp_path, monkeypatch, n_shards=2)
    cache = tmp_path / "cache"
    builder = FisherCacheBuilder()
    assert not builder.is_source_prepared()
    assert not builder.is_source_prepared(cache_dir=str(cache))  # no index at all
    assert not builder.is_source_prepared(cache_dir=str(cache), shar_dir=str(shar))
    with pytest.raises(FileNotFoundError, match="create_dataset.shar_dir"):
        builder.prepare_source(cache_dir=str(cache))
    builder.prepare_source(
        cache_dir=str(cache), shar_dir=str(shar), cache_kinds=["speech"], jobs=1
    )
    kw = {"cache_dir": str(cache), "cache_kinds": ["speech"]}
    assert builder.is_source_prepared(**kw)  # shards from the index files
    assert builder.is_source_prepared(shar_dir=str(shar), **kw)
    assert builder.is_source_prepared(shards=[0, 1], **kw)
    assert not builder.is_source_prepared(shards=[0, 1, 2], **kw)
    assert not builder.is_source_prepared(cache_dir=str(cache))  # default kinds
    builder.prepare_source(cache_dir=str(cache), shar_dir=str(shar), jobs=1)
    assert builder.is_source_prepared(cache_dir=str(cache), shards=[0, 1])
    assert builder.is_built() and builder.build() is None


def test_main_builds_the_cache(tmp_path, monkeypatch, capsys):
    shar = _fake_shar(tmp_path, monkeypatch, n_shards=2)
    cache = tmp_path / "cache"
    fisher.main([str(shar), str(cache), "--kinds", "speech", "noise", "--jobs", "1"])
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and out[0].startswith("shard 0: 2 meetings")
    assert _is_cache_complete(cache, [0, 1], ["speech", "noise"])
    assert not (cache / "dry.000000.npy").exists()
    with pytest.raises(ValueError, match="unknown cache kinds"):
        fisher.main([str(shar), str(cache), "--kinds", "wet"])
    with pytest.raises(FileNotFoundError, match="no cuts"):
        fisher.main([str(tmp_path / "cache"), str(cache)])
