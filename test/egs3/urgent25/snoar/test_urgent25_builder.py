import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from egs3.urgent25.snoar.dataset.builder import (
    Urgent25Builder,
    read_source_list,
    write_dev_set,
    write_omniio_store,
)
from egs3.urgent25.snoar.dataset.licenses import (
    audit_noise_licenses,
    parse_cc_license,
    write_license_record,
)

CC = "http://creativecommons.org/licenses/{}/3.0/"


def _write_store(root, subset, ids, sr=16000, seconds=0.5):
    """An OMNIIO subset: one blob of FLAC clips and its metadata.parquet."""
    d = root / subset
    d.mkdir(parents=True)
    blob, rows = d / "blob_0.bin", []
    with open(blob, "wb") as f:
        for k, i in enumerate(ids):
            buf = io.BytesIO()
            x = 0.1 * np.sin(np.arange(int(sr * seconds)) * (0.01 + k / 100))
            sf.write(buf, x.astype(np.float32), sr, format="FLAC")
            s0 = f.tell()
            f.write(buf.getvalue())
            rows.append(
                dict(
                    id=i,
                    sample_rate=sr,
                    samples=int(sr * seconds),
                    start_byte=s0,
                    end_byte=f.tell(),
                    path=str(blob),
                )
            )
    pq.write_table(pa.Table.from_pylist(rows), d / "metadata.parquet")


@pytest.fixture
def sources(tmp_path):
    """A tiny URGENT store plus FSD50K / FSDKaggle2018 / FMA / MUSAN metadata."""
    urgent = tmp_path / "urgent2025"
    _write_store(urgent, "noise_fsd50k", ["fsd50k_1", "fsd50k_2", "fsd50k_3"])
    _write_store(urgent, "noise_fma_novocal", ["fma_10", "fma_11"])
    _write_store(
        urgent,
        "noise_dns5",
        ["Freesound_validated_500_0", "Freesound_validated_600_0", "audioset_x"],
    )
    fsd = tmp_path / "FSD50K.metadata"
    fsd.mkdir()
    clips = {
        "1": {"license": CC.format("by"), "uploader": "ann", "title": "rain"},
        "2": {"license": CC.format("by-nc"), "uploader": "bob", "title": "car"},
        "3": {"license": "http://creativecommons.org/publicdomain/zero/1.0/"},
    }
    (fsd / "dev_clips_info_FSD50K.json").write_text(json.dumps(clips))
    (fsd / "eval_clips_info_FSD50K.json").write_text("{}")
    kag = tmp_path / "FSDKaggle2018.meta"
    kag.mkdir()
    (kag / "train_post_competition.csv").write_text(
        "fname,label,manually_verified,freesound_id,license\n"
        "a.wav,Bark,1,500,Attribution\n"
    )
    (kag / "test_post_competition_scoring_clips.csv").write_text(
        "fname,label,usage,freesound_id,license\n"
    )
    fma = tmp_path / "fma_metadata"
    fma.mkdir()
    (fma / "raw_tracks.csv").write_text(
        "track_id,artist_name,track_title,track_url,license_url\n"
        f"10,cat,song,http://fma/10,{CC.format('by-sa')}\n"
        "11,dog,tune,http://fma/11,http://creativecommons.org/publicdomain/mark/1.0/\n"
    )
    musan = tmp_path / "musan" / "noise"
    for sub, name in (
        ("free-sound", "noise-free-sound-0001"),
        ("sound-bible", "noise-sound-bible-0001"),
        ("sound-bible", "noise-sound-bible-0002"),
    ):
        (musan / sub).mkdir(parents=True, exist_ok=True)
        sf.write(musan / sub / f"{name}.wav", np.zeros(800, np.float32), 16000)
    (musan / "sound-bible" / "LICENSE").write_text(
        "noise-sound-bible-0001\nTitle: Bell\nLicense: Attribution 3.0\n"
        "Recorded by eve\nhttp://soundbible.com/1.html\n=====\n"
        "noise-sound-bible-0002\nTitle: Bang\nLicense: Noncommercial 3.0\n=====\n"
    )
    return dict(
        urgent_root=urgent,
        fsd50k_meta=fsd,
        fma_meta=fma,
        fsdkaggle_meta=kag,
        musan_noise=musan,
    )


def test_parse_cc_license():
    assert parse_cc_license(CC.format("by-nc-sa")) == "by-nc-sa"
    assert parse_cc_license("http://creativecommons.org/licenses/publicdomain/") == (
        "publicdomain"
    )
    assert parse_cc_license(CC.format("by") + "us/") == "by"
    assert parse_cc_license(None) == "unknown"
    # only a whole CC URL counts: no partial path or foreign host
    assert parse_cc_license(CC.format("by123")) == "unknown"
    assert parse_cc_license("http://x.org/creativecommons.org/licenses/by/3.0/") == (
        "unknown"
    )


def test_audit_keeps_only_commercial_use_licenses(sources, tmp_path):
    rows = audit_noise_licenses(**sources)
    counts = write_license_record(rows, tmp_path / "out")
    allow = (tmp_path / "out" / "commercial_allow.txt").read_text().split()
    # CC BY and CC0 FSD50K clips, the public-domain FMA track, the DNS5 clip
    # whose Freesound id FSDKaggle2018 lists as CC BY; not NC, SA, unknown or
    # AudioSet
    assert allow == [
        "noise_fsd50k/fsd50k_1",
        "noise_fsd50k/fsd50k_3",
        "noise_fma_novocal/fma_11",
        "noise_dns5/Freesound_validated_500_0",
    ]
    musan = (tmp_path / "out" / "musan_noise_commercial.txt").read_text().split()
    assert [m.rsplit("/", 1)[1] for m in musan] == [
        "noise-free-sound-0001.wav",
        "noise-sound-bible-0001.wav",
    ]
    assert counts == dict(files=11, allowed=4, musan=2)
    credit = (tmp_path / "out" / "noise_attribution.tsv").read_text().splitlines()
    assert "noise_fsd50k\tfsd50k_1\tby\tFSD50K clips_info\tann\train\t" in credit[1]
    assert "noise/sound-bible/noise-sound-bible-0001.wav\tby" in credit[-1]
    assert str(tmp_path) not in "\n".join(credit)


def test_audit_without_allowed_files_raises(sources, tmp_path):
    rows = audit_noise_licenses(**sources)
    write_license_record(rows, tmp_path / "out")
    before = (tmp_path / "out" / "commercial_allow.txt").read_text()
    with pytest.raises(ValueError, match="no noise file has a commercial-use"):
        write_license_record([r for r in rows if r[2] == "by-nc"], tmp_path / "out")
    # the failed rerun leaves the previous record and lists untouched
    assert (tmp_path / "out" / "commercial_allow.txt").read_text() == before
    assert len((tmp_path / "out" / "noise_licenses.tsv").read_text().splitlines()) == 12
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_builder_writes_lists_and_dev_set(sources, tmp_path):
    dev = tmp_path / "urgent2026"
    _write_store(dev, "dev_noisy", ["d0", "d1"], sr=48000)
    _write_store(dev, "dev_clean", ["d0", "d1"], sr=48000)
    out = tmp_path / "data"
    kwargs = dict(sources, dev_root=dev, out_dir=out, commercial_only=True)
    builder = Urgent25Builder()
    assert builder.is_source_prepared(**kwargs)
    assert not builder.is_built(**kwargs)
    builder.build(**kwargs)
    assert builder.is_built(**kwargs)
    rows = [json.loads(line) for line in open(out / "manifest/dev.jsonl")]
    assert [r["id"] for r in rows] == ["d0", "d1"]
    info = sf.info(rows[0]["speech_ref"])
    assert info.samplerate == 16000 and info.frames == 8000
    assert (out / "commercial_allow.txt").is_file()


def test_builder_default_pool_needs_no_license_metadata(sources, tmp_path):
    dev = tmp_path / "urgent2026"
    _write_store(dev, "dev_noisy", ["d0"], sr=48000)
    _write_store(dev, "dev_clean", ["d0"], sr=48000)
    out = tmp_path / "data"
    kwargs = dict(urgent_root=sources["urgent_root"], dev_root=dev, out_dir=out)
    builder = Urgent25Builder()
    builder.build(**kwargs)
    assert builder.is_built(**kwargs)
    assert (out / "manifest/dev.jsonl").is_file()
    assert not (out / "commercial_allow.txt").exists()
    assert not builder.is_built(**kwargs, commercial_only=True)


def test_builder_errors(sources, tmp_path):
    builder = Urgent25Builder()
    assert not builder.is_source_prepared(urgent_root=None, dev_root=None)
    with pytest.raises(ValueError, match="urgent_root and dev_root"):
        builder.prepare_source(urgent_root="/x", dev_root=None)
    with pytest.raises(FileNotFoundError, match="source_lists"):
        builder.prepare_source(urgent_root=tmp_path / "u", dev_root=tmp_path / "d")
    with pytest.raises(ValueError, match="commercial_only needs"):
        builder.build(
            urgent_root=sources["urgent_root"],
            out_dir=tmp_path / "o",
            commercial_only=True,
        )
    dev = tmp_path / "urgent2026"
    _write_store(dev, "dev_noisy", ["d0", "d1"])
    _write_store(dev, "dev_clean", ["d0"])
    with pytest.raises(ValueError, match="lack a reference"):
        write_dev_set(dev, tmp_path / "o")


def test_audit_is_redone_when_its_inputs_change(sources, tmp_path):
    dev = tmp_path / "urgent2026"
    _write_store(dev, "dev_noisy", ["d0"], sr=48000)
    _write_store(dev, "dev_clean", ["d0"], sr=48000)
    kwargs = dict(sources, dev_root=dev, out_dir=tmp_path / "data")
    kwargs["commercial_only"] = True
    builder = Urgent25Builder()
    builder.build(**kwargs)
    assert builder.is_built(**kwargs)
    # another FMA metadata directory: the cached lists no longer apply
    assert not builder.is_built(**dict(kwargs, fma_meta=tmp_path / "other_fma"))


def test_write_dev_set_publishes_manifest_only_when_complete(tmp_path, monkeypatch):
    import egs3.urgent25.snoar.dataset.builder as builder_mod

    dev = tmp_path / "urgent2026"
    _write_store(dev, "dev_noisy", ["d0", "d1"], sr=48000)
    _write_store(dev, "dev_clean", ["d0", "d1"], sr=48000)
    calls = []
    real = builder_mod._read_store_audio

    def fail_on_third(row, fs):
        calls.append(row["id"])
        if len(calls) == 3:
            raise RuntimeError("decode failed")
        return real(row, fs)

    monkeypatch.setattr(builder_mod, "_read_store_audio", fail_on_third)
    with pytest.raises(RuntimeError, match="decode failed"):
        write_dev_set(dev, tmp_path / "o")
    assert not (tmp_path / "o" / "manifest" / "dev.jsonl").exists()


def test_read_source_list(tmp_path):
    lst = tmp_path / "a.scp"
    lst.write_text("u1 16000 /x/u1.wav\n\nu2 /x/u2.wav\n")
    assert read_source_list(lst) == [("u1", "/x/u1.wav"), ("u2", "/x/u2.wav")]
    lst.write_text("u1 /x/u1.wav\nu1 /x/u1b.wav\n")
    with pytest.raises(ValueError, match="repeats"):
        read_source_list(lst)
    lst.write_text("lonely\n")
    with pytest.raises(ValueError, match="expected"):
        read_source_list(lst)
    with pytest.raises(FileNotFoundError):
        read_source_list(tmp_path / "none.scp")


def test_prepare_source_writes_omniio_stores(tmp_path):
    pytest.importorskip("omniio")
    wav = tmp_path / "wav"
    wav.mkdir()
    lists = {}
    for subset, ids in (
        ("noise_fsd50k", ["fsd50k_1", "fsd50k_2"]),
        ("rir_dns5", ["rir_a"]),
        ("dev_noisy", ["d0"]),
        ("dev_clean", ["d0"]),
    ):
        lines = []
        for i in ids:
            path = wav / f"{subset}_{i}.wav"
            sf.write(path, 0.1 * np.ones(1600, np.float32), 16000)
            lines.append(f"{i} 16000 {path}")
        lists[subset] = tmp_path / f"{subset}.scp"
        lists[subset].write_text("\n".join(lines) + "\n")
    kwargs = dict(
        urgent_root=tmp_path / "u25",
        dev_root=tmp_path / "u26",
        source_lists={k: str(lists[k]) for k in ("noise_fsd50k", "rir_dns5")},
        dev_source_lists={k: str(lists[k]) for k in ("dev_noisy", "dev_clean")},
        num_workers=0,
    )
    builder = Urgent25Builder()
    assert not builder.is_source_prepared(**kwargs)
    builder.prepare_source(**kwargs)
    assert builder.is_source_prepared(**kwargs)
    table = pq.read_table(tmp_path / "u25" / "noise_fsd50k" / "metadata.parquet")
    assert sorted(table.column("id").to_pylist()) == ["fsd50k_1", "fsd50k_2"]
    row = table.to_pylist()[0]
    assert row["format"] == "flac" and row["samples"] == 1600
    # a rerun finds every subset complete and writes nothing
    assert write_omniio_store(tmp_path / "u25", kwargs["source_lists"]) == {
        "noise_fsd50k": 2,
        "rir_dns5": 1,
    }
    (wav / "rir_dns5_rir_a.wav").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        write_omniio_store(tmp_path / "u_new", {"rir_dns5": str(lists["rir_dns5"])})
