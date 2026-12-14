import io

import numpy as np
import pytest
import soundfile as sf

from espnet3.systems.snoar.src.data.urgent import (
    DatasetBuilder,
    UrgentBuilder,
    UrgentMixDataset,
)

from ...conftest import FS


def _fake_omniio(root, name, clips):
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = root / name
    d.mkdir(parents=True)
    blob, rows = d / "blob_0.bin", []
    with open(blob, "wb") as f:
        for i, (x, sr) in enumerate(clips):
            buf = io.BytesIO()
            sf.write(buf, x, sr, format="FLAC", subtype="PCM_16")
            s0 = f.tell()
            f.write(buf.getvalue())
            rows.append(
                dict(
                    id=f"{name}{i}",
                    sample_rate=sr,
                    samples=len(x) if x.ndim == 1 else x.shape[0],
                    start_byte=s0,
                    end_byte=f.tell(),
                    path=str(blob),
                )
            )
    pq.write_table(pa.Table.from_pylist(rows), d / "metadata.parquet")


def test_urgent_mix_from_omniio_store(tmp_path):
    rng = np.random.default_rng(0)

    def tone(sr, sec):
        return (0.3 * np.sin(np.arange(int(sr * sec)) * 0.05)).astype(np.float32)

    _fake_omniio(
        tmp_path, "speech_a", [(tone(48000, 2.0), 48000), (tone(22050, 1.5), 22050)]
    )
    _fake_omniio(
        tmp_path,
        "noise_a",
        [(rng.uniform(-0.3, 0.3, (32000, 2)).astype(np.float32), 32000)],
    )
    rir = np.zeros(800, dtype=np.float32)
    rir[0], rir[400] = 1.0, 0.5
    _fake_omniio(tmp_path, "rir_a", [(rir, 16000)])
    ds = UrgentMixDataset(
        str(tmp_path),
        split=None,
        speech_subsets=["speech_a"],
        noise_subsets=["noise_a"],
        rir_subsets=["rir_a"],
        segment_seconds=1.0,
        reverb_prob=0.5,
        snr_range=[5.0, 5.0],
        gain_range=[0.0, 0.0],
        num_items=8,
        deterministic=True,
    )
    for i in range(8):
        it = ds[i]
        s, n = it["speech_ref"], it["noise_ref"]
        assert it["speech_mix"].shape == (FS,)
        np.testing.assert_allclose(it["speech_mix"], s + n, atol=1e-6)
        snr = 10 * np.log10(
            np.mean(s.astype(np.float64) ** 2) / np.mean(n.astype(np.float64) ** 2)
        )
        assert abs(snr - 5.0) < 0.05
    np.testing.assert_array_equal(ds[2]["speech_mix"], ds[2]["speech_mix"])
    with pytest.raises(ValueError):
        UrgentMixDataset(str(tmp_path), split="bogus")

    # an allow-list that excludes every noise_a file leaves only the extra file
    allow = tmp_path / "allow.txt"
    allow.write_text("noise_a/not_there\n")
    extra = tmp_path / "extra.wav"
    sf.write(extra, rng.uniform(-0.1, 0.1, 8000).astype(np.float32), 8000)
    (tmp_path / "extra.txt").write_text(f"{extra}\n")
    kw = dict(
        split=None,
        speech_subsets=["speech_a"],
        noise_subsets=["noise_a"],
        rir_subsets=["rir_a"],
        segment_seconds=1.0,
        num_items=2,
        deterministic=True,
    )
    ds2 = UrgentMixDataset(
        str(tmp_path),
        noise_allow_list=str(allow),
        noise_allow_subsets=["noise_a"],
        extra_noise_list=str(tmp_path / "extra.txt"),
        **kw,
    )
    assert len(ds2.noise) == 1 and ds2.noise.blobs == [str(extra)]
    assert ds2[0]["noise_ref"].shape == (FS,)
    with pytest.raises(ValueError):
        UrgentMixDataset(
            str(tmp_path),
            noise_allow_list=str(allow),
            noise_allow_subsets=["noise_a"],
            **kw,
        )


def test_urgent_builder_needs_an_omniio_store(tmp_path):
    assert DatasetBuilder is UrgentBuilder
    builder = UrgentBuilder()
    assert not builder.is_source_prepared()
    assert not builder.is_source_prepared(root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="no URGENT 2025 OMNIIO store at"):
        builder.prepare_source(root=str(tmp_path))
    _fake_omniio(tmp_path, "speech_a", [(np.zeros(1600, np.float32), FS)])
    assert builder.is_source_prepared(root=str(tmp_path))
    assert builder.is_built() and builder.build() is None
