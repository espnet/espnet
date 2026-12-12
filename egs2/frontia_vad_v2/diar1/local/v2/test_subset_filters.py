"""Tests of the subsets left out by provenance (Shinji 2026-12-05).

python3 -m pytest local/v2/test_subset_filters.py
"""

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from registry import ADAPTERS  # noqa: E402
from test_adapters_round5 import FakeWriters, audio  # noqa: E402


def run(name, root):
    w = FakeWriters()
    ADAPTERS[name].prepare(root, w, 0, 1)
    return w


def test_dcase_bioacoustic_leaves_out_wmw(tmp_path):
    a = tmp_path / "ARCHIVES"
    a.mkdir()
    with zipfile.ZipFile(a / "Development_set.zip", "w") as z:
        z.writestr("Development_Set/Training_Set/BV/a.wav", audio(2))
        z.writestr("Development_Set/Training_Set/WMW/b.wav", audio(2))
        z.writestr("Development_Set/Validation_Set/HB/c.wav", audio(2))
    sources = sorted(x["source"] for x in run("dcase_bioacoustic", tmp_path).added())
    assert sources == [
        "Development_Set/Training_Set/BV/a.wav",
        "Development_Set/Validation_Set/HB/c.wav",
    ]


def test_indic_diarbench_leaves_out_in_the_wild(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = tmp_path / "Hindi"
    d.mkdir()
    seg = [{"speaker": "A", "start_time": 0.1, "end_time": 0.5}]
    rows = [
        {
            "sample_id": sid,
            "recording_id": sid,
            "language": "Hindi",
            "dataset_type": kind,
            "audio": {"bytes": audio(), "path": None},
            "annotated_transcript": seg,
        }
        for sid, kind in (
            ("m1", "Near field"),
            ("y1", "In the wild"),
            ("f1", "Far field"),
        )
    ]
    pq.write_table(pa.Table.from_pylist(rows), d / "test-00000.parquet")
    got = sorted(
        (x["rec_id"], x["mic"]) for x in run("indic_diarbench", tmp_path).added()
    )
    assert got == [("Hindi_f1", "far_field"), ("Hindi_m1", "near_field")]
