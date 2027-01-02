"""Tests of the redump with categories: combine --categories, backfill in a
mirror of a reused dump, and the provenance gate of stage 5 (gate_check.py).

python3 -m pytest local/v2/test_redump_categories.py
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import categories  # noqa: E402
import gate_check  # noqa: E402
from prep import Writers  # noqa: E402
from registry import Adapter  # noqa: E402

SPEC = Adapter("", "meeting", "H", "CC BY 4.0", None)
V2X = HERE.parents[1] / "conf" / "label_map" / "v2x.yaml"


def make_corpus(root, name, n=3):
    w = Writers(root, SPEC, name, 16000, 0, 1, None)
    for i in range(n):
        w["train" if i else "dev"].add(
            f"r{i}", np.zeros(32000, dtype=np.float32), 16000, speech=[(0.2, 0.9)]
        )
    w.close()
    return root / name


def dumps(corpus):
    return sorted(p.parent for p in corpus.rglob("espnet_rttm"))


def mirror(src, dst):
    """What stage 5 does with cp -rs: real directories, files as symbolic links."""
    for d, _, files in os.walk(src):
        out = dst / Path(d).relative_to(src)
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            (out / f).symlink_to(Path(d, f).resolve())


def combine(out, dirs, *opts):
    return subprocess.run(
        [sys.executable, str(HERE / "combine.py"), str(out)]
        + [str(d) for d in dirs]
        + list(opts),
        capture_output=True,
        text=True,
    )


def test_combine_categories_and_backfilled_mirror(tmp_path):
    new = make_corpus(tmp_path / "new", "fresh")
    old = make_corpus(tmp_path / "old", "reused")
    for d in dumps(old):
        (d / "categories_rttm").unlink()  # a dump written before categories
    r = combine(tmp_path / "raw0", [new, old], "--categories")
    assert r.returncode != 0 and "categories_rttm: missing" in r.stderr

    m = tmp_path / "mirror" / "reused"
    mirror(old, m)
    assert categories.main(["backfill"] + [str(d) for d in dumps(m)]) == 0
    # the reused dump itself is left as it was
    assert not any((d / "categories_rttm").exists() for d in dumps(old))

    r = combine(tmp_path / "raw", [new, m], "--categories")
    assert r.returncode == 0, r.stderr
    for split in ("train", "dev"):
        out = tmp_path / "raw" / split
        assert (out / "categories_rttm").exists()
        assert categories.check(out, categories.load_map(V2X))


def test_combine_without_categories_writes_none(tmp_path):
    new = make_corpus(tmp_path / "new", "fresh")
    assert combine(tmp_path / "raw", [new]).returncode == 0
    assert not (tmp_path / "raw" / "train" / "categories_rttm").exists()


@pytest.fixture
def no_sheets(monkeypatch):
    import adapters

    monkeypatch.delenv(adapters.SHEETS_ENV, raising=False)


def test_gate_check(tmp_path, no_sheets):
    dirs = [tmp_path / c for c in ("ami", "fsd50k", "aishell3", "ruv")]
    assert gate_check.bad_corpora(["ami", "icsi"], dirs) == ["aishell3", "ruv"]
    assert gate_check.main(["ami,icsi"] + [str(d) for d in dirs[:2]]) == 0
    assert gate_check.main(["ami,icsi"] + [str(d) for d in dirs]) == 1
