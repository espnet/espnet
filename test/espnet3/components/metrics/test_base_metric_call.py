import pytest

from espnet3.components.metrics.base_metric import BaseMetric
from espnet3.contract import Field
from espnet3.contract.metrics import check_metric_output


class Lengths(BaseMetric):
    inputs = (Field("ref", "text"), Field("hyp", "text"))
    outputs = (Field("chars", "number"),)

    def __init__(self):
        super().__init__()
        self.add_state("chars", 0, "sum")
        self.add_state("calls", 0, "sum")

    def update(self, *, ref, hyp):
        self.chars += sum(len(r) for r in ref)
        self.calls += 1

    def compute(self):
        return {"chars": self.chars}

    def write_artifacts(self, test_dir):
        (test_dir / "lengths.txt").write_text(str(self.chars), encoding="utf-8")


ROWS = ["ab", "cde", "f"]


def _data(tmp_path):
    data = {}
    for name in ("ref", "hyp"):
        path = tmp_path / f"{name}.scp"
        lines = [f"utt{i} {row}" for i, row in enumerate(ROWS)]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        data[name] = path
    return data


def test_call_over_scp_equals_in_memory_update(tmp_path):
    result = Lengths()(_data(tmp_path), "t", None)
    m = Lengths()
    m.update(ref=ROWS, hyp=ROWS)
    assert result == m.compute() == {"chars": 6}


def test_call_updates_in_chunks(tmp_path):
    m = Lengths()
    m.chunk_size = 2
    m(_data(tmp_path), "t", None)
    assert m.calls == 2


def test_call_resets_between_runs(tmp_path):
    m = Lengths()
    data = _data(tmp_path)
    m(data, "t", None)
    assert m(data, "t", None) == {"chars": 6}


def test_call_without_output_dir_writes_nothing(tmp_path):
    Lengths()(_data(tmp_path), "t", None)
    assert not (tmp_path / "t").exists()


def test_call_writes_artifacts_under_the_test_name(tmp_path):
    Lengths()(_data(tmp_path), "t", tmp_path / "out")
    assert (tmp_path / "out" / "t" / "lengths.txt").read_text(encoding="utf-8") == "6"


def test_compute_writes_no_file(tmp_path):
    m = Lengths()
    m.update(ref=ROWS, hyp=ROWS)
    before = sorted(tmp_path.rglob("*"))
    m.compute()
    assert sorted(tmp_path.rglob("*")) == before


def test_compute_result_passes_check_metric_output():
    m = Lengths()
    m.update(ref=ROWS, hyp=ROWS)
    check_metric_output(m, m.compute())


class Scores(BaseMetric):
    """A metric with a declared ``number`` input, read from an SCP file."""

    inputs = (Field("score", "number"),)
    outputs = (Field("total", "number"),)

    def __init__(self):
        super().__init__()
        self.add_state("values", [], "cat")

    def update(self, *, score):
        # A caller that passes Python numbers directly (not through __call__,
        # e.g. a training callback) must keep working unchanged.
        self.values.extend(score)

    def compute(self):
        return {"total": sum(self.values)}


def test_call_coerces_a_number_input_from_its_scp_string(tmp_path):
    """SCP values are always strings; a declared ``number`` input is parsed.

    ``measure`` hands every metric the same string-valued SCP rows
    regardless of the metric's own declared kinds, so ``__call__`` must
    convert a ``number`` field's raw text before ``update`` sees it.
    """
    path = tmp_path / "score.scp"
    path.write_text("utt0 1\nutt1 2.5\n", encoding="utf-8")

    m = Scores()
    result = m({"score": path}, "t", None)

    assert result == {"total": 3.5}
    assert all(isinstance(v, float) for v in m.values)


def test_call_rejects_a_non_numeric_scp_value_for_a_number_input(tmp_path):
    path = tmp_path / "score.scp"
    path.write_text("utt0 not-a-number\n", encoding="utf-8")

    with pytest.raises(ValueError):
        Scores()({"score": path}, "t", None)


class WriteArtifactsNeedsUttId(BaseMetric):
    """A metric whose write_artifacts needs utterance ids.

    It does this without overriding ``__call__`` itself to keep ``data``
    around.
    """

    inputs = (Field("hyp", "text"),)
    outputs = (Field("count", "number"),)

    def __init__(self):
        super().__init__()
        self.add_state("count", 0, "sum")

    def update(self, *, hyp):
        self.count += len(hyp)

    def compute(self):
        return {"count": self.count}

    def write_artifacts(self, test_dir):
        utt_ids = [utt_id for utt_id, _ in self.iter_inputs(self._scored_data, "hyp")]
        (test_dir / "utt_ids.txt").write_text("\n".join(utt_ids), encoding="utf-8")


def test_write_artifacts_can_recover_data_without_a_call_override(tmp_path):
    path = tmp_path / "hyp.scp"
    path.write_text("utt0 a\nutt1 b\n", encoding="utf-8")

    m = WriteArtifactsNeedsUttId()
    m({"hyp": path}, "t", tmp_path / "out")

    written = (tmp_path / "out" / "t" / "utt_ids.txt").read_text(encoding="utf-8")
    assert written.splitlines() == ["utt0", "utt1"]


def test_scored_data_is_cleared_after_call(tmp_path):
    path = tmp_path / "hyp.scp"
    path.write_text("utt0 a\n", encoding="utf-8")

    m = WriteArtifactsNeedsUttId()
    m({"hyp": path}, "t", tmp_path / "out")

    assert m._scored_data is None
