"""Tests for the phone recognition metrics.

# Test Case Summary
| Test | Description |
|---|---|
| test_clean_ipa_text_normalizes | Spaces, punctuation and Latin g are normalized away |
| test_clean_ipa_text_strips_angle_brackets | Special tokens must go first |
| test_segment_ipa_keeps_diacritics_together | Multi-codepoint phones stay one segment |
| test_per_declares_typed_contract | PER declares ref/hyp inputs, PER output |
| test_pfer_declares_typed_contract | PFER declares ref/hyp inputs, PFER output |
| test_per_scores_and_writes_alignment | PER on a known pair, plus its alignment file |
| test_per_is_zero_for_identical_transcripts | Identical input scores 0 |
| test_per_ignores_tokenization_differences | Tokenization does not matter |
| test_per_update_compute_across_chunks | update() accumulates state across chunks |
| test_pfer_is_below_per_for_near_miss | Feature distance gives partial credit |
| test_pfer_is_zero_for_identical_transcripts | Identical input scores 0 |
| test_pfer_raises_when_nothing_to_score | Empty reference raises, not a misleading 0 |
| test_per_raises_when_all_references_are_empty | No reference phones raises |
| test_per_empty_references_add_no_phantom_hits | Empty references add no hits |
| test_per_empty_sides_count_errors | Empty sides contribute the correct errors |
| test_per_empty_refs_chunk_consistency | Empty refs preserve chunked totals |
| test_pfer_update_compute_across_chunks | update() accumulates state across chunks |
| test_metrics_reject_misaligned_scp | iter_inputs enforces matching utterance ids |
| test_metrics_require_panphon | A clear error when the optional dependency is absent |
"""

from pathlib import Path

import pytest

import espnet3.systems.pr.metrics.scoring_utils as scoring_utils
from espnet3.systems.pr.metrics.per import PER
from espnet3.systems.pr.metrics.pfer import PFER
from espnet3.systems.pr.metrics.scoring_utils import clean_ipa_text, segment_ipa

panphon = pytest.importorskip("panphon", reason="panphon is an optional dependency")


def _build_inputs(tmp_path: Path, ref_lines, hyp_lines) -> dict:
    ref_path = tmp_path / "ref.scp"
    hyp_path = tmp_path / "hyp.scp"
    ref_path.write_text("\n".join(ref_lines), encoding="utf-8")
    hyp_path.write_text("\n".join(hyp_lines), encoding="utf-8")
    return {"ref": ref_path, "hyp": hyp_path}


def test_clean_ipa_text_normalizes():
    # Spaces and the slash separators a model may emit are both removed, and
    # Latin g is rewritten as the IPA glyph so both sides compare equal.
    assert clean_ipa_text("ð ɪ s") == "ðɪs"
    assert clean_ipa_text("ð/ɪ/s") == "ðɪs"
    assert clean_ipa_text("go") == "ɡo"
    assert clean_ipa_text("") == ""


def test_clean_ipa_text_strips_angle_brackets():
    # Angle brackets are ASCII punctuation, so an unremoved special token would
    # survive as bare letters and be scored as phones.
    assert clean_ipa_text("<unk>") == "unk"


def test_segment_ipa_keeps_diacritics_together():
    assert segment_ipa("t͡ʃaː") == ["t͡ʃ", "aː"]
    assert segment_ipa("ðɪs") == ["ð", "ɪ", "s"]
    assert segment_ipa("") == []


def test_per_declares_typed_contract():
    assert [f.name for f in PER().inputs] == ["ref", "hyp"]
    assert [f.name for f in PER().outputs] == ["PER"]


def test_pfer_declares_typed_contract():
    assert [f.name for f in PFER().inputs] == ["ref", "hyp"]
    assert [f.name for f in PFER().outputs] == ["PFER"]


def test_per_scores_and_writes_alignment(tmp_path: Path):
    # One substitution against a three-phone reference.
    data = _build_inputs(tmp_path, ["utt1 ðɪs"], ["utt1 ðɪz"])

    result = PER()(data, "test", tmp_path)

    assert result == {"PER": pytest.approx(33.3)}
    alignment_path = tmp_path / "test" / "per_alignment"
    assert alignment_path.exists()
    assert alignment_path.read_text().strip() != ""


def test_per_is_zero_for_identical_transcripts(tmp_path: Path):
    data = _build_inputs(tmp_path, ["utt1 ðɪs"], ["utt1 ðɪs"])
    assert PER()(data, "test", tmp_path) == {"PER": 0.0}


def test_per_ignores_tokenization_differences(tmp_path: Path):
    # The reference is space-separated and the hypothesis slash-separated; both
    # are re-segmented, so they must score as a perfect match.
    data = _build_inputs(tmp_path, ["utt1 ð ɪ s"], ["utt1 ð/ɪ/s"])
    assert PER()(data, "test", tmp_path) == {"PER": 0.0}


def test_per_update_compute_across_chunks():
    # Two update() chunks for the same utterances the whole-set __call__
    # would score in one pass must give the same corpus-level result.
    metric = PER()
    metric.update(ref=["ðɪs"], hyp=["ðɪs"])
    metric.update(ref=["ðɪz"], hyp=["ðɪs"])
    assert metric.compute() == {"PER": pytest.approx(16.7)}


def test_pfer_is_below_per_for_near_miss(tmp_path: Path):
    # s and z differ only in voicing, so the feature distance is a fraction of
    # the flat cost PER charges.
    data = _build_inputs(tmp_path, ["utt1 ðɪs"], ["utt1 ðɪz"])

    pfer = PFER()(data, "test", tmp_path)["PFER"]
    per = PER()(data, "test", tmp_path)["PER"]

    assert 0.0 < pfer < per


def test_pfer_is_zero_for_identical_transcripts(tmp_path: Path):
    data = _build_inputs(tmp_path, ["utt1 ðɪs"], ["utt1 ðɪs"])
    assert PFER()(data, "test", tmp_path) == {"PFER": 0.0}


def test_pfer_raises_when_nothing_to_score(tmp_path: Path):
    # "..." normalizes to the empty string, so there is no phone to divide by.
    # A 0.0 score here would be indistinguishable from a perfect match, so
    # this must raise instead of silently reporting one (PER raises on the
    # analogous "nothing was scored" case; see
    # test_per_raises_when_nothing_to_score).
    data = _build_inputs(tmp_path, ["utt1 ..."], ["utt1 ..."])
    with pytest.raises(ValueError, match="nothing to score"):
        PFER()(data, "test", tmp_path)


@pytest.mark.parametrize("hypothesis", ["", "a"])
def test_per_raises_when_all_references_are_empty(hypothesis):
    metric = PER()
    metric.update(ref=[""], hyp=[hypothesis])
    with pytest.raises(ValueError, match="nothing to score"):
        metric.compute()


def test_per_empty_references_add_no_phantom_hits():
    metric = PER()
    metric.update(ref=["a", ""], hyp=["b", ""])
    assert metric.compute() == {"PER": 100.0}
    assert metric.hits == 0
    assert metric.substitutions == 1


def test_per_empty_sides_count_errors():
    metric = PER()
    metric.update(ref=["a bi", "", ""], hyp=["", "ba", ""])
    assert metric.deletions == 3
    assert metric.insertions == 2
    assert metric.compute() == {"PER": pytest.approx(166.7)}


def test_per_empty_refs_chunk_consistency():
    whole = PER()
    whole.update(ref=["a", "", ""], hyp=["b", "a", ""])
    chunks = PER()
    chunks.update(ref=["a"], hyp=["b"])
    chunks.update(ref=["", ""], hyp=["a", ""])
    assert whole.compute() == chunks.compute() == {"PER": 200.0}


def test_pfer_update_compute_across_chunks():
    # Two update() chunks must accumulate into the same corpus-level total
    # a single whole-set update would produce.
    metric = PFER()
    metric.update(ref=["ðɪs"], hyp=["ðɪs"])
    metric.update(ref=["ðɪs"], hyp=["ðɪz"])
    merged = metric.compute()

    single = PFER()
    single.update(ref=["ðɪs", "ðɪs"], hyp=["ðɪs", "ðɪz"])
    assert merged == single.compute()


@pytest.mark.parametrize("metric_cls", [PER, PFER])
def test_metrics_reject_misaligned_scp(tmp_path: Path, metric_cls):
    data = _build_inputs(tmp_path, ["utt1 ðɪs"], ["utt2 ðɪs"])
    with pytest.raises(AssertionError):
        metric_cls()(data, "test", tmp_path)


def test_metrics_require_panphon(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(scoring_utils, "panphon", None)
    monkeypatch.setattr(scoring_utils, "_DISTANCE", None)
    data = _build_inputs(tmp_path, ["utt1 ðɪs"], ["utt1 ðɪz"])

    with pytest.raises(RuntimeError, match=r"espnet\[pr\]"):
        PFER()(data, "test", tmp_path)
