from pathlib import Path

import pytest

from espnet3.systems.esp2_spk.metrics.eer import EER
from espnet3.systems.esp2_spk.metrics.min_dcf import MinDCF


def _build_inputs(tmp_path: Path, scores, labels) -> dict[str, Path]:
    score_path = tmp_path / "score.scp"
    label_path = tmp_path / "label.scp"
    score_path.write_text(
        "\n".join(f"{i} {value}" for i, value in enumerate(scores)), encoding="utf-8"
    )
    label_path.write_text(
        "\n".join(f"{i} {value}" for i, value in enumerate(labels)), encoding="utf-8"
    )
    return {"score": score_path, "label": label_path}


@pytest.mark.parametrize("labels", [[1, 1, 0, 0], [1.0, 1.0, 0.0, 0.0]])
def test_eer_is_zero_for_separable_scores(tmp_path: Path, labels):
    data = _build_inputs(tmp_path, [0.9, 0.8, 0.2, 0.1], labels)

    assert EER()(data, "vox1_o", tmp_path) == {"EER": 0.0}


def test_eer_is_fifty_percent_for_inverted_scores(tmp_path: Path):
    data = _build_inputs(tmp_path, [0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])

    assert EER()(data, "vox1_o", tmp_path) == {"EER": 100.0}


def test_eer_writes_score_distribution(tmp_path: Path):
    data = _build_inputs(tmp_path, [1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0])

    EER()(data, "vox1_o", tmp_path)

    written = (tmp_path / "vox1_o" / "score_distribution").read_text()
    assert "n_trials 4" in written
    assert "target 1.0000 +- 0.0000" in written
    assert "nontarget 0.0000 +- 0.0000" in written


def test_min_dcf_is_zero_for_separable_scores(tmp_path: Path):
    data = _build_inputs(tmp_path, [0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])

    assert MinDCF()(data, "vox1_o", tmp_path) == {"minDCF": 0.0}


def test_min_dcf_follows_the_configured_operating_point(tmp_path: Path):
    data = _build_inputs(tmp_path, [0.5, 0.4, 0.6, 0.3], [1, 1, 0, 0])

    lenient = MinDCF(p_target=0.5)(data, "vox1_o", tmp_path)["minDCF"]
    strict = MinDCF(p_target=0.01)(data, "vox1_o", tmp_path)["minDCF"]

    assert strict > lenient


@pytest.mark.parametrize("metric_class", [EER, MinDCF])
def test_metrics_reject_fractional_trial_labels(tmp_path: Path, metric_class):
    data = _build_inputs(tmp_path, [0.9, 0.8, 0.2, 0.1], [1, 1.5, 0, 0])

    with pytest.raises(ValueError, match=r"label\[1\] must be 0 or 1, got 1\.5"):
        metric_class()(data, "vox1_o", tmp_path)


def test_metrics_reject_unaligned_trial_ids(tmp_path: Path):
    data = _build_inputs(tmp_path, [0.9], [1])
    (tmp_path / "label.scp").write_text("7 1", encoding="utf-8")

    with pytest.raises(AssertionError):
        EER()(data, "vox1_o", tmp_path)


def test_merged_states_score_like_one_list():
    # The validation callback merges per-rank states before computing.
    trials = ([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1])
    whole_eer, whole_dcf = EER(), MinDCF()
    whole_eer.update(label=trials[0], score=trials[1])
    whole_dcf.update(label=trials[0], score=trials[1])
    rank0, rank1 = EER(), EER()
    rank0.update(label=trials[0][:3], score=trials[1][:3])
    rank1.update(label=trials[0][3:], score=trials[1][3:])

    eer, min_dcf = EER(), MinDCF()
    merged = eer.merge_states([rank0.state(), rank1.state()])
    eer.load_state(merged)
    min_dcf.load_state(merged)

    assert eer.compute() == whole_eer.compute()
    assert min_dcf.compute() == whole_dcf.compute()
