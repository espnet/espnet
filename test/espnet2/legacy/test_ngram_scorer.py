import logging
from pathlib import Path

import pytest
import torch

from espnet2.legacy.nets.batch_beam_search import BatchBeamSearch
from espnet2.legacy.nets.beam_search import BeamSearch

pytest.importorskip("kenlm")

from espnet2.legacy.nets.scorers.ngram import NgramFullScorer  # noqa: E402
from espnet2.legacy.nets.scorers.ngram import NgramPartScorer

ARPA = str(Path(__file__).with_name("test.arpa"))
WORDS = ["<blank>", "<unk>", "I", "like", "apple", "<eos>"]
PIECES = ["<blank>", "<unk>", "▁I", "▁li", "ke", "▁apple", "<eos>"]


def messages(caplog, level):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == level and r.name.endswith("scorers.ngram")
    ]


@pytest.mark.parametrize("tokens, known", [(WORDS, 4), (PIECES, 1)])
def test_vocabulary_overlap_is_logged(caplog, tokens, known):
    caplog.set_level(logging.INFO)
    NgramFullScorer(ARPA, tokens)
    (message,) = messages(caplog, logging.INFO)
    assert message.startswith(f"{known} of {len(tokens)} entries")


def test_unk_rate_is_accumulated(caplog):
    scorer = NgramFullScorer(ARPA, WORDS)
    caplog.set_level(logging.INFO)
    scorer.log_unk_rate([2, 3, 4, 1])
    scorer.log_unk_rate([])
    scorer.log_unk_rate([1, 1, 2, 3], "utt 1: ")
    assert messages(caplog, logging.INFO) == [
        "n-gram unk rate: 25.0% (1 of 4 tokens), 25.0% in total",
        "utt 1: n-gram unk rate: 50.0% (2 of 4 tokens), 37.5% in total",
    ]


def test_warning_is_given_once_for_mismatched_units(caplog):
    scorer = NgramFullScorer(ARPA, PIECES)
    pieces = [2, 3, 4, 5]
    for _ in range(24):
        scorer.log_unk_rate(pieces)
    assert messages(caplog, logging.WARNING) == []  # fewer than 100 tokens
    for _ in range(10):
        scorer.log_unk_rate(pieces)
    (message,) = messages(caplog, logging.WARNING)
    assert message.startswith("100.0% of the decoded tokens are not in the n-gram")


def test_no_warning_for_a_few_rare_tokens(caplog):
    scorer = NgramFullScorer(ARPA, WORDS)
    for _ in range(100):
        scorer.log_unk_rate([2, 3, 4, 1])
    assert messages(caplog, logging.WARNING) == []


@pytest.mark.parametrize("primer", [None, [5, 1, 1]])
@pytest.mark.parametrize(
    "scorer_class, search_class",
    [
        (NgramFullScorer, BeamSearch),
        (NgramFullScorer, BatchBeamSearch),
        (NgramPartScorer, BeamSearch),
    ],
)
def test_beam_search_counts_the_output_tokens(scorer_class, search_class, primer):
    """<sos>, <eos> and the primer are not part of the decoding result."""
    scorer = scorer_class(ARPA, WORDS)
    search = search_class(
        scorers={"ngram": scorer},
        weights={"ngram": 1.0},
        beam_size=2,
        vocab_size=len(WORDS),
        sos=5,
        eos=5,
        pre_beam_score_key=None,
    )
    search.set_hyp_primer(primer)
    with torch.no_grad():
        best = search(torch.zeros(4, 2))[0]
    output = best.yseq.tolist()[1 if primer is None else len(primer) : -1]
    assert scorer.n_tokens == len(output)
    assert scorer.n_unk == sum(i in (0, 1) for i in output)
