import logging

import pytest
import torch

from espnet2.asr.decoder.transformer_decoder import TransformerDecoder
from espnet2.legacy.nets.batch_beam_search_online import BatchBeamSearchOnline
from espnet2.legacy.nets.batch_beam_search_online_sim import BatchBeamSearchOnlineSim
from espnet2.legacy.nets.beam_search import Hypothesis
from espnet2.legacy.nets.scorer_interface import BatchScorerInterface
from espnet2.legacy.nets.scorers.ctc import CTCPrefixScorer
from espnet2.legacy.nets.scorers.length_bonus import LengthBonus

VOCAB_SIZE = 5
SOS = EOS = VOCAB_SIZE - 1


def build_beam_search(cls=BatchBeamSearchOnline, **kwargs):
    """Build a scorer-light BatchBeamSearchOnline.

    `length_bonus` is the only scorer so that the search runs without a decoder,
    which keeps the test focused on `forward()`'s control flow.
    """
    return cls(
        beam_size=2,
        vocab_size=VOCAB_SIZE,
        weights={"length_bonus": 1.0},
        scorers={"length_bonus": LengthBonus(VOCAB_SIZE)},
        sos=SOS,
        eos=EOS,
        token_list=[str(i) for i in range(VOCAB_SIZE)],
        hyp_primer=[SOS, SOS],
        time_sync=False,
        **kwargs,
    )


def test_batch_beam_search_online_block_size_zero():
    """Decoding with block_size == 0 and time_sync off must reach the end.

    Regression test for the `process_one_block()` call in that branch being one
    argument short, which made every call raise TypeError before any search ran.
    """
    beam = build_beam_search(block_size=0)
    x = torch.randn(6, 4)
    nbest = beam(x, maxlenratio=0.0, minlenratio=0.0, is_final=True)
    assert len(nbest) > 0
    for hyp in nbest:
        assert hyp.yseq[:2].tolist() == [SOS, SOS]


@pytest.mark.parametrize("block_size", [0, 4])
def test_batch_beam_search_online_process_one_block_args(block_size):
    """`minlen` and `maxlenratio` must reach the slots they are named for.

    Both `if`/`else` pairs in `forward()` are covered: passing `maxlenratio` in
    the `minlen` slot raises TypeError, but swapping two adjacent arguments
    would silently change the length constraints instead, so the bound values
    are checked and not just the arity.
    """
    calls = []

    class _RecordingBeamSearch(BatchBeamSearchOnline):
        def process_one_block(self, h, is_final, maxlen, minlen, maxlenratio):
            calls.append(dict(minlen=minlen, maxlenratio=maxlenratio))
            return []

    beam = build_beam_search(
        _RecordingBeamSearch, block_size=block_size, hop_size=2, look_ahead=1
    )
    x = torch.randn(10, 4)
    beam(x, maxlenratio=0.5, minlenratio=0.2, is_final=True)

    assert len(calls) > 0
    for call in calls:
        assert call["minlen"] == int(0.2 * x.shape[0])
        assert call["maxlenratio"] == 0.5


def _ended(score):
    return Hypothesis(yseq=torch.tensor([SOS, 1, EOS]), score=score)


def test_process_one_block_not_final_without_search_returns_ended_hyps():
    """A non-final block whose search loop does not run returns ended_hyps.

    local_ended_hyps is set before the loop, so this path does not depend on
    the loop having assigned it.
    """
    beam = build_beam_search(block_size=0)
    x = torch.randn(6, 4)
    beam(x, maxlenratio=0.0, minlenratio=0.0, is_final=False)
    beam.ended_hyps = [_ended(-2.0), _ended(-1.0)]
    beam.process_idx = 10  # >= maxlen, so the while loop is skipped

    nbest = beam.process_one_block(x, False, 3, 0, 0.0)

    assert [float(h.score) for h in nbest] == [-1.0, -2.0]


def test_process_one_block_not_final_adds_ended_hyps_to_block_result():
    """A non-final block returns its own ended hyps plus the earlier ones."""
    beam = build_beam_search(block_size=0)
    x = torch.randn(6, 4)
    beam(x, maxlenratio=0.0, minlenratio=0.0, is_final=False)
    earlier = _ended(100.0)
    beam.ended_hyps = [earlier]

    nbest = beam.process_one_block(x, False, beam.process_idx + 2, 0, 0.0)

    assert nbest[0] is earlier
    assert beam.ended_hyps == [earlier]  # a non-final block does not add to it


class _ScriptedScorer(BatchScorerInterface):
    """Prefer token 0, or <eos> once the first input frame is flagged with 1."""

    def score(self, y, state, x):
        raise NotImplementedError

    def batch_score(self, ys, states, xs):
        scores = torch.full((ys.shape[0], VOCAB_SIZE), -10.0)
        token = EOS if float(xs[0, 0, 0]) == 1.0 else 0
        scores[:, token] = -1.0
        return scores, states


def test_hold_n_does_not_trim_the_primer():
    """hold_n withholds generated tokens only, never part of the primer.

    A non-final chunk ends on a repetition with [primer, 0]; holding back 2
    tokens used to cut the primer to 3 tokens, and the hypothesis that ended
    in the next chunk then had no generated length, so normalize_length
    divided its score by zero.
    """
    primer = [SOS, 1, 2, 3]
    beam = BatchBeamSearchOnline(
        beam_size=1,
        vocab_size=VOCAB_SIZE,
        weights={"decoder": 1.0},
        scorers={"decoder": _ScriptedScorer()},
        sos=SOS,
        eos=EOS,
        token_list=[str(i) for i in range(VOCAB_SIZE)],
        hyp_primer=primer,
        block_size=0,
        incremental_decode=True,
        hold_n=2,
        time_sync=False,
        normalize_length=True,
    )
    beam(torch.zeros(6, 3), maxlenratio=0.0, minlenratio=0.0, is_final=False)
    assert beam.running_hyps.yseq[0].tolist() == primer

    x = torch.zeros(6, 3)
    x[0, 0] = 1.0
    nbest = beam(x, maxlenratio=0.0, minlenratio=0.0, is_final=True)
    assert len(nbest) > 0
    for hyp in nbest:
        assert hyp.yseq[: len(primer)].tolist() == primer
        assert len(hyp.yseq) > len(primer)
        assert torch.isfinite(torch.as_tensor(hyp.score))


def test_assemble_hyps_logs_the_score_without_the_primer(caplog):
    """The logged normalized score divides by the tokens after the primer."""
    beam = build_beam_search(block_size=0)  # a primer of 2 tokens
    hyp = Hypothesis(yseq=torch.tensor([SOS, SOS, 1, EOS]), score=-1.0)
    with caplog.at_level(logging.INFO):
        beam.assemble_hyps([hyp])
    assert "normalized log probability: -0.50" in caplog.text


def build_decoder_beam_search(cls, **kwargs):
    """Build a search with a decoder that ends only at the maximum length."""
    torch.manual_seed(0)
    decoder = TransformerDecoder(
        VOCAB_SIZE, 4, attention_heads=2, linear_units=4, num_blocks=1
    ).eval()
    with torch.no_grad():
        decoder.output_layer.bias[EOS] = -100.0
    return cls(
        beam_size=2,
        vocab_size=VOCAB_SIZE,
        weights={"decoder": 1.0},
        scorers={"decoder": decoder},
        sos=SOS,
        eos=EOS,
        token_list=[str(i) for i in range(VOCAB_SIZE)],
        **kwargs,
    )


@pytest.mark.parametrize(
    "maxlenratio, maxlen", [(-1, 1), (-2, 2), (-3, 3), (-7, 7), (0.05, 1), (0.25, 5)]
)
@pytest.mark.parametrize("chunk_size", [3, 8, 20])
def test_max_length_reached_before_the_final_block(maxlenratio, maxlen, chunk_size):
    """Decoding goes on to the final block and ends at the maximum length."""
    beam = build_decoder_beam_search(
        BatchBeamSearchOnline,
        block_size=8,
        hop_size=2,
        look_ahead=2,
        disable_repetition_detection=True,
    )
    x = torch.randn(20, 4)
    with torch.no_grad():
        for start in range(0, len(x), chunk_size):
            nbest = beam(
                x[start : start + chunk_size],
                maxlenratio=maxlenratio,
                is_final=start + chunk_size >= len(x),
            )

    # yseq also holds <sos> and <eos>
    assert len(nbest[0].yseq) - 2 == maxlen


@pytest.mark.parametrize("incremental_decode", [False, True])
@pytest.mark.parametrize("maxlenratio, maxlen", [(-1, 1), (-7, 7), (0.25, 5)])
def test_block_size_zero_recomputed_input(maxlenratio, maxlen, incremental_decode):
    """With block_size == 0, each call passes the whole input so far.

    No primer is set, and the maximum length can be reached before the final
    call.
    """
    beam = build_decoder_beam_search(
        BatchBeamSearchOnline,
        block_size=0,
        incremental_decode=incremental_decode,
        disable_repetition_detection=True,
    )
    x = torch.randn(20, 4)
    with torch.no_grad():
        for end in (5, 10, 15, 20):
            nbest = beam(x[:end], maxlenratio=maxlenratio, is_final=end == len(x))
            assert len(beam.encbuffer) == end

    assert nbest[0].yseq[0] == SOS
    assert len(nbest[0].yseq) - 2 == maxlen


@pytest.mark.parametrize(
    "maxlenratio, maxlen",
    [(-0.5, 1), (-1, 1), (-2, 2), (-3, 3), (-7, 7), (0.05, 1), (0.1, 2), (0.25, 5)],
)
@pytest.mark.parametrize("block_size, hop_size, look_ahead", [(0, 0, 0), (8, 2, 2)])
def test_online_sim_max_length(maxlenratio, maxlen, block_size, hop_size, look_ahead):
    """The simulated streaming search ends at the maximum length."""
    beam = build_decoder_beam_search(BatchBeamSearchOnlineSim)
    beam.set_block_size(block_size)
    beam.set_hop_size(hop_size)
    beam.set_look_ahead(look_ahead)
    with torch.no_grad():
        nbest = beam(torch.randn(20, 4), maxlenratio=maxlenratio)

    assert len(nbest[0].yseq) - 2 == maxlen


class _IdentityCTC:
    """Use the encoder output as the CTC logits."""

    def log_softmax(self, x):
        return x.log_softmax(-1)


@pytest.mark.parametrize("incremental_decode", [True, False])
@pytest.mark.parametrize("primer", [[SOS], [SOS, 1, 2]])
def test_recomputed_encoder_output_replaces_the_ctc_posteriors(
    incremental_decode, primer
):
    """With block_size == 0, CTC must score with the newest encoder output.

    The CTC scorer used to keep the posteriors that it saw first, so the frames
    of the earlier chunks were scored with an outdated encoder output.
    """
    torch.manual_seed(0)
    beam = BatchBeamSearchOnline(
        beam_size=3,
        vocab_size=VOCAB_SIZE,
        weights={"ctc": 0.5, "length_bonus": 1.0},
        scorers={
            "ctc": CTCPrefixScorer(ctc=_IdentityCTC(), eos=EOS),
            "length_bonus": LengthBonus(VOCAB_SIZE),
        },
        sos=SOS,
        eos=EOS,
        token_list=[str(i) for i in range(VOCAB_SIZE)],
        hyp_primer=primer,
        block_size=0,
        incremental_decode=incremental_decode,
        disable_repetition_detection=True,
        time_sync=False,
    )
    beam(torch.randn(6, VOCAB_SIZE), is_final=False)
    x = torch.randn(10, VOCAB_SIZE)
    old = beam.running_hyps
    new = beam.recompute(x, old)

    y = old.yseq[:, len(primer) - 1 :]
    assert y.shape[1] > 1  # the first chunk gave some labels
    for i in range(len(y)):
        scorer = CTCPrefixScorer(ctc=_IdentityCTC(), eos=EOS)
        state, score = scorer.batch_init_state(x), 0.0
        for n in range(1, y.shape[1]):
            local, state = scorer.batch_score_partial(
                y[i : i + 1, :n], y[i : i + 1, n : n + 1], [state], x
            )
            score = score + local[0, y[i, n]]
            state = scorer.select_state(state, 0, y[i, n])
        torch.testing.assert_close(new.scores["ctc"][i], score)
        torch.testing.assert_close(
            new.states["ctc"][i][0].clamp(min=-1e9), state[0].clamp(min=-1e9)
        )
    torch.testing.assert_close(
        new.score - old.score, 0.5 * (new.scores["ctc"] - old.scores["ctc"])
    )
    assert len(beam(x, is_final=True)) > 0
    # the search itself used the new posteriors
    torch.testing.assert_close(beam.scorers["ctc"].impl.x[0, :, 0], x.log_softmax(-1))


@pytest.mark.parametrize("hold_n", [0, 1])
def test_recomputed_encoder_output_replaces_the_decoder_cache(hold_n):
    """With block_size == 0, the decoder must not reuse an outdated cache.

    The cache of the earlier tokens comes from the cross attention to the
    encoder output of the previous call.
    """
    torch.manual_seed(0)
    decoder = TransformerDecoder(
        VOCAB_SIZE, 8, attention_heads=2, linear_units=8, num_blocks=2
    ).eval()
    with torch.no_grad():
        decoder.output_layer.bias[EOS] = -10.0  # do not end in the first chunk
    beam = BatchBeamSearchOnline(
        beam_size=2,
        vocab_size=VOCAB_SIZE,
        weights={"decoder": 1.0},
        scorers={"decoder": decoder},
        sos=SOS,
        eos=EOS,
        token_list=[str(i) for i in range(VOCAB_SIZE)],
        block_size=0,
        incremental_decode=True,
        hold_n=hold_n,
        disable_repetition_detection=True,
        time_sync=False,
    )
    calls = []
    batch_score = decoder.batch_score

    def record(ys, states, xs, **kwargs):
        logp, new_states = batch_score(ys, states, xs, **kwargs)
        calls.append((ys, xs, logp))
        return logp, new_states

    decoder.batch_score = record
    with torch.no_grad():
        beam(torch.randn(6, 8), is_final=False)
        assert beam.running_hyps.yseq.shape[1] > 2  # the first chunk gave tokens
        calls.clear()
        beam(torch.randn(10, 8), is_final=True)
        assert len(calls) > 0
        for ys, xs, logp in calls:
            expected, _ = batch_score(ys, [None] * len(ys), xs)
            torch.testing.assert_close(logp, expected)
