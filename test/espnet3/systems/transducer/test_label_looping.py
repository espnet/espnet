"""Label-looping must return what the frame-by-frame greedy searches return."""

from functools import partial

import pytest
import torch

from espnet2.asr_transducer.decoder.rnn_decoder import RNNDecoder
from espnet2.asr_transducer.decoder.stateless_decoder import StatelessDecoder
from espnet2.asr_transducer.encoder.encoder import Encoder
from espnet2.asr_transducer.joint_network import JointNetwork
from espnet3.systems.transducer.src.losses.rnnt import RNNTLoss
from espnet3.systems.transducer.src.losses.tdt import TDTLoss
from espnet3.systems.transducer.src.model import TransducerModel
from espnet3.systems.transducer.src.search.greedy import (
    GreedySearch,
    TDTGreedySearch,
)
from espnet3.systems.transducer.src.search.label_looping import LabelLoopingSearch

DECODERS = {
    "lstm": partial(RNNDecoder, embed_size=8, hidden_size=8),
    "gru": partial(RNNDecoder, embed_size=8, hidden_size=8, rnn_type="gru"),
    "stateless": partial(StatelessDecoder, embed_size=8),
}
BODY = [
    dict(
        block_type="conformer",
        hidden_size=8,
        linear_size=8,
        heads=2,
        conv_mod_kernel_size=3,
    )
]


class _Frontend(torch.nn.Module):
    """Only tells the model the feature size; the tests start at the encoder."""

    def output_size(self):
        return 8


def _model(loss, decoder, seed):
    torch.manual_seed(seed)
    model = TransducerModel(
        token_list=["<blank>", "a", "b", "c", "d"],
        encoder=partial(Encoder, body_conf=BODY),
        decoder=DECODERS[decoder],
        joint_network=partial(JointNetwork, joint_space_size=8),
        losses=dict(main=loss),
        frontend=_Frontend(),
    ).eval()
    # Spread the random outputs so that blanks and labels both occur.
    with torch.no_grad():
        model.joint_network.lin_out.weight *= 8
    return model


def _check(model, reference, search, seed):
    torch.manual_seed(seed)
    encoder_out = torch.randn(4, 20, 8)
    lengths = torch.tensor([20, 13, 0, 1])
    with torch.no_grad():
        actual = search.search_batch(encoder_out, lengths, model)
        expected = [reference(o[:n], model) for o, n in zip(encoder_out, lengths)]
    for got, want in zip(actual, expected):
        assert got[0].yseq == want[0].yseq
        assert got[0].score == pytest.approx(want[0].score, abs=1e-4)
    return sum(len(h[0].yseq) for h in actual)


@pytest.mark.parametrize("window", [1, 3, 8, 64])
@pytest.mark.parametrize("decoder", DECODERS)
def test_rnnt_matches_greedy(window, decoder):
    emitted = 0
    for seed in range(4):
        model = _model(RNNTLoss(), decoder, seed)
        search = LabelLoopingSearch(window=window, max_symbols_per_frame=3)
        emitted += _check(model, GreedySearch(3), search, seed)
    assert emitted > 0


@pytest.mark.parametrize("window", [1, 3, 8, 64])
@pytest.mark.parametrize("durations", [[0, 1, 2, 4], [1, 2]])
def test_tdt_matches_greedy(window, durations):
    emitted = 0
    for seed in range(8):
        model = _model(TDTLoss(durations=durations), "lstm", seed)
        search = LabelLoopingSearch(window=window, max_symbols_per_frame=3)
        emitted += _check(model, TDTGreedySearch(3), search, seed)
    assert emitted > 0


def test_prediction_network_runs_once_per_label(monkeypatch):
    model = _model(RNNTLoss(), "lstm", 0)
    calls = []
    forward = model.decoder.rnn_forward
    monkeypatch.setattr(
        model.decoder, "rnn_forward", lambda *a: calls.append(1) or forward(*a)
    )
    encoder_out = torch.randn(3, 20, 8)
    with torch.no_grad():
        hyps = LabelLoopingSearch().search_batch(
            encoder_out, torch.tensor([20] * 3), model
        )
    assert len(calls) == 1 + max(len(h[0].yseq) for h in hyps)


def test_rejects_bad_settings():
    with pytest.raises(ValueError):
        LabelLoopingSearch(window=0)


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("cap", [1, 2])
def test_tdt_symbol_limit_with_rows_finding_labels_at_different_times(cap, window):
    """One row's jump must not be forgotten while other rows keep searching."""
    for seed in range(30):
        model = _model(TDTLoss(durations=[0, 1, 2]), "lstm", seed)
        search = LabelLoopingSearch(window=window, max_symbols_per_frame=cap)
        _check(model, TDTGreedySearch(cap), search, seed)
