import re

import pytest
import torch

from espnet2.asr.ctc import CTC
from espnet3.systems.esp2_asr.src.models.zipformer.encoder import (
    ZipformerEncoder,
)
from espnet3.systems.esp2_asr.src.models.zipformer.scaling import ScheduledFloat
from espnet3.systems.esp2_asr.src.models.zipformer.subsampling import (
    Conv2dSubsampling,
)
from espnet3.systems.esp2_asr.src.models.zipformer.zipformer import (
    SimpleDownsample,
)

SMALL = dict(
    downsampling_factor=(1, 2, 4, 2),
    encoder_dim=(32, 48, 64, 48),
    num_encoder_layers=(1, 1, 2, 1),
    encoder_unmasked_dim=24,
    query_head_dim=8,
    pos_head_dim=4,
    value_head_dim=4,
    num_heads=(2, 2, 4, 2),
    feedforward_dim=(48, 64, 96, 64),
    cnn_module_kernel=(7, 7, 5, 7),
    pos_dim=16,
)


def _encoder(input_size=40, **kwargs):
    return ZipformerEncoder(input_size, **{**SMALL, **kwargs})


def _expected_len(t):
    return ((t - 7) // 2 + 1) // 2


def test_output_size_is_the_widest_stack():
    assert _encoder().output_size() == 64
    assert _encoder(encoder_dim=40, encoder_unmasked_dim=20).output_size() == 40


@pytest.mark.parametrize("t", [9, 10, 31, 100, 163])
def test_output_lengths_match_shapes(t):
    enc = _encoder().eval()
    out, olens, states = enc(torch.randn(2, t, 40), torch.tensor([t, t]))
    assert states is None
    assert out.shape == (2, _expected_len(t), enc.output_size())
    assert olens.tolist() == [_expected_len(t)] * 2


def test_variable_lengths_and_mask_agree_with_olens():
    enc = _encoder().eval()
    ilens = torch.tensor([163, 120, 57, 9])
    out, olens, _ = enc(torch.randn(4, 163, 40), ilens)
    assert olens.tolist() == [_expected_len(int(n)) for n in ilens]
    assert out.size(1) == int(olens.max())
    assert torch.isfinite(out).all()


def test_too_short_input_is_rejected():
    with pytest.raises(ValueError):
        _encoder()(torch.randn(1, 8, 40), torch.tensor([8]))
    with pytest.raises(ValueError):
        ZipformerEncoder(6)


def test_padding_values_do_not_change_valid_outputs():
    """Content of the padded frames must not leak into valid frames."""
    torch.manual_seed(0)
    enc = _encoder().eval()
    feats = torch.randn(2, 163, 40)
    lens = torch.tensor([163, 100])
    other = feats.clone()
    other[1, 100:] = torch.randn(63, 40) * 50
    with torch.no_grad():
        a, olens, _ = enc(feats, lens)
        b, _, _ = enc(other, lens)
    # The last valid frames share a downsampled group with padding (as in icefall)
    # and attention spreads that difference slightly.
    n = int(olens[1]) - 2
    assert torch.allclose(a[1, :n], b[1, :n], atol=2e-2)
    assert torch.allclose(a[0], b[0], atol=1e-5)


def test_batched_and_alone_agree_away_from_the_edge():
    torch.manual_seed(0)
    enc = _encoder().eval()
    feats = torch.randn(2, 163, 40)
    feats[1, 120:] = 0.0
    lens = torch.tensor([163, 120])
    with torch.no_grad():
        batched, ob, _ = enc(feats, lens)
        alone, oa, _ = enc(feats[1:, :120], lens[1:])
    assert int(ob[1]) == int(oa[0])
    n = int(oa[0]) - 3
    assert torch.allclose(batched[1, :n], alone[0, :n], atol=5e-3)


def test_downsample_pads_by_repeating_the_last_frame():
    ds = SimpleDownsample(1, 2, 0.0, False)
    x = torch.arange(3.0).view(3, 1, 1)
    out = ds(x)
    assert out.shape == (2, 1, 1)
    assert torch.allclose(out[1, 0, 0], torch.tensor(2.0))


def test_subsampling_length_formula():
    sub = Conv2dSubsampling(40, 32).eval()
    x, lens = sub(torch.randn(2, 50, 40), torch.tensor([50, 31]))
    assert x.shape == (2, 21, 32)
    assert lens.tolist() == [21, 12]


def test_gradients_reach_every_parameter():
    torch.manual_seed(0)
    enc = _encoder().train()
    feats = torch.randn(3, 90, 40)
    out, olens, _ = enc(feats, torch.tensor([90, 70, 45]))
    ctc = CTC(odim=30, encoder_output_size=enc.output_size())
    loss = ctc(out, olens, torch.randint(1, 30, (3, 5)), torch.tensor([5, 5, 5]))
    loss.backward()
    # icefall's layers keep an unused ``bypass_scale``; the stochastic
    # ``linear_pos`` of a layer can also be skipped in one step.
    missing = [n for n, p in enc.named_parameters() if p.grad is None]
    assert all(
        re.search(r"layers\.\d+\.bypass_scale$|linear_pos\.weight$", n) for n in missing
    ), missing
    assert all(
        torch.isfinite(p.grad).all() for p in enc.parameters() if p.grad is not None
    )
    # parameters of the final stack and the front-end both learn
    assert enc.encoder_embed.out.weight.grad.abs().sum() > 0
    assert enc.encoder.encoders[-1].encoder.layers[0].norm.bias.grad is not None


def test_padded_frames_get_no_gradient_in_the_input():
    enc = _encoder().eval()
    feats = torch.randn(2, 100, 40, requires_grad=True)
    out, olens, _ = enc(feats, torch.tensor([100, 60]))
    out[1, : int(olens[1])].sum().backward()
    # The padded frames only matter through the last valid frames (icefall's
    # downsampled stacks average across the sequence end).
    assert feats.grad[1, 70:].abs().sum() < 0.05 * feats.grad[1, :60].abs().sum()


def test_zipformer_is_registered_only_in_the_espnet3_task():
    from espnet2.tasks.asr import encoder_choices as espnet2_choices
    from espnet3.systems.esp2_asr.task import encoder_choices

    assert encoder_choices.get_class("zipformer") is ZipformerEncoder
    assert "zipformer" not in espnet2_choices.choices()


def test_espnet_asr_model_trains_one_step_with_zipformer():
    from espnet2.asr.ctc import CTC
    from espnet2.asr.decoder.transformer_decoder import TransformerDecoder
    from espnet2.asr.espnet_model import ESPnetASRModel

    vocab = 30
    enc = _encoder(input_size=80)
    model = ESPnetASRModel(
        vocab_size=vocab,
        token_list=[str(i) for i in range(vocab)],
        frontend=None,
        specaug=None,
        normalize=None,
        preencoder=None,
        encoder=enc,
        postencoder=None,
        decoder=TransformerDecoder(
            vocab, enc.output_size(), attention_heads=2, linear_units=32, num_blocks=1
        ),
        ctc=CTC(odim=vocab, encoder_output_size=enc.output_size()),
        joint_network=None,
        ctc_weight=0.3,
    )
    speech = torch.randn(2, 120, 80)
    loss, stats, _ = model(
        speech,
        torch.tensor([120, 90]),
        torch.randint(1, vocab - 1, (2, 6)),
        torch.tensor([6, 4]),
    )
    loss.backward()
    assert torch.isfinite(loss)


def test_accepts_lists_as_given_by_yaml_configs():
    conf = {k: list(v) if isinstance(v, tuple) else v for k, v in SMALL.items()}
    assert ZipformerEncoder(40, **conf).output_size() == 64


def test_batch_counter_advances_only_in_training_and_is_checkpointed():
    enc = _encoder()
    feats, lens = torch.randn(2, 60, 40), torch.tensor([60, 50])
    enc.eval()
    enc(feats, lens)
    assert int(enc.batch_idx_train) == 0
    enc.train()
    enc(feats, lens)
    enc(feats, lens)
    assert int(enc.batch_idx_train) == 2
    restored = _encoder()
    restored.load_state_dict(enc.state_dict())
    restored.train()
    restored(feats, lens)
    assert int(restored.batch_idx_train) == 3


def test_scheduled_floats_follow_the_batch_counter():
    enc = _encoder().train()
    feats, lens = torch.randn(2, 60, 40), torch.tensor([60, 50])
    enc(feats, lens)  # batch 0 -> schedules at their start values
    sched = [m for m in enc.modules() if isinstance(m, ScheduledFloat)]
    assert sched
    start = [float(m) for m in sched]
    enc.batch_idx_train.fill_(30000)
    enc.load_state_dict(enc.state_dict())  # resets the cached python counter
    enc(feats, lens)
    end = [float(m) for m in sched]
    assert start != end


def test_batch_count_scale_stretches_the_schedules():
    feats, lens = torch.randn(2, 60, 40), torch.tensor([60, 50])
    fast, slow = _encoder().train(), _encoder(batch_count_scale=0.5).train()
    for enc in (fast, slow):
        enc.batch_idx_train.fill_(10000)
        enc.load_state_dict(enc.state_dict())
        enc(feats, lens)
    fast_values = [float(m) for m in fast.modules() if isinstance(m, ScheduledFloat)]
    slow_values = [float(m) for m in slow.modules() if isinstance(m, ScheduledFloat)]
    assert fast_values != slow_values


def test_constant_dropout_rate_is_supported():
    enc = _encoder(dropout_rate=0.2).train()
    out, _, _ = enc(torch.randn(2, 60, 40), torch.tensor([60, 50]))
    assert torch.isfinite(out).all()


def test_causal_training_forward_runs():
    enc = _encoder(
        causal=True, chunk_size=[16], left_context_frames=[32], cnn_module_kernel=7
    ).train()
    out, olens, _ = enc(torch.randn(2, 163, 40), torch.tensor([163, 120]))
    out.sum().backward()
    assert out.shape[:2] == (2, int(olens.max()))
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("saved_at", [13, 20])
def test_resumed_schedules_match_an_unbroken_run(saved_at):
    feats, lens = torch.randn(2, 60, 40), torch.tensor([60, 50])

    def values(enc):
        return [m.batch_count for m in enc.modules() if isinstance(m, ScheduledFloat)]

    unbroken = _encoder().train()
    for _ in range(saved_at):
        unbroken(feats, lens)
    resumed = _encoder().train()
    resumed.load_state_dict(unbroken.state_dict())
    unbroken(feats, lens)
    resumed(feats, lens)

    assert values(resumed) == values(unbroken)
