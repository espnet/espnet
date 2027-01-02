"""Training, saving and decoding a tiny transducer model."""

from functools import partial

import lightning as L
import pytest
import torch
from omegaconf import OmegaConf

from espnet2.asr_transducer.decoder.rnn_decoder import RNNDecoder
from espnet2.asr_transducer.encoder.encoder import Encoder
from espnet2.asr_transducer.joint_network import JointNetwork
from espnet3.systems.transducer.inference import TransducerSpeech2Text
from espnet3.systems.transducer.src.losses.ctc import CTCLoss
from espnet3.systems.transducer.src.losses.pruned import (
    PrunedRNNTLoss,
    PrunedTDTLoss,
)
from espnet3.systems.transducer.src.losses.rnnt import RNNTLoss
from espnet3.systems.transducer.src.losses.tdt import TDTLoss
from espnet3.systems.transducer.src.model import TransducerModel
from espnet3.systems.transducer.src.search.beam import BeamSearch
from espnet3.systems.transducer.src.search.greedy import (
    GreedySearch,
    TDTGreedySearch,
)
from espnet3.systems.transducer.src.search.label_looping import LabelLoopingSearch
from test.espnet3.systems.transducer._device import DEVICE, needs_kernels
from test.espnet3.systems.transducer._reference import (
    ReferencePrunedRNNTLoss,
    ReferenceRNNTLoss,
    ReferenceTDTLoss,
)

TOKENS = ["<blank>", "<unk>", "a", "b", "c", "d", "e", "<sos/eos>"]
BODY = [
    dict(
        block_type="conformer",
        hidden_size=4,
        linear_size=4,
        heads=2,
        conv_mod_kernel_size=3,
    )
]


def _model(losses):
    return TransducerModel(
        token_list=TOKENS,
        encoder=partial(Encoder, body_conf=BODY),
        decoder=partial(RNNDecoder, embed_size=4, hidden_size=4),
        joint_network=partial(JointNetwork, joint_space_size=4),
        losses=losses,
        frontend=_Frontend(),
    )


class _Frontend(torch.nn.Module):
    """Cut the waveform into 8-dimensional frames."""

    def output_size(self):
        return 8

    def forward(self, speech, lengths):
        frames = speech.size(1) // 8
        return speech[:, : frames * 8].reshape(speech.size(0), frames, 8), lengths // 8


def _batch():
    torch.manual_seed(0)
    return dict(
        speech=torch.randn(2, 320),
        speech_lengths=torch.tensor([320, 240]),
        text=torch.tensor([[2, 3, 4], [5, -1, -1]]),
        text_lengths=torch.tensor([3, 1]),
    )


@pytest.mark.parametrize(
    "main, searches",
    [
        (
            ReferenceRNNTLoss,
            [
                GreedySearch(),
                BeamSearch("default", 2),
                BeamSearch("tsd", 2),
                BeamSearch("maes", 2),
            ],
        ),
        (ReferenceTDTLoss, [TDTGreedySearch()]),
    ],
)
def test_train_and_decode(main, searches):
    model = _model(dict(main=main(), ctc=CTCLoss()))
    loss, stats, weight = model(**_batch())
    loss.backward()
    assert set(stats) == {"loss", "loss_main", "loss_ctc"}
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
    torch.testing.assert_close(
        stats["loss"], stats["loss_main"] + 0.3 * stats["loss_ctc"]
    )

    model.eval()
    with torch.no_grad():
        encoder_out, lengths = model.encode(torch.randn(1, 320), torch.tensor([320]))
        for search in searches:
            hyps = search(encoder_out[0, : lengths[0]], model)
            assert all(0 < token < len(TOKENS) for token in hyps[0].yseq)


@pytest.mark.parametrize("duration_index, labels", [(2, 3), (0, 10 * 5)])
def test_tdt_greedy_follows_durations(duration_index, labels):
    """Always label "a": step 2 frames, or stay (0) until the per-frame limit."""
    model = _model(dict(tdt=TDTLoss(durations=[0, 1, 2]))).eval()
    with torch.no_grad():
        output = model.joint_network.lin_out
        output.weight.zero_()
        output.bias.zero_()
        output.bias[2] = 10.0
        output.bias[len(TOKENS) + duration_index] = 10.0
        hyps = TDTGreedySearch()(torch.zeros(5, 4), model)
    assert hyps[0].yseq == [2] * labels


def test_searches_reject_the_other_model_kind():
    rnnt, tdt = _model(dict(rnnt=RNNTLoss())), _model(dict(tdt=TDTLoss()))
    encoder_out = torch.zeros(3, 4)
    with pytest.raises(ValueError):
        TDTGreedySearch()(encoder_out, rnnt)
    with pytest.raises(ValueError):
        GreedySearch()(encoder_out, tdt)
    with pytest.raises(ValueError):
        BeamSearch()(encoder_out, tdt)


def test_only_one_loss_may_extend_the_joint_output():
    with pytest.raises(ValueError):
        _model(dict(a=TDTLoss(), b=TDTLoss()))


@pytest.mark.parametrize("suffix", ["ckpt", "pth"])
def test_lightning_checkpoint_loads_for_inference(tmp_path, suffix):
    """Train one step, then rebuild the model from model.yaml and the weights."""
    from espnet3.components.modeling.lightning_module import ESPnetLightningModule

    config = OmegaConf.create(
        {
            "_target_": f"{TransducerModel.__module__}.TransducerModel",
            "_convert_": "all",
            "token_list": TOKENS,
            "frontend": {
                "_target_": "espnet2.asr.frontend.default.DefaultFrontend",
                "n_fft": 128,
                "n_mels": 8,
            },
            "encoder": {
                "_target_": "espnet2.asr_transducer.encoder.encoder.Encoder",
                "_partial_": True,
                "body_conf": BODY,
            },
            "decoder": {
                "_target_": "espnet2.asr_transducer.decoder.rnn_decoder.RNNDecoder",
                "_partial_": True,
                "embed_size": 4,
                "hidden_size": 4,
            },
            "joint_network": {
                "_target_": "espnet2.asr_transducer.joint_network.JointNetwork",
                "_partial_": True,
                "joint_space_size": 4,
            },
            "losses": {
                "tdt": {"_target_": f"{TDTLoss.__module__}.TDTLoss"},
            },
        }
    )
    OmegaConf.save(config, tmp_path / "model.yaml")

    from hydra.utils import instantiate

    model = instantiate(config)
    module = ESPnetLightningModule.__new__(ESPnetLightningModule)
    L.LightningModule.__init__(module)
    module.model = model

    model_file = tmp_path / f"model.{suffix}"
    state = module.state_dict()
    if suffix == "ckpt":
        # A Lightning checkpoint wraps what LightningModule.state_dict returns.
        torch.save({"state_dict": state, "epoch": 0}, model_file)
    else:
        torch.save({f"model.{k}": v for k, v in state.items()}, model_file)

    speech2text = TransducerSpeech2Text(
        model_config=str(tmp_path / "model.yaml"),
        model_file=str(model_file),
        search=TDTGreedySearch(),
        token_type=None,
    )
    result = speech2text(torch.randn(4000).numpy())
    assert result[0][0] is None and len(result[0][1]) == len(result[0][2])
    assert speech2text(torch.randn(100)) == []


def test_batched_inference_matches_single(tmp_path):
    from hydra.utils import instantiate

    torch.manual_seed(0)
    config = OmegaConf.create(
        {
            "_target_": f"{TransducerModel.__module__}.TransducerModel",
            "_convert_": "all",
            "token_list": TOKENS,
            "frontend": {
                "_target_": "espnet2.asr.frontend.default.DefaultFrontend",
                "n_fft": 128,
                "n_mels": 8,
            },
            "encoder": {
                "_target_": "espnet2.asr_transducer.encoder.encoder.Encoder",
                "_partial_": True,
                "body_conf": BODY,
            },
            "decoder": {
                "_target_": "espnet2.asr_transducer.decoder.rnn_decoder.RNNDecoder",
                "_partial_": True,
                "embed_size": 4,
                "hidden_size": 4,
            },
            "joint_network": {
                "_target_": "espnet2.asr_transducer.joint_network.JointNetwork",
                "_partial_": True,
                "joint_space_size": 4,
            },
            "losses": {"rnnt": {"_target_": f"{RNNTLoss.__module__}.RNNTLoss"}},
        }
    )
    OmegaConf.save(config, tmp_path / "model.yaml")
    torch.save(instantiate(config).state_dict(), tmp_path / "model.pth")
    speech2text = TransducerSpeech2Text(
        model_config=str(tmp_path / "model.yaml"),
        model_file=str(tmp_path / "model.pth"),
        search=LabelLoopingSearch(window=4),
        token_type=None,
    )
    waves = [torch.randn(4000).numpy(), torch.randn(2000).numpy()]
    batched = speech2text(waves + [torch.randn(100).numpy()])
    assert batched[2] == []
    for got, wave in zip(batched, waves):
        assert got[0][2] == speech2text(wave)[0][2]
    assert speech2text([torch.randn(100).numpy()]) == [[]]


def test_pruned_loss_trains_through_the_model():
    model = _model(dict(main=ReferencePrunedRNNTLoss(prune_range=2, warmup_steps=5)))
    value, _, _ = model(**_batch())
    value.backward()
    assert torch.isfinite(value)
    assert model.joint_network.lin_out.weight.grad.abs().sum() > 0


@needs_kernels
@pytest.mark.parametrize("loss", [RNNTLoss, TDTLoss, PrunedRNNTLoss, PrunedTDTLoss])
def test_library_losses_train_through_the_model(loss):
    model = _model(dict(main=loss(), ctc=CTCLoss())).to(DEVICE)
    batch = {name: value.to(DEVICE) for name, value in _batch().items()}
    value, _, _ = model(**batch)
    value.backward()
    assert torch.isfinite(value)
    assert model.joint_network.lin_out.weight.grad.abs().sum() > 0
