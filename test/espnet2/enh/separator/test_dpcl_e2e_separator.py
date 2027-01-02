import pytest
import torch
from torch import Tensor
from torch_complex import ComplexTensor

from espnet2.enh.separator.dpcl_e2e_separator import DPCLE2ESeparator


@pytest.mark.parametrize("input_dim", [5])
@pytest.mark.parametrize("rnn_type", ["blstm"])
@pytest.mark.parametrize("layer", [1, 3])
@pytest.mark.parametrize("unit", [8])
@pytest.mark.parametrize("dropout", [0.0, 0.2])
@pytest.mark.parametrize("num_spk", [2])
@pytest.mark.parametrize("predict_noise", [True, False])
@pytest.mark.parametrize("emb_D", [40])
@pytest.mark.parametrize("nonlinear", ["relu", "sigmoid", "tanh"])
@pytest.mark.parametrize("alpha", [1.0, 5.0])
@pytest.mark.parametrize("max_iteration", [100, 500])
def test_dpcl_e2e_separator_forward_backward_complex(
    input_dim,
    rnn_type,
    layer,
    unit,
    dropout,
    num_spk,
    predict_noise,
    emb_D,
    nonlinear,
    alpha,
    max_iteration,
):
    model = DPCLE2ESeparator(
        input_dim=input_dim,
        rnn_type=rnn_type,
        layer=layer,
        unit=unit,
        dropout=dropout,
        num_spk=num_spk,
        predict_noise=predict_noise,
        emb_D=emb_D,
        nonlinear=nonlinear,
        alpha=alpha,
        max_iteration=max_iteration,
    )
    model.train()

    real = torch.rand(2, 10, input_dim)
    imag = torch.rand(2, 10, input_dim)
    x = ComplexTensor(real, imag)
    x_lens = torch.tensor([10, 8], dtype=torch.long)

    masked, flens, others = model(x, ilens=x_lens)

    assert isinstance(masked[0], ComplexTensor)
    assert len(masked) == num_spk

    masked[0].abs().mean().backward()


@pytest.mark.parametrize("input_dim", [5])
@pytest.mark.parametrize("rnn_type", ["blstm"])
@pytest.mark.parametrize("layer", [1, 3])
@pytest.mark.parametrize("unit", [8])
@pytest.mark.parametrize("dropout", [0.0, 0.2])
@pytest.mark.parametrize("num_spk", [2])
@pytest.mark.parametrize("predict_noise", [True, False])
@pytest.mark.parametrize("emb_D", [40])
@pytest.mark.parametrize("nonlinear", ["relu", "sigmoid", "tanh"])
@pytest.mark.parametrize("alpha", [1.0, 5.0])
@pytest.mark.parametrize("max_iteration", [100, 500])
def test_dpcl_e2e_separator_forward_backward_real(
    input_dim,
    rnn_type,
    layer,
    unit,
    dropout,
    num_spk,
    predict_noise,
    emb_D,
    nonlinear,
    alpha,
    max_iteration,
):
    model = DPCLE2ESeparator(
        input_dim=input_dim,
        rnn_type=rnn_type,
        layer=layer,
        unit=unit,
        dropout=dropout,
        num_spk=num_spk,
        predict_noise=predict_noise,
        emb_D=emb_D,
        nonlinear=nonlinear,
        alpha=alpha,
        max_iteration=max_iteration,
    )
    model.train()

    x = torch.rand(2, 10, input_dim)
    x_lens = torch.tensor([10, 8], dtype=torch.long)

    masked, flens, others = model(x, ilens=x_lens)

    assert isinstance(masked[0], Tensor)
    assert len(masked) == num_spk

    masked[0].abs().mean().backward()


def test_dpcl_e2e_separator_invalid_type():
    with pytest.raises(ValueError):
        DPCLE2ESeparator(
            input_dim=10,
            rnn_type="rnn",
            layer=2,
            unit=10,
            dropout=0.1,
            num_spk=2,
            emb_D=40,
            nonlinear="fff",
            alpha=5.0,
            max_iteration=100,
        )


def test_dpcl_e2e_separator_output():
    x = torch.rand(1, 10, 10)
    x_lens = torch.tensor([10], dtype=torch.long)

    for num_spk in range(1, 4):
        model = DPCLE2ESeparator(
            input_dim=10,
            rnn_type="rnn",
            layer=2,
            unit=10,
            dropout=0.1,
            num_spk=num_spk,
            emb_D=40,
            nonlinear="relu",
            alpha=5.0,
            max_iteration=100,
        )
        model.eval()
        specs, _, others = model(x, x_lens)
        assert isinstance(specs, list)
        assert isinstance(others, dict)
        for n in range(num_spk):
            assert "mask_spk{}".format(n + 1) in others
            assert specs[n].shape == others["mask_spk{}".format(n + 1)].shape


def test_dpcl_e2e_cannot_initialize_centers_from_padding():
    model = DPCLE2ESeparator(input_dim=2, layer=1, unit=4, predict_noise=True)
    with pytest.raises(ValueError, match="valid bin per output"):
        model(torch.ones(2, 3, 2), torch.tensor([3, 1]))


@pytest.mark.parametrize("padded", [True, False])
def test_dpcl_e2e_clustering_is_per_utterance(padded):
    """Each utterance should give the same valid masks alone and in a batch."""
    model = DPCLE2ESeparator(
        input_dim=2,
        num_spk=2,
        emb_D=1,
        unit=4,
        layer=1,
        nonlinear="relu",
        alpha=3.0,
        threshold=0.0 if padded else 0.001,
        max_iteration=2 if padded else 100,
    ).eval()
    model.linear = torch.nn.Identity()
    # The projection can produce nonzero embeddings even at padded frames.
    # The companion takes more iterations even when both lengths are equal.
    short = torch.tensor([[0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    long = torch.tensor([[0.0, 0.8], [0.2, 1.0]]).repeat(2, 1)
    frames = 4 if padded else 2
    recorded = []

    def masks(embeddings, lengths):
        model.blstm.forward = lambda x, ilens: (embeddings, ilens, None)
        model(torch.ones_like(embeddings), lengths)
        return recorded.pop()[-1, :2, :4]

    model.enh_blstm.register_forward_pre_hook(
        lambda module, args: recorded.append(args[0])
    )
    alone = masks(short[None], torch.tensor([2]))
    padded_short = torch.nn.functional.pad(short, (0, 0, 0, frames - 2), value=2.0)
    mixed = torch.stack([long[:frames], padded_short])
    together = masks(mixed, torch.tensor([frames, 2]))
    torch.testing.assert_close(together, alone)
    (grad_alone,) = torch.autograd.grad(alone.square().sum(), short)
    (grad_mixed,) = torch.autograd.grad(together.square().sum(), short)
    torch.testing.assert_close(grad_mixed, grad_alone)


def test_dpcl_e2e_separator_soft_kmeans_separates_clusters():
    """The stage-1 soft K-means must assign each T-F bin to its nearest center."""
    model = DPCLE2ESeparator(
        input_dim=4, num_spk=2, emb_D=2, unit=8, layer=1, alpha=5.0
    ).eval()
    # embeddings of the 3 x 4 bins alternate between (1, 0) and (0, 1)
    emb = torch.tensor([1.0, 0.0, 0.0, 1.0]).repeat(6).reshape(1, 3, 8)
    model.blstm.forward = lambda x, ilens: (emb, ilens, None)
    model.linear = torch.nn.Identity()
    stage2_input = []

    def record(x, ilens):
        stage2_input.append(x)
        return x.new_zeros(*x.shape[:2], 8), ilens, None

    model.enh_blstm.forward = record
    model.enh_linear = torch.nn.Identity()

    model(torch.ones(1, 3, 4), torch.tensor([3]))

    # with a unit mixture, the stage-2 input starts with the two stage-1 masks
    spk1 = stage2_input[0][..., :4]
    spk2 = stage2_input[0][..., 4:8]
    expected = torch.tensor([1.0, 0.0, 1.0, 0.0]).expand(1, 3, 4)
    torch.testing.assert_close(spk1, expected, atol=1e-2, rtol=0)
    torch.testing.assert_close(spk2, 1 - expected, atol=1e-2, rtol=0)


def test_dpcl_mask_deviation_averages_valid_frames_per_utterance():
    model = DPCLE2ESeparator(
        input_dim=3,
        layer=1,
        unit=9,
        emb_D=3,
        predict_noise=True,
        nonlinear="relu",
        alpha=100.0,
    )
    # The long item has uniform assignments. The one valid frame of the
    # short item assigns one frequency bin to each speaker and to noise.
    embeddings = torch.zeros(2, 3, 9)
    embeddings[1, 0] = torch.eye(3).flatten()
    model.blstm.forward = lambda x, ilens: (embeddings, ilens, None)
    model.linear = torch.nn.Identity()
    _, _, others = model(torch.ones(2, 3, 3), torch.tensor([3, 1]))

    # Mean absolute deviation from 1/3 for [1, 0, 0] is 4/9.
    assert others["dpcl_mask_deviation"].item() == pytest.approx(2 / 9, abs=1e-5)
