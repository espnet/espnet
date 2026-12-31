import pytest
import torch
from torch_complex import ComplexTensor

from espnet2.enh.loss.criterions.tf_domain import (
    FrequencyDomainAbsCoherence,
    FrequencyDomainCrossEntropy,
    FrequencyDomainDPCL,
    FrequencyDomainL1,
    FrequencyDomainMSE,
    _create_mask_label,
)


@pytest.mark.parametrize("criterion_class", [FrequencyDomainL1, FrequencyDomainMSE])
@pytest.mark.parametrize(
    "mask_type", ["IBM", "IRM", "IAM", "PSM", "NPSM", "PSM^2", "CIRM"]
)
@pytest.mark.parametrize("compute_on_mask", [True, False])
@pytest.mark.parametrize("input_ch", [1, 2])
def test_tf_domain_criterion_forward(
    criterion_class, mask_type, compute_on_mask, input_ch
):
    criterion = criterion_class(compute_on_mask=compute_on_mask, mask_type=mask_type)
    complex_wrapper = torch.complex

    batch = 2
    shape = (batch, 10, 200) if input_ch == 1 else (batch, 10, input_ch, 200)
    ref_spec = [complex_wrapper(torch.rand(*shape), torch.rand(*shape))]
    mix_spec = complex_wrapper(torch.rand(*shape), torch.rand(*shape))
    noise_spec = complex_wrapper(torch.rand(*shape), torch.rand(*shape))

    if compute_on_mask:
        inf = [torch.rand(*shape)]
        ref = criterion.create_mask_label(mix_spec, ref_spec, noise_spec=noise_spec)
        loss = criterion(ref[0], inf[0])
    else:
        inf_spec = [complex_wrapper(torch.rand(*shape), torch.rand(*shape))]
        loss = criterion(ref_spec[0], inf_spec[0])

    assert loss.shape == (batch,), "Invlid loss shape with " + criterion.name


@pytest.mark.parametrize("num_spk", [1, 2, 3])
def test_irm_is_target_to_total_energy_ratio(num_spk):
    shape = (2, 10, 20)
    ref_spec = [torch.randn(*shape, dtype=torch.cfloat) for _ in range(num_spk)]
    noise_spec = torch.randn(*shape, dtype=torch.cfloat)
    # Only the first speaker is active in the first frame.
    for spec in ref_spec[1:] + [noise_spec]:
        spec[:, 0] = 0
    # A fixed magnitude, so that EPS is negligible there.
    ref_spec[0][:, 0] = 1
    mix_spec = sum(ref_spec) + noise_spec

    masks = _create_mask_label(
        mix_spec, ref_spec, noise_spec=noise_spec, mask_type="IRM"
    )

    assert len(masks) == num_spk
    for ref, mask in zip(ref_spec, masks):
        target = ref.abs().pow(2)
        residual = (mix_spec - ref).abs().pow(2)
        assert torch.allclose(mask, (target / (target + residual)).sqrt(), atol=1e-3)
        assert mask.min() >= 0 and mask.max() <= 1
    assert torch.allclose(masks[0][:, 0], torch.ones(2, 20), atol=1e-2)


@pytest.mark.parametrize("input_ch", [1, 2])
def test_tf_coh_criterion_forward(input_ch):
    criterion = FrequencyDomainAbsCoherence()
    complex_wrapper = torch.complex

    batch = 2
    shape = (batch, 10, 200) if input_ch == 1 else (batch, 10, input_ch, 200)
    inf_spec = complex_wrapper(torch.rand(*shape), torch.rand(*shape))
    ref_spec = complex_wrapper(torch.rand(*shape), torch.rand(*shape))

    loss = criterion(ref_spec, inf_spec)
    assert loss.shape == (batch,), "Invlid loss shape with " + criterion.name


@pytest.mark.parametrize("input_ch", [1, 2])
def test_tf_coh_criterion_invalid_forward(input_ch):
    criterion = FrequencyDomainAbsCoherence()
    complex_wrapper = torch.complex

    batch = 2
    shape = (batch, 10, 200) if input_ch == 1 else (batch, 10, input_ch, 200)
    inf_spec = complex_wrapper(torch.rand(*shape), torch.rand(*shape))
    ref_spec = complex_wrapper(torch.rand(*shape), torch.rand(*shape))

    with pytest.raises(ValueError):
        criterion(ref_spec.real, inf_spec)

    with pytest.raises(ValueError):
        if input_ch == 1:
            criterion(ref_spec[0], inf_spec[0])
        else:
            criterion(ref_spec[0, 0], inf_spec[0, 0])


@pytest.mark.parametrize("input_ch", [1, 2])
def test_tf_ce_criterion_forward(input_ch):
    criterion = FrequencyDomainCrossEntropy()

    batch = 2
    ncls = 200
    shape = (batch, 10, ncls) if input_ch == 1 else (batch, 10, input_ch, ncls)
    label_shape = (batch, 10) if input_ch == 1 else (batch, 10, input_ch)
    inf_spec = torch.rand(*shape)
    ref_spec = torch.randint(0, ncls, label_shape)

    loss = criterion(ref_spec, inf_spec)
    assert loss.shape == (batch,), "Invlid loss shape with " + criterion.name


@pytest.mark.parametrize("loss_type", ["dpcl", "mdc"])
def test_tf_dpcl_loss_criterion_forward(loss_type):
    criterion = FrequencyDomainDPCL(loss_type=loss_type)

    batch = 2
    inf = torch.rand(batch, 10 * 200, 40)
    ref_spec = [
        ComplexTensor(torch.rand(batch, 10, 200), torch.rand(batch, 10, 200)),
        ComplexTensor(torch.rand(batch, 10, 200), torch.rand(batch, 10, 200)),
        ComplexTensor(torch.rand(batch, 10, 200), torch.rand(batch, 10, 200)),
    ]

    ref = [abs(r) for r in ref_spec]

    loss = criterion(ref, inf)
    assert loss.shape == (batch,), "Invalid loss shape with " + criterion.name


@pytest.mark.parametrize("name", [None, "my_loss"])
@pytest.mark.parametrize(
    "criterion_class",
    [FrequencyDomainAbsCoherence, FrequencyDomainL1, FrequencyDomainMSE],
)
def test_criterion_name(criterion_class, name):
    speech = criterion_class(name=name).name
    assert name is None or speech == name
    assert criterion_class(name=name, is_noise_loss=True).name == speech + "_noise"
    assert (
        criterion_class(name=name, is_dereverb_loss=True).name == speech + "_dereverb"
    )


@pytest.mark.parametrize("num_spk", [2, 3, 4])
def test_tf_dpcl_loss_with_silent_frames(num_spk):
    """Bins that are zero for every speaker count for the last speaker only."""
    criterion = FrequencyDomainDPCL(loss_type="dpcl")
    inf = torch.rand(2, 10 * 20, 8)
    ref = [torch.rand(2, 10, 20) for _ in range(num_spk)]
    for r in ref:
        r[1, 6:] = 0

    dominant = torch.stack(ref).argmax(0)
    dominant[1, 6:] = num_spk - 1
    target = torch.nn.functional.one_hot(dominant, num_spk).view(2, -1, num_spk).float()
    affinity_error = inf @ inf.transpose(1, 2) - target @ target.transpose(1, 2)
    expected = affinity_error.pow(2).sum(dim=(1, 2))

    torch.testing.assert_close(criterion(ref, inf), expected, rtol=1e-3, atol=1e-3)
