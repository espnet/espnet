import pytest
import torch

from espnet2.asr.specaug.specaug import SpecAug


@pytest.mark.parametrize("apply_time_warp", [False, True])
@pytest.mark.parametrize("apply_freq_mask", [False, True])
@pytest.mark.parametrize("apply_time_mask", [False, True])
@pytest.mark.parametrize("time_mask_width_range", [None, 100, (0, 100)])
@pytest.mark.parametrize("time_mask_width_ratio_range", [None, 0.1, (0.0, 0.1)])
def test_SpecAuc(
    apply_time_warp,
    apply_freq_mask,
    apply_time_mask,
    time_mask_width_range,
    time_mask_width_ratio_range,
):
    if (
        (not apply_time_warp and not apply_time_mask and not apply_freq_mask)
        or (
            apply_time_mask
            and time_mask_width_range is None
            and time_mask_width_ratio_range is None
        )
        or (
            apply_time_mask
            and time_mask_width_range is not None
            and time_mask_width_ratio_range is not None
        )
    ):
        with pytest.raises(ValueError):
            specaug = SpecAug(
                apply_time_warp=apply_time_warp,
                apply_freq_mask=apply_freq_mask,
                apply_time_mask=apply_time_mask,
                time_mask_width_range=time_mask_width_range,
                time_mask_width_ratio_range=time_mask_width_ratio_range,
            )
    else:
        specaug = SpecAug(
            apply_time_warp=apply_time_warp,
            apply_freq_mask=apply_freq_mask,
            apply_time_mask=apply_time_mask,
            time_mask_width_range=time_mask_width_range,
            time_mask_width_ratio_range=time_mask_width_ratio_range,
        )
        x = torch.randn(2, 1000, 80)
        specaug(x)


@pytest.mark.parametrize("apply_time_warp", [False, True])
@pytest.mark.parametrize("apply_freq_mask", [False, True])
@pytest.mark.parametrize("apply_time_mask", [False, True])
@pytest.mark.parametrize("time_mask_width_range", [None, 100, (0, 100)])
@pytest.mark.parametrize("time_mask_width_ratio_range", [None, 0.1, (0.0, 0.1)])
def test_SpecAuc_repr(
    apply_time_warp,
    apply_freq_mask,
    apply_time_mask,
    time_mask_width_range,
    time_mask_width_ratio_range,
):
    if (
        (not apply_time_warp and not apply_time_mask and not apply_freq_mask)
        or (
            apply_time_mask
            and time_mask_width_range is None
            and time_mask_width_ratio_range is None
        )
        or (
            apply_time_mask
            and time_mask_width_range is not None
            and time_mask_width_ratio_range is not None
        )
    ):
        return
    specaug = SpecAug(
        apply_time_warp=apply_time_warp,
        apply_freq_mask=apply_freq_mask,
        apply_time_mask=apply_time_mask,
        time_mask_width_range=time_mask_width_range,
        time_mask_width_ratio_range=time_mask_width_ratio_range,
    )
    print(specaug)


@pytest.mark.parametrize("x_lens", [None, torch.tensor([100, 60])])
@pytest.mark.parametrize("apply_time_warp", [False, True])
def test_SpecAug_multi_channel_time_mask_width(apply_time_warp, x_lens):
    """The time mask width is a ratio of the time axis, not of the channels."""
    specaug = SpecAug(
        apply_time_warp=apply_time_warp,
        time_warp_window=5,
        apply_freq_mask=False,
        time_mask_width_ratio_range=(0.2, 0.5),
        num_time_mask=1,
    )
    # Bias keeps the values away from zero, so only masked frames are zero
    x = torch.rand(1, 3, 100, 8) + 10
    x = x.repeat(2, 1, 1, 1)
    y, _ = specaug(x, x_lens)
    assert y.shape == (2, 3, 100, 8)
    # The first utterance has no padding
    masked = (y[0] == 0).all(dim=-1).sum(dim=-1)
    assert (masked >= 20).all()
    assert (masked < 50).all()
