import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.compliance.kaldi as ta_kaldi
from einops import rearrange, repeat

# OpenBEATs 7M-sound corpus stats. Encoder/tokenizer must match;
# recipes overlay corpus values via beats.sh stage 4.
# See Appendix A of arXiv:2212.09058 for original BEATs' stats.
DEFAULT_FBANK_MEAN = 15.29130
DEFAULT_FBANK_STD = 5.90532


def make_pad_mask(lengths: torch.Tensor, maxlen: int = None) -> torch.Tensor:
    """Linear-memory pad mask. (B, maxlen) bool, True at padded positions.

    Replaces espnet2.legacy ...nets_utils.make_pad_mask, whose default ONNX
    traceable path materialises an O(maxlen^2) helper that OOMs on long
    raw-waveform lengths (10 s @ 16 kHz → ~25 GB).
    """
    if maxlen is None:
        maxlen = int(lengths.max())
    seq_range = torch.arange(maxlen, device=lengths.device).unsqueeze(0)
    return seq_range >= lengths.unsqueeze(1)


def l2norm(t):
    return F.normalize(t, p=2, dim=-1)


def ema_inplace(moving_avg, new, decay):
    moving_avg.data.mul_(decay).add_(new, alpha=(1 - decay))


def norm_ema_inplace(moving_avg, new, decay):
    moving_avg.data.mul_(decay).add_(new, alpha=(1 - decay))
    moving_avg.data.copy_(l2norm(moving_avg.data))


def sample_vectors(samples, num):
    num_samples, device = samples.shape[0], samples.device

    if num_samples >= num:
        indices = torch.randperm(num_samples, device=device)[:num]
    else:
        indices = torch.randint(0, num_samples, (num,), device=device)

    return samples[indices]


def kmeans(samples, num_clusters, num_iters=10, use_cosine_sim=False):
    dim, dtype = samples.shape[-1], samples.dtype
    logging.info(
        f"Running K-means with {num_clusters} clusters, "
        f"{num_iters} iterations, cosine similarity: {use_cosine_sim}"
    )

    means = sample_vectors(samples, num_clusters)
    logging.info("Init means!")

    for _ in range(num_iters):
        logging.info(f"Running iteration {_ + 1}...")
        if use_cosine_sim:
            # Assumes samples are normalized
            dists = samples @ means.t()
        else:
            diffs = rearrange(samples, "n d -> n () d") - rearrange(
                means, "c d -> () c d"
            )
            dists = -(diffs**2).sum(dim=-1)

        buckets = dists.max(dim=-1).indices
        bins = torch.bincount(buckets, minlength=num_clusters)
        zero_mask = bins == 0
        bins_min_clamped = bins.masked_fill(zero_mask, 1)

        new_means = buckets.new_zeros(num_clusters, dim, dtype=dtype)
        new_means.scatter_add_(0, repeat(buckets, "n -> n d", d=dim), samples)
        new_means = new_means / bins_min_clamped[..., None]

        if use_cosine_sim:
            new_means = l2norm(new_means)

        means = torch.where(zero_mask[..., None], means, new_means)

    return means, bins


def compute_kaldi_fbank(waveforms: torch.Tensor) -> torch.Tensor:
    """Compute BEATs' Kaldi log-mel fbank for a whole batch at once.

    Matches ``torchaudio.compliance.kaldi.fbank(w, num_mel_bins=128,
    sample_frequency=16000, frame_length=25, frame_shift=10)`` applied to each
    row (Kaldi defaults otherwise: povey window, pre-emphasis 0.97, DC offset
    removal, snip_edges, 512-point power spectrum, 20 Hz to Nyquist), but runs
    the frames of all rows in one pass. The per-row call launches thousands of
    small kernels and copies the mel bank to the device for every row, which
    made it a third of a BEATs training step.

    Args:
        waveforms: ``(batch, num_samples)`` waveforms, already scaled to the
            int16 range.

    Returns:
        torch.Tensor: ``(batch, num_frames, 128)`` log-mel energies.

    Raises:
        ValueError: If the waveforms are shorter than one 25 ms frame, which
            ``ta_kaldi.fbank`` rejects as well.
    """
    window_size, window_shift, padded_size = 400, 160, 512
    num_samples = waveforms.size(1)
    device, dtype = waveforms.device, waveforms.dtype
    if num_samples < window_size:
        raise ValueError(
            f"fbank needs at least {window_size} samples (one 25 ms frame at "
            f"16 kHz), got {num_samples}."
        )
    # (batch, num_frames, window_size); num_frames as Kaldi's snip_edges.
    frames = waveforms.unfold(1, window_size, window_shift)
    frames = frames - frames.mean(dim=-1, keepdim=True)
    previous = torch.cat([frames[..., :1], frames[..., :-1]], dim=-1)
    frames = frames - 0.97 * previous
    window = torch.hann_window(
        window_size, periodic=False, device=device, dtype=dtype
    ).pow(0.85)
    frames = F.pad(frames * window, (0, padded_size - window_size))
    spectrum = torch.fft.rfft(frames).abs().pow(2.0)
    mel_banks, _ = ta_kaldi.get_mel_banks(
        128, padded_size, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0
    )
    mel_banks = F.pad(mel_banks, (0, 1)).to(device=device, dtype=dtype)
    mel_energies = torch.matmul(spectrum, mel_banks.T)
    epsilon = torch.tensor(torch.finfo(torch.float).eps, device=device, dtype=dtype)
    return torch.max(mel_energies, epsilon).log()


@torch.no_grad()
def beats_frontend(
    source: torch.Tensor,
    fbank_mean: float,
    fbank_std: float,
) -> torch.Tensor:
    """Preprocess raw audio."""
    fbank = compute_kaldi_fbank(source * 2**15)  # float32 to int16 range
    fbank = (fbank - fbank_mean) / (2 * fbank_std)
    return fbank


@torch.no_grad()
def forward_padding_mask_conv(
    padding_mask: torch.Tensor,
    n_dim: int,
    conv_module: nn.Module,
):
    """Forward padding mask.

    To be applied after features are passed through conv module
    or after converting to spectrogram, for consistency.
    padding_mask: BT
    n_dim: number of dimensions before the transformation was applied to features.
        When applying after fbank computation set this to a non-positive value.
    conv_module: conv module applied to features,
        the channel dimension must be 1.
    """
    assert padding_mask.dim() == 2
    if n_dim >= 1:
        padding_mask = padding_mask.unsqueeze(-1).repeat(1, 1, n_dim)  # btn
    padding_mask = padding_mask.unsqueeze(1)  # b1tn or b1t, depending on n_dim
    dtype_ = next(conv_module.parameters()).dtype
    padding_mask = conv_module(padding_mask.to(dtype_))
    padding_mask = padding_mask != 0
    padding_mask = (
        padding_mask.view(padding_mask.shape[0], padding_mask.shape[1], -1)
        .squeeze(-2)
        .contiguous()
    )
    return padding_mask


def freeze_conv_module(conv_module: nn.Module):
    # Fix patch embedding for padding
    conv_module.weight.data.fill_(1)
    conv_module.weight.requires_grad = False
    if conv_module.bias is not None:
        conv_module.bias.data.fill_(0)
        conv_module.bias.requires_grad = False
