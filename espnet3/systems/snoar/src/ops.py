"""Signal operations shared by DNF, MixIT and SNOAR training.

Ported from the SNOAR reference implementation (bDNF, branch
``fix/resumable-legs-and-fixed-mixtures`` at 2b1e186):
``bdnf/losses/sisdr.py``, ``bdnf/probes/projection.py``,
``bdnf/bootstrap/remix.py``, ``bdnf/models/consistency.py`` and the remix-level
helpers of ``run_whamr_compare.py``. All functions act on the last axis, which
is time, and keep the reference's conventions:

* SI-SDR with ``eps = 1e-8`` and no mean removal.
* The DNF projection (eq. 14 of arXiv:2606.02327) uses one coefficient per
  utterance, guarded by ``tau = tau_rel * mean_batch(||n_hat||^2)``.
* ``align_scale`` pins the free SI-SDR gain of a pseudo-label to the gain of
  the observation it was estimated from.
"""

from __future__ import annotations

import math

import torch

EPS = 1e-8


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sum(a * b, dim=-1, keepdim=True)


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def compute_si_sdr(
    est: torch.Tensor, ref: torch.Tensor, eps: float = EPS
) -> torch.Tensor:
    """Return the scale-invariant SDR in dB, one value per row.

    Args:
        est: Estimate, shape ``(..., T)``.
        ref: Reference, shape ``(..., T)``.
        eps: Numerical floor.

    Returns:
        Tensor of shape ``(...)``.

    Examples:
        >>> x = torch.randn(2, 100)
        >>> bool((compute_si_sdr(x, x) > 60).all())
        True
    """
    alpha = _dot(est, ref) / (_dot(ref, ref) + eps)
    proj = alpha * ref
    err = est - proj
    ratio = _dot(proj, proj) / (_dot(err, err) + eps)
    return 10.0 * torch.log10(ratio.squeeze(-1) + eps)


def compute_sisdr_loss(
    est: torch.Tensor, ref: torch.Tensor, scale_w: float = 0.0
) -> torch.Tensor:
    """Return the batch mean of negative SI-SDR plus an optional scale anchor.

    ``scale_w > 0`` adds ``scale_w * (alpha - 1)^2`` with
    ``alpha = <est, ref> / ||ref||^2``. The reference trains every arm with
    ``scale_w = 0``, i.e. plain negative SI-SDR.

    Args:
        est: Estimate, shape ``(..., T)``.
        ref: Reference, shape ``(..., T)``.
        scale_w: Weight of the scale anchor; ``0`` disables it.

    Returns:
        Scalar loss tensor.

    Examples:
        >>> x = torch.randn(2, 100)
        >>> bool(compute_sisdr_loss(x, x) < -60)
        True
    """
    loss = -compute_si_sdr(est, ref)
    if scale_w > 0.0:
        alpha = _dot(est, ref) / (_dot(ref, ref) + EPS)
        loss = loss + scale_w * ((alpha - 1.0) ** 2).squeeze(-1)
    return loss.mean()


def compute_mixit_loss(
    o0: torch.Tensor,
    o1: torch.Tensor,
    o2: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
) -> torch.Tensor:
    """Return the constrained MixIT speech-enhancement loss.

    Wisdom et al. 2020 (arXiv:2006.12701), enhancement setup: the model sees
    ``m1 + m2`` (``m1`` noisy speech, ``m2`` noise only) and emits one speech
    slot ``o0`` and two noise slots. ``m1`` is rebuilt from ``o0`` plus one
    noise slot and ``m2`` from the other, so speech is never assigned to the
    noise-only mixture. The best of the two assignments is taken per example.

    Args:
        o0: Speech slot, shape ``(B, T)``.
        o1: First noise slot, shape ``(B, T)``.
        o2: Second noise slot, shape ``(B, T)``.
        m1: Noisy-speech mixture, shape ``(B, T)``.
        m2: Noise-only mixture, shape ``(B, T)``.

    Returns:
        Scalar loss tensor (batch mean of the negative summed SI-SDR).

    Examples:
        >>> s, n1, n2 = torch.randn(3, 2, 100)
        >>> bool(compute_mixit_loss(s, n1, n2, s + n1, n2) < -100)
        True
    """
    score_a = compute_si_sdr(o0 + o1, m1) + compute_si_sdr(o2, m2)
    score_b = compute_si_sdr(o0 + o2, m1) + compute_si_sdr(o1, m2)
    return (-torch.maximum(score_a, score_b)).mean()


# --------------------------------------------------------------------------- #
# DNF projection and pseudo-label operators
# --------------------------------------------------------------------------- #
def project(
    s_hat: torch.Tensor, n_hat: torch.Tensor, tau_rel: float = 1e-3
) -> torch.Tensor:
    """Return the DNF projection ``s_hat - c * n_hat``.

    ``c = <n_hat, s_hat> / (||n_hat||^2 + tau)`` with
    ``tau = tau_rel * mean_batch(||n_hat||^2)``, i.e. one global coefficient
    per utterance. The coefficient is invariant to a rescaling of ``n_hat``,
    so the free SI-SDR gain of the noise head does not matter.

    Args:
        s_hat: Noisy speech estimate, shape ``(B, T)``.
        n_hat: Noise estimate, shape ``(B, T)``.
        tau_rel: Guard ``tau`` relative to the batch-mean noise energy.

    Returns:
        Projected speech, shape ``(B, T)``.

    Examples:
        >>> s, n = torch.randn(2, 1, 100)
        >>> out = project(s + 0.5 * n, n, tau_rel=0.0)
        >>> bool(torch.allclose(project(out, n, tau_rel=0.0), out, atol=1e-5))
        True
    """
    n_energy = _dot(n_hat, n_hat)
    tau = tau_rel * n_energy.mean().detach()
    c = _dot(n_hat, s_hat) / (n_energy + tau + EPS)
    return s_hat - c * n_hat


def decontaminate(n_hat: torch.Tensor, s_ref: torch.Tensor) -> torch.Tensor:
    """Remove from ``n_hat`` its component along ``s_ref``.

    Args:
        n_hat: Noise estimate, shape ``(..., T)``.
        s_ref: Speech estimate to remove, shape ``(..., T)``.

    Returns:
        ``n_hat`` orthogonal to ``s_ref``, shape ``(..., T)``.

    Examples:
        >>> n, s = torch.randn(2, 1, 100)
        >>> out = decontaminate(n + 2.0 * s, s)
        >>> bool((out * s).sum().abs() < 1e-3)
        True
    """
    coef = _dot(n_hat, s_ref) / (_dot(s_ref, s_ref) + EPS)
    return n_hat - coef * s_ref


def align_scale(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Scale ``x`` by ``<x, ref> / ||x||^2``, its least-squares gain onto ``ref``.

    The observation ``ref`` has speech gain 1 by construction, so this pins
    the free SI-SDR gain of a teacher output before it is reused as a target.

    Args:
        x: Signal to rescale, shape ``(..., T)``.
        ref: Signal whose gain ``x`` is pinned to, shape ``(..., T)``.

    Returns:
        Rescaled ``x``, shape ``(..., T)``.

    Examples:
        >>> ref = torch.randn(1, 100)
        >>> bool(torch.allclose(align_scale(3.0 * ref, ref), ref, atol=1e-5))
        True
    """
    scale = _dot(x, ref) / (_dot(x, x) + EPS)
    return scale * x


def add_observation(
    s_hat: torch.Tensor, x_obs: torch.Tensor, gamma: float
) -> torch.Tensor:
    """Return the observation-added target ``(1 - gamma) s_hat + gamma x_obs``.

    Args:
        s_hat: Speech pseudo-label, shape ``(..., T)``.
        x_obs: Observation it was estimated from, shape ``(..., T)``.
        gamma: Weight of the observation.

    Returns:
        The mixed target, shape ``(..., T)``.

    Examples:
        >>> add_observation(torch.zeros(3), torch.ones(3), 0.25)
        tensor([0.2500, 0.2500, 0.2500])
    """
    return (1.0 - gamma) * s_hat + gamma * x_obs


def normalize_gain(x: torch.Tensor, target_energy: torch.Tensor) -> torch.Tensor:
    """Scale each row of ``x`` to the energy ``target_energy``.

    Args:
        x: Signals, shape ``(..., T)``.
        target_energy: Energy per row, shape ``(..., 1)``.

    Returns:
        Rescaled ``x``, shape ``(..., T)``.

    Examples:
        >>> out = normalize_gain(torch.ones(2, 4), torch.full((2, 1), 16.0))
        >>> (out**2).sum(-1)
        tensor([16., 16.])
    """
    return x * torch.sqrt(target_energy / (_dot(x, x) + EPS))


def scale_to_snr(
    s_ref: torch.Tensor, noise: torch.Tensor, snr_db: torch.Tensor
) -> torch.Tensor:
    """Scale ``noise`` per row to the SNR ``snr_db`` (dB) against ``s_ref``.

    After scaling, ``10 log10(||s_ref||^2 / ||noise||^2) == snr_db``.

    Args:
        s_ref: Speech, shape ``(B, T)``.
        noise: Noise to rescale, shape ``(B, T)``.
        snr_db: Target SNR per row in dB, shape ``(B,)``.

    Returns:
        Rescaled noise, shape ``(B, T)``.

    Examples:
        >>> s, n = torch.randn(2, 3, 100)
        >>> out = scale_to_snr(s, n, torch.full((3,), 5.0))
        >>> snr = 10 * torch.log10((s**2).sum(-1) / (out**2).sum(-1))
        >>> bool(torch.allclose(snr, torch.full((3,), 5.0), atol=1e-4))
        True
    """
    es = _dot(s_ref, s_ref)
    en = _dot(noise, noise).clamp_min(EPS)
    return noise * torch.sqrt(es / (en * 10 ** (snr_db.unsqueeze(-1) / 10)))


def make_roll_permutation(n: int, device, min_shift: int = 1) -> torch.Tensor:
    """Return a circular-shift permutation that pairs every row with another.

    Args:
        n: Number of rows (batch size).
        device: Torch device of the returned indices.
        min_shift: Shift of the roll; values below 1 are raised to 1.

    Returns:
        Long tensor of shape ``(n,)`` with ``(i + shift) % n`` at row ``i``.

    Examples:
        >>> make_roll_permutation(4, "cpu")
        tensor([1, 2, 3, 0])
    """
    shift = max(1, min_shift)
    return (torch.arange(n, device=device) + shift) % n


def anneal_gamma(gen: int, n_gen: int, gamma: float, gamma_end: float) -> float:
    """Return the observation-adding weight for generation ``gen`` (1-based).

    Cosine anneal from ``gamma`` at generation 1 to ``gamma_end`` at
    generation ``n_gen``; generations after ``n_gen`` stay at ``gamma_end``.

    Args:
        gen: Current generation, 1-based.
        n_gen: Generation at which ``gamma_end`` is reached.
        gamma: Weight at generation 1.
        gamma_end: Weight from generation ``n_gen`` on.

    Returns:
        The weight for generation ``gen``.

    Examples:
        >>> anneal_gamma(1, 3, 0.5, 0.1), anneal_gamma(3, 3, 0.5, 0.1)
        (0.5, 0.1)
    """
    gen = min(max(gen, 1), max(n_gen, 1))
    cos = 0.5 * (1.0 + math.cos(math.pi * (gen - 1) / max(1, n_gen - 1)))
    return float(gamma_end + (gamma - gamma_end) * cos)


# --------------------------------------------------------------------------- #
# Mixture consistency (Wisdom et al. 2019, arXiv:1811.08521)
# --------------------------------------------------------------------------- #
def apply_mixture_consistency(
    sources: torch.Tensor,
    mixture: torch.Tensor,
    mode: str = "energy",
    n_fft: int = 512,
    hop: int = 128,
) -> torch.Tensor:
    """Project ``sources`` (B, J, T) so that they sum to ``mixture`` (B, T).

    ``uniform`` splits the residual equally (eq. 4). ``energy`` splits it per
    time-frequency bin by source power (eq. 5), which needs an STFT round
    trip. ``global`` uses one power weight per source and utterance.
    ``none`` returns ``sources`` unchanged.

    Args:
        sources: Source estimates, shape ``(B, J, T)``.
        mixture: Mixture, shape ``(B, T)``.
        mode: ``none``, ``uniform``, ``global`` or ``energy``.
        n_fft: STFT size of the ``energy`` mode.
        hop: STFT hop of the ``energy`` mode.

    Returns:
        Projected sources, shape ``(B, J, T)``.

    Raises:
        ValueError: For an unknown ``mode``.

    Examples:
        >>> src, mix = torch.randn(2, 3, 100), torch.randn(2, 100)
        >>> out = apply_mixture_consistency(src, mix, mode="uniform")
        >>> bool(torch.allclose(out.sum(dim=1), mix, atol=1e-5))
        True
    """
    if mode == "none":
        return sources
    B, J, T = sources.shape
    if mode == "uniform":
        resid = mixture - sources.sum(dim=1)
        return sources + resid.unsqueeze(1) / J
    if mode == "global":
        resid = mixture - sources.sum(dim=1)
        e = (sources**2).sum(dim=-1, keepdim=True)
        w = e / (e.sum(dim=1, keepdim=True) + EPS)
        return sources + w * resid.unsqueeze(1)
    if mode != "energy":
        raise ValueError(f"unknown mixture-consistency mode {mode!r}")
    win = torch.hann_window(n_fft, device=sources.device, dtype=torch.float32)
    S = torch.stft(
        sources.reshape(B * J, T).float(), n_fft, hop, window=win, return_complex=True
    )
    S = S.reshape(B, J, *S.shape[-2:])
    Y = torch.stft(mixture.float(), n_fft, hop, window=win, return_complex=True)
    resid = Y - S.sum(dim=1)
    p = S.abs() ** 2
    w = p / (p.sum(dim=1, keepdim=True) + EPS)
    Sc = S + w * resid.unsqueeze(1)
    out = torch.istft(
        Sc.reshape(B * J, *Sc.shape[-2:]), n_fft, hop, window=win, length=T
    )
    return out.reshape(B, J, T).to(sources.dtype)
