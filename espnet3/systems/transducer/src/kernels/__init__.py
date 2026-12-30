"""Triton GPU kernels of the transducer losses.

Importing a kernel module needs ``triton``. The kernels run on CUDA, or on CPU
through Triton's interpreter (``TRITON_INTERPRET=1``), which is only for tests.

====================  =====================================================
Module                What it computes, and why a kernel
====================  =====================================================
``lattice``           RNN-T forward-backward; one program per utterance, a
                      row of the lattice in registers.
``tdt``               The same for TDT, with emissions that skip frames.
``logits``            Blank and target log-probabilities of joint outputs,
                      without storing their softmax.
``simple``            Normalizer of a simple joiner, without building the
                      (B, T, U + 1, V) sum of its two factors.
====================  =====================================================

.. note::

    These kernels are optimized code written by Claude. They are
    sanity-checked by unit tests
    (``test/espnet3/systems/transducer/test_kernels.py``), which compare their
    values and gradients with PyTorch reference code on small random inputs.
    This is not a proof of correctness, and the tests of the kernels are
    skipped without a GPU or ``TRITON_INTERPRET=1``, so CPU CI does not run
    them. Run them on a GPU after changing a kernel or upgrading ``triton``.
"""

import contextlib
import importlib.util
import os

import torch

# Log-probability of an impossible transition. Finite, so that no infinity or
# NaN arises inside the recursions.
LOG_ZERO = -1e30


def are_kernels_available(device: torch.device) -> bool:
    """Tell whether the kernels can run on tensors of ``device``.

    Args:
        device: Device of the tensors.

    Returns:
        True with ``triton`` installed and a CUDA device, or with
        ``TRITON_INTERPRET=1`` and a CPU device.

    """
    if importlib.util.find_spec("triton") is None:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return device.type == "cpu"
    return device.type == "cuda"


def require_kernels(device: torch.device) -> None:
    """Refuse to compute a transducer loss where the kernels cannot run.

    Args:
        device: Device of the tensors.

    Raises:
        RuntimeError: If :func:`are_kernels_available` is False.

    """
    if not are_kernels_available(device):
        raise RuntimeError(
            f"Triton kernels cannot run on {device}. The transducer losses need "
            "a CUDA GPU and a torch build that includes triton."
        )


def use_device(device: torch.device):
    """Make ``device`` current while a kernel is launched.

    Triton launches on the current GPU, which need not be the one that holds the
    tensors.

    Args:
        device: Device of the tensors.

    Returns:
        A context manager.

    """
    if device.type == "cuda":
        return torch.cuda.device(device)
    return contextlib.nullcontext()
