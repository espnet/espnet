"""RNN-T losses computed by external libraries."""

import torch

from espnet3.systems.transducer.src.losses.base import LossInput, TransducerLoss


class TorchaudioRNNTLoss(TransducerLoss):
    """``torchaudio.functional.rnnt_loss``.

    Args:
        clamp: Gradient clamp of torchaudio; negative disables it.
        weight: Factor of this loss in the training objective.

    """

    def __init__(self, clamp: float = -1.0, weight: float = 1.0):
        """Import the function."""
        super().__init__(weight)
        from torchaudio.functional import rnnt_loss

        self.function = rnnt_loss
        self.clamp = clamp

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Return the batch mean of the loss."""
        with torch.amp.autocast("cuda", enabled=False):
            return self.function(
                inputs.joint()[..., : inputs.vocab_size].float(),
                inputs.targets.int(),
                inputs.encoder_out_lens.int(),
                inputs.target_lens.int(),
                blank=0,
                clamp=self.clamp,
                reduction="mean",
            )


class WarpRNNTLoss(TransducerLoss):
    """RNN-T loss of warp-transducer, the one ESPnet2 uses, with FastEmit.

    Args:
        fastemit_lambda: Weight of the FastEmit latency penalty.
        weight: Factor of this loss in the training objective.

    Raises:
        ImportError: If ``warprnnt_pytorch`` is not installed.

    """

    def __init__(self, fastemit_lambda: float = 0.0, weight: float = 1.0):
        """Create the criterion."""
        super().__init__(weight)
        try:
            from warprnnt_pytorch import RNNTLoss
        except ImportError as e:
            raise ImportError(
                "WarpRNNTLoss needs warprnnt_pytorch; install it with "
                "tools/installers/install_warp-transducer.sh"
            ) from e
        self.criterion = RNNTLoss(reduction="mean", fastemit_lambda=fastemit_lambda)

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Return the batch mean of the loss."""
        with torch.amp.autocast("cuda", enabled=False):
            return self.criterion(
                inputs.joint()[..., : inputs.vocab_size].float(),
                inputs.targets.int(),
                inputs.encoder_out_lens.int(),
                inputs.target_lens.int(),
            )
