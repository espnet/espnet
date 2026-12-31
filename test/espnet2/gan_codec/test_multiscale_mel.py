# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Per-scale mel configuration and scalar backward compatibility."""

import unittest

import torch

from espnet2.gan_codec.shared.loss.freq_loss import MultiScaleMelSpectrogramLoss


class TestMultiScaleMel(unittest.TestCase):
    def make_loss(self, bins):
        return MultiScaleMelSpectrogramLoss(
            fs=120, range_start=3, range_end=5, n_mels=bins
        )

    def test_scalar_and_repeated_list_agree(self):
        audio = torch.randn(1, 1, 32, requires_grad=True)
        reference = torch.randn_like(audio)
        scalar = self.make_loss(3)(audio, reference)
        listed = self.make_loss([3, 3])(audio, reference)
        torch.testing.assert_close(scalar, listed)
        scalar.backward()
        self.assertTrue(torch.isfinite(audio.grad).all())

    def test_distinct_bins_and_invalid_count(self):
        loss = self.make_loss([3, 4])
        bins = [item.wav_to_mel.logmel.melmat.shape[-1] for item in loss.mel_loss]
        self.assertEqual(bins, [3, 4])
        with self.assertRaisesRegex(ValueError, "one value per"):
            self.make_loss([3])
