# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Standalone WaveRVQ generator training and token round-trip checks."""

import io
import unittest

import torch
from torch.nn import functional as F

from espnet2.gan_codec.wavervq.soundstream_generator import WaveRVQSoundStreamGenerator


def generator_args():
    return dict(
        sample_rate=120,
        hidden_dim=4,
        encdec_n_filters=2,
        encdec_ratios=[2, 2],
        encdec_lstm=0,
        encdec_norm="none",
        encdec_pad_mode="constant",
        encdec_kernel_size=3,
        encdec_last_kernel_size=3,
        encdec_residual_kernel_size=3,
        quantizer_codebook_dim=2,
        quantizer_n_q=3,
        quantizer_n_iter=3,
        quantizer_bins=8,
        quantizer_kmeans_init=False,
        quantizer_target_bandwidth=[-1],
    )


class TestWaveRVQGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def make_generator(self, shared):
        torch.manual_seed(17)
        return WaveRVQSoundStreamGenerator(**generator_args(), param_share=shared)

    @torch.no_grad()
    def test_saved_tokens_round_trip_for_each_bandwidth_and_iteration(self):
        for shared in (False, True):
            model = self.make_generator(shared).eval()
            audio = torch.randn(1, 1, 33)
            for iterations in (1, 2, 3):
                for bandwidth, quantizers in ((-1, 3), (0.2, 2)):
                    with self.subTest(
                        shared=shared, iterations=iterations, bandwidth=bandwidth
                    ):
                        codes = model.encode(
                            audio, target_bw=bandwidth, target_iter=iterations
                        )
                        self.assertEqual(
                            tuple(codes.shape), (iterations * quantizers, 1, 9)
                        )
                        stream = io.BytesIO()
                        torch.save(codes, stream)
                        stream.seek(0)
                        saved = torch.load(stream, weights_only=True)
                        decoded = model.decode(saved, target_iter=iterations)
                        rebuilt = model.reconstruct(
                            audio, target_bw=bandwidth, target_iter=iterations
                        )
                        self.assertEqual(tuple(rebuilt.shape), tuple(audio.shape))
                        torch.testing.assert_close(decoded[..., :33], rebuilt)

    @torch.no_grad()
    def test_defaults_are_not_changed_by_partial_inference(self):
        model = self.make_generator(True).eval()
        audio = torch.randn(1, 1, 33)
        expected = model.reconstruct(audio)
        model.reconstruct(audio, target_bw=0.2, target_iter=1)
        torch.testing.assert_close(model.reconstruct(audio), expected)
        self.assertEqual(model.n_iter, 3)
        self.assertEqual(model.target_bandwidths, [-1])

    @torch.no_grad()
    def test_reconstruction_matches_training_generator_at_full_bandwidth(self):
        for shared in (False, True):
            model = self.make_generator(shared).eval()
            audio = torch.randn(1, 1, 33)
            expected = model(F.pad(audio, (0, 3)))[0]
            torch.testing.assert_close(model.reconstruct(audio), expected[..., :33])

    def test_training_backward_with_shared_and_separate_networks(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                model = self.make_generator(shared).train()
                result = model(torch.randn(2, 1, 32))
                self.assertEqual(len(result), 4)
                self.assertIsNone(result[3])
                loss = result[0].square().mean() + result[1] + result[2]
                loss.backward()
                for quantizer in model.quantizer:
                    gradient = quantizer.vq.layers[0].project_out.weight.grad
                    self.assertIsNotNone(gradient)
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(gradient.abs().sum().item(), 0)

    def test_invalid_options_and_token_layout_are_rejected(self):
        model = self.make_generator(True).eval()
        audio = torch.randn(1, 1, 33)
        for count in (0, 4, 1.5, True):
            with self.subTest(iterations=count), self.assertRaises(ValueError):
                model.encode(audio, target_iter=count)
        for bandwidth in (0, -2, float("nan"), True):
            with self.subTest(bandwidth=bandwidth), self.assertRaises(ValueError):
                model.encode(audio, target_bw=bandwidth)
        with self.assertRaises(ValueError):
            model.decode(torch.zeros(4, 1, 9, dtype=torch.long))
        with self.assertRaises(ValueError):
            model.decode(torch.zeros(3, 1, 9))
