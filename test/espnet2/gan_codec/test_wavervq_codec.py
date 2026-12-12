# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""WaveRVQ model training, cache, and checkpoint compatibility."""

import copy
import io
import unittest
from unittest.mock import patch

import torch
from torch import nn

from espnet2.gan_codec.espnet_model import ESPnetGANCodecModel
from espnet2.gan_codec.wavervq.wavervq_soundstream import WaveRVQSoundStream
from espnet2.tasks.gan_codec import codec_choices
from test.espnet2.gan_codec.test_wavervq_generator import generator_args


class RecordingDiscriminator(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.conv = nn.Conv1d(1, 2, 3, padding=1)
        self.inputs = []

    def forward(self, audio):
        self.inputs.append(audio.detach().clone())
        features = self.conv(audio)
        return [[features, features.mean(dim=-1, keepdim=True)]]


def make_codec(shared=True, cache=False):
    params = generator_args()
    params.pop("sample_rate")
    params["param_share"] = shared
    with patch(
        "espnet2.gan_codec.wavervq.wavervq_soundstream.SoundStreamDiscriminator",
        RecordingDiscriminator,
    ):
        return WaveRVQSoundStream(
            sampling_rate=120,
            generator_params=params,
            cache_generator_outputs=cache,
            use_mel_loss=False,
        )


class TestWaveRVQCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_training_and_cache_in_both_optimizer_orders(self):
        for shared in (False, True):
            for cache in (False, True):
                for order in ((True, False), (False, True)):
                    with self.subTest(shared=shared, cache=cache, order=order):
                        torch.manual_seed(7)
                        codec = make_codec(shared, cache).train()
                        audio = torch.randn(2, 32)
                        for turn, generator in enumerate(order):
                            codec.zero_grad(set_to_none=True)
                            codec.discriminator.inputs.clear()
                            result = codec(audio, forward_generator=generator)
                            self.assertEqual(result["optim_idx"], 0 if generator else 1)
                            torch.testing.assert_close(
                                codec.discriminator.inputs[1], audio.unsqueeze(1)
                            )
                            self.assertTrue(torch.isfinite(result["loss"]))
                            result["loss"].backward()
                            active = (
                                codec.generator if generator else codec.discriminator
                            )
                            gradients = [
                                p.grad
                                for p in active.parameters()
                                if p.grad is not None
                            ]
                            self.assertTrue(gradients)
                            self.assertTrue(
                                all(torch.isfinite(g).all() for g in gradients)
                            )
                            if cache and turn == 0:
                                self.assertEqual(len(codec._cache), 4)
                            else:
                                self.assertIsNone(codec._cache)

    @torch.no_grad()
    def test_checkpoint_round_trip_and_model_wrappers(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                model = ESPnetGANCodecModel(make_codec(shared)).eval()
                stream = io.BytesIO()
                torch.save(model.state_dict(), stream)
                stream.seek(0)
                restored = ESPnetGANCodecModel(make_codec(shared)).eval()
                restored.load_state_dict(
                    torch.load(stream, weights_only=True), strict=True
                )
                audio = torch.randn(33)
                codes = restored.encode(audio, target_iter=2)
                decoded = restored.decode(codes, target_iter=2)
                rebuilt = restored.reconstruct(audio, target_iter=2)
                self.assertEqual(tuple(codes.shape), (6, 1, 9))
                self.assertEqual(tuple(rebuilt.shape), (1, 1, 33))
                torch.testing.assert_close(decoded[..., :33], rebuilt)
                torch.testing.assert_close(
                    model.reconstruct(audio, target_iter=2), rebuilt
                )
                self.assertEqual(model.meta_info()["num_streams"], 9)

    def test_dual_decoder_is_rejected_and_defaults_are_not_mutated(self):
        with self.assertRaisesRegex(ValueError, "dual_decoder"):
            WaveRVQSoundStream(use_dual_decoder=True)
        params = generator_args()
        params.pop("sample_rate")
        before = copy.deepcopy(params)
        with patch(
            "espnet2.gan_codec.wavervq.wavervq_soundstream.SoundStreamDiscriminator",
            RecordingDiscriminator,
        ):
            WaveRVQSoundStream(
                sampling_rate=120, generator_params=params, use_mel_loss=False
            )
        self.assertEqual(params, before)

    def test_task_registration(self):
        self.assertIs(
            codec_choices.get_class("wavervq_soundstream"), WaveRVQSoundStream
        )
