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
from espnet2.gan_codec.shared.loss.loss_balancer import Balancer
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


def make_codec(shared=True, cache=False, **kwargs):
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
            **kwargs,
        )


class TestWaveRVQCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_model_forward_with_non_frame_aligned_audio(self):
        torch.manual_seed(7)
        codec = make_codec()
        model = ESPnetGANCodecModel(codec).train()
        audio = torch.randn(2, 33)

        for generator_turn in (True, False):
            with self.subTest(generator_turn=generator_turn):
                model.zero_grad(set_to_none=True)
                codec.discriminator.inputs.clear()
                result = model(audio, forward_generator=generator_turn)
                generated, reference = codec.discriminator.inputs
                self.assertEqual(generated.shape, (2, 1, 33))
                torch.testing.assert_close(reference, audio.unsqueeze(1))
                self.assertTrue(torch.isfinite(result["loss"]))
                result["loss"].backward()
                active = codec.generator if generator_turn else codec.discriminator
                gradients = [
                    param.grad
                    for param in active.parameters()
                    if param.grad is not None
                ]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))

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
                                self.assertIsNotNone(codec._cache)
                            else:
                                self.assertIsNone(codec._cache)

    def test_loss_balancer_handles_zero_gradient_norm(self):
        balancer = make_codec(use_loss_balancer=True).loss_balancer
        audio = torch.zeros(2, 1, 4, requires_grad=True)
        losses = {
            "stationary": audio.square().mean() + 1.0,
            "active": (audio - 1.0).square().mean(),
        }
        balanced, stats = balancer(losses, audio)
        self.assertEqual(stats["stationary_norm"], 0.0)
        self.assertEqual(balancer.averager.cache["stationary"].item(), 0.0)
        torch.testing.assert_close(balanced["stationary"], losses["stationary"])

        reference, _ = Balancer(ema_decay=0.99)({"active": losses["active"]}, audio)
        torch.testing.assert_close(balanced["active"], reference["active"])
        (expected_grad,) = torch.autograd.grad(
            reference["active"], audio, retain_graph=True
        )
        loss = sum(balanced.values())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        torch.testing.assert_close(audio.grad, expected_grad)

    def test_loss_balancer_skips_zero_weight_losses(self):
        names = ("reconstruct", "adv", "feat_match", "mel")
        cases = [(), *((name,) for name in names), names]
        params = generator_args()
        sample_rate = params.pop("sample_rate")
        for disabled in cases:
            with self.subTest(disabled=disabled):
                torch.manual_seed(7)
                weights = {
                    f"lambda_{name}": float(name not in disabled) for name in names
                }
                with (
                    patch(
                        "espnet2.gan_codec.wavervq.wavervq_soundstream.SoundStreamDiscriminator",
                        RecordingDiscriminator,
                    ),
                    patch(
                        "espnet2.gan_codec.wavervq.wavervq_soundstream.MultiScaleMelSpectrogramLoss",
                        return_value=nn.L1Loss(),
                    ),
                ):
                    codec = WaveRVQSoundStream(
                        sampling_rate=sample_rate,
                        generator_params=params,
                        use_loss_balancer=True,
                        **weights,
                    ).train()
                result = codec(torch.randn(2, 32), forward_generator=True)
                stats = result["stats"]
                for name in names:
                    self.assertEqual(f"{name}_norm" in stats, name not in disabled)
                self.assertTrue(torch.isfinite(result["loss"]))
                if disabled == names:
                    torch.testing.assert_close(result["loss"], stats["codec_loss"])
                result["loss"].backward()
                gradients = [
                    p.grad for p in codec.generator.parameters() if p.grad is not None
                ]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))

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

    def test_enhancement_is_rejected_at_construction(self):
        with self.assertRaisesRegex(ValueError, "apply_enhancement=True"):
            WaveRVQSoundStream(apply_enhancement=True)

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

    @torch.no_grad()
    def test_continuous_codec_with_shared_and_separate_networks(self):
        torch.manual_seed(7)
        audio = torch.randn(2, 32)
        shared = ESPnetGANCodecModel(make_codec(shared=True)).eval()
        latents = shared.encode_continuous(audio)
        generator = shared.codec.generator
        torch.testing.assert_close(latents, generator.encoder(audio.unsqueeze(1)))
        torch.testing.assert_close(
            shared.decode_continuous(latents), generator.decoder(latents)
        )

        separate = ESPnetGANCodecModel(make_codec(shared=False)).eval()
        with self.assertRaisesRegex(NotImplementedError, "param_share=True"):
            separate.encode_continuous(audio)
        with self.assertRaisesRegex(NotImplementedError, "param_share=True"):
            separate.decode_continuous(latents)

    def test_task_registration(self):
        self.assertIs(
            codec_choices.get_class("wavervq_soundstream"), WaveRVQSoundStream
        )

    def test_cache_is_reused_only_within_an_optimizer_pair(self):
        torch.manual_seed(7)
        codec = make_codec(cache=True).train()
        with patch.object(
            codec.generator, "forward", wraps=codec.generator.forward
        ) as generate:
            for generator_first in (True, False):
                audio = torch.randn(2, 32)
                calls_before = generate.call_count
                codec(audio, forward_generator=generator_first)
                codec(audio, forward_generator=not generator_first)
                self.assertEqual(generate.call_count, calls_before + 1)
                self.assertIsNone(codec._cache)

            # The trainer clears the cache when the first discriminator is skipped.
            codec._cache = None
            codec(torch.randn(2, 32), forward_generator=True)
            for _ in range(2):
                audio = torch.randn(2, 32)
                calls_before = generate.call_count
                codec(audio, forward_generator=False)
                self.assertEqual(generate.call_count, calls_before + 1)
                torch.testing.assert_close(
                    generate.call_args.args[0], audio.unsqueeze(1)
                )
                codec(audio, forward_generator=True)
                self.assertEqual(generate.call_count, calls_before + 1)
                self.assertIsNone(codec._cache)
