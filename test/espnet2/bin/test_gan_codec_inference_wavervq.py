# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Check WaveRVQ token layout across the inference API and file writer."""

import argparse
import tempfile
import unittest
import warnings
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from espnet2.bin.gan_codec_inference import (
    AudioCoding,
    GANCodecTask,
    get_parser,
    inference,
)
from espnet2.gan_codec.espnet_model import ESPnetGANCodecModel
from espnet2.gan_codec.wavervq.soundstream_generator import WaveRVQSoundStreamGenerator
from espnet2.gan_codec.wavervq.wavervq_soundstream import WaveRVQSoundStream
from test.espnet2.gan_codec.test_wavervq_generator import generator_args


class TestWaveRVQAudioCoding(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        args = generator_args()
        args["quantizer_codebook_dim"] = 2
        with patch(
            "espnet2.gan_codec.wavervq.wavervq_soundstream.SoundStreamDiscriminator",
            return_value=nn.Identity(),
        ):
            codec = WaveRVQSoundStream(
                sampling_rate=120,
                generator_params=args,
                use_mel_loss=False,
                use_dual_decoder=False,
                use_feat_match_loss=False,
            )
        self.model = ESPnetGANCodecModel(codec).eval()
        self.audio = torch.randn(33)
        self.bandwidth = 0.21  # Two 0.09 kb/s quantizers per iteration.
        self.model_patch = patch.object(
            GANCodecTask,
            "build_model_from_file",
            return_value=(self.model, argparse.Namespace()),
        )
        self.preprocess_patch = patch.object(
            GANCodecTask, "build_preprocess_fn", return_value=None
        )
        self.model_patch.start()
        self.preprocess_patch.start()
        self.addCleanup(self.model_patch.stop)
        self.addCleanup(self.preprocess_patch.stop)

    def test_existing_positional_constructor_arguments_are_preserved(self):
        coding = AudioCoding(None, None, self.bandwidth, "float32", "cpu", 7, False)
        self.assertEqual(coding.dtype, "float32")
        self.assertEqual(coding.seed, 7)
        self.assertIsNone(coding.decode_conf["target_iter"])

    def test_default_inference_decodes_selected_iterations(self):
        coding = AudioCoding(target_bandwidth=self.bandwidth, target_iter=2)
        output = coding(self.audio.numpy())
        reconstructed = coding(self.audio, reconstruct_only=True)["resyn_audio"]
        self.assertEqual(output["codes"].shape, (4, 1, 9))
        self.assertEqual(output["resyn_audio"].shape, (36,))
        self.assertEqual(reconstructed.shape, (33,))
        torch.testing.assert_close(output["resyn_audio"][:33], reconstructed)

    def test_cli_target_iteration_is_an_integer(self):
        parser = get_parser()
        args = [
            "--output_dir",
            "out",
            "--data_path_and_name_and_type",
            "wav.scp,audio,sound",
        ]
        self.assertIsNone(parser.parse_args(args).target_iter)
        parsed = parser.parse_args([*args, "--target_iter", "2"])
        self.assertIs(type(parsed.target_iter), int)
        self.assertEqual(parsed.target_iter, 2)
        with self.assertRaises(SystemExit):
            parser.parse_args([*args, "--target_iter", "1.5"])
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "decode.yaml"
            config.write_text("target_iter: 2\n", encoding="utf-8")
            parsed = parser.parse_args([*args, "--config", str(config)])
        self.assertEqual(parsed.target_iter, 2)

    @torch.no_grad()
    def test_encode_skips_final_decoder(self):
        audio = self.audio.view(1, 1, -1)
        for shared in (True, False):
            generator = WaveRVQSoundStreamGenerator(
                **generator_args(), param_share=shared
            ).eval()
            decoders = [generator.decoder] if shared else generator.decoder
            with ExitStack() as stack:
                forwards = [
                    stack.enter_context(
                        patch.object(decoder, "forward", wraps=decoder.forward)
                    )
                    for decoder in decoders
                ]
                for iterations in (1, 3):
                    with self.subTest(shared=shared, iterations=iterations):
                        for forward in forwards:
                            forward.reset_mock()
                        codes = generator.encode(audio, target_iter=iterations)
                        self.assertEqual(
                            sum(forward.call_count for forward in forwards),
                            iterations - 1,
                        )
                        reference_codes, reference_waveform = generator._encode(
                            audio, None, iterations, return_waveform=True
                        )
                        self.assertEqual(
                            sum(forward.call_count for forward in forwards),
                            2 * iterations - 1,
                        )
                        torch.testing.assert_close(codes, reference_codes)
                        torch.testing.assert_close(
                            generator.decode(codes, target_iter=iterations),
                            reference_waveform,
                        )
                        torch.testing.assert_close(
                            generator.reconstruct(audio, target_iter=iterations),
                            reference_waveform[..., : audio.size(-1)],
                        )

    def test_output_modes_do_not_include_unrequested_values(self):
        coding = AudioCoding(target_iter=2)
        self.assertEqual(set(coding(self.audio, encode_only=True)), {"codes"})
        self.assertEqual(
            set(coding(self.audio, reconstruct_only=True)), {"resyn_audio"}
        )

    def test_decode_override_converts_numpy_without_mutating_configuration(self):
        coding = AudioCoding(target_bandwidth=self.bandwidth, target_iter=3)
        config = {"target_iter": 1}
        codes = coding(self.audio, encode_only=True, decode_conf=config)["codes"]
        self.assertEqual(codes.shape, (2, 1, 9))
        decoded = coding.decode(codes.numpy(), decode_conf=config)["resyn_audio"]
        expected = coding(self.audio, reconstruct_only=True, decode_conf=config)
        torch.testing.assert_close(decoded.view(-1)[:33], expected["resyn_audio"])
        self.assertEqual(coding.decode_conf["target_iter"], 3)

    def test_decode_warns_when_target_iter_may_be_missing(self):
        coding = AudioCoding(target_bandwidth=-1)
        codes = coding(self.audio, encode_only=True)["codes"]
        partial = coding(self.audio, encode_only=True, decode_conf={"target_iter": 1})[
            "codes"
        ]
        with self.assertWarnsRegex(UserWarning, "Set target_iter"):
            coding.decode(partial)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            coding.decode(codes)
            coding.decode(partial, decode_conf={"target_iter": 1})
            # Lower bandwidth in one call: the iteration count is known.
            AudioCoding(target_bandwidth=self.bandwidth)(self.audio)

    def test_cli_saves_codes_for_independent_decoding(self):
        loader = [
            (
                ["utterance"],
                {"audio": self.audio.unsqueeze(0), "audio_lengths": torch.tensor([33])},
            )
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(GANCodecTask, "build_streaming_iterator", return_value=loader),
            patch.object(GANCodecTask, "build_collate_fn", return_value=None),
        ):
            inference(
                output_dir=directory,
                batch_size=1,
                dtype="float32",
                ngpu=0,
                seed=7,
                num_workers=0,
                log_level="ERROR",
                data_path_and_name_and_type=[],
                key_file=None,
                train_config=None,
                model_file=None,
                model_tag=None,
                target_bandwidth=self.bandwidth,
                target_iter=2,
                encode_only=False,
                reconstruct_only=False,
                always_fix_seed=False,
                allow_variable_data_keys=False,
            )
            path = Path(directory) / "codec"
            codes = np.load(path / "utterance.npy")
            # Decoding needs only the iteration count used for encoding.
            decoded = AudioCoding(target_iter=2).decode(codes)["resyn_audio"]
            self.assertEqual(decoded.size(-1), 36)
            with torch.no_grad():
                expected = self.model.reconstruct(
                    self.audio, target_bw=self.bandwidth, target_iter=2
                )
            torch.testing.assert_close(decoded[..., :33], expected)


if __name__ == "__main__":
    unittest.main()
