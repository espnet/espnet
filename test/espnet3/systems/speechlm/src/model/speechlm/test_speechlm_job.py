"""Tests for espnet3/systems/speechlm/src/model/speechlm/speechlm_job.py.

Tests SpeechLMJobTemplate and SpeechLMPreprocessor with mock IO classes
that implement the BaseIO interface without heavy dependencies.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import yaml

from espnet3.systems.speechlm.src.model.speechlm.multimodal_io.base_io import BaseIO


class MockDiscreteIO(BaseIO):
    """Text-like discrete IO with 1 stream and 100 tokens."""

    def __init__(self):
        super().__init__(modality="text", is_discrete=True)

    def num_stream(self):
        return 1

    def get_vocabulary(self):
        return [f"tok_{i}" for i in range(100)]

    def get_stream_interval(self):
        return [(0, 100)]

    def get_stream_weight(self):
        return [1.0]

    def preprocess(self, data):
        seq = np.array([[0], [1], [2]], dtype=np.int64)
        loss_mask = np.ones((3, 1), dtype=np.float32)
        return seq, None, loss_mask

    def find_length(self, data):
        return 3

    def copy_for_worker(self):
        return self

    def feature_dim(self):
        return None

    def dummy_forward(self, ref_tensor=None):
        return torch.zeros(1)


class MockDiscreteAudioIO(BaseIO):
    """Audio-like discrete IO with 4 streams and 400 tokens."""

    def __init__(self):
        super().__init__(modality="audio", is_discrete=True)

    def num_stream(self):
        return 4

    def get_vocabulary(self):
        return [f"audio_tok_{i}" for i in range(400)]

    def get_stream_interval(self):
        return [(0, 100), (100, 200), (200, 300), (300, 400)]

    def get_stream_weight(self):
        return [1.0, 1.0, 1.0, 1.0]

    def preprocess(self, data):
        seq = np.zeros((5, 4), dtype=np.int64)
        loss_mask = np.ones((5, 4), dtype=np.float32)
        return seq, None, loss_mask

    def find_length(self, data):
        return 5

    def copy_for_worker(self):
        return self

    def feature_dim(self):
        return None

    def dummy_forward(self, ref_tensor=None):
        return torch.zeros(1)


class MockContinuousAudioIO(BaseIO):
    """Continuous audio IO (feature-based, not tokenized)."""

    def __init__(self):
        super().__init__(modality="audio", is_discrete=False)

    def num_stream(self):
        return None

    def get_vocabulary(self):
        return None

    def get_stream_interval(self):
        return None

    def preprocess(self, data):
        length = 5
        seq = np.zeros((length, 1), dtype=np.int64)
        feat = np.random.randn(length, 80).astype(np.float32)
        conti_feat = (length, torch.from_numpy(feat))
        loss_mask = np.ones((length, 1), dtype=np.float32)
        return seq, conti_feat, loss_mask

    def find_length(self, data):
        return 5

    def copy_for_worker(self):
        return self

    def feature_dim(self):
        return 80

    def dummy_forward(self, ref_tensor=None):
        return torch.zeros(1)


MOCK_IOS = {
    "text": MockDiscreteIO,
    "discrete_audio": MockDiscreteAudioIO,
    "continuous_audio": MockContinuousAudioIO,
}


def _make_config(
    audio_input="continuous_audio",
    audio_output="discrete_audio",
    loss_region="assistant",
    batchfy_method="bucket",
    batch_size=-1,
    audio_cfg=0.0,
):
    """Create a minimal SpeechLMJobTemplate config dict."""
    return {
        "multimodal_io": {
            "text": {},
            "discrete_audio": {},
        },
        "preprocessor": {
            "audio_input": audio_input,
            "audio_output": audio_output,
            "loss_region": loss_region,
            "audio_cfg": audio_cfg,
        },
        "data_loading": {
            "batchfy_method": batchfy_method,
            "batch_size": batch_size,
        },
        "model": {
            "model_choice": "parallel",
            "model_hf_tag": "mock",
            "model_conf": {},
        },
    }


@pytest.fixture
def job_template():
    """Build a SpeechLMJobTemplate with mocked multimodal IOs."""
    with patch(
        "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._multimodal_ios",
        MOCK_IOS,
    ):
        from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
            SpeechLMJobTemplate,
        )

        return SpeechLMJobTemplate(_make_config(), is_train=True)


@pytest.fixture
def preprocessor(job_template):
    """Build a SpeechLMPreprocessor from the job template."""
    return job_template.build_preprocessor()


@pytest.fixture
def preprocessor_all_loss():
    """Preprocessor with loss_region='all'."""
    with patch(
        "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._multimodal_ios",
        MOCK_IOS,
    ):
        from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
            SpeechLMJobTemplate,
        )

        config = _make_config(loss_region="all")
        jt = SpeechLMJobTemplate(config, is_train=True)
        return jt.build_preprocessor()


class TestSpeechLMJobTemplate:
    def test_init_builds_multimodal_io(self, job_template):
        assert isinstance(job_template.multimodal_io, dict)
        assert len(job_template.multimodal_io) > 0
        for io in job_template.multimodal_io.values():
            assert isinstance(io, BaseIO)

    def test_init_builds_vocab_meta(self, job_template):
        vm = job_template.vocab_meta
        assert isinstance(vm, dict)
        assert isinstance(vm["vocab"], list)
        assert len(vm["vocab"]) > 0
        assert isinstance(vm["vocab_intervals"], dict)

    def test_vocab_meta_keys(self, job_template):
        vm = job_template.vocab_meta
        for key in (
            "vocab",
            "vocab_intervals",
            "vocab_weight",
            "vocab_size",
            "mm_start",
            "mm_end",
            "text_start",
            "text_end",
            "num_stream",
        ):
            assert key in vm, f"vocab_meta missing key {key!r}"

    def test_vocab_meta_vocab_size_matches(self, job_template):
        vm = job_template.vocab_meta
        assert vm["vocab_size"] == len(vm["vocab"])

    def test_vocab_weight_shape(self, job_template):
        vm = job_template.vocab_meta
        assert vm["vocab_weight"].shape == (vm["vocab_size"],)
        assert vm["vocab_weight"].dtype == torch.float32

    def test_num_stream_matches_max(self, job_template):
        discrete = [io for io in job_template.multimodal_io.values() if io.is_discrete]
        expected = max(io.num_stream() for io in discrete)
        assert job_template.vocab_meta["num_stream"] == expected

    def test_text_start_end_match_interval(self, job_template):
        vm = job_template.vocab_meta
        iv = vm["vocab_intervals"]["text"]
        assert vm["text_start"] == iv[0][0]
        assert vm["text_end"] == iv[-1][1]

    def test_mm_range_covers_discrete_audio(self, job_template):
        vm = job_template.vocab_meta
        audio_iv = vm["vocab_intervals"]["discrete_audio"]
        audio_start = min(s for s, _ in audio_iv)
        audio_end = max(e for _, e in audio_iv)
        assert vm["mm_start"] == audio_start
        assert vm["mm_end"] == audio_end

    def test_build_vocabulary_special_tokens(self, job_template):
        vocab = job_template.vocab_meta["vocab"]
        assert vocab[0] == "<|pad|>"
        assert vocab[1] == "<|bos|>"
        assert vocab[2] == "<|eos|>"
        assert vocab[3] == "<|eot|>"
        for i in range(256):
            assert vocab[i].startswith("<|")

    def test_build_vocabulary_modality_tokens(self, job_template):
        vocab = job_template.vocab_meta["vocab"]
        assert len(vocab) > 256
        assert "tok_0" in vocab

    def test_build_vocabulary_intervals(self, job_template):
        intervals = job_template.vocab_meta["vocab_intervals"]
        assert "special_token" in intervals
        assert intervals["special_token"] == [(0, 256)]
        assert "text" in intervals
        assert intervals["text"][0][0] == 256

    def test_build_vocabulary_no_duplicates(self, job_template):
        vocab = job_template.vocab_meta["vocab"]
        assert len(vocab) == len(set(vocab))

    def test_build_preprocessor_respects_augment_flag(self):
        with patch(
            "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._multimodal_ios",
            MOCK_IOS,
        ):
            from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
                SpeechLMJobTemplate,
                SpeechLMPreprocessor,
            )

            jt = SpeechLMJobTemplate(_make_config(audio_cfg=0.5), is_train=True)
            train_proc = jt.build_preprocessor(augment=True)
            val_proc = jt.build_preprocessor(augment=False)
            assert isinstance(train_proc, SpeechLMPreprocessor)
            assert train_proc.audio_cfg == 0.5
            assert val_proc.audio_cfg == 0.0

    def test_build_model_dispatches_parallel(self, job_template):
        mock_model = MagicMock()
        mock_class = MagicMock(return_value=mock_model)
        with patch(
            "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._lms",
            {"parallel": mock_class},
        ):
            job_template.build_model()
            mock_class.assert_called_once()
            assert mock_class.call_args.kwargs["load_pretrained"] is True

    def test_preprocessor_no_discrete_raises(self):
        from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
            SpeechLMPreprocessor,
        )

        with pytest.raises(ValueError, match="at least one discrete multimodal IO"):
            SpeechLMPreprocessor(
                is_train=True,
                multimodal_io={"continuous_audio": MockContinuousAudioIO()},
                vocab=["<|pad|>"] + [f"v{i}" for i in range(255)],
                vocab_intervals={"special_token": [(0, 256)]},
            )

    def test_build_model_dispatches_parallel_pp(self, job_template):
        stage_module = torch.nn.Linear(1, 1)
        mock_parallel = MagicMock(return_value=torch.nn.Linear(1, 1))
        mock_pp = MagicMock(return_value=stage_module)

        parallel_dims = MagicMock()
        parallel_dims.pp_enabled = True
        pp_mesh = MagicMock()
        pp_mesh.size.return_value = 1
        parallel_dims.get_mesh.return_value = pp_mesh

        job_template.config["trainer"] = {"titan_config": {"pp_layout": [12]}}

        with patch(
            "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._lms",
            {"parallel": mock_parallel, "parallel_pp": mock_pp},
        ):
            job_template.build_model(parallel_dims=parallel_dims)
            mock_pp.assert_called_once()
            mock_parallel.assert_not_called()


class TestSpecialTokenAndMask:
    def test_special_token_shape(self, preprocessor):
        tok = preprocessor.special_token("<|bos|>")
        assert tok.shape == (1, preprocessor.num_stream)
        assert tok.dtype == np.int64

    def test_special_token_first_stream(self, preprocessor):
        tok = preprocessor.special_token("<|bos|>")
        assert tok[0, 0] == preprocessor.vocab.index("<|bos|>")

    def test_special_token_padding(self, preprocessor):
        tok = preprocessor.special_token("<|bos|>")
        for s in range(1, preprocessor.num_stream):
            assert tok[0, s] == preprocessor.pad_id

    def test_special_token_invalid(self, preprocessor):
        with pytest.raises(ValueError):
            preprocessor.special_token("<|nonexistent|>")

    def test_special_mask_shape(self, preprocessor):
        m = preprocessor.special_mask(1.0)
        assert m.shape == (1, preprocessor.num_stream)
        assert m.dtype == np.float32

    def test_special_mask_value_zero(self, preprocessor):
        m = preprocessor.special_mask(0.0)
        assert m[0, 0] == 0.0
        for s in range(1, preprocessor.num_stream):
            assert m[0, s] == 0.0

    def test_special_mask_value_one(self, preprocessor):
        m = preprocessor.special_mask(1.0)
        assert m[0, 0] == 1.0
        for s in range(1, preprocessor.num_stream):
            assert m[0, s] == 0.0


class TestApplyChatTemplate:
    def test_chat_template_from_task(self, preprocessor):
        data_dict = {"text1": "hello", "audio1": "/tmp/audio.wav"}
        messages = preprocessor._apply_chat_template("text_to_audio", data_dict)
        assert len(messages) == 2
        assert messages[0][0] == "user"
        assert messages[0][1] == "text"
        assert messages[1][0] == "assistant"

    def test_chat_template_from_dialogue(self, preprocessor):
        data_dict = {
            "dialogue": [
                ("user", "text", "hello"),
                ("assistant", "text", "hi"),
            ]
        }
        messages = preprocessor._apply_chat_template("text_only", data_dict)
        assert len(messages) == 2
        assert messages[0][0] == "user"
        assert messages[1][0] == "assistant"

    def test_chat_template_dialogue_exclusive(self, preprocessor):
        data_dict = {
            "dialogue": [("user", "text", "hello")],
            "text1": "extra",
        }
        with pytest.raises(ValueError, match="no more other entries"):
            preprocessor._apply_chat_template("text_only", data_dict)

    def test_chat_template_audio_io_selection(self, preprocessor):
        data_dict = {
            "dialogue": [
                ("user", "audio", "/tmp/in.wav"),
                ("assistant", "audio", "/tmp/out.wav"),
            ]
        }
        messages = preprocessor._apply_chat_template("text_to_audio", data_dict)
        assert messages[0][1] == preprocessor.audio_input
        assert messages[1][1] == preprocessor.audio_output

    def test_chat_template_inference_stops_at_assistant(self):
        with patch(
            "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._multimodal_ios",
            MOCK_IOS,
        ):
            from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
                SpeechLMJobTemplate,
            )

            config = _make_config()
            jt = SpeechLMJobTemplate(config, is_train=False)
            proc = jt.build_preprocessor()

            data_dict = {
                "dialogue": [
                    ("user", "text", "hello"),
                    ("assistant", "text", "hi"),
                ]
            }
            messages = proc._apply_chat_template("text_only", data_dict)
            assert len(messages) == 1
            assert messages[0][0] == "user"


class TestFindLength:
    def test_find_length_text_task(self, preprocessor):
        key = ("text_only", "utt_id", "set_name")
        data_dict = {"text1": "hello"}
        length = preprocessor.find_length(key, data_dict)
        assert length == 1 + 3 + 3

    def test_find_length_multi_message(self, preprocessor):
        key = ("text_to_audio", "utt_id", "set_name")
        data_dict = {"text1": "hello", "audio1": "/tmp/audio.wav"}
        length = preprocessor.find_length(key, data_dict)
        assert length == 1 + 6 + 8


class TestPreprocessing:
    def _preprocess_text_only(self, preprocessor):
        key = ("text_only", "utt_id", "set_name")
        data_dict = {"text1": "hello"}
        return preprocessor.preprocessing(key, data_dict)

    def test_preprocessing_returns_expected_keys(self, preprocessor):
        result = self._preprocess_text_only(preprocessor)
        assert "sequence" in result
        assert "conti_feats" in result
        assert "loss_mask" in result

    def test_preprocessing_sequence_shape(self, preprocessor):
        result = self._preprocess_text_only(preprocessor)
        seq = result["sequence"]
        assert seq.ndim == 2
        assert seq.shape[1] == preprocessor.num_stream

    def test_preprocessing_loss_mask_shape(self, preprocessor):
        result = self._preprocess_text_only(preprocessor)
        assert result["sequence"].shape == result["loss_mask"].shape

    def test_preprocessing_starts_with_bos(self, preprocessor):
        result = self._preprocess_text_only(preprocessor)
        bos_id = preprocessor.vocab.index("<|bos|>")
        assert result["sequence"][0, 0] == bos_id

    def test_preprocessing_ends_with_eos(self, preprocessor):
        result = self._preprocess_text_only(preprocessor)
        eos_id = preprocessor.vocab.index("<|eos|>")
        assert result["sequence"][-1, 0] == eos_id

    def test_preprocessing_loss_mask_assistant_only(self, preprocessor):
        key = ("text_to_audio", "utt_id", "set_name")
        data_dict = {"text1": "hello", "audio1": "/tmp/audio.wav"}
        result = preprocessor.preprocessing(key, data_dict)
        loss_mask = result["loss_mask"]

        assert loss_mask[0, 0] == 0.0
        for i in range(1, 7):
            assert loss_mask[i, 0] == 0.0
        has_nonzero = any(loss_mask[i, 0] > 0 for i in range(7, len(loss_mask)))
        assert has_nonzero

    def test_preprocessing_loss_mask_all(self, preprocessor_all_loss):
        key = ("text_to_audio", "utt_id", "set_name")
        data_dict = {"text1": "hello", "audio1": "/tmp/audio.wav"}
        result = preprocessor_all_loss.preprocessing(key, data_dict)
        loss_mask = result["loss_mask"]
        for i in range(1, len(loss_mask)):
            assert loss_mask[i, 0] == 1.0


class TestCollateFn:
    def _make_sample(self, task="text_only", text="hello"):
        key = (task, "utt_id", "set_name")
        return (key, {"text1": text})

    def test_collate_bucket_basic(self, preprocessor):
        samples = [self._make_sample() for _ in range(2)]
        result = preprocessor.collate_fn(samples)
        assert "seqs" in result
        assert "loss_masks" in result
        assert "keys" in result
        assert result["seqs"].shape[0] == 2
        assert result["seqs"].shape[2] == preprocessor.num_stream

    def test_collate_bucket_with_continuous_feats(self):
        with patch(
            "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._multimodal_ios",
            MOCK_IOS,
        ):
            from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
                SpeechLMJobTemplate,
            )

            config = _make_config(batchfy_method="bucket")
            config["multimodal_io"]["continuous_audio"] = {}
            jt = SpeechLMJobTemplate(config, is_train=True)
            proc = jt.build_preprocessor()
            key = ("dialogue", "utt_id", "set_name")
            samples = [
                (
                    key,
                    {
                        "dialogue": [
                            ("user", "audio", "/tmp/a.wav"),
                            ("assistant", "text", "ok"),
                        ]
                    },
                )
            ]
            result = proc.collate_fn(samples)
            assert "continuous_audio_feats" in result
            assert "continuous_audio_indices" in result
            assert "continuous_audio_lengths" in result

    def test_collate_pack_basic_and_padding(self):
        with patch(
            "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._multimodal_ios",
            MOCK_IOS,
        ):
            from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
                SpeechLMJobTemplate,
            )

            config = _make_config(batchfy_method="pack", batch_size=100)
            config["multimodal_io"]["continuous_audio"] = {}
            jt = SpeechLMJobTemplate(config, is_train=True)
            proc = jt.build_preprocessor()

            key = ("dialogue", "utt_id", "set_name")
            samples = [
                (
                    key,
                    {
                        "dialogue": [
                            ("user", "audio", "/tmp/a.wav"),
                            ("assistant", "text", "hi"),
                        ]
                    },
                ),
                (("text_only", "utt2", "set_name"), {"text1": "world"}),
            ]
            result = proc.collate_fn(samples)
            assert "position_ids" in result
            assert result["seqs"].shape[0] == 1
            assert result["seqs"].shape[1] >= 100
            assert "continuous_audio_feats" in result

    def test_collate_invalid_method_raises(self):
        from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
            SpeechLMPreprocessor,
        )

        proc = SpeechLMPreprocessor(
            is_train=True,
            multimodal_io={
                "text": MockDiscreteIO(),
                "discrete_audio": MockDiscreteAudioIO(),
            },
            vocab=["<|pad|>"]
            + [f"v{i}" for i in range(255)]
            + [f"t{i}" for i in range(100)],
            vocab_intervals={
                "special_token": [(0, 256)],
                "text": [(256, 356)],
            },
            audio_input="continuous_audio",
            audio_output="discrete_audio",
        )
        proc.batchfy_method = "invalid"
        key = ("text_only", "utt_id", "set_name")
        with pytest.raises(NotImplementedError):
            proc.collate_fn([(key, {"text1": "hello"})])


class TestApplyCfg:
    def test_cfg_no_audio_output(self, preprocessor):
        messages = [("user", "text", "hello"), ("assistant", "text", "hi")]
        seq = [np.zeros((1, 4))] * (1 + len(messages) * 4)
        loss_masks = [np.zeros((1, 4))] * (1 + len(messages) * 4)
        conti_feats = []
        result_seq, result_lm, _ = preprocessor._apply_cfg(
            seq, loss_masks, conti_feats, messages
        )
        assert result_seq is seq
        assert result_lm is loss_masks

    def test_cfg_zeros_non_selected_and_keeps_one_audio(self, preprocessor):
        messages = [
            ("user", "text", "hello"),
            ("assistant", preprocessor.audio_output, "/tmp/a.wav"),
            ("assistant", preprocessor.audio_output, "/tmp/b.wav"),
        ]
        seq = [np.ones((1, 4)) for _ in range(13)]
        loss_masks = [np.ones((1, 4)) for _ in range(13)]
        conti_feats = [("continuous_audio", 1, (5, torch.zeros(5, 80)))]
        result_seq, _, result_cf = preprocessor._apply_cfg(
            seq, loss_masks, conti_feats, messages
        )
        assert np.all(result_seq[0] == 0)
        assert result_cf == []
        nonzero_segments = sum(
            1 for i in range(len(messages)) if np.any(result_seq[i * 4 + 1] != 0)
        )
        assert nonzero_segments == 1


class TestRecordedTokenLayout:
    def _build(self, config):
        with patch(
            "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._multimodal_ios",
            MOCK_IOS,
        ):
            from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
                SpeechLMJobTemplate,
            )

            return SpeechLMJobTemplate(config, is_train=True)

    def _recorded(self, job_template):
        return {
            name: [[int(start), int(end)] for start, end in pairs]
            for name, pairs in job_template.vocab_meta["vocab_intervals"].items()
        }

    def test_a_config_without_a_record_still_loads(self):
        config = _make_config()
        assert "vocab_intervals" not in config
        assert self._build(config) is not None

    def test_a_matching_record_passes(self):
        layout = self._recorded(self._build(_make_config()))
        config = _make_config()
        config["vocab_intervals"] = layout
        assert self._build(config) is not None

    def test_a_moved_interval_is_refused(self):
        layout = self._recorded(self._build(_make_config()))
        moved = next(name for name in layout if name != "special_token")
        layout[moved] = [[start + 1, end + 1] for start, end in layout[moved]]
        config = _make_config()
        config["vocab_intervals"] = layout
        with pytest.raises(ValueError) as raised:
            self._build(config)
        message = str(raised.value)
        assert moved in message
        assert "sort_keys=False" in message

    def test_a_default_re_dump_is_refused(self):
        config = _make_config()
        config["vocab_intervals"] = self._recorded(self._build(config))
        re_dumped = yaml.safe_load(yaml.safe_dump(config))
        assert list(re_dumped["multimodal_io"]) != list(config["multimodal_io"])
        with pytest.raises(ValueError, match="sort_keys=False"):
            self._build(re_dumped)


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"is_train": True}, True),
        ({"is_train": False}, True),
        ({}, True),
        ({"is_train": False, "load_pretrained": False}, False),
    ],
    ids=["train", "inference", "default", "inference-with-checkpoint"],
)
def test_continuous_audio_skips_weights_only_when_asked(options, expected):
    """Skip the omni model's encoder weights only on load_pretrained=False."""
    from espnet3.systems.speechlm.src.model.speechlm.multimodal_io.audio import (
        ContinuousAudioIO,
    )

    seen = {}

    class RecordingIO(ContinuousAudioIO):
        def _init_encoder(self):
            seen["load_pretrained"] = self.load_pretrained

    config = _make_config()
    config["multimodal_io"]["continuous_audio"] = {
        "encoder_hf_model_tag": "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    }
    with patch(
        "espnet3.systems.speechlm.src.model.speechlm.speechlm_job._multimodal_ios",
        {**MOCK_IOS, "continuous_audio": RecordingIO},
    ):
        from espnet3.systems.speechlm.src.model.speechlm.speechlm_job import (
            SpeechLMJobTemplate,
        )

        SpeechLMJobTemplate(config, **options)

    assert seen == {"load_pretrained": expected}
