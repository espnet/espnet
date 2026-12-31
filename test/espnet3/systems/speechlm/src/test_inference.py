"""Unit tests for `espnet3.systems.speechlm.src.inference`."""

import base64
import io
import json
import urllib.error
import wave
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf
import torch

from espnet3.systems.speechlm.src import inference as mod
from espnet3.systems.speechlm.src.inference import (
    AUTO,
    RELEASES,
    TTS_SYSTEM,
    Decoding,
    LocalBagpiper,
    ServedBagpiper,
    _resolve_tts_system,
    local_decoding_options,
    split_thinking,
)


def _wav_bytes(seconds=0.1, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


@pytest.fixture
def audio_file(tmp_path):
    path = tmp_path / "sound.wav"
    path.write_bytes(_wav_bytes())
    return path


class _FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def server(monkeypatch):
    sent = {}

    def answer(text="an answer", audio=None):
        message = {"content": text}
        if audio is not None:
            message["audio"] = {"data": base64.b64encode(audio).decode()}
        return {"choices": [{"message": message, "finish_reason": "stop"}]}

    sent["reply"] = answer()

    def fake_urlopen(request, timeout=None):
        sent["url"] = request.full_url
        sent["payload"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse(sent["reply"])

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    sent["answer"] = answer
    return sent


# --- ServedBagpiper ---


def test_served_describe_and_missing_file(server, audio_file, tmp_path):
    text = ServedBagpiper().describe(audio_file, prompt="What is this?")
    assert text == "an answer"
    payload = server["payload"]
    assert payload["stop_token_ids"] == [mod.EOT]
    part = payload["messages"][1]["content"][0]
    assert part["type"] == "input_audio"
    assert part["input_audio"]["format"] == "wav"
    assert base64.b64decode(part["input_audio"]["data"]) == audio_file.read_bytes()
    assert payload["messages"][-1]["content"] == "What is this?"

    with pytest.raises(FileNotFoundError):
        ServedBagpiper().describe(tmp_path / "nope.wav")


def test_served_render_contract_guidance_audio_and_system(server, monkeypatch):
    ServedBagpiper().render("Rain on a tin roof.")
    payload = server["payload"]
    assert payload["messages"][0] == {"role": "system", "content": TTS_SYSTEM}
    extra = payload["vllm_xargs"]
    assert payload["temperature"] == extra["audio_temperature"]
    assert payload["top_k"] == extra["audio_topk"]
    assert extra["text_temperature"] == 0.6
    assert extra["mode"] == "text_audio"
    assert "stop_token_ids" not in payload
    assert "cfg" not in extra

    ServedBagpiper().render("A bell.", decoding=Decoding(cfg=3.0))
    assert server["payload"]["vllm_xargs"]["cfg"] == 3.0

    server["reply"] = server["answer"]("a bell rings", audio=_wav_bytes())
    audio, text = ServedBagpiper().render("A bell.")
    assert text == "a bell rings"
    assert audio == _wav_bytes()

    server["reply"] = server["answer"]("plain text")
    audio, text = ServedBagpiper().render("A bell.")
    assert audio is None
    assert text == "plain text"

    ServedBagpiper().render("A bell.", system=None)
    assert server["payload"]["messages"][0]["role"] == "user"

    ServedBagpiper(model="bagpiper-tts-sft").render("A bell.")
    assert server["payload"]["messages"][0]["role"] == "user"

    monkeypatch.setattr(mod, "SERVED_TTS_SYSTEM", "")
    ServedBagpiper().render("A bell.")
    assert server["payload"]["messages"][0]["role"] == "user"

    monkeypatch.setattr(mod, "SERVED_TTS_SYSTEM", "house prompt")
    ServedBagpiper().render("A bell.")
    assert server["payload"]["messages"][0]["content"] == "house prompt"


def test_served_ask_custom_url_and_connection_error(server, monkeypatch):
    ServedBagpiper(url="http://gpu-7:8000/v1/", model="bagpiper-tts").ask("hi")
    assert server["url"] == "http://gpu-7:8000/v1/chat/completions"
    assert server["payload"]["model"] == "bagpiper-tts"

    def refuse(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(mod.urllib.request, "urlopen", refuse)
    with pytest.raises(RuntimeError, match="from_pretrained"):
        ServedBagpiper().ask("hi")


# --- LocalBagpiper ---

PUBLISHED_TEXT = {
    "dtype": "bfloat16",
    "num_hypo": 1,
    "enforce_modality": ["text"],
    "audio": {"temperature": 0.8, "topk": 20, "cfg": 3, "max_step": 2048},
    "text": {"temperature": 0.6, "topk": 20, "cfg": 1, "max_step": 2048},
}
PUBLISHED_AUDIO = dict(PUBLISHED_TEXT, enforce_modality=["text", "audio"])


class _FakePreprocessor:
    def __init__(self):
        self.seen = None

    def collate_fn(self, data_lst):
        self.seen = data_lst
        return {"keys": [data_lst[0][0]], "seqs": torch.zeros(1, 1, 1).long()}


class _FakeModel:
    def __init__(self, answer):
        self.answer = answer
        self.config = None
        self.batch = None

    def inference(self, config, **batch):
        self.config = config
        self.batch = batch
        return self.answer, None


def _local(answer):
    preprocessor = _FakePreprocessor()
    model = _FakeModel(answer)
    engine = LocalBagpiper(
        model=model,
        preprocessor=preprocessor,
        text_config=dict(PUBLISHED_TEXT),
        audio_config=dict(PUBLISHED_AUDIO),
        device="cpu",
        dtype=torch.float32,
    )
    return engine, model, preprocessor


def test_local_describe_render_and_ask(audio_file):
    engine, model, preprocessor = _local([["assistant", "text", ["a bell"]]])
    assert engine.describe(audio_file, prompt="What is this?") == "a bell"
    ((key, data),) = preprocessor.seen
    assert key[0] == "dialogue"
    assert [(r, m) for r, m, _ in data["dialogue"]] == [
        ("system", "text"),
        ("user", "audio"),
        ("user", "text"),
    ]
    array, rate = data["dialogue"][1][2]
    assert isinstance(array, np.ndarray) and array.ndim == 2
    assert rate == 16000
    assert "keys" not in model.batch
    assert model.config["enforce_modality"] == ["text"]

    assert engine.ask("Hello") == "a bell"
    assert model.config["enforce_modality"] == ["text"]

    engine.render("A bell.", decoding=Decoding(cfg=1.0, max_steps=64))
    assert model.config["enforce_modality"] == ["text", "audio"]
    assert model.config["audio"]["cfg"] == 1.0
    assert model.config["audio"]["max_step"] == 64

    engine.render("A bell.")
    assert model.config["audio"]["cfg"] == 3


def test_local_render_wav_and_text_only_and_tts_system():
    speech = torch.zeros(1, 1, 800)
    engine, _, preprocessor = _local(
        [
            ["assistant", "text", ["a bell rings"]],
            ["assistant", "audio", (speech, torch.tensor([800]), 16000)],
        ]
    )
    audio, text = engine.render("A bell.")
    assert text == "a bell rings"
    data, rate = sf.read(io.BytesIO(audio))
    assert rate == 16000
    assert len(data) == 800

    engine2, _, preprocessor2 = _local([["assistant", "text", ["no audio"]]])
    engine2.tts_system = RELEASES["espnet/bagpiper-tts-sft"]["system"]
    audio2, text2 = engine2.render("Say hello.")
    assert audio2 is None
    assert text2 == "no audio"
    ((_, data2),) = preprocessor2.seen
    assert [role for role, _, _ in data2["dialogue"]] == ["user"]


# --- Helpers, decoding options, release discovery ---


def test_local_decoding_options_validation():
    assert local_decoding_options(None) == {}
    opts = local_decoding_options(Decoding(cfg=2.0, max_steps=32, topk=10))
    assert opts["cfg"] == 2.0
    assert opts["max_steps"] == 32
    assert "max_tokens" not in opts

    with pytest.raises(ValueError, match="max_steps"):
        local_decoding_options({"max_tokens": 128})
    with pytest.raises(ValueError, match="topk"):
        local_decoding_options({"topk": 0})
    with pytest.raises(ValueError, match="max_steps"):
        local_decoding_options({"max_steps": 0})
    with pytest.raises(ValueError, match="finite nonnegative"):
        local_decoding_options({"cfg": -1.0})


def test_resolve_tts_system_matches_hub_and_local_copies(tmp_path):
    tts_release = RELEASES["espnet/bagpiper-tts-sft"]
    assert _resolve_tts_system(tmp_path, tts_release, {}, AUTO) is None

    tts_layout = tmp_path / "custom_local_copy"
    tts_layout.mkdir()
    (tts_layout / "inference.yaml").write_text("dtype: bfloat16\n", encoding="utf-8")
    assert _resolve_tts_system(tts_layout, {}, {}, AUTO) is None

    tts_named = tmp_path / "bagpiper-tts-sft"
    tts_named.mkdir()
    assert _resolve_tts_system(tts_named, {}, {}, AUTO) is None

    sft_dir = tmp_path / "my_sft"
    sft_dir.mkdir()
    (sft_dir / "inference_text.yaml").write_text("dtype: bfloat16\n", encoding="utf-8")
    (sft_dir / "inference_audio.yaml").write_text("dtype: bfloat16\n", encoding="utf-8")
    assert _resolve_tts_system(sft_dir, {}, {}, AUTO) == TTS_SYSTEM

    assert _resolve_tts_system(sft_dir, {}, {"tts_system": None}, AUTO) is None
    assert _resolve_tts_system(sft_dir, {}, {}, "Custom prompt") == "Custom prompt"
    assert _resolve_tts_system(tts_layout, {}, {}, "Forced") == "Forced"


def test_base_release_rejected_without_allow_base():
    with pytest.raises(ValueError, match="allow_base=True"):
        LocalBagpiper.from_pretrained("espnet/bagpiper")


def test_split_thinking():
    assert split_thinking("<think>plan</think>\nanswer") == ("plan", "answer")
    assert split_thinking("plain answer") == ("", "plain answer")


def test_decoding_config_attention_and_release_discovery(tmp_path, monkeypatch):
    # Fallback to paper defaults when no inference YAML exists
    cfg = mod._decoding_config(tmp_path, "inference_text.yaml")
    assert cfg["audio"]["cfg"] == 3
    cfg["audio"]["cfg"] = 99
    assert mod.PAPER_DECODING["audio"]["cfg"] == 3

    # Single inference.yaml serves both directions
    (tmp_path / "inference.yaml").write_text(
        "dtype: bfloat16\ntext: {temperature: 0.6}\naudio: {cfg: 3}\n"
    )
    assert mod._decoding_config(tmp_path, "inference_audio.yaml")["audio"]["cfg"] == 3

    # Attention rewrite
    config = {
        "model": {"model_conf": {"attn_implementation": "flash_attention_3"}},
        "multimodal_io": {
            "continuous_audio": {"attn_implementation": "flash_attention_3"},
            "text": {"tokenizer_name": "Qwen/Qwen3-8B-Base"},
        },
    }
    mod._set_attention(config, "sdpa")
    assert config["model"]["model_conf"]["attn_implementation"] == "sdpa"
    assert config["multimodal_io"]["continuous_audio"]["attn_implementation"] == "sdpa"
    assert config["multimodal_io"]["text"] == {"tokenizer_name": "Qwen/Qwen3-8B-Base"}

    # Release files discovery and ambiguity messages
    (tmp_path / "model.pt").write_bytes(b"")
    (tmp_path / "train_x.yaml").write_text("job_type: speechlm\n")
    (tmp_path / "meta.yaml").write_text(
        "schema_version: 1\nfiles: {}\n"
        "yaml_files:\n  inference_config: conf/inference.yaml\n"
    )
    (tmp_path / "train_x.resolved.yaml").write_text("job_type: resolved\n")
    assert mod._resolve(tmp_path) == tmp_path
    assert mod._one_yaml(tmp_path).name == "train_x.yaml"
    assert mod._one_checkpoint(tmp_path).name == "model.pt"

    # Identical config.yaml alias alongside train_*.yaml (published HF layout)
    (tmp_path / "config.yaml").write_text("job_type: speechlm\n")
    assert mod._one_yaml(tmp_path).name == "train_x.yaml"

    # Distinct train configs still fail with an ambiguity error
    (tmp_path / "config.yaml").write_text("job_type: other\n")
    with pytest.raises(FileNotFoundError, match="train_config="):
        mod._one_yaml(tmp_path)
    (tmp_path / "config.yaml").unlink()

    (tmp_path / "base.pt").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="checkpoint="):
        mod._one_checkpoint(tmp_path)
    (tmp_path / "train_x.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="train_config="):
        mod._one_yaml(tmp_path)


@pytest.mark.parametrize(
    "files, expected",
    [
        (
            {
                "config.yaml": "a: 1\n",
                "meta.yaml": "schema_version: 1\n",
                "train_x.yaml": "a: 1\n",
                "inference_text.yaml": "dtype: bfloat16\n",
            },
            "train_x.yaml",
        ),
        ({"config.yaml": "a: 1\n", "train_x.yaml": "a: 1\n"}, "train_x.yaml"),
        ({"config.yaml": "a: 1\n", "other.yaml": "a: 2\n"}, "config.yaml"),
        ({"other.yaml": "a: 1\n"}, None),
        ({"train_x.yaml": "a: 1\n", "train_x.resolved.yaml": "a: 2\n"}, "train_x.yaml"),
        ({"config.yaml": "a: 1\n", "train_x.yaml": "a: 2\n"}, None),
        (
            {
                "config.yaml": "multimodal_io: {text: {}, discrete_audio: {}}\n",
                "train_x.yaml": "multimodal_io: {discrete_audio: {}, text: {}}\n",
            },
            None,
        ),
        ({"meta.yaml": "schema_version: 1\n"}, None),
    ],
    ids=[
        "sft",
        "base",
        "unrelated file ignored",
        "unrelated file only",
        "resolved",
        "different",
        "reordered",
        "no config",
    ],
)
def test_espnet2_and_espnet3_choose_the_same_train_config(tmp_path, files, expected):
    """`_one_yaml` exists in both packages; the two copies must agree."""
    from espnet2.bin import speechlm_inference as espnet2_mod

    for name, content in files.items():
        (tmp_path / name).write_text(content)

    for module in (espnet2_mod, mod):
        if expected is None:
            with pytest.raises(FileNotFoundError, match="train_config="):
                module._one_yaml(tmp_path)
        else:
            assert module._one_yaml(tmp_path).name == expected


def test_local_from_pretrained_falls_back_to_sdpa_on_cpu(tmp_path, monkeypatch):
    from espnet3.systems.speechlm.src import model as job_types
    from espnet3.systems.speechlm.src.utils import checkpoint_utils

    (tmp_path / "model.pt").write_bytes(b"")
    (tmp_path / "train.yaml").write_text(
        "job_type: speechlm\n"
        "model:\n"
        "  model_conf:\n"
        "    attn_implementation: flash_attention_3\n"
        "multimodal_io:\n"
        "  continuous_audio:\n"
        "    attn_implementation: flash_attention_3\n"
    )
    (tmp_path / "inference.yaml").write_text("dtype: bfloat16\n")

    model = MagicMock()
    model.to.return_value.eval.return_value = model
    template = MagicMock()
    template.return_value.build_model.return_value = model
    monkeypatch.setattr(job_types, "_all_job_types", {"speechlm": template})
    monkeypatch.setattr(checkpoint_utils, "load_checkpoint", lambda m, path: m)

    LocalBagpiper.from_pretrained(tmp_path, device="cpu")
    loaded_cfg = template.call_args.args[0]
    assert loaded_cfg["model"]["model_conf"]["attn_implementation"] == "sdpa"
    assert (
        loaded_cfg["multimodal_io"]["continuous_audio"]["attn_implementation"] == "sdpa"
    )

    # Explicit attn_implementation override is preserved verbatim
    LocalBagpiper.from_pretrained(tmp_path, device="cpu", attn_implementation="eager")
    explicit_cfg = template.call_args.args[0]
    assert explicit_cfg["model"]["model_conf"]["attn_implementation"] == "eager"
    assert (
        explicit_cfg["multimodal_io"]["continuous_audio"]["attn_implementation"]
        == "eager"
    )


def test_fallback_attention_handles_cuda_capabilities(monkeypatch):
    import transformers.utils as tf_utils

    fa3_cfg = {"model": {"model_conf": {"attn_implementation": "flash_attention_3"}}}
    fa2_cfg = {"model": {"model_conf": {"attn_implementation": "flash_attention_2"}}}
    sdpa_cfg = {"model": {"model_conf": {"attn_implementation": "sdpa"}}}

    assert mod._fallback_attention(sdpa_cfg, "cuda:0") is None
    assert mod._fallback_attention(fa3_cfg, "cpu") == "sdpa"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert mod._fallback_attention(fa3_cfg, "cuda:0") == "sdpa"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        tf_utils, "is_flash_attn_3_available", lambda: True, raising=False
    )
    monkeypatch.setattr(
        tf_utils, "is_flash_attn_2_available", lambda: False, raising=False
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 0))
    assert mod._fallback_attention(fa3_cfg, "cuda:0") == "sdpa"
    assert mod._fallback_attention(fa2_cfg, "cuda:0") == "sdpa"

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    assert mod._fallback_attention(fa3_cfg, "cuda:0") is None


def test_local_from_pretrained_skips_base_weights_and_stereo_audio(
    tmp_path, monkeypatch
):
    from espnet3.systems.speechlm.src import model as job_types
    from espnet3.systems.speechlm.src.utils import checkpoint_utils

    (tmp_path / "model.pt").write_bytes(b"")
    (tmp_path / "train.yaml").write_text("job_type: speechlm\n")
    (tmp_path / "inference.yaml").write_text("dtype: bfloat16\n")

    model = MagicMock()
    model.to.return_value.eval.return_value = model
    template = MagicMock()
    template.return_value.build_model.return_value = model
    monkeypatch.setattr(job_types, "_all_job_types", {"speechlm": template})
    monkeypatch.setattr(checkpoint_utils, "load_checkpoint", lambda m, path: m)

    LocalBagpiper.from_pretrained(tmp_path, device="cpu")
    assert template.call_args.kwargs == {"is_train": False, "load_pretrained": False}

    # Stereo audio becomes channels-first
    wav = tmp_path / "stereo.wav"
    sf.write(wav, np.zeros((800, 2), dtype="float32"), 16000)
    _, _, (array, rate) = mod._dialogue_turn(("user", "audio", str(wav)))
    assert array.shape == (2, 800)
    assert rate == 16000
