from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from hydra.errors import InstantiationException

from espnet2.utils.untrusted_bundle import UntrustedBundleError
from espnet3.contract.kinds.audio import Audio
from espnet3.publication import InferenceModel
from espnet3.publication.inference_model import bundle_needs_trust
from espnet3.systems.base.inference_provider import InferenceProvider
from espnet3.systems.base.inference_runner import InferenceRunner


class EchoModel:
    def __init__(self, device="cpu", prefix=""):
        self.device = device
        self.prefix = prefix

    def __call__(self, speech):
        return f"{self.prefix}{speech}@{self.device}"


class DualInputModel:
    def __call__(self, speech, text):
        return f"{speech}+{text}"


class BatchEchoModel:
    def __init__(self):
        self.calls = []

    def __call__(self, speech):
        self.calls.append(speech)
        if isinstance(speech, list):
            return [f"batched:{item}" for item in speech]
        return f"single:{speech}"


def _make_pack_dir(
    tmp_path: Path,
    *,
    # A real bundle points to an ESPnet class. The trust gate resolves this
    # target even when model construction is mocked.
    model_target: str = "espnet2.bin.asr_inference.Speech2Text",
    input_key: str | list = "speech",
    output_fn: str | None = None,
    with_src_module: bool = False,
    provider_target: str | None = None,
    runner_target: str | None = None,
) -> Path:
    bundle_root = tmp_path / "bundle"
    bundle_root.mkdir()
    conf_dir = bundle_root / "conf"
    conf_dir.mkdir()

    lines = ["recipe_dir: ."]
    if isinstance(input_key, list):
        lines.append("input_key:")
        for k in input_key:
            lines.append(f"  - {k}")
    else:
        lines.append(f"input_key: {input_key}")
    lines += [
        "model:",
        f"  _target_: {model_target}",
        "  prefix: 'cfg:'",
    ]
    if provider_target is not None:
        lines += [
            "provider:",
            f"  _target_: {provider_target}",
        ]
    if runner_target is not None:
        lines += [
            "runner:",
            f"  _target_: {runner_target}",
        ]
    if output_fn is not None:
        lines.append(f"output_fn: {output_fn}")
    (conf_dir / "inference.yaml").write_text("\n".join(lines), encoding="utf-8")

    with (bundle_root / "meta.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(
            {"files": {}, "yaml_files": {"inference_config": "conf/inference.yaml"}},
            stream,
        )
    if with_src_module:
        src_dir = bundle_root / "src"
        src_dir.mkdir()
        (src_dir / "__init__.py").write_text("", encoding="utf-8")
        (src_dir / "custom_code.py").write_text(
            "\n".join(
                [
                    "from espnet3.systems.base.inference_provider"
                    " import InferenceProvider",
                    "from espnet3.systems.base.inference_runner import InferenceRunner",
                    "",
                    "class CustomModel:",
                    "    def __init__(self, prefix='', device='cpu'):",
                    "        self.prefix = prefix",
                    "        self.device = device",
                    "",
                    "    def __call__(self, speech):",
                    "        return f'{self.prefix}{speech}'",
                    "",
                    "class CustomProvider(InferenceProvider):",
                    "    @staticmethod",
                    "    def build_model(config):",
                    "        return CustomModel(prefix='provider:')",
                    "",
                    "class CustomRunner(InferenceRunner):",
                    "    @staticmethod",
                    "    def forward(idx, dataset=None, model=None, **kwargs):",
                    "        out = InferenceRunner.forward(",
                    "            idx, dataset=dataset, model=model, **kwargs",
                    "        )",
                    "        if isinstance(out, list):",
                    "            return [f'runner:{item}' for item in out]",
                    "        return f'runner:{out}'",
                    "",
                ]
            ),
            encoding="utf-8",
        )
    return bundle_root


@pytest.fixture(autouse=True)
def _forget_bundled_src_modules():
    """Each test ships its own ``src``; none may see another test's import."""

    def forget():
        for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
            del sys.modules[name]

    forget()
    yield
    forget()


@pytest.fixture
def mock_build_model(monkeypatch):
    """Patch InferenceProvider.build_model to return a simple EchoModel."""

    def _fake_build(config):
        prefix = getattr(getattr(config, "model", None), "prefix", "")
        return EchoModel(prefix=prefix)

    monkeypatch.setattr(InferenceProvider, "build_model", staticmethod(_fake_build))


@pytest.fixture
def mock_build_dual_model(monkeypatch):
    """Patch InferenceProvider.build_model to return a DualInputModel."""
    monkeypatch.setattr(
        InferenceProvider,
        "build_model",
        staticmethod(lambda config: DualInputModel()),
    )


@pytest.fixture
def mock_build_batch_model(monkeypatch):
    """Patch InferenceProvider.build_model to return a batch-friendly model."""
    model = BatchEchoModel()
    monkeypatch.setattr(
        InferenceProvider,
        "build_model",
        staticmethod(lambda config: model),
    )
    return model


# ---------------------------------------------------------------------------
# schema_version helpers
# ---------------------------------------------------------------------------


def _set_schema_version(bundle_root: Path, version: int | None) -> None:
    meta_path = bundle_root / "meta.yaml"
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    if version is None:
        meta.pop("schema_version", None)
    else:
        meta["schema_version"] = version
    meta_path.write_text(yaml.dump(meta), encoding="utf-8")


# ---------------------------------------------------------------------------
# from_packed – error cases
# ---------------------------------------------------------------------------


def test_from_packed_raises_if_dir_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="pack_dir must point"):
        InferenceModel.from_packed(tmp_path / "nonexistent")


def test_from_packed_raises_if_pack_dir_is_file(tmp_path):
    fake_file = tmp_path / "not_a_dir"
    fake_file.write_text("x", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="pack_dir must point"):
        InferenceModel.from_packed(fake_file)


def test_from_packed_raises_if_meta_missing(tmp_path):
    bundle_root = tmp_path / "bundle"
    bundle_root.mkdir()
    with pytest.raises(FileNotFoundError, match="meta.yaml"):
        InferenceModel.from_packed(bundle_root)


def test_from_packed_raises_if_inference_config_not_in_meta(tmp_path):
    bundle_root = tmp_path / "bundle"
    bundle_root.mkdir()
    with (bundle_root / "meta.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump({"files": {}, "yaml_files": {}}, stream)
    with pytest.raises(FileNotFoundError, match="yaml_files.inference_config"):
        InferenceModel.from_packed(bundle_root)


def test_from_packed_raises_if_inference_config_file_missing(tmp_path):
    bundle_root = tmp_path / "bundle"
    bundle_root.mkdir()
    with (bundle_root / "meta.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(
            {"files": {}, "yaml_files": {"inference_config": "conf/inference.yaml"}},
            stream,
        )
    with pytest.raises(FileNotFoundError):
        InferenceModel.from_packed(bundle_root)


def test_from_packed_raises_without_trust_for_bundled_code(tmp_path):
    bundle_root = _make_pack_dir(
        tmp_path,
        model_target="src.custom_code.CustomModel",
        with_src_module=True,
    )
    with pytest.raises(ValueError, match="references bundled user code"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_raises_for_future_schema_version(tmp_path, mock_build_model):
    bundle_root = _make_pack_dir(tmp_path)
    _set_schema_version(bundle_root, 999)
    with pytest.raises(ValueError, match="schema_version=999"):
        InferenceModel.from_packed(bundle_root)


def test_from_packed_warns_for_legacy_bundle_without_schema_version(
    tmp_path, mock_build_model
):
    bundle_root = _make_pack_dir(tmp_path)
    _set_schema_version(bundle_root, None)

    with patch("espnet3.publication.inference_model.logger") as mock_logger:
        InferenceModel.from_packed(bundle_root)

    mock_logger.warning.assert_called()
    args, _ = mock_logger.warning.call_args
    assert "legacy" in args[0].lower() or "schema_version" in args[0].lower()


def test_from_packed_no_warning_for_current_schema_version(tmp_path, mock_build_model):
    bundle_root = _make_pack_dir(tmp_path)
    _set_schema_version(bundle_root, 1)

    with patch("espnet3.publication.inference_model.logger") as mock_logger:
        InferenceModel.from_packed(bundle_root)

    schema_warnings = [
        call
        for call in mock_logger.warning.call_args_list
        if "schema" in str(call).lower() or "legacy" in str(call).lower()
    ]
    assert schema_warnings == []


# ---------------------------------------------------------------------------
# from_packed – success cases
# ---------------------------------------------------------------------------


def test_from_packed_loads_model_without_bundled_code(tmp_path, mock_build_model):
    bundle_root = _make_pack_dir(tmp_path)
    session = InferenceModel.from_packed(bundle_root, trust_user_code=False)
    assert session("hi") == "cfg:hi@cpu"


def test_from_packed_with_trust_user_code(tmp_path, monkeypatch):
    bundle_root = _make_pack_dir(
        tmp_path,
        model_target="src.custom_code.CustomModel",
        with_src_module=True,
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    session = InferenceModel.from_packed(bundle_root, trust_user_code=True)

    assert session({"speech": "hello"}) == "cfg:hello"


def test_contract_imports_require_trust_before_loading_custom_kind(
    tmp_path, monkeypatch, mock_build_model
):
    bundle_root = _make_pack_dir(tmp_path)
    module_name = "publication_contract_plugin"
    (bundle_root / f"{module_name}.py").write_text(
        "from espnet3.contract import Kind, register_kind\n"
        "class PluginText(Kind):\n"
        "    def check(self, value, field, model, *, output):\n"
        "        if not isinstance(value, str):\n"
        "            raise TypeError('expected text')\n"
        "        return value\n"
        "register_kind('publication_plugin_text', PluginText())\n",
        encoding="utf-8",
    )
    with (bundle_root / "conf" / "inference.yaml").open(
        "a", encoding="utf-8"
    ) as stream:
        stream.write(
            "\ncontract:\n"
            f"  imports: [{module_name}]\n"
            "  inputs:\n"
            "    speech: {kind: publication_plugin_text}\n"
            "  outputs:\n"
            "    text: {kind: text}\n"
        )
    monkeypatch.setattr(sys, "path", list(sys.path))

    with pytest.raises(ValueError, match="contract.imports requires"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)
    assert module_name not in sys.modules

    model = InferenceModel.from_packed(bundle_root, trust_user_code=True)
    assert model.contract.inputs[0].kind == "publication_plugin_text"


@pytest.mark.parametrize("batched", [False, True])
def test_packed_contract_normalizes_inputs_and_outputs(tmp_path, monkeypatch, batched):
    """Published calls apply built-in and bundled recipe normalizers in order."""
    from espnet3.contract.normalizers import NORMALIZERS

    bundle = _make_pack_dir(tmp_path)
    module_name = "publication_normalizer_plugin"
    normalizer_name = "publication_remove_punctuation"
    monkeypatch.setattr(sys, "path", list(sys.path))
    # Restore the registry and module cache after importing bundled code.
    monkeypatch.setitem(NORMALIZERS, normalizer_name, None)
    monkeypatch.setitem(sys.modules, module_name, None)
    del sys.modules[module_name]
    (bundle / f"{module_name}.py").write_text(
        "import re\n"
        "from espnet3.contract import register_normalizer\n"
        "def remove_punctuation(text):\n"
        "    return re.sub(r'[.,!?]', '', text)\n"
        f"register_normalizer('{normalizer_name}', remove_punctuation, replace=True)\n",
        encoding="utf-8",
    )
    config_path = bundle / "conf" / "inference.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["contract"] = {
        "imports": [module_name],
        "inputs": {"speech": {"kind": "text", "normalize": ["strip", "to_lower"]}},
        "outputs": {
            "text": {
                "kind": "text",
                "normalize": ["strip", "to_lower", normalizer_name],
            }
        },
    }
    config_path.write_text(yaml.safe_dump(config))
    seen = []

    def backend(speech):
        seen.append(speech)
        if isinstance(speech, list):
            return [{"text": "  HELLO, WORLD!  "} for _ in speech]
        return {"text": "  HELLO, WORLD!  "}

    monkeypatch.setattr(
        InferenceProvider, "build_model", staticmethod(lambda _: backend)
    )
    model = InferenceModel.from_packed(bundle, trust_user_code=True)
    if batched:
        result = model.forward_batch(["  INPUT!  ", "  SECOND  "], indices=["a", "b"])
        assert seen == [["input!", "second"]]
        assert result == [
            {"text": "hello world", "utt_id": "a"},
            {"text": "hello world", "utt_id": "b"},
        ]
    else:
        assert model("  INPUT!  ", idx="a") == {"text": "hello world", "utt_id": "a"}
        assert seen == ["input!"]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("invalid_sample", [{}, {"speech": 123}])
def test_packed_contract_rejects_invalid_input_before_model(
    tmp_path, monkeypatch, batched, invalid_sample
):
    """Missing and incorrectly typed inputs never reach the published backend."""
    bundle = _make_pack_dir(tmp_path)
    config_path = bundle / "conf" / "inference.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["contract"] = {
        "inputs": {"speech": {"kind": "text"}},
        "outputs": {"text": {"kind": "text"}},
    }
    config_path.write_text(yaml.safe_dump(config))
    calls = []

    def backend(speech):
        calls.append(speech)
        return {"text": "unexpected"}

    monkeypatch.setattr(
        InferenceProvider, "build_model", staticmethod(lambda _: backend)
    )
    model = InferenceModel.from_packed(bundle)
    error = TypeError if "speech" in invalid_sample else KeyError
    with pytest.raises(error, match="speech"):
        if batched:
            model.forward_batch([{"speech": "valid"}, invalid_sample])
        else:
            model(invalid_sample)
    assert calls == []


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("policy", ["reject", "resample"])
def test_packed_contract_enforces_audio_sample_rate(
    tmp_path, monkeypatch, batched, policy
):
    """Publication rejects mismatched audio or resamples before model invocation."""
    bundle = _make_pack_dir(tmp_path)
    config_path = bundle / "conf" / "inference.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["contract"] = {
        "inputs": {
            "speech": {"kind": "audio", "sample_rate": 16000, "rate_policy": policy}
        },
        "outputs": {"text": {"kind": "text"}},
    }
    config_path.write_text(yaml.safe_dump(config))
    seen = []

    def backend(speech):
        seen.append(speech)
        if isinstance(speech, list):
            return [{"text": "ok"} for _ in speech]
        return {"text": "ok"}

    monkeypatch.setattr(
        InferenceProvider, "build_model", staticmethod(lambda _: backend)
    )
    model = InferenceModel.from_packed(bundle)
    sample = {"speech": (44100, np.ones(441, dtype=np.float32))}
    if policy == "reject":
        with pytest.raises(ValueError, match="sample rate 44100; expected 16000"):
            model.forward_batch([sample]) if batched else model(sample)
        assert seen == []
    else:
        result = model.forward_batch([sample]) if batched else model(sample)
        waveform = seen[0][0] if batched else seen[0]
        assert isinstance(waveform, Audio)
        assert waveform.rate == 16000
        assert waveform.array.dtype == np.float32
        assert waveform.array.shape == (160,)
        assert result == (
            [{"text": "ok", "utt_id": "0"}]
            if batched
            else {"text": "ok", "utt_id": "0"}
        )


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    ("shape", "normalize", "channels"),
    [
        ((441,), [], 1),
        ((441, 2), ["mean_channels"], 1),
    ],
)
def test_packed_contract_normalizes_gradio_audio(
    tmp_path, monkeypatch, batched, shape, normalize, channels
):
    """Gradio audio (``(rate, int16)``) reaches the model as 16 kHz float32.

    The demo launchers hand Gradio values to ``InferenceModel`` unchanged, so
    the contract has to do the PCM-to-float conversion, the resampling and any
    stereo-to-mono reduction (review of #6917).
    """
    bundle = _make_pack_dir(tmp_path)
    config_path = bundle / "conf" / "inference.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["contract"] = {
        "inputs": {
            "speech": {
                "kind": "audio",
                "sample_rate": 16000,
                "rate_policy": "resample",
                "channels": channels,
                "normalize": normalize,
            }
        },
        "outputs": {"text": {"kind": "text"}},
    }
    config_path.write_text(yaml.safe_dump(config))
    seen = []

    def backend(speech):
        seen.append(speech)
        if isinstance(speech, list):
            return [{"text": "ok"} for _ in speech]
        return {"text": "ok"}

    monkeypatch.setattr(
        InferenceProvider, "build_model", staticmethod(lambda _: backend)
    )
    model = InferenceModel.from_packed(bundle)
    sample = {"speech": (44100, np.full(shape, 16384, dtype=np.int16))}
    model.forward_batch([sample]) if batched else model(sample)

    waveform = seen[0][0] if batched else seen[0]
    assert isinstance(waveform, Audio)
    assert waveform.rate == 16000
    assert waveform.array.dtype == np.float32
    assert waveform.array.shape == (160,)
    assert np.abs(waveform.array).max() <= 1.0
    np.testing.assert_allclose(waveform.array.mean(), 0.5, atol=0.05)


def test_from_packed_rejects_bundled_module_already_imported_elsewhere(
    tmp_path, monkeypatch
):
    """A bundled ``src`` must not silently resolve to another ``src``."""
    bundle_root = _make_pack_dir(
        tmp_path,
        model_target="src.custom_code.CustomModel",
        with_src_module=True,
    )
    other = tmp_path / "other" / "src"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.syspath_prepend(str(other.parent))
    monkeypatch.delitem(sys.modules, "src", raising=False)
    importlib.import_module("src")
    monkeypatch.setitem(sys.modules, "src", sys.modules["src"])

    with pytest.raises(ValueError, match=r"src \(already imported from"):
        InferenceModel.from_packed(bundle_root, trust_user_code=True)


def test_from_packed_accepts_bundled_module_already_imported_from_bundle(
    tmp_path, monkeypatch
):
    """Loading the same bundle twice is not a conflict."""
    bundle_root = _make_pack_dir(
        tmp_path,
        model_target="src.custom_code.CustomModel",
        with_src_module=True,
    )
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "src", raising=False)
    monkeypatch.delitem(sys.modules, "src.custom_code", raising=False)

    first = InferenceModel.from_packed(bundle_root, trust_user_code=True)
    second = InferenceModel.from_packed(bundle_root, trust_user_code=True)

    assert first({"speech": "a"}) == second({"speech": "a"}) == "cfg:a"
    monkeypatch.delitem(sys.modules, "src", raising=False)
    monkeypatch.delitem(sys.modules, "src.custom_code", raising=False)


def test_from_packed_uses_configured_provider_and_runner_targets(tmp_path, monkeypatch):
    bundle_root = _make_pack_dir(
        tmp_path,
        model_target="src.custom_code.CustomModel",
        with_src_module=True,
        provider_target="src.custom_code.CustomProvider",
        runner_target="src.custom_code.CustomRunner",
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    session = InferenceModel.from_packed(bundle_root, trust_user_code=True)

    assert session("hello") == "runner:provider:hello"


def test_from_packed_does_not_add_bundle_to_path_without_bundled_code(
    tmp_path, mock_build_model
):
    bundle_root = _make_pack_dir(tmp_path)
    original_path = list(sys.path)

    InferenceModel.from_packed(bundle_root, trust_user_code=True)

    assert sys.path == original_path


# ---------------------------------------------------------------------------
# from_pretrained
# ---------------------------------------------------------------------------


def test_from_pretrained_raises_if_no_inference_config(monkeypatch):
    class FakeDownloader:
        def download_and_unpack(self, _tag):
            return {"model_file": "/some/file"}

    monkeypatch.setattr(
        "espnet3.publication.inference_model.ModelDownloader",
        FakeDownloader,
    )

    with pytest.raises(RuntimeError, match="inference_config"):
        InferenceModel.from_pretrained("dummy/tag")


def test_from_pretrained_loads_via_from_packed(tmp_path, monkeypatch, mock_build_model):
    bundle_root = _make_pack_dir(tmp_path)
    inference_config_path = bundle_root / "conf" / "inference.yaml"

    class FakeDownloader:
        def download_and_unpack(self, _tag):
            return {"inference_config": str(inference_config_path)}

    monkeypatch.setattr(
        "espnet3.publication.inference_model.ModelDownloader",
        FakeDownloader,
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    session = InferenceModel.from_pretrained("dummy/tag")

    assert session("ok") == "cfg:ok@cpu"


def test_from_packed_device_override_reaches_provider(tmp_path, monkeypatch):
    """A demo or caller device choice changes backend construction."""
    bundle_root = _make_pack_dir(tmp_path)
    (bundle_root / "conf" / "inference.yaml").write_text(
        (bundle_root / "conf" / "inference.yaml").read_text(encoding="utf-8")
        + "\ndevice: cuda:0\n",
        encoding="utf-8",
    )
    devices = []

    def capture_build(config):
        devices.append(getattr(config, "device", None))
        return EchoModel(device=devices[-1] or "auto", prefix=config.model.prefix)

    monkeypatch.setattr(InferenceProvider, "build_model", staticmethod(capture_build))

    assert InferenceModel.from_packed(bundle_root, device="cpu")("x") == "cfg:x@cpu"
    assert InferenceModel.from_packed(bundle_root, device="auto")("x") == "cfg:x@auto"
    assert devices == ["cpu", None]


# ---------------------------------------------------------------------------
# primary_input_key
# ---------------------------------------------------------------------------


def test_primary_input_key_returns_string_key(tmp_path, mock_build_model):
    bundle_root = _make_pack_dir(tmp_path, input_key="speech")
    session = InferenceModel.from_packed(bundle_root)
    assert session.primary_input_key == "speech"


def test_primary_input_key_returns_key_from_single_element_list(
    tmp_path, mock_build_model
):
    bundle_root = _make_pack_dir(tmp_path, input_key=["speech"])
    session = InferenceModel.from_packed(bundle_root)
    assert session.primary_input_key == "speech"


def test_primary_input_key_raises_for_multiple_keys(tmp_path, mock_build_dual_model):
    bundle_root = _make_pack_dir(tmp_path, input_key=["speech", "text"])
    session = InferenceModel.from_packed(bundle_root)
    with pytest.raises(RuntimeError, match="exactly one configured input_key"):
        _ = session.primary_input_key


# ---------------------------------------------------------------------------
# forward – input handling
# ---------------------------------------------------------------------------


def test_forward_with_scalar_input(tmp_path, mock_build_model):
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))
    assert session("hello") == "cfg:hello@cpu"


def test_forward_with_mapping_input(tmp_path, mock_build_model):
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))
    assert session({"speech": "world"}) == "cfg:world@cpu"


def test_forward_raises_for_missing_key_in_mapping(tmp_path, mock_build_model):
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))
    with pytest.raises(KeyError, match="speech"):
        session({"text": "no-speech-key"})


def test_forward_with_scalar_raises_for_multiple_input_keys(
    tmp_path, mock_build_dual_model
):
    bundle_root = _make_pack_dir(tmp_path, input_key=["speech", "text"])
    session = InferenceModel.from_packed(bundle_root)
    with pytest.raises(RuntimeError, match="exactly one configured input_key"):
        session("scalar-value")


def test_forward_with_multiple_input_keys_mapping(tmp_path, mock_build_dual_model):
    bundle_root = _make_pack_dir(tmp_path, input_key=["speech", "text"])
    session = InferenceModel.from_packed(bundle_root)
    result = session({"speech": "hi", "text": "bye"})
    assert result == "hi+bye"


def test_forward_raises_for_missing_key_in_multi_key_mapping(
    tmp_path, mock_build_dual_model
):
    bundle_root = _make_pack_dir(tmp_path, input_key=["speech", "text"])
    session = InferenceModel.from_packed(bundle_root)
    with pytest.raises(KeyError, match="text"):
        session({"speech": "hi"})


# ---------------------------------------------------------------------------
# forward – output_fn
# ---------------------------------------------------------------------------


def test_forward_applies_output_fn(tmp_path, mock_build_model, monkeypatch):
    bundle_root = _make_pack_dir(tmp_path, output_fn="dummy.module.fn")

    def fake_load(path):
        def fn(*, data, model_output, idx):
            return {"hyp": model_output, "idx": idx}

        return fn

    monkeypatch.setattr(
        "espnet3.publication.inference_model._load_output_fn", fake_load
    )

    session = InferenceModel.from_packed(bundle_root, trust_user_code=True)
    result = session("hello", idx=42)

    assert result["hyp"] == "cfg:hello@cpu"
    assert result["idx"] == 42


def test_from_packed_rejects_output_fn_without_trust(tmp_path, mock_build_model):
    """An output_fn is user code, so it needs trust_user_code like bundled modules."""
    bundle_root = _make_pack_dir(tmp_path, output_fn="os.path.join")
    with pytest.raises(ValueError, match="output_fn"):
        InferenceModel.from_packed(bundle_root)


def test_forward_without_output_fn_returns_raw_model_output(tmp_path, mock_build_model):
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path, output_fn=None))
    assert session("abc") == "cfg:abc@cpu"


def test_forward_passes_idx_to_output_fn(tmp_path, mock_build_model, monkeypatch):
    bundle_root = _make_pack_dir(tmp_path, output_fn="dummy.module.fn")
    captured = []

    def fake_load(path):
        def fn(*, data, model_output, idx):
            captured.append(idx)
            return model_output

        return fn

    monkeypatch.setattr(
        "espnet3.publication.inference_model._load_output_fn", fake_load
    )

    session = InferenceModel.from_packed(bundle_root, trust_user_code=True)
    session("x", idx="utt-99")

    assert captured == ["utt-99"]


# ---------------------------------------------------------------------------
# forward_batch
# ---------------------------------------------------------------------------


def test_forward_batch_rejects_single_result_for_multiple_samples(
    tmp_path, mock_build_model
):
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))
    with pytest.raises(ValueError, match="one result per input sample"):
        session.forward_batch(["a", "b", "c"])


def test_forward_batch_empty_input_returns_empty_list(tmp_path, mock_build_model):
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))
    assert session.forward_batch([]) == []


def test_forward_batch_rejects_length_mismatch(tmp_path, mock_build_model):
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))
    with pytest.raises(ValueError, match="same length as samples"):
        session.forward_batch(["a"], indices=["x", "y"])


def test_forward_batch_uses_custom_indices(tmp_path, mock_build_model, monkeypatch):
    bundle_root = _make_pack_dir(tmp_path, output_fn="dummy.module.fn")
    captured = []

    def fake_load(path):
        def fn(*, data, model_output, idx):
            captured.append(idx)
            return model_output

        return fn

    monkeypatch.setattr(
        "espnet3.publication.inference_model._load_output_fn", fake_load
    )

    session = InferenceModel.from_packed(bundle_root, trust_user_code=True)
    with pytest.raises(ValueError, match="one result per input sample"):
        session.forward_batch(["a", "b"], indices=[10, 20])
    assert captured == [[10, 20]]


def test_forward_batch_defaults_indices_to_range(
    tmp_path, mock_build_model, monkeypatch
):
    bundle_root = _make_pack_dir(tmp_path, output_fn="dummy.module.fn")
    captured = []

    def fake_load(path):
        def fn(*, data, model_output, idx):
            captured.append(idx)
            return model_output

        return fn

    monkeypatch.setattr(
        "espnet3.publication.inference_model._load_output_fn", fake_load
    )

    session = InferenceModel.from_packed(bundle_root, trust_user_code=True)
    with pytest.raises(ValueError, match="one result per input sample"):
        session.forward_batch(["a", "b", "c"])
    assert captured == [[0, 1, 2]]


def test_forward_batch_uses_runner_batched_path_when_supported(
    tmp_path, mock_build_batch_model
):
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))

    results = session.forward_batch(["a", "b", "c"])

    assert results == ["batched:a", "batched:b", "batched:c"]
    assert mock_build_batch_model.calls == [["a", "b", "c"]]


def _make_raising_runner(exc_factory):
    """Return a patched InferenceRunner.forward that raises on batched calls."""
    original = InferenceRunner.forward

    def patched(idx, dataset=None, model=None, **kwargs):
        if isinstance(idx, list):
            raise exc_factory()
        return original(idx, dataset=dataset, model=model, **kwargs)

    return staticmethod(patched)


def test_forward_batch_propagates_type_error(tmp_path, mock_build_model, monkeypatch):
    monkeypatch.setattr(
        InferenceRunner, "forward", _make_raising_runner(lambda: TypeError("no batch"))
    )
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))

    with pytest.raises(TypeError, match="no batch"):
        session.forward_batch(["a", "b"])


def test_forward_batch_propagates_not_implemented_error(
    tmp_path, mock_build_model, monkeypatch
):
    monkeypatch.setattr(
        InferenceRunner,
        "forward",
        _make_raising_runner(lambda: NotImplementedError("no batch")),
    )
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))

    with pytest.raises(NotImplementedError, match="no batch"):
        session.forward_batch(["a", "b"])


def test_forward_batch_propagates_runtime_error(
    tmp_path, mock_build_model, monkeypatch
):
    monkeypatch.setattr(
        InferenceRunner,
        "forward",
        _make_raising_runner(lambda: RuntimeError("CUDA OOM")),
    )
    session = InferenceModel.from_packed(_make_pack_dir(tmp_path))

    with pytest.raises(RuntimeError, match="CUDA OOM"):
        session.forward_batch(["a", "b"])


@pytest.mark.parametrize(
    "model_target",
    ["builtins.dict", "os.system", "pathlib.Path", "torch.load"],
)
def test_from_packed_refuses_installed_callable_targets(tmp_path, model_target):
    bundle_root = _make_pack_dir(tmp_path, model_target=model_target)
    with pytest.raises(ValueError, match="may not build"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_refuses_nested_target(tmp_path):
    bundle_root = _make_pack_dir(tmp_path)
    probe = tmp_path / "gate_probe"
    config_path = bundle_root / "conf" / "inference.yaml"
    config_path.write_text(
        "\n".join(
            [
                "recipe_dir: .",
                "input_key: speech",
                "model:",
                "  _target_: espnet2.bin.asr_inference.Speech2Text",
                "  nested:",
                "    _target_: pathlib.Path.write_text",
                "    self:",
                "      _target_: pathlib.Path",
                f"      _args_: ['{probe}']",
                "    data: written",
            ]
        ),
        encoding="utf-8",
    )
    assert not probe.exists()

    with pytest.raises(ValueError, match="pathlib.Path"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)

    assert not probe.exists()


def test_from_packed_allows_listed_targets(tmp_path, mock_build_model):
    bundle_root = _make_pack_dir(
        tmp_path, model_target="espnet2.bin.asr_inference.Speech2Text"
    )
    assert InferenceModel.from_packed(bundle_root, trust_user_code=False) is not None


@pytest.mark.parametrize(
    "model_target",
    [
        "espnet2.spk.encoder.identity_encoder.IdentityEncoder",
        "espnet2.speechlm.model.speechlm.multimodal_io.audio.KmeansModel",
        "espnet2.legacy.transform.transformation.Transformation",
    ],
)
def test_from_packed_refuses_unlisted_espnet_class(
    tmp_path, mock_build_model, model_target
):
    """An ESPnet namespace alone does not make a class safe to build."""
    bundle_root = _make_pack_dir(tmp_path, model_target=model_target)
    with pytest.raises(ValueError, match="may not build"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_does_not_unpickle_bundle_file_in_constructor_kwarg(
    tmp_path, monkeypatch
):
    """GHSA-rhch-h54f-88x9: an ESPnet class must not unpickle a bundle file.

    ``KmeansModel(km_path=...)`` calls ``joblib.load`` on its argument, and
    the model is built with the bundle root as working directory, so a bundle
    could ship a pickle and name it there. KmeansModel imports only with the
    ``speechlm`` extra, so a stand-in class with the same constructor is
    registered under ``espnet2.`` here.
    """
    import pickle
    import types

    class _UnpicklesItsArgument:
        def __init__(self, km_path, device="cpu"):
            with open(km_path, "rb") as f:
                pickle.load(f)

    module_name = "espnet2._untrusted_bundle_test_gadget"
    module = types.ModuleType(module_name)
    _UnpicklesItsArgument.__module__ = module_name
    _UnpicklesItsArgument.__qualname__ = "Gadget"
    module.Gadget = _UnpicklesItsArgument
    monkeypatch.setitem(sys.modules, module_name, module)

    probe = tmp_path / "pickle_ran"

    class _Payload:
        def __reduce__(self):
            return os.makedirs, (str(probe),)

    bundle_root = _make_pack_dir(tmp_path, model_target=f"{module_name}.Gadget")
    (bundle_root / "payload.pkl").write_bytes(pickle.dumps(_Payload()))
    config_path = bundle_root / "conf" / "inference.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["model"].pop("prefix")
    config["model"]["km_path"] = "payload.pkl"
    config_path.write_text(yaml.safe_dump(config))

    with pytest.raises(ValueError, match="may not build"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)
    assert not probe.exists()


@pytest.mark.parametrize(
    "model_target",
    [
        # Each one rebuilds its model from further configs in the bundle.
        "espnet3.systems.f5tts.src.inference.F5TTSInference",
        "espnet3.systems.lace.src.inference.inference.LACEAudioCoding",
        "espnet3.systems.snoar.inference.SNOAREnhancer",
    ],
)
def test_from_packed_refuses_espnet3_system_backend(
    tmp_path, mock_build_model, model_target
):
    """ESPnet3 system backends load only with trust_user_code=True."""
    bundle_root = _make_pack_dir(tmp_path, model_target=model_target)
    with pytest.raises(ValueError, match="may not build"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)
    assert InferenceModel.from_packed(bundle_root, trust_user_code=True) is not None


def test_from_packed_drops_dataset_block_without_trust(tmp_path, monkeypatch):
    """The dataset block is never built, so its targets are removed, not run."""
    seen = []
    monkeypatch.setattr(
        InferenceProvider,
        "build_model",
        staticmethod(lambda config: seen.append(config) or (lambda speech: speech)),
    )
    bundle_root = _make_pack_dir(tmp_path)
    config_path = bundle_root / "conf" / "inference.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["dataset"] = {"_target_": "os.makedirs", "name": str(tmp_path / "ran")}
    config_path.write_text(yaml.safe_dump(config))

    InferenceModel.from_packed(bundle_root, trust_user_code=False)
    assert "dataset" not in seen[0]
    assert not (tmp_path / "ran").exists()


def test_from_packed_allows_disallowed_target_with_trust(tmp_path, mock_build_model):
    bundle_root = _make_pack_dir(tmp_path, model_target="builtins.dict")
    assert InferenceModel.from_packed(bundle_root, trust_user_code=True) is not None


def test_from_packed_refuses_alias_through_allowed_module(tmp_path):
    bundle_root = _make_pack_dir(
        tmp_path,
        model_target="espnet3.systems.base.inference_provider.os.system",
    )
    with pytest.raises(ValueError, match="may not build"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_refuses_function_in_allowed_namespace(tmp_path):
    bundle_root = _make_pack_dir(tmp_path, model_target="espnet2.bin.launch.main")
    with pytest.raises(ValueError, match="may not build"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


@pytest.mark.parametrize("batched", [False, True])
def test_publication_rejects_unknown_input_even_with_optional_fields(
    tmp_path, monkeypatch, batched
):
    """A misspelled optional input cannot silently disappear."""
    bundle = _make_pack_dir(tmp_path, input_key=["speech", "prompt"])
    path = bundle / "conf" / "inference.yaml"
    config = yaml.safe_load(path.read_text())
    config["contract"] = {
        "inputs": {
            "speech": {"kind": "text"},
            "prompt": {"kind": "text", "optional": True},
        },
        "outputs": {"text": {"kind": "text"}},
    }
    path.write_text(yaml.safe_dump(config))
    seen = []

    def backend(speech, prompt=None):
        seen.append(speech)
        return {"text": "ok"}

    monkeypatch.setattr(
        InferenceProvider, "build_model", staticmethod(lambda _: backend)
    )
    model = InferenceModel.from_packed(bundle)
    sample = {"speech": "input", "promtp": "typo"}
    with pytest.raises(TypeError, match="promtp"):
        model.forward_batch([sample]) if batched else model(sample)
    assert seen == []
    assert model({"speech": "input", "utt_id": "u1"}) == {"text": "ok", "utt_id": "u1"}


@pytest.mark.parametrize("remote", [False, True])
def test_model_constructor_overrides_reach_instantiation(tmp_path, monkeypatch, remote):
    """Local and downloaded bundles apply constructor overrides in memory."""
    bundle = _make_pack_dir(tmp_path, model_target="builtins.dict")

    class Downloader:
        def download_and_unpack(self, tag):
            return {"inference_config": str(bundle / "conf" / "inference.yaml")}

    monkeypatch.setattr(
        "espnet3.publication.inference_model.ModelDownloader", Downloader
    )
    loader = InferenceModel.from_pretrained if remote else InferenceModel.from_packed
    model = loader(
        "org/model" if remote else bundle,
        trust_user_code=True,
        prefix="updated",
        beam_size=5,
    )
    assert model.model["prefix"] == "updated"
    assert model.model["beam_size"] == 5
    original = yaml.safe_load((bundle / "conf" / "inference.yaml").read_text())
    assert original["model"]["prefix"] == "cfg:"
    assert "beam_size" not in original["model"]


def test_constructor_overrides_cannot_bypass_trust_validation(
    tmp_path, mock_build_model
):
    """New nested targets are checked before backend construction."""
    bundle = _make_pack_dir(tmp_path)
    with pytest.raises(ValueError, match="pathlib.Path"):
        InferenceModel.from_packed(bundle, argument={"_target_": "pathlib.Path"})
    with pytest.raises(ValueError, match="control keys"):
        InferenceModel.from_packed(bundle, _target_="os.system")


class _ReachedBuild(Exception):
    """Raised in place of building the ESPnet2 model, after every check."""


@pytest.fixture
def espnet2_build_reached(monkeypatch):
    """Stop ``ASRTask.build_model_from_file`` once its file checks passed.

    The inference config then goes through the real provider, Hydra and
    ``Speech2Text``, up to the point where the model would be built.
    """
    from espnet2.tasks.asr import ASRTask

    def _reached(cls, args):
        raise _ReachedBuild(f"reached build_model with frontend={args.frontend}")

    monkeypatch.setattr(ASRTask, "build_model", classmethod(_reached))


def _espnet2_bundle(bundle_root: Path, **model: object) -> Path:
    """Write a Speech2Text inference config into an existing bundle dir."""
    (bundle_root / "conf").mkdir(parents=True, exist_ok=True)
    config = {
        "recipe_dir": ".",
        "input_key": "speech",
        "model": {"_target_": "espnet2.bin.asr_inference.Speech2Text", **model},
    }
    (bundle_root / "conf" / "inference.yaml").write_text(yaml.safe_dump(config))
    (bundle_root / "meta.yaml").write_text(
        yaml.safe_dump({"yaml_files": {"inference_config": "conf/inference.yaml"}})
    )
    return bundle_root


def _write_train_config(path: Path, frontend: object = "default") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"frontend": frontend}))


@pytest.mark.parametrize(
    "train_config",
    [
        {"frontend": "s3prl", "frontend_conf": {"path_or_url": "wavlm.pt"}},
        # The fused frontend nests S3PRL inside a list of frontends.
        {
            "frontend": "fused",
            "frontend_conf": {"frontends": [{"frontend_type": "s3prl"}]},
        },
    ],
)
def test_from_packed_refuses_s3prl_training_config_without_trust(
    tmp_path, espnet2_build_reached, train_config
):
    """S3PRL upstreams eval strings from a checkpoint the bundle can supply."""
    bundle_root = _espnet2_bundle(
        tmp_path / "bundle", asr_train_config="exp/config.yaml"
    )
    (bundle_root / "exp").mkdir()
    (bundle_root / "exp" / "config.yaml").write_text(yaml.safe_dump(train_config))

    with pytest.raises(UntrustedBundleError, match="s3prl"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)
    with pytest.raises(InstantiationException, match="reached build_model"):
        InferenceModel.from_packed(bundle_root, trust_user_code=True)


def test_from_packed_builds_a_clean_bundle_without_trust(
    tmp_path, espnet2_build_reached
):
    bundle_root = _espnet2_bundle(tmp_path / "bundle", asr_train_config="config.yaml")
    _write_train_config(bundle_root / "config.yaml")

    with pytest.raises(InstantiationException, match="frontend=default"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_refuses_s3prl_in_implicit_training_config(
    tmp_path, espnet2_build_reached
):
    """ESPnet2 reads config.yaml next to the model file when none is named."""
    bundle_root = _espnet2_bundle(tmp_path / "bundle", asr_model_file="exp/model.pth")
    _write_train_config(bundle_root / "exp" / "config.yaml", "s3prl")

    with pytest.raises(UntrustedBundleError, match="s3prl"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


@pytest.mark.parametrize(
    "key,value",
    [("asr_train_config", "../outside.yaml"), ("asr_model_file", "/tmp/model.pth")],
)
def test_from_packed_refuses_files_outside_the_bundle(
    tmp_path, espnet2_build_reached, key, value
):
    bundle_root = _espnet2_bundle(tmp_path / "bundle", **{key: value})
    _write_train_config(tmp_path / "outside.yaml")
    _write_train_config(bundle_root / "config.yaml")

    with pytest.raises(UntrustedBundleError, match="outside the bundle"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_refuses_a_directory_symlink_out_of_the_bundle(
    tmp_path, espnet2_build_reached
):
    """The file read through a linked directory lies outside the bundle."""
    _write_train_config(tmp_path / "elsewhere" / "config.yaml", "s3prl")
    bundle_root = _espnet2_bundle(tmp_path / "bundle", asr_model_file="exp/model.pth")
    (bundle_root / "exp").symlink_to(tmp_path / "elsewhere", target_is_directory=True)

    with pytest.raises(UntrustedBundleError, match="outside the bundle"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


@pytest.mark.parametrize(
    "hydra_keys",
    [
        # _args_ could pass the training config by position.
        {"_args_": ["../outside.yaml"]},
        # _partial_ would build Speech2Text after the bundle checks ended.
        {"_partial_": True},
    ],
)
def test_from_packed_refuses_args_and_partial(
    tmp_path, espnet2_build_reached, hydra_keys
):
    bundle_root = _espnet2_bundle(tmp_path / "bundle", **hydra_keys)

    with pytest.raises(ValueError, match=next(iter(hydra_keys))):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_checks_the_file_a_symlink_then_parent_path_opens(
    tmp_path, espnet2_build_reached
):
    """``link/../config.yaml`` opens the config next to the link target."""
    (tmp_path / "elsewhere" / "sub").mkdir(parents=True)
    _write_train_config(tmp_path / "elsewhere" / "config.yaml", "s3prl")
    bundle_root = _espnet2_bundle(
        tmp_path / "bundle", asr_train_config="link/../config.yaml"
    )
    _write_train_config(bundle_root / "config.yaml")
    (bundle_root / "link").symlink_to(tmp_path / "elsewhere" / "sub")

    with pytest.raises(UntrustedBundleError, match="outside the bundle"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_accepts_hugging_face_snapshot_links(
    tmp_path, espnet2_build_reached
):
    """Hugging Face snapshot files link into the repository's blob store."""
    repo = tmp_path / "hub" / "models--org--name"
    _write_train_config(repo / "blobs" / "abc")
    bundle_root = _espnet2_bundle(
        repo / "snapshots" / "rev", asr_train_config="exp/config.yaml"
    )
    (bundle_root / "exp").mkdir()
    (bundle_root / "exp" / "config.yaml").symlink_to(
        Path("..", "..", "..", "blobs", "abc")
    )

    with pytest.raises(InstantiationException, match="frontend=default"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_accepts_links_into_the_shared_blob_store(
    tmp_path, espnet2_build_reached
):
    """huggingface_hub 2 keeps a large blob in ``hub/blobs/<xx>/<sha>``."""
    hub = tmp_path / "hub"
    repo = hub / "models--org--name"
    _write_train_config(hub / "blobs" / "73" / "7358a2")
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "abc").symlink_to(Path("..", "..", "blobs", "73", "7358a2"))
    bundle_root = _espnet2_bundle(
        repo / "snapshots" / "rev", asr_train_config="exp/config.yaml"
    )
    (bundle_root / "exp").mkdir()
    (bundle_root / "exp" / "config.yaml").symlink_to(
        Path("..", "..", "..", "blobs", "abc")
    )

    with pytest.raises(InstantiationException, match="frontend=default"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_from_packed_refuses_file_links_outside_a_blob_store(
    tmp_path, espnet2_build_reached
):
    """Only a Hugging Face snapshot may link files out of the bundle."""
    _write_train_config(tmp_path / "blobs" / "abc")
    bundle_root = _espnet2_bundle(tmp_path / "bundle", asr_train_config="config.yaml")
    (bundle_root / "config.yaml").symlink_to(tmp_path / "blobs" / "abc")

    with pytest.raises(UntrustedBundleError, match="outside the bundle"):
        InferenceModel.from_packed(bundle_root, trust_user_code=False)


def test_bundle_needs_trust_reads_the_inference_config_named_in_meta(tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "custom").mkdir()
    assert bundle_needs_trust(_make_pack_dir(tmp_path / "plain")) is False
    custom = _make_pack_dir(
        tmp_path / "custom",
        model_target="src.custom_code.CustomModel",
        with_src_module=True,
    )
    assert bundle_needs_trust(custom) is True


def test_bundle_needs_trust_raises_without_an_inference_config(tmp_path):
    bundle_root = tmp_path / "bundle"
    bundle_root.mkdir()
    (bundle_root / "meta.yaml").write_text("yaml_files: {}\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="yaml_files.inference_config"):
        bundle_needs_trust(bundle_root)


def _make_esp2_bundle(
    bundle_root: Path, model_args: dict, extra: dict | None = None
) -> Path:
    """Write a bundle whose inference config builds an ESPnet2 Speech2Text."""
    (bundle_root / "conf").mkdir(parents=True)
    (bundle_root / "exp").mkdir()
    model = {"_target_": "espnet2.bin.asr_inference.Speech2Text", **model_args}
    config = {"recipe_dir": ".", "input_key": "speech", "model": model}
    config.update(extra or {})
    (bundle_root / "conf" / "inference.yaml").write_text(
        yaml.safe_dump(config), encoding="utf-8"
    )
    (bundle_root / "meta.yaml").write_text(
        yaml.safe_dump({"yaml_files": {"inference_config": "conf/inference.yaml"}}),
        encoding="utf-8",
    )
    return bundle_root


_TRAIN_CONFIG = {"asr_train_config": "${recipe_dir}/exp/config.yaml"}


@pytest.mark.parametrize(
    "model_args",
    [
        # the training config named directly
        _TRAIN_CONFIG,
        # no training config: config.yaml next to the model file; the weights
        # need not be present
        {"asr_model_file": "${recipe_dir}/exp/valid.acc.best.pth"},
        # a language model, built when lm_train_config is given
        {
            **_TRAIN_CONFIG,
            "lm_train_config": "${recipe_dir}/lm/config.yaml",
            "lm_file": "${recipe_dir}/lm/valid.loss.best.pth",
        },
    ],
)
def test_bundle_needs_trust_finds_s3prl_in_the_config_the_backend_reads(
    tmp_path, model_args
):
    bundle_root = _make_esp2_bundle(tmp_path / "bundle", model_args)
    read = "lm" if "lm_train_config" in model_args else "exp"
    (bundle_root / "lm").mkdir()
    for directory in ("exp", "lm"):
        (bundle_root / directory / "config.yaml").write_text(
            "frontend: default\n", encoding="utf-8"
        )
    assert bundle_needs_trust(bundle_root) is False
    (bundle_root / read / "config.yaml").write_text(
        "frontend: s3prl\n", encoding="utf-8"
    )
    assert bundle_needs_trust(bundle_root) is True


def test_bundle_needs_trust_ignores_configs_the_backend_does_not_read(tmp_path):
    bundle_root = _make_esp2_bundle(
        tmp_path / "bundle",
        # with the training config named, config.yaml next to the model file
        # is not read (AbsTask.build_model_from_file)
        {**_TRAIN_CONFIG, "asr_model_file": "${recipe_dir}/model/best.pth"},
        # never built by InferenceModel: only config.model is
        extra={
            "dataset": {"train_config": "${recipe_dir}/data/config.yaml"},
            "runner": {"train_config": "${recipe_dir}/data/config.yaml"},
        },
    )
    (bundle_root / "exp" / "config.yaml").write_text(
        "frontend: default\n", encoding="utf-8"
    )
    for directory in ("model", "data", "exp/other"):
        (bundle_root / directory).mkdir()
        (bundle_root / directory / "config.yaml").write_text(
            "frontend: s3prl\n", encoding="utf-8"
        )
    (bundle_root / "conf" / "metrics.yaml").write_text(
        "frontend: s3prl\n", encoding="utf-8"
    )
    assert bundle_needs_trust(bundle_root) is False


def test_bundle_needs_trust_skips_a_language_model_the_backend_skips(tmp_path):
    """Without lm_train_config the backend builds no language model."""
    bundle_root = _make_esp2_bundle(
        tmp_path / "bundle",
        {**_TRAIN_CONFIG, "lm_file": "${recipe_dir}/lm/valid.loss.best.pth"},
    )
    (bundle_root / "exp" / "config.yaml").write_text(
        "frontend: default\n", encoding="utf-8"
    )
    (bundle_root / "lm").mkdir()
    (bundle_root / "lm" / "config.yaml").write_text(
        "frontend: s3prl\n", encoding="utf-8"
    )
    assert bundle_needs_trust(bundle_root) is False


@pytest.mark.parametrize(
    "outside_key,needs_trust",
    [
        ("asr_model_file", True),
        ("lm_file", True),
        # lm_file alone is never opened
        ("lm_file_without_config", False),
    ],
)
def test_bundle_needs_trust_when_a_model_file_is_outside_the_bundle(
    tmp_path, outside_key, needs_trust
):
    """build_model_from_file checks the model file, not only the config."""
    outside = str(tmp_path / "elsewhere" / "model.pth")
    model_args = dict(_TRAIN_CONFIG)
    if outside_key == "asr_model_file":
        model_args["asr_model_file"] = outside
    else:
        model_args["lm_file"] = outside
        if outside_key == "lm_file":
            model_args["lm_train_config"] = "${recipe_dir}/exp/config.yaml"
    bundle_root = _make_esp2_bundle(tmp_path / "bundle", model_args)
    (bundle_root / "exp" / "config.yaml").write_text(
        "frontend: default\n", encoding="utf-8"
    )
    assert bundle_needs_trust(bundle_root) is needs_trust


def test_bundle_needs_trust_gives_the_same_answer_for_a_relative_root(
    tmp_path, monkeypatch
):
    bundle_root = _make_esp2_bundle(tmp_path / "bundle", _TRAIN_CONFIG)
    (bundle_root / "exp" / "config.yaml").write_text(
        "frontend: s3prl\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    assert bundle_needs_trust(Path("bundle")) is True


def test_bundle_needs_trust_skips_a_named_config_it_cannot_parse(tmp_path):
    bundle_root = _make_esp2_bundle(tmp_path / "bundle", _TRAIN_CONFIG)
    (bundle_root / "exp" / "config.yaml").write_text("a: [1\n", encoding="utf-8")
    assert bundle_needs_trust(bundle_root) is False


@pytest.mark.parametrize("shared_store", [False, True])
def test_bundle_needs_trust_reads_configs_linked_into_the_hub_cache(
    tmp_path, shared_store
):
    """Snapshot files are symlinks into blobs/ (hub 1.x) or on to hub/blobs/."""
    repo = tmp_path / "hub" / "models--espnet--x"
    bundle_root = _make_esp2_bundle(repo / "snapshots" / "rev", _TRAIN_CONFIG)
    blob = repo / "blobs" / "a1b2"
    blob.parent.mkdir(parents=True)
    if shared_store:
        shared = tmp_path / "hub" / "blobs" / "a1" / "a1b2"
        shared.parent.mkdir(parents=True)
        shared.write_text("frontend: s3prl\n", encoding="utf-8")
        blob.symlink_to(shared)
    else:
        blob.write_text("frontend: s3prl\n", encoding="utf-8")
    os.symlink(
        os.path.relpath(blob, bundle_root / "exp"), bundle_root / "exp" / "config.yaml"
    )
    assert bundle_needs_trust(bundle_root) is True


def test_bundle_needs_trust_when_a_config_links_out_of_the_bundle(tmp_path):
    """InferenceModel refuses the link without trust and follows it with it."""
    bundle_root = _make_esp2_bundle(tmp_path / "bundle", _TRAIN_CONFIG)
    outside = tmp_path / "outside.yaml"
    outside.write_text("frontend: default\n", encoding="utf-8")
    (bundle_root / "exp" / "config.yaml").symlink_to(outside)
    assert bundle_needs_trust(bundle_root) is True


def test_bundle_needs_trust_reads_a_real_hub_snapshot(tmp_path, monkeypatch):
    """Configs laid out by the installed huggingface_hub, not by hand.

    espnet/meld_cls_wavlm_base_plus names its training config, which selects
    S3PRL, and its model file. The model file is dropped here, so the config
    is found only through the path the inference config names, which is a
    symlink into the cache's blob store. The bundle also ships an output_fn,
    so the target check is replaced to test the S3PRL decision alone.
    """
    from huggingface_hub import snapshot_download

    import espnet3.publication.inference_model as inference_model

    root = Path(
        snapshot_download(
            "espnet/meld_cls_wavlm_base_plus",
            cache_dir=tmp_path,
            allow_patterns=["*.yaml", "*.yml"],
        )
    )
    train_config = root / "exp" / "train_cls_wavlm_transformer" / "config.yaml"
    assert train_config.is_symlink()

    load = inference_model._load_inference_config

    def load_without_model_file(*args):
        config = load(*args)
        del config.model["classification_model_file"]
        return config

    monkeypatch.setattr(
        inference_model, "_load_inference_config", load_without_model_file
    )
    monkeypatch.setattr(
        inference_model, "_validate_untrusted_config", lambda *args: None
    )
    config = inference_model._load_inference_config(
        root / "conf" / "inference.yaml", root
    )
    assert inference_model._files_read_by_backend(config, root) == [
        (train_config, True)
    ]
    assert bundle_needs_trust(root) is True
