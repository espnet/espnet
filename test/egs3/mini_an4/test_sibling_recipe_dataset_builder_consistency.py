"""Each mini_an4 sibling recipe's Dataset must read its own builder's output.

esp2_codec, f5tts and lace each have their own MiniAn4Builder and
config.yaml, not the ASR recipe's - but their Dataset classes subclass
esp2_asr's MiniAn4Dataset. Before this test, MiniAn4Dataset.__init__ always
resolved its data_path and is_built() check through the ASR recipe's own
module-level config, regardless of which subclass called it: a sibling
recipe's own config.yaml (its own data_path) was never consulted, so
changing it there left the builder and the dataset disagreeing about where
the manifests live. See sw005320's review on PR #7147.
"""

import numpy as np
import pytest
import soundfile as sf

from egs3.mini_an4.esp2_codec.dataset import builder as esp2_codec_builder
from egs3.mini_an4.esp2_codec.dataset.dataset import MiniAn4CodecDataset
from egs3.mini_an4.f5tts.dataset import builder as f5tts_builder
from egs3.mini_an4.f5tts.dataset.dataset import MiniAn4F5TTSDataset
from egs3.mini_an4.lace.dataset import builder as lace_builder
from egs3.mini_an4.lace.dataset.dataset import MiniAn4LACEDataset

_CASES = [
    (esp2_codec_builder, MiniAn4CodecDataset),
    (f5tts_builder, MiniAn4F5TTSDataset),
    (lace_builder, MiniAn4LACEDataset),
]


def _write_manifest(recipe_dir, data_path, manifest_paths):
    """Write a one-row manifest per split at a (possibly non-default) data_path."""
    data_root = recipe_dir / data_path
    wav_path = data_root / "a.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), np.zeros(1600, dtype=np.float32), 16000)
    for relpath in manifest_paths.values():
        manifest = data_root / relpath
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(f"utt1\t{wav_path}\thello\n", encoding="utf-8")


@pytest.mark.parametrize(
    "builder_module,dataset_cls",
    _CASES,
    ids=["esp2_codec", "f5tts", "lace"],
)
def test_dataset_reads_its_own_builders_custom_data_path(
    tmp_path, monkeypatch, builder_module, dataset_cls
):
    custom_data_path = "custom_data"
    monkeypatch.setitem(builder_module._CFG, "data_path", custom_data_path)
    _write_manifest(tmp_path, custom_data_path, builder_module._CFG["manifest_paths"])

    builder = builder_module.MiniAn4Builder()
    assert builder.is_built(recipe_dir=tmp_path)

    dataset = dataset_cls(split="train", recipe_dir=tmp_path)
    assert len(dataset) == 1
