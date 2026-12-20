"""Each Mini AN4 sibling recipe reads the manifests its builder writes."""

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
def test_dataset_reads_its_own_builders_custom_manifest_paths(
    tmp_path, monkeypatch, builder_module, dataset_cls
):
    custom_data_path = "custom_data"
    monkeypatch.setitem(builder_module._CFG, "data_path", custom_data_path)
    custom_manifest = "manifest/custom_train.tsv"
    monkeypatch.setitem(builder_module._CFG["manifest_paths"], "train", custom_manifest)
    monkeypatch.setitem(
        builder_module._DATASET_CFG["split_manifest_paths"], "train", custom_manifest
    )
    _write_manifest(tmp_path, custom_data_path, builder_module._CFG["manifest_paths"])

    builder = builder_module.MiniAn4Builder()
    assert builder.is_built(recipe_dir=tmp_path)

    dataset = dataset_cls(split="train", recipe_dir=tmp_path)
    assert len(dataset) == 1

    with pytest.raises(ValueError, match="Unknown split 'unknown'"):
        dataset_cls(split="unknown", recipe_dir=tmp_path)
