from argparse import ArgumentParser
from inspect import signature

import pytest

from espnet2.bin.cls_inference import Classification
from espnet2.bin.mt_inference import Text2Text
from espnet2.bin.pack import ClassificationPackedContents, get_parser, main
from espnet2.bin.slu_inference import Speech2Understand
from espnet2.bin.st_inference import Speech2Text as STSpeech2Text
from espnet2.bin.uasr_inference import Speech2Text as UASRSpeech2Text
from espnet2.main_funcs.pack_funcs import unpack


def test_get_parser():
    assert isinstance(get_parser(), ArgumentParser)


def test_main():
    with pytest.raises(SystemExit):
        main()


def test_cls_packing():
    packing_obj = ClassificationPackedContents()
    valid_args = signature(Classification.__init__).parameters
    for filename in packing_obj.files:
        assert filename in valid_args, f"{filename} not in {valid_args}"
    for yaml_filename in packing_obj.yaml_files:
        assert yaml_filename in valid_args, f"{yaml_filename} not in {valid_args}"


@pytest.mark.parametrize(
    "task, inference_class",
    [
        ("st", STSpeech2Text),
        ("mt", Text2Text),
        ("slu", Speech2Understand),
        ("uasr", UASRSpeech2Text),
    ],
)
@pytest.mark.parametrize("use_lm", [False, True])
def test_pack_as_the_recipes_do(task, inference_class, use_lm, tmp_path, monkeypatch):
    """The unpacked names are the arguments of the inference class."""
    monkeypatch.chdir(tmp_path)
    contents = {f"{task}_train_config": "config.yaml", f"{task}_model_file": "a.pth"}
    if use_lm:
        contents.update(lm_train_config="lm.yaml", lm_file="lm.pth")
    cmd = [task, "--outpath", "packed.zip"]
    for name, path in contents.items():
        (tmp_path / path).write_text("a: 1\n")
        cmd += [f"--{name}", path]
    main(cmd)

    unpacked = unpack("packed.zip", "out")
    assert set(unpacked) == set(contents)
    assert set(unpacked) <= set(signature(inference_class.__init__).parameters)
