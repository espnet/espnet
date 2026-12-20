"""Unit tests for `espnet3.systems.speechlm.src.dataloader.task_conf`."""

import pytest

from espnet3.systems.speechlm.src.dataloader.task_conf import (
    SUPPORTED_ENTRIES,
    TASK_CONFIGS,
    parse_data_specifier,
)


def test_parse_registered_specifiers():
    assert parse_data_specifier("dialogue:valid", registered=True) == (
        "dialogue",
        "valid",
        1.0,
    )
    assert parse_data_specifier("dialogue:train:2.5", registered=True) == (
        "dialogue",
        "train",
        2.5,
    )


def test_parse_unregistered_specifiers_with_spaces_and_factors():
    assert parse_data_specifier(
        "dialogue:my_set:/tmp/dir with space/train.json", registered=False
    ) == ("dialogue", "my_set", "/tmp/dir with space/train.json", 1.0)
    assert parse_data_specifier(
        "dialogue:my_set:/tmp/train.json:0.5", registered=False
    ) == ("dialogue", "my_set", "/tmp/train.json", 0.5)


@pytest.mark.parametrize(
    "spec,registered",
    [
        (":name", True),
        ("only_one", True),
        ("dialogue:bad/name", True),
        ("dialogue:name:nan", True),
        ("dialogue:name:0", True),
        ("dialogue:name:-1", True),
        ("dialogue:only_two", False),
    ],
)
def test_parse_data_specifier_rejects_invalid_inputs(spec, registered):
    with pytest.raises(ValueError):
        parse_data_specifier(spec, registered=registered)


def test_task_configs_reference_supported_entries():
    for task, cfg in TASK_CONFIGS.items():
        for entry in cfg["required_entries"]:
            assert entry in SUPPORTED_ENTRIES, f"{task} uses unsupported entry {entry}"
