import pytest

from espnet2.train.trainer import check_adapter_options


def test_lora_adapter_only_is_rejected():
    with pytest.raises(ValueError, match="adapter_only"):
        check_adapter_options("lora", True, "adapter_only")


@pytest.mark.parametrize("save_strategy", ["all", "required_grad_only"])
def test_lora_other_save_strategies_are_accepted(save_strategy):
    check_adapter_options("lora", True, save_strategy)


def test_options_are_ignored_without_adapter():
    check_adapter_options("lora", False, "adapter_only")
