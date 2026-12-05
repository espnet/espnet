"""Tests for espnet3.contract.stages."""

import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import (
    StageContractError,
    StageSpec,
    check_stage_contract,
    generate_stage_flag_mapping,
    resolve_stage_log_dir,
    roles,
    stage_names,
    stage_spec,
)

# ---------------------------------------------------------------------------
# StageSpec: keyword-only construction
# ---------------------------------------------------------------------------


def test_stagespec_rejects_positional_arguments():
    with pytest.raises(TypeError):
        StageSpec("train", "training")


# ---------------------------------------------------------------------------
# check_stage_contract: definition-time errors
# ---------------------------------------------------------------------------


def test_check_stage_contract_rejects_empty_stages():
    class Empty:
        stages = ()

    with pytest.raises(StageContractError, match="must be a non-empty tuple"):
        check_stage_contract(Empty)


def test_check_stage_contract_rejects_non_stagespec_elements():
    class NotASpec:
        stages = ("train",)

        def train(self):
            pass

    with pytest.raises(StageContractError, match="must be a non-empty tuple"):
        check_stage_contract(NotASpec)


def test_check_stage_contract_rejects_duplicate_names():
    class Duplicate:
        stages = (
            StageSpec(name="train", config="training"),
            StageSpec(name="train", config="training"),
        )

        def train(self):
            pass

    with pytest.raises(StageContractError, match="repeats a name"):
        check_stage_contract(Duplicate)


def test_check_stage_contract_accepts_any_identifier_config_role():
    """Roles aren't a fixed list anymore; any non-empty identifier is a role."""

    class CustomRole:
        stages = (StageSpec(name="train", config="not_a_predeclared_role"),)

        def train(self):
            pass

    check_stage_contract(CustomRole)


def test_check_stage_contract_rejects_empty_config_role():
    class EmptyRole:
        stages = (StageSpec(name="train", config=""),)

        def train(self):
            pass

    with pytest.raises(StageContractError, match="non-empty identifier"):
        check_stage_contract(EmptyRole)


def test_check_stage_contract_rejects_non_identifier_config_role():
    class BadRole:
        stages = (StageSpec(name="train", config="not-an-identifier"),)

        def train(self):
            pass

    with pytest.raises(StageContractError, match="non-empty identifier"):
        check_stage_contract(BadRole)


def test_check_stage_contract_rejects_a_config_role_that_is_not_a_str():
    class TupleRole:
        stages = (StageSpec(name="train", config=("training", "publication")),)

        def train(self):
            pass

    with pytest.raises(StageContractError, match="config must be a str"):
        check_stage_contract(TupleRole)


def test_check_stage_contract_rejects_a_non_str_config():
    class WrongType:
        stages = (StageSpec(name="train", config=123),)

        def train(self):
            pass

    with pytest.raises(StageContractError, match="config must be a str"):
        check_stage_contract(WrongType)


def test_check_stage_contract_rejects_non_str_log_dir():
    class BadLogDir:
        stages = (StageSpec(name="train", config="training", log_dir=123),)

        def train(self):
            pass

    with pytest.raises(StageContractError, match="log_dir must be a str or None"):
        check_stage_contract(BadLogDir)


def test_check_stage_contract_rejects_stage_with_no_method():
    class MissingMethod:
        stages = (StageSpec(name="train", config="training"),)

    with pytest.raises(StageContractError, match="defines no method"):
        check_stage_contract(MissingMethod)


def test_check_stage_contract_rejects_public_method_not_a_stage():
    class ExtraPublicMethod:
        stages = (StageSpec(name="train", config="training"),)

        def train(self):
            pass

        def helper(self):
            pass

    with pytest.raises(StageContractError, match="helper is public but not a stage"):
        check_stage_contract(ExtraPublicMethod)


def test_check_stage_contract_allows_private_helpers():
    class WithPrivateHelper:
        stages = (StageSpec(name="train", config="training"),)

        def train(self):
            pass

        def _helper(self):
            pass

    check_stage_contract(WithPrivateHelper)


def test_check_stage_contract_accepts_valid_declaration():
    class Good:
        stages = (
            StageSpec(name="create_dataset", config="training", log_dir="data_dir"),
            StageSpec(name="pack_model", config="publication"),
        )

        def create_dataset(self):
            pass

        def pack_model(self):
            pass

    check_stage_contract(Good)


# ---------------------------------------------------------------------------
# Reading a system's declared stages
# ---------------------------------------------------------------------------


class _ExampleSystem:
    stages = (
        StageSpec(name="train", config="training"),
        StageSpec(name="pack_model", config="publication"),
    )

    def train(self):
        pass

    def pack_model(self):
        pass


def test_list_stage_names_preserves_declared_order():
    assert stage_names(_ExampleSystem) == ["train", "pack_model"]


def test_find_stage_spec_returns_the_matching_spec():
    assert stage_spec(_ExampleSystem, "pack_model").config == "publication"


def test_find_stage_spec_raises_for_unknown_name():
    with pytest.raises(StageContractError, match="has no stage 'decode'"):
        stage_spec(_ExampleSystem, "decode")


def test_resolve_stage_log_dir_reads_the_configured_path(tmp_path):
    spec = StageSpec(name="train", config="training", log_dir="exp_dir")
    config = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})

    assert resolve_stage_log_dir(config, spec) == tmp_path / "exp"


def test_resolve_stage_log_dir_is_none_when_config_is_none():
    spec = StageSpec(name="train", config="training", log_dir="exp_dir")

    assert resolve_stage_log_dir(None, spec) is None


def test_resolve_stage_log_dir_is_none_when_spec_has_no_log_dir():
    spec = StageSpec(name="pack_model", config="publication")
    config = OmegaConf.create({"out_dir": "somewhere"})

    assert resolve_stage_log_dir(config, spec) is None


def test_resolve_stage_log_dir_is_none_when_the_key_is_absent():
    spec = StageSpec(name="train", config="training", log_dir="exp_dir")
    config = OmegaConf.create({"other": "value"})

    assert resolve_stage_log_dir(config, spec) is None


def test_list_roles_derives_from_declared_stages_without_duplicates():
    assert roles(_ExampleSystem) == ("training", "publication")


def test_list_roles_preserves_stage_order_of_first_appearance():
    class System:
        stages = (
            StageSpec(name="train", config="training"),
            StageSpec(name="infer", config="inference"),
            StageSpec(name="measure", config="inference"),
        )

        def train(self):
            pass

        def infer(self):
            pass

        def measure(self):
            pass

    assert roles(System) == ("training", "inference")


def test_list_roles_is_empty_for_a_system_with_no_stages_declared():
    class NoRoles:
        stages = ()

    assert roles(NoRoles) == ()


def test_list_roles_keeps_each_role_once_in_stage_order():
    class System:
        stages = (
            StageSpec(name="train", config="training"),
            StageSpec(name="infer", config="inference"),
            StageSpec(name="measure", config="metrics"),
            StageSpec(name="pack_model", config="publication"),
        )

        def train(self):
            pass

        def infer(self):
            pass

        def measure(self):
            pass

        def pack_model(self):
            pass

    assert roles(System) == ("training", "inference", "metrics", "publication")


def test_generate_stage_flag_mapping_basic():
    """Basic: log_dir="stats_dir" -> flag `--stats_dir`."""
    spec = StageSpec(name="train", config="training", log_dir="stats_dir")
    result = generate_stage_flag_mapping([spec])
    assert result == {"stats_dir": "stats_dir"}


def test_generate_stage_flag_mapping_exp_dir():
    """log_dir="exp_dir" -> flag `--exp_dir`."""
    spec = StageSpec(name="train", config="training", log_dir="exp_dir")
    result = generate_stage_flag_mapping([spec])
    assert result == {"exp_dir": "exp_dir"}


def test_generate_stage_flag_mapping_tokenizer_save_path():
    """Dotted key: log_dir="tokenizer.save_path" -> flag `--tokenizer_save_path`."""
    spec = StageSpec(name="tokenize", config="tokenizer", log_dir="tokenizer.save_path")
    result = generate_stage_flag_mapping([spec])
    assert result == {"tokenizer_save_path": "tokenizer.save_path"}


def test_generate_stage_flag_mapping_with_alias():
    """Alias + canonical: both flag names map to the SAME canonical key

    string, so either CLI flag writes to the same config location.
    """
    spec = StageSpec(
        name="train",
        config="training",
        log_dir="exp_dir",
        dir_aliases=("training_dir",),
    )
    result = generate_stage_flag_mapping([spec])
    assert result["exp_dir"] == "exp_dir"
    assert result["training_dir"] == "exp_dir"


def test_generate_stage_flag_mapping_shared_canonical_key():
    """Two stages sharing the same canonical key produce only one flag."""
    spec1 = StageSpec(name="train", config="training", log_dir="exp_dir")
    spec2 = StageSpec(name="infer", config="inference", log_dir="exp_dir")
    result = generate_stage_flag_mapping([spec1, spec2])
    assert result == {"exp_dir": "exp_dir"}


def test_generate_stage_flag_mapping_with_aliases_from_shared_key():
    """Shared key where both stages have aliases: every flag (canonical and

    both aliases) must resolve to the SAME canonical key, "output" - not an
    arbitrary alphabetically-first alias.
    """
    spec1 = StageSpec(
        name="train", config="training", log_dir="output", dir_aliases=("out_dir",)
    )
    spec2 = StageSpec(
        name="infer", config="inference", log_dir="output", dir_aliases=("results",)
    )
    result = generate_stage_flag_mapping([spec1, spec2])
    assert result["output"] == "output"
    assert result["out_dir"] == "output"
    assert result["results"] == "output"


def test_generate_stage_flag_mapping_log_dir_none():
    """log_dir=None produces no flag, no error."""
    spec = StageSpec(name="foo", config="bar", log_dir=None)
    result = generate_stage_flag_mapping([spec])
    assert result == {}


def test_generate_stage_flag_mapping_collision_alias_vs_another_canonical():
    """Alias colliding with a different canonical key raises StageContractError."""
    spec1 = StageSpec(name="train", config="training", log_dir="stats_dir")
    spec2 = StageSpec(
        name="decode",
        config="inference",
        log_dir="training_dir",
        dir_aliases=("stats_dir",),
    )
    with pytest.raises(StageContractError, match="CLI flag name collision"):
        generate_stage_flag_mapping([spec1, spec2])


def test_generate_stage_flag_mapping_multiple_canonical_collision():
    """Multiple canonicals mapping to flags that would collide."""
    spec1 = StageSpec(name="a", config="role1", log_dir="dir1")
    spec2 = StageSpec(name="b", config="role2", log_dir="dir2", dir_aliases=("dir1",))
    with pytest.raises(StageContractError, match="CLI flag name collision"):
        generate_stage_flag_mapping([spec1, spec2])
