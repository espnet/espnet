"""Tests for the create_token_list stage."""

import logging

import pytest
from omegaconf import OmegaConf

from espnet3.systems.esp2_gan_svs.src.create_token_list import create_token_list


def _make_text_builder(texts):
    """Return a ``text_builder`` config whose target returns ``texts``."""
    # builtins.list stands in for a recipe's gather_training_text.
    return {"_target_": "builtins.list", "_args_": [texts]}


def _build_stage_config(tmp_path, texts, **overrides):
    """Build a training config whose stage block carries the given overrides."""
    create_token_list_config = {
        "save_path": str(tmp_path / "tokens"),
        "filename": "tokens.txt",
        "text_builder": _make_text_builder(texts),
        "token_type": "char",
    }
    create_token_list_config.update(overrides)
    return OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "create_token_list": create_token_list_config,
        }
    )


def _read_tokens(tmp_path):
    """Return the token list the stage wrote."""
    return (tmp_path / "tokens" / "tokens.txt").read_text().splitlines()


def test_create_token_list_char_tokens(tmp_path):
    """Char tokens are sorted by frequency with ``add_symbol`` positions honoured."""
    config = _build_stage_config(
        tmp_path,
        ["aab", "ab"],
        add_symbol=["<blank>:0", "<unk>:1", "<sos/eos>:-1"],
    )
    create_token_list(config)

    # 'a' occurs 3 times, 'b' twice; special symbols land at 0, 1 and -1.
    assert _read_tokens(tmp_path) == ["<blank>", "<unk>", "a", "b", "<sos/eos>"]


def test_create_token_list_phn_tokens_keep_first_seen_order_on_ties(tmp_path):
    """Phoneme tokens split on spaces; equal counts keep their first order."""
    config = _build_stage_config(tmp_path, ["y v", "SP y v"], token_type="phn")
    create_token_list(config)

    assert _read_tokens(tmp_path) == ["y", "v", "SP"]


def test_create_token_list_requires_config(tmp_path):
    """Missing config sections raise ``RuntimeError``."""
    config = OmegaConf.create({"exp_dir": str(tmp_path / "exp")})
    with pytest.raises(RuntimeError, match="create_token_list must be set"):
        create_token_list(config)

    config = OmegaConf.create(
        {"exp_dir": str(tmp_path / "exp"), "create_token_list": {}}
    )
    with pytest.raises(RuntimeError, match="save_path must be set"):
        create_token_list(config)

    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "create_token_list": {"save_path": str(tmp_path / "tokens")},
        }
    )
    with pytest.raises(RuntimeError, match="filename must be set"):
        create_token_list(config)

    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "create_token_list": {
                "save_path": str(tmp_path / "tokens"),
                "filename": "tokens.txt",
            },
        }
    )
    with pytest.raises(RuntimeError, match="text_builder must be set"):
        create_token_list(config)


def test_create_token_list_bad_add_symbol(tmp_path):
    """A malformed ``add_symbol`` entry raises ``RuntimeError``."""
    config = _build_stage_config(tmp_path, ["ab"], add_symbol=["<blank>"])
    with pytest.raises(RuntimeError, match="Format error"):
        create_token_list(config)


def test_create_token_list_vocabulary_size(tmp_path):
    """``vocabulary_size`` truncates the list; too small for the symbols is an error."""
    config = _build_stage_config(
        tmp_path, ["aab", "abc"], add_symbol=["<blank>:0"], vocabulary_size=2
    )
    create_token_list(config)
    assert _read_tokens(tmp_path) == ["<blank>", "a"]  # top-1 token + the symbol

    config = _build_stage_config(
        tmp_path,
        ["aab", "abc"],
        add_symbol=["<blank>:0", "<unk>:1"],
        vocabulary_size=1,
    )
    with pytest.raises(RuntimeError, match="vocabulary_size is too small"):
        create_token_list(config)


def test_create_token_list_cutoff(tmp_path):
    """Tokens seen ``cutoff`` times or fewer are dropped."""
    create_token_list(_build_stage_config(tmp_path, ["aab", "abc"], cutoff=1))

    # 'a' x3 and 'b' x2 survive; 'c' was seen once, which is not above 1.
    assert _read_tokens(tmp_path) == ["a", "b"]


def test_create_token_list_skips_empty_transcripts(tmp_path):
    """An empty or blank transcript contributes no tokens."""
    create_token_list(_build_stage_config(tmp_path, ["ab", "", "  ", "ab"]))

    assert _read_tokens(tmp_path) == ["a", "b"]


def test_create_token_list_warns_on_empty_text(tmp_path, caplog):
    """Text yielding no tokens logs a warning and writes an empty file."""
    with caplog.at_level(logging.WARNING):
        create_token_list(_build_stage_config(tmp_path, [""]))

    assert "the training text contained no tokens" in caplog.text
    assert (tmp_path / "tokens" / "tokens.txt").read_text() == ""


@pytest.mark.parametrize(
    "text_builder, match",
    [
        ({"_target_": "builtins.int", "_args_": [3]}, "iterable of transcripts"),
        ({"_target_": "builtins.str", "_args_": ["ab"]}, "iterable of transcripts"),
        ({"_target_": "builtins.list", "_args_": [[1, 2]]}, "must return strings"),
    ],
)
def test_create_token_list_rejects_a_text_builder_without_strings(
    tmp_path, text_builder, match
):
    """A ``text_builder`` that returns no list of strings raises ``RuntimeError``."""
    config = _build_stage_config(tmp_path, [], text_builder=text_builder)
    with pytest.raises(RuntimeError, match=match):
        create_token_list(config)
