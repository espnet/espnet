"""Unit tests for `espnet3.systems.speechlm.src.inference`."""

import pytest

from espnet3.systems.speechlm.src.inference import (
    AUTO,
    RELEASES,
    TTS_SYSTEM,
    LocalBagpiper,
    _resolve_tts_system,
    split_thinking,
)


def test_resolve_tts_system_matches_hub_and_local_copies(tmp_path):
    """Local copies of bagpiper-tts-sft get tts_system=None like the Hub tag."""
    # Hub release entry for bagpiper-tts-sft has system=None.
    tts_release = RELEASES["espnet/bagpiper-tts-sft"]
    assert _resolve_tts_system(tmp_path, tts_release, {}, AUTO) is None

    # Local copy shipping a single inference.yaml (bagpiper-tts-sft layout).
    tts_layout = tmp_path / "custom_local_copy"
    tts_layout.mkdir()
    (tts_layout / "inference.yaml").write_text("dtype: bfloat16\n", encoding="utf-8")
    assert _resolve_tts_system(tts_layout, {}, {}, AUTO) is None

    # Local copy named bagpiper-tts-sft without inference YAMLs.
    tts_named = tmp_path / "bagpiper-tts-sft"
    tts_named.mkdir()
    assert _resolve_tts_system(tts_named, {}, {}, AUTO) is None

    # Local copy of bagpiper-sft (split inference_text/audio.yaml) keeps TTS_SYSTEM.
    sft_dir = tmp_path / "my_sft"
    sft_dir.mkdir()
    (sft_dir / "inference_text.yaml").write_text("dtype: bfloat16\n", encoding="utf-8")
    (sft_dir / "inference_audio.yaml").write_text("dtype: bfloat16\n", encoding="utf-8")
    assert _resolve_tts_system(sft_dir, {}, {}, AUTO) == TTS_SYSTEM

    # Explicit config key or caller override always wins.
    assert _resolve_tts_system(sft_dir, {}, {"tts_system": None}, AUTO) is None
    assert _resolve_tts_system(sft_dir, {}, {}, "Custom prompt") == "Custom prompt"
    assert _resolve_tts_system(tts_layout, {}, {}, "Forced") == "Forced"


def test_base_release_rejected_without_allow_base():
    with pytest.raises(ValueError, match="allow_base=True"):
        LocalBagpiper.from_pretrained("espnet/bagpiper")


def test_split_thinking():
    assert split_thinking("<think>plan</think>\nanswer") == ("plan", "answer")
    assert split_thinking("plain answer") == ("", "plain answer")
