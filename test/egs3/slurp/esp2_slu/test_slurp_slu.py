"""Tests for the ESPnet3 SLURP SLU recipe."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.slurp.esp2_slu.dataset.builder import (
    SlurpBuilder,
    get_manifest_path,
    normalize_transcript,
    read_manifest,
)
from egs3.slurp.esp2_slu.dataset.dataset import SlurpDataset
from egs3.slurp.esp2_slu.src.tokenizer import (
    gather_training_text,
    gather_transcript_text,
    read_intent_labels,
)

_PROMPTS = {
    "train": [("audio", "volume_mute", "Turn off the speakers.", "1")],
    "train_synthetic": [("audio", "volume_mute", "MUTE the Speakers", "2")],
    "devel": [("calendar", "query", "what's on my agenda @ noon", "3")],
    "test": [("news", "query", "read me the news, please", "4")],
}


def _write_prompt_file(path: Path, prompts, prefix: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as prompt_file:
        for scenario, action, sentence, recording in prompts:
            prompt_file.write(
                json.dumps(
                    {
                        "scenario": scenario,
                        "action": action,
                        "sentence": sentence,
                        "recordings": [{"file": f"audio-{prefix}{recording}.flac"}],
                    }
                )
                + "\n"
            )


@pytest.fixture()
def slurp_root(tmp_path: Path) -> Path:
    """Create a miniature SLURP corpus with real and synthetic audio."""
    root = tmp_path / "slurp"
    metadata = {}
    for split, prompts in _PROMPTS.items():
        prefix = "s" if split == "train_synthetic" else "r"
        _write_prompt_file(
            root / "dataset" / "slurp" / f"{split}.jsonl", prompts, prefix
        )
        audio_dir = (
            root
            / "audio"
            / ("slurp_synth" if split == "train_synthetic" else "slurp_real")
        )
        audio_dir.mkdir(parents=True, exist_ok=True)
        for _, _, _, recording in prompts:
            name = f"audio-{prefix}{recording}.flac"
            sf.write(audio_dir / name, np.zeros(1600, dtype=np.float32), 16000)
            metadata[f"{split}-{recording}"] = {
                "recordings": {name: {"usrid": f"user{recording}"}}
            }
    with (root / "dataset" / "slurp" / "metadata.json").open(
        "w", encoding="utf-8"
    ) as metadata_file:
        json.dump(metadata, metadata_file)
    return root


@pytest.fixture()
def recipe_dir(tmp_path: Path, slurp_root: Path) -> Path:
    """Build the recipe manifests from the miniature corpus."""
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    SlurpBuilder().build(recipe_dir=recipe, source_dir=slurp_root)
    return recipe


def test_normalize_transcript_matches_egs2_rules():
    assert normalize_transcript("mail  @ home, now.") == "mail at home now"
    assert normalize_transcript("#tag <unk>") == "hashtag tag unknown"
    assert normalize_transcript("Mute IT", lowercase=True) == "mute it"


def test_builder_writes_manifests_and_intent_list(recipe_dir: Path):
    rows = read_manifest(get_manifest_path(recipe_dir, "train"))
    assert len(rows) == 1
    assert rows[0]["intent"] == "audio_volume_mute"
    assert rows[0]["transcript"] == "Turn off the speakers"
    assert rows[0]["utt_id"] == "slurp_user1_r1"

    synthetic = read_manifest(get_manifest_path(recipe_dir, "train_synthetic"))
    assert synthetic[0]["transcript"] == "mute the speakers"
    assert synthetic[0]["utt_id"] == "slurp_synthetic_s2"

    # Only the training splits contribute intent labels.
    assert read_intent_labels(recipe_dir) == ["audio_volume_mute"]


def test_builder_leaves_no_temporary_files(recipe_dir: Path):
    """Manifests are written through a temp file that must be renamed away."""
    leftovers = sorted(p.name for p in (recipe_dir / "data" / "manifest").glob(".*"))
    assert leftovers == []


def test_builder_is_built_reports_readiness(tmp_path: Path, slurp_root: Path):
    builder = SlurpBuilder()
    recipe = tmp_path / "empty_recipe"
    recipe.mkdir()
    assert builder.is_source_prepared(recipe_dir=recipe, source_dir=slurp_root)
    assert not builder.is_built(recipe_dir=recipe, source_dir=slurp_root)
    builder.build(recipe_dir=recipe, source_dir=slurp_root)
    assert builder.is_built(recipe_dir=recipe, source_dir=slurp_root)


def test_builder_rejects_missing_corpus(tmp_path: Path):
    recipe = tmp_path / "recipe_without_corpus"
    recipe.mkdir()
    builder = SlurpBuilder()
    assert not builder.is_source_prepared(recipe_dir=recipe)
    with pytest.raises(FileNotFoundError, match="SLURP source not found"):
        builder.prepare_source(recipe_dir=recipe)


def test_dataset_returns_the_declared_fields(recipe_dir: Path):
    """A recipe sample must never carry utt_id: it breaks downstream collation."""
    dataset = SlurpDataset(split="devel", recipe_dir=recipe_dir)
    sample = dataset[0]
    assert sorted(sample) == ["speech", "text"]
    assert sample["text"] == "calendar_query what's on my agenda at noon"
    assert sample["speech"].dtype == np.float32


def test_training_samples_carry_no_plain_string_fields(recipe_dir: Path):
    """Training must not see the scoring references.

    `intent` and `reference_transcript` are plain strings that no preprocessor
    tokenizes, so `common_collate_fn` raises `AttributeError: 'str' object has
    no attribute 'dtype'` on them. They are read at scoring time from the test
    set, which is why `with_references` gates them and the training configs
    leave it off.
    """
    train = SlurpDataset(
        split="devel",
        recipe_dir=recipe_dir,
        with_transcript=True,
    )[0]
    assert "intent" not in train and "reference_transcript" not in train
    # `with_transcript` is the model's input and is unaffected by the gate
    assert train["transcript"] == "what's on my agenda at noon"

    scored = SlurpDataset(
        split="devel",
        recipe_dir=recipe_dir,
        with_references=True,
    )[0]
    assert sorted(scored) == ["intent", "reference_transcript", "speech", "text"]


def test_scoring_references_are_separate_from_the_transcript_input(
    recipe_dir: Path, tmp_path: Path
):
    """`metrics.yaml` scores against the corpus, never against the model's input.

    With `transcript_source` the `transcript` field holds a first-pass
    hypothesis. Scoring WER against that would compare the model with itself,
    so `reference_transcript` stays the corpus text either way.
    """
    source_dir = tmp_path / "inference_transcripts"
    _write_hypotheses(source_dir, "devel", ["a wrong guess"])
    dataset = SlurpDataset(
        split="devel",
        recipe_dir=recipe_dir,
        with_transcript=True,
        with_references=True,
        transcript_source=source_dir,
    )
    sample = dataset[0]

    assert sample["transcript"] == "a wrong guess"
    assert sample["reference_transcript"] == "what's on my agenda at noon"
    assert sample["intent"] == "calendar_query"


def test_dataset_declares_its_contract():
    names = [field.name for field in SlurpDataset.fields]
    assert names == [
        "speech",
        "text",
        "transcript",
        "intent",
        "reference_transcript",
    ]
    assert dict((f.name, f.optional) for f in SlurpDataset.fields)["transcript"]


def test_dataset_rejects_unknown_split(recipe_dir: Path):
    with pytest.raises(ValueError, match="Unknown split"):
        SlurpDataset(split="eval", recipe_dir=recipe_dir)


def test_gather_training_text_returns_transcripts_only(recipe_dir: Path):
    texts = gather_training_text(recipe_dir=recipe_dir)
    assert texts == ["Turn off the speakers", "mute the speakers"]


def test_dataset_requires_create_dataset(tmp_path: Path):
    """Preparation belongs to `create_dataset`, not to the first item read."""
    with pytest.raises(FileNotFoundError, match="Run the `create_dataset` stage"):
        SlurpDataset(split="devel", recipe_dir=tmp_path)


def test_gather_training_text_requires_create_dataset(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Run the `create_dataset` stage"):
        gather_training_text(recipe_dir=tmp_path)


def test_read_intent_labels_requires_create_dataset(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Intent label list not found"):
        read_intent_labels(tmp_path)


def _write_hypotheses(source_dir: Path, split: str, transcripts) -> None:
    """Write the SCP the infer stage dumps for one split."""
    scp_path = source_dir / split / "hyp_transcript.scp"
    scp_path.parent.mkdir(parents=True, exist_ok=True)
    scp_path.write_text(
        "".join(f"{i} {text}\n" for i, text in enumerate(transcripts)),
        encoding="utf-8",
    )


def test_gather_transcript_text_returns_the_reference_transcripts(recipe_dir: Path):
    """With no source the words come from the corpus transcript.

    The system turns these lines into the vocabulary `ESPnetSLUModel`
    detokenizes the transcript field through, so a missing word is a word the
    post-decoder can never read.
    """
    texts = gather_transcript_text(recipe_dir=recipe_dir)

    # "Turn off the speakers" (real, kept as written) and "mute the speakers"
    # (synthetic, lowercased) are the fixture's two training utterances.
    assert sorted(texts) == ["Turn off the speakers", "mute the speakers"]


def test_gather_transcript_text_follows_the_transcript_source(
    tmp_path: Path, recipe_dir: Path
):
    """With a source the words come from the hypotheses instead.

    That is what the ASR-transcript config trains on, so collecting from the
    reference would leave its own inputs as `<unk>`.
    """
    source_dir = tmp_path / "inference_transcripts"
    _write_hypotheses(source_dir, "train", ["turn of the speaker"])
    _write_hypotheses(source_dir, "train_synthetic", ["mood the speakers"])

    texts = gather_transcript_text(recipe_dir=recipe_dir, transcript_source=source_dir)

    assert sorted(texts) == ["mood the speakers", "turn of the speaker"]


def test_gather_transcript_text_reports_a_missing_source(
    tmp_path: Path, recipe_dir: Path
):
    """A source the infer stage has not filled in must say so."""
    with pytest.raises(FileNotFoundError, match="First-pass transcripts not found"):
        gather_transcript_text(
            recipe_dir=recipe_dir, transcript_source=tmp_path / "never_run"
        )
