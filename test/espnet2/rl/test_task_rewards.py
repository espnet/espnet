"""Speaker, verification, long-form, multi-speaker and mixed rewards and contracts."""

import json

import pytest

from espnet2.rl.batch import collate_rollouts
from espnet2.rl.rewards import REWARDS, get_reward, outcome_rewards
from espnet2.rl.rewards.asr import (
    longform_wer_reward,
    word_error_reward,
)
from espnet2.rl.rewards.cpwer import (
    concatenated_wer,
    multispeaker_cpwer_reward,
    split_speaker_streams,
)
from espnet2.rl.rewards.mixed import mixed_task_reward
from espnet2.rl.rewards.speaker import (
    match_speaker,
    speaker_id_reward,
    speaker_verification_reward,
)
from espnet2.rl.tasks.manifest import read_manifest

CHOICES = ["1263", "374", "8842", "2277"]


def speaker_source(**updates):
    return {
        "id": "spk-1",
        "mode": "audio_text",
        "speaker": "1263",
        "speaker_choices": list(CHOICES),
        **updates,
    }


def longform_source(words=250, **updates):
    return {
        "id": "lf-1",
        "mode": "audio_text",
        "reference": " ".join(f"w{index}" for index in range(words)),
        "min_reference_words": 200,
        **updates,
    }


def verification_source(verdict="same", identity="a__b__4s"):
    return {
        "id": identity,
        "verdict": verdict,
        "verdict_choices": ["same", "different"],
        "reward_task": "speaker_verification",
    }


def verification_score(text, verdict="same"):
    return speaker_verification_reward(verification_source(verdict), {"text": text})


def multispeaker_source(**updates):
    return {
        "id": "ms-1",
        "mode": "audio_text",
        "references": ["hello there my friend", "i am leaving now"],
        "speaker_tags": ["<spk0>", "<spk1>"],
        **updates,
    }


# --------------------------------------------------------------- speaker id


def test_speaker_label_is_matched_as_words_not_as_a_substring():
    # "1263" must not be found inside a longer number, and a stated label is
    # recognized without an answer tag.
    assert match_speaker("the speaker is 1263", CHOICES) == (0, "unique")
    assert match_speaker("speaker 12634", CHOICES) == (None, "none")
    assert match_speaker("either 374 or 8842", CHOICES) == (None, "ambiguous")


def test_speaker_reward_scores_accuracy_plus_a_terminal_format_bonus():
    source = speaker_source()
    exact = speaker_id_reward(source, {"text": "Low voice. <answer>1263</answer>"})
    assert exact["reward"] == pytest.approx(1.1)
    assert (exact["acc"], exact["format"], exact["path_tag"]) == (1.0, 1.0, 1.0)

    wrong = speaker_id_reward(source, {"text": "<answer>374</answer>"})
    assert wrong["reward"] == pytest.approx(0.1)
    assert (wrong["acc"], wrong["parsed"]) == (0.0, 1.0)

    untagged = speaker_id_reward(source, {"text": "I think it is 1263"})
    assert untagged["reward"] == pytest.approx(1.0)
    assert (untagged["format"], untagged["path_line"]) == (0.0, 1.0)

    # Naming two candidates earns no accuracy: the response chose nobody.
    hedged = speaker_id_reward(source, {"text": "<answer>374 or 8842</answer>"})
    assert (hedged["acc"], hedged["ambiguous"], hedged["reward"]) == (
        0.0,
        1.0,
        pytest.approx(0.1),
    )

    silent = speaker_id_reward(source, {"text": ""})
    assert (silent["acc"], silent["parsed"], silent["reward"]) == (0.0, 0.0, 0.0)


# ------------------------------------------------------- speaker verification


def test_verification_tagged_correct_answer_earns_accuracy_and_format():
    scores = verification_score("The voices match. <answer>same</answer>", "same")
    assert scores["acc"] == 1.0
    assert scores["format"] == 1.0
    assert scores["parsed"] == 1.0
    assert scores["reward"] == pytest.approx(1.1)
    assert scores["path_tag"] == 1.0


def test_verification_tagged_wrong_answer_keeps_only_the_format_bonus():
    scores = verification_score("<answer>different</answer>", "same")
    assert scores["acc"] == 0.0
    assert scores["format"] == 1.0
    assert scores["reward"] == pytest.approx(0.1)


def test_verification_falls_back_to_the_last_line_without_a_tag():
    scores = verification_score(
        "A long caption about the recording.\nThe speakers are different.",
        "different",
    )
    assert scores["path_line"] == 1.0
    assert scores["format"] == 0.0
    assert scores["acc"] == 1.0
    assert scores["reward"] == pytest.approx(1.0)


def test_per_class_columns_reconstruct_tpr_tnr_and_balanced_accuracy():
    # A policy that always answers "same": accuracy 0.5 on a balanced set, but
    # balanced accuracy exactly 0.5 -- which is the point of these columns.
    batch = [
        verification_score("<answer>same</answer>", verdict)
        for verdict in ["same"] * 4 + ["different"] * 4
    ]

    def mean(name):
        return sum(row[name] for row in batch) / len(batch)

    assert mean("acc") == pytest.approx(0.5)
    tpr = mean("hit_same") / mean("true_same")
    tnr = mean("hit_different") / mean("true_different")
    assert tpr == pytest.approx(1.0)
    assert tnr == pytest.approx(0.0)
    assert (tpr + tnr) / 2 == pytest.approx(0.5)
    assert mean("said_same") == pytest.approx(1.0)


# --------------------------------------------------------- corpus leak gates
#
# These assert the five construction properties that make a verification corpus
# unsolvable without listening. They are here, not only in the preparer's
# comments, so that refactoring the preparer cannot silently drop one: each
# test crafts a corpus violating exactly one property and requires a rejection.


def verification_pair(identity, verdict, left, right, chapters=("c1", "c2"), **extra):
    return {
        "id": identity,
        "verdict": verdict,
        "verdict_choices": ["same", "different"],
        "reward_task": "speaker_verification",
        "prompt": "P",
        "total_seconds": 8.4,
        "segments": [
            {"speaker": left, "chapter": chapters[0]},
            {"speaker": right, "chapter": chapters[1]},
        ],
        **extra,
    }


def verification_corpus(speakers=("a", "b", "c", "d"), per=3):
    """Balanced, pool-symmetric, cross-chapter: must pass every gate."""
    rows, index = [], 0
    for _ in range(per):
        for speaker in speakers:
            rows.append(verification_pair(f"p{index}", "same", speaker, speaker))
            index += 1
        for left, right in zip(speakers, speakers[1:] + speakers[:1]):
            rows.append(verification_pair(f"n{index}", "different", left, right))
            index += 1
    return rows


def test_a_clean_corpus_passes_every_gate():
    speaker_verification_reward.validate_sources(verification_corpus())


def test_a_same_speaker_pair_from_one_recording_is_rejected():
    rows = verification_corpus()
    rows[0]["segments"][1]["chapter"] = rows[0]["segments"][0]["chapter"]
    with pytest.raises(ValueError, match="one \nrecording|one recording"):
        speaker_verification_reward.validate_sources(rows)


def test_a_prompt_that_predicts_the_label_is_rejected():
    rows = verification_corpus(per=4)
    for row in rows:
        row["prompt"] = "SAME-PROMPT" if row["verdict"] == "same" else "DIFF-PROMPT"
    with pytest.raises(ValueError, match="prompt value .* carries label"):
        speaker_verification_reward.validate_sources(rows)


# ---------------------------------------------------------------- long-form


def test_longform_reward_separates_early_stopping_from_looping():
    source = longform_source(words=200)
    half = " ".join(f"w{index}" for index in range(100))
    stopped = longform_wer_reward(source, {"text": half, "finish_reason": "stop"})
    # 100 deletions over 200 reference words.
    assert stopped["wer"] == pytest.approx(0.5)
    assert stopped["reward"] == pytest.approx(-0.5)
    assert stopped["length_ratio"] == pytest.approx(0.5)
    assert (stopped["truncated"], stopped["repeat_rate"]) == (0.0, 0.0)

    looped = longform_wer_reward(
        source,
        {
            "text": " ".join(["w0 w1 w2 w3 w4 w5 w6 w7 w8"] * 30),
            "finish_reason": {"type": "length"},
        },
    )
    assert looped["truncated"] == 1.0
    assert looped["repeat_rate"] > 0.9
    assert looped["length_ratio"] > 1.0
    # However many words a loop inserts, it never scores below silence.
    assert looped["reward"] == pytest.approx(-1.0)

    empty = longform_wer_reward(source, {"text": ""})
    assert (empty["empty"], empty["reward"]) == (1.0, pytest.approx(-1.0))


# ------------------------------------------------------- multi-speaker cpWER


def test_cpwer_is_invariant_to_which_tag_a_speaker_was_given():
    source = multispeaker_source()
    first, second = source["references"]
    ordered = multispeaker_cpwer_reward(
        source, {"text": f"<spk0> {first} <spk1> {second}"}
    )
    swapped = multispeaker_cpwer_reward(
        source, {"text": f"<spk0> {second} <spk1> {first}"}
    )
    assert ordered["cpwer"] == swapped["cpwer"] == 0.0
    assert ordered["reward"] == swapped["reward"] == 0.0
    assert ordered["tag_format"] == 1.0


def test_cpwer_counts_a_missing_speaker_as_whole_stream_deletions():
    source = multispeaker_source()
    first, _ = source["references"]
    row = multispeaker_cpwer_reward(source, {"text": f"<spk0> {first}"})
    # Four words of speaker one are right; all four of speaker two are missing.
    assert row["cpwer"] == pytest.approx(4 / 8)
    assert (row["tag_format"], row["empty_streams"]) == (0.0, 1.0)


def test_cpwer_joins_repeated_turns_of_one_speaker_in_order():
    streams, preamble, stated = split_speaker_streams(
        "<spk0> hello <spk1> hi <spk0> again", ["<spk0>", "<spk1>"]
    )
    assert streams == {"<spk0>": "hello again", "<spk1>": "hi"}
    assert (preamble, stated) == ("", ["<spk0>", "<spk1>", "<spk0>"])


def test_cpwer_normalizes_by_total_reference_words_not_per_speaker():
    # One long and one short reference: a short speaker's errors cannot
    # dominate, which per-speaker averaging would allow.
    assert concatenated_wer(["a b c d e f g h", "i"], ["a b c d e f g h", "i"]) == 0.0
    assert concatenated_wer(["a b c d e f g h", "i"], ["a b c d e f g h", "x"]) == (
        pytest.approx(1 / 9)
    )


# ----------------------------------------------------------- mixed-task mix


def batched_component(sources, generations):
    batched_component.calls.append(len(sources))
    return [{"reward": -float(len(generation["text"]))} for generation in generations]


batched_component.batched = True
batched_component.calls = []


def test_every_record_is_scored_by_the_task_it_declares():
    sources = [
        speaker_source(id="a", reward_task="speaker_id"),
        longform_source(id="b", reward_task="longform_wer", words=200),
        speaker_source(id="c", reward_task="speaker_id"),
    ]
    generations = [
        {"text": "<answer>1263</answer>"},
        {"text": " ".join(f"w{index}" for index in range(200))},
        {"text": "<answer>374</answer>"},
    ]
    rows = mixed_task_reward(sources, generations)
    assert [row["reward"] for row in rows] == [
        pytest.approx(1.1),
        pytest.approx(0.0),
        pytest.approx(0.1),
    ]
    # One fixed column set, so outcome_rewards can log batch means.
    assert {tuple(sorted(row)) for row in rows} == {
        (
            "reward",
            "share_longform_wer",
            "share_speaker_id",
            "sum_longform_wer",
            "sum_speaker_id",
        )
    }
    share = sum(row["share_speaker_id"] for row in rows) / len(rows)
    total = sum(row["sum_speaker_id"] for row in rows) / len(rows)
    assert total / share == pytest.approx(0.6)  # (1.1 + 0.1) / 2


def test_an_unknown_reward_name_lists_the_registered_names():
    with pytest.raises(ValueError, match="Unknown reward 'speaker-identification'"):
        get_reward("speaker-identification")
    # The task names the preparers stamp into reward_task stay registered.
    assert {"asr_wer", "longform_wer", "speaker_id", "multispeaker_cpwer"} <= set(
        REWARDS
    )


def test_every_registered_reward_resolves_and_no_name_is_the_default_wer():
    for name in REWARDS:
        assert callable(get_reward(name)), name
    assert get_reward(None) is get_reward("wer") is word_error_reward
    assert get_reward("espnet2.rl.rewards.asr:asr_wer_reward") is get_reward("asr_wer")


def test_mixed_rewards_reach_the_trainer_through_outcome_rewards():
    sources = [
        speaker_source(id="a", reward_task="speaker_id"),
        longform_source(id="b", reward_task="longform_wer", words=200),
    ]
    texts = [
        "<answer>1263</answer>",
        " ".join(f"w{index}" for index in range(100)),
    ]
    generations = [
        {
            "source_id": source["id"],
            "token_ids": [7, 7],
            "log_probs": [-1.0, -1.0],
            "prompt_token_ids": [1],
            "text": text,
        }
        for source, text in zip(sources, texts, strict=True)
    ]
    batch = collate_rollouts(sources, generations, 1)
    rewards, token_rewards, metrics = outcome_rewards(batch, "mixed")
    assert rewards.tolist() == [pytest.approx(1.1), pytest.approx(-0.5)]
    # The reward lands on each candidate's last sampled action.
    assert token_rewards[0].tolist() == [0.0, pytest.approx(1.1)]
    assert metrics["reward/share_speaker_id"] == pytest.approx(0.5)
    assert metrics["reward/sum_longform_wer"] == pytest.approx(-0.25)


def test_speaker_contract_rejects_a_candidate_list_that_leaks_the_label(tmp_path):
    """The gap this closes: no reward can see how the data was built.

    A per-speaker-constant candidate list makes the list a function of the
    label whenever training and heldout share one speaker inventory, which is
    the only closed-set split a disjoint-speaker corpus allows.
    """
    config = type("C", (), {"reward_function": "speaker_id"})()

    def manifest(name, records):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return path

    leaky = [
        {
            "id": f"{speaker}-c-{index:04d}",
            "speaker": speaker,
            # same list, same order, for every utterance of this speaker
            "speaker_choices": ["A", "B"] if speaker == "A" else ["B", "A"],
        }
        for speaker in ("A", "B")
        for index in range(3)
    ]
    with pytest.raises(ValueError, match="identifies the answer"):
        read_manifest(manifest("leaky.jsonl", leaky), config=config)

    # Declaring the per-speaker draw is an acknowledged choice, not an accident.
    acknowledged = [{**r, "choice_key": "speaker"} for r in leaky]
    assert len(read_manifest(manifest("ack.jsonl", acknowledged), config=config)) == 6

    # Varying the list per utterance closes the channel.
    safe = [
        {**r, "speaker_choices": (["A", "B"] if i % 2 else ["B", "A"])}
        for i, r in enumerate(leaky)
    ]
    assert len(read_manifest(manifest("safe.jsonl", safe), config=config)) == 6

    # One utterance per speaker cannot leak anything, so it must still pass.
    single = [
        {"id": "A-c-0000", "speaker": "A", "speaker_choices": ["A", "B"]},
        {"id": "B-c-0000", "speaker": "B", "speaker_choices": ["B", "A"]},
    ]
    assert len(read_manifest(manifest("single.jsonl", single), config=config)) == 2
