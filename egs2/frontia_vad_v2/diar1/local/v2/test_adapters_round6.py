"""Tests of the readers of the corpora Shinji allowed on 2026-12-05
(local/v2/adapters_round6.py), each with its subset condition.

python3 -m pytest local/v2/test_adapters_round6.py
"""

import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import adapters  # noqa: E402
import adapters_round6 as r6  # noqa: E402
from registry import ADAPTERS  # noqa: E402
from test_adapters_round5 import FakeWriters, audio  # noqa: E402

NEW = (
    "commonvoice_13_0",
    "emns",
    "vibravox_speech",
    "vibravox_speechless",
    "kannada",
    "aid_interferers",
)


def run(name, root, **kw):
    w = FakeWriters()
    ADAPTERS[name].prepare(root, w, 0, 1, **kw)
    return w


def test_gate_admits_the_shinji_allow_corpora(tmp_path, monkeypatch):
    monkeypatch.delenv(adapters.SHEETS_ENV, raising=False)
    for name in NEW + ("recanvo",):
        assert name not in adapters.training_corpora()
    for d in ("commonvoice_13_0", "emns", "vibravox", "kannada", "aid_interferers",
              "recanvo"):  # fmt: skip
        (tmp_path / f"{d}.json").write_text(
            json.dumps({"verdict": "ALLOW", "decided_by": "Shinji Watanabe"})
        )
    used = adapters.training_corpora(tmp_path)
    assert set(NEW) <= set(used)
    assert "recanvo" not in used  # NOT_USED until its labels are decided


def tsv(rows):
    head = "client_id\tpath\tsentence\n"
    return head + "".join(f"{c}\t{p}\t{s}\n" for c, p, s in rows)


def cv13_locale(base, loc, validated, test, extra=()):
    """Omni-IO lists and blob of one locale; 1 s clips."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    t = base / "text" / "commonvoice_13_0" / loc
    t.mkdir(parents=True)
    (t / "validated.tsv").write_text(tsv(validated))
    (t / "test.tsv").write_text(tsv(test))
    a = base / "audio" / "commonvoice_13_0" / loc
    a.mkdir(parents=True)
    blob, rows = b"", []
    for k, c in enumerate([p for _, p, _ in validated] + list(extra)):
        data = audio(seed=k)
        rows.append(
            dict(id=f"{r6.CV13_RELEASE}/{loc}/clips/{c}", bin_index=0,
                 start_byte=len(blob), end_byte=len(blob) + len(data), duration=1.0)
        )  # fmt: skip
        blob += data
    (a / "blob_0.bin").write_bytes(blob)
    pq.write_table(pa.Table.from_pylist(rows), a / "metadata.parquet")


def test_cv13_validated_without_test_and_skipped_locales(tmp_path):
    base = tmp_path / "OMNIIO"
    for loc in ("cy", "ia"):
        clips = [f"common_voice_{loc}_{k}.mp3" for k in (1, 2, 3)]
        cv13_locale(
            base, loc,
            [("s1", clips[0], "un"), ("s2", clips[1], "dau"), ("s3", clips[2], "")],
            [("s2", clips[1], "dau")],
            extra=[f"common_voice_{loc}_9.mp3"],  # in other.tsv, not validated
        )  # fmt: skip
    w = run("commonvoice_13_0", tmp_path, skip_locales=("ia",))
    # validated, not in test.tsv, with a sentence; ia left out
    got = [(x["rec_id"], x["text"], x["lang_sym"]) for x in w.added()]
    assert got == [("cy-common_voice_cy_1", "un", "<cym>")]
    assert round(w.added()[0]["seconds"], 2) == 1.0


def test_cv13_reads_a_locale_up_to_its_budget(tmp_path):
    clips = [(f"s{k}", f"common_voice_cy_{k}.mp3", "un") for k in range(5)]
    cv13_locale(tmp_path / "OMNIIO", "cy", clips, [])
    w = run("commonvoice_13_0", tmp_path, read_hours_per_locale=2 / 3600)
    assert len(w.added()) == 2  # 1 s clips, 2 s read
    w = run("commonvoice_13_0", tmp_path, read_hours_per_locale=None)
    assert len(w.added()) == 5


def test_cv13_cap_and_cv27_locales():
    assert adapters.MAX_HOURS_PER_LANG["commonvoice_13_0"] == r6.CV13_HOURS_PER_LANG
    # the clean6 "commonvoice" (Common Voice 27.0) locales
    assert set(r6.CV13_SKIP_LOCALES) == set("ba bas en gn ky mrj nl ps skr".split())
    assert r6.CV13_READ_FACTOR > 1


def test_emns_complete_rows_only(tmp_path):
    (tmp_path / "cleaned_webm").mkdir()
    for n in ("a", "b"):
        (tmp_path / "cleaned_webm" / f"recorded_audio_{n}.webm").write_bytes(audio())
    (tmp_path / "metadata.csv").write_text(
        "id|utterance|description|emotion|date_created|status|gender|age|level"
        "|audio_recording|user_id\n"
        "1|Hello there.|d|Sad|x|Complete|F|20s|3|wavs/recorded_audio_a.webm|3\n"
        "2|Bye.|d|Sad|x|Pending|F|20s|3|wavs/recorded_audio_b.webm|3\n"
    )
    w = run("emns", tmp_path)
    assert [(x["rec_id"], x["text"]) for x in w.added()] == [
        ("recorded_audio_a", "Hello there.")
    ]
    assert w.skipped() == ["status Pending"]


def vibravox_parquet(path, speech=True):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        f"audio.{s}": {"bytes": audio(seed=i), "path": None}
        for i, s in enumerate(("headset_microphone", "throat_microphone"))
    }
    row.update(speaker_id="spk1", duration=1.0)
    if speech:
        row.update(sentence_id=1, raw_text="Bonjour à tous.")
    pq.write_table(pa.Table.from_pylist([row]), path)


def test_vibravox_clean_subsets_only(tmp_path):
    for subset in ("speech_clean", "speech_noisy", "speechless_clean",
                   "speechless_noisy"):  # fmt: skip
        for split in ("train", "validation", "test"):
            vibravox_parquet(
                tmp_path / subset / f"{split}-00000-of-00001.parquet",
                speech=subset.startswith("speech_"),
            )
    w = run("vibravox_speech", tmp_path)
    got = sorted((x["source"].split(":")[0], x["text"]) for x in w.added())
    assert got == [
        ("speech_clean/train-00000-of-00001.parquet", "Bonjour à tous."),
        ("speech_clean/validation-00000-of-00001.parquet", "Bonjour à tous."),
    ]
    w = run("vibravox_speechless", tmp_path)
    sources = sorted(x["source"] for x in w.added())
    assert sources == [
        "speechless_clean/train-00000-of-00001.parquet:0:headset_microphone",
        "speechless_clean/validation-00000-of-00001.parquet:0:headset_microphone",
    ]
    assert {x["negative_type"] for x in w.added()} == {"room_silence"}
    for subset in ("speech_noisy", "speechless_noisy"):
        with pytest.raises(ValueError):
            r6.vibravox_files(tmp_path, subset)


def test_kannada_sentences(tmp_path):
    (tmp_path / "10-06-02.wav").write_bytes(audio())
    (tmp_path / "10-06-07.wav").write_bytes(audio())
    w = run("kannada", tmp_path)
    assert [(x["rec_id"], x["text"], x["lang_sym"]) for x in w.added()] == [
        ("kannada_10-06-02", r6.KANNADA_SENTENCES["02"], "<kan>")
    ]
    assert w.skipped() == ["unknown sentence number"]


def test_aid_leaves_out_vocal_classes(tmp_path):
    a = tmp_path / "ARCHIVES"
    a.mkdir()
    names = [
        "zipper_01_RHODE_NT5",
        "zipper_01_SH_MKH800",
        "breath_02_SH_MKH800",
        "lip_flabber_01_RHODE_NT5",
        "whistle_03_SH_MKH800",
        "cough_01_SH_MKH800",
        "consonant_04_SH_MKH800",
    ]
    with zipfile.ZipFile(a / "AID.zip", "w") as z:
        z.writestr("AID/LICENSE", "CC BY 4.0")
        for n in names:
            z.writestr(f"AID/wavs/{n}.wav", audio())
    w = run("aid_interferers", tmp_path)
    added = sorted((x["rec_id"], x["negative_type"]) for x in w.added())
    assert added == [
        ("aid_zipper_01_RHODE_NT5", "zipper"),
        ("aid_zipper_01_SH_MKH800", "zipper"),
    ]
    assert r6.aid_class("AID/wavs/lip_flabber_01_SH_MKH800.wav") == "lip_flabber"


def test_recanvo_labels(tmp_path):
    (tmp_path / "a.wav").write_bytes(audio())
    (tmp_path / "b.wav").write_bytes(audio())
    (tmp_path / "dataset_file_directory.csv").write_text(
        "Filename,Participant,Label\na.wav,P01,laughter\nb.wav,P01,yes\n"
    )
    w = run("recanvo", tmp_path, speech_labels=("yes",))
    got = sorted(
        (x["rec_id"], x.get("negative_type"), "speech" in x) for x in w.added()
    )
    assert got == [("recanvo_a", "recanvo:laughter", False), ("recanvo_b", None, True)]
    assert "recanvo" in adapters.NOT_USED


def test_ipse_dixit_interviews_only():
    assert r6.ipse_dixit_kept("Nicholas Bagley on Reforming Administrative Procedure")
    for t in (
        "From the Archives 114: Barbara Ringer on Implementing the Copyright Law",
        "The Homicide Squad 1: The Banks of the Ohio",
        "Lex Phonographica 6: Lawrence Lessig, The Law of the Horse",
        "Coronavirus Cocktail Hour 5: Antrim Cocktail",
        "Ben Carter's Imaginary Commencement Address",
    ):
        assert not r6.ipse_dixit_kept(t), t


def test_technische_aufklaerung_subset():
    for f in (
        "ta007-anne-roth.mp3",
        "ta011-pk.mp3",
        "ta044-snowden-filmeindruecke-und-podiumsdiskussion.mp3",
        "ta061-zwischenstand-pk-der-opposition-zum-sondervotum.mp3",
        "ARCHIVES/ta062-ende-des-podcasts-bundestagsdebatte-zum-abschlussbericht.mp3",
    ):
        assert not r6.technische_aufklaerung_kept(f), f
    assert r6.technische_aufklaerung_kept(
        "ta027-oeffentliche-sitzung-am-28-01-2016.mp3"
    )
    assert r6.episode_hours(
        [("ta001-a.mp3", "1:00:00"), ("ta007-b.mp3", "30:00")],
        r6.technische_aufklaerung_kept,
    ) == (1.0, 1.5)
