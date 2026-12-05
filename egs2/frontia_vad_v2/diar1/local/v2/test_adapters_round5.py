"""Tests of the round 2-4 readers (local/v2/adapters_round5.py) on tiny corpora.

python3 -m pytest local/v2/test_adapters_round5.py
"""

import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parent))

import adapters  # noqa: E402
import adapters_round5 as r5  # noqa: E402
from registry import ADAPTERS, AUTO, hash_split  # noqa: E402


class FakeWriter:
    def __init__(self):
        self.added, self.skipped = [], []

    def add(self, rec_id, x, rate, **kw):
        self.added.append(dict(rec_id=rec_id, seconds=len(x) / rate, **kw))
        return 1

    def skip(self, source, reason):
        self.skipped.append((source, reason))


class FakeWriters(dict):
    def __missing__(self, split):
        if split.startswith(AUTO):
            return self[hash_split(split[len(AUTO) :])]
        self[split] = FakeWriter()
        return self[split]

    def added(self):
        return [a for w in self.values() for a in w.added]

    def skipped(self):
        return [r for w in self.values() for _, r in w.skipped]


def audio(seconds=1.0, fmt="WAV", rate=16000, seed=0):
    x = np.random.default_rng(seed).standard_normal(int(seconds * rate)) * 0.1
    b = io.BytesIO()
    soundfile.write(b, x.astype(np.float32), rate, format=fmt)
    return b.getvalue()


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def run(name, root, **kw):
    w = FakeWriters()
    ADAPTERS[name].prepare(root, w, 0, 1, **kw)
    return w


def test_registered_out_of_training_until_provenance():
    for name in ("ruv", "manatts", "clartts", "tatoeba_audio"):
        assert ADAPTERS[name].label_source == "A"
        assert adapters.NOT_USED[name] == adapters.AWAITING_PROVENANCE
        assert name not in adapters.training_corpora()


def test_ruv(tmp_path):
    a = tmp_path / "ARCHIVES"
    write_tsv(
        a / "metadata.tsv",
        [
            dict(
                seg_id="prog1.flac",
                utt_id="prog1_0000.flac",
                speaker_id="1",
                duration=1,
                text="góðan daginn",
            ),
            dict(
                seg_id="prog1.flac",
                utt_id="prog1_0001.flac",
                speaker_id="1",
                duration=1,
                text="takk",
            ),
        ],
    )
    with zipfile.ZipFile(a / "cut_audio_RELEASE.zip", "w") as z:
        z.writestr("audio_RELEASE/prog1_0000.flac", audio(fmt="FLAC"))
    w = run("ruv", tmp_path)
    assert [(x["rec_id"], x["text"], x["lang_sym"]) for x in w.added()] == [
        ("prog1_0000", "góðan daginn", "<isl>")
    ]
    assert w.skipped() == ["not in the archive"]


def test_manatts_and_clartts(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = tmp_path / "mana" / "ARCHIVES" / "dataset"
    d.mkdir(parents=True)
    rows = [
        {
            "file name": "art1_1",
            "transcript": "سلام",
            "CER": 0.05,
            "audio": audio(),
            "samplerate": 16000,
        },
        {
            "file name": "art1_2",
            "transcript": "بد",
            "CER": 0.6,
            "audio": audio(),
            "samplerate": 16000,
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), d / "dataset_part_001.parquet")
    w = run("manatts", tmp_path / "mana")
    assert [(x["rec_id"], x["lang_sym"]) for x in w.added()] == [("art1_1", "<fas>")]
    assert any("CER" in r for r in w.skipped())
    c = tmp_path / "clar" / "ARCHIVES"
    c.mkdir(parents=True)
    rows = [
        {
            "text": "نص",
            "file": "wav/00001.wav",
            "audio": {"bytes": audio(), "path": None},
            "sampling_rate": 16000,
        }
    ]
    pq.write_table(pa.Table.from_pylist(rows), c / "train-00000-of-00001.parquet")
    w = run("clartts", tmp_path / "clar")
    assert [(x["rec_id"], x["lang_sym"]) for x in w.added()] == [("00001", "<ara>")]


def test_tatoeba_licence_filter(tmp_path, monkeypatch):
    dl = tmp_path / "downloads"
    write_tsv(
        dl / "tatoeba_audio.text.tsv",
        [
            dict(
                relative_path="ARCHIVES/1.mp3",
                audio_id=1,
                sentence_id=10,
                lang="rus",
                text="Привет",
            ),
            dict(
                relative_path="ARCHIVES/2.mp3",
                audio_id=2,
                sentence_id=11,
                lang="eng",
                text="Hi",
            ),
        ],
    )
    write_tsv(
        dl / "tatoeba_audio.licences.tsv",
        [
            dict(
                relative_path="ARCHIVES/1.mp3",
                licence="CC-BY-4.0",
                licence_url="",
                creator="a",
                source_page="",
            ),
            dict(
                relative_path="ARCHIVES/2.mp3",
                licence="CC-BY-NC-4.0",
                licence_url="",
                creator="b",
                source_page="",
            ),
        ],
    )
    monkeypatch.setattr(r5, "DOWNLOADS", dl)
    root = tmp_path / "tatoeba"
    (root / "ARCHIVES").mkdir(parents=True)
    for k in (1, 2):
        (root / "ARCHIVES" / f"{k}.mp3").write_bytes(audio())
    w = run("tatoeba_audio", root)
    assert [(x["text"], x["lang_sym"]) for x in w.added()] == [("Привет", "<rus>")]
    assert any("licence" in r for r in w.skipped())


def test_cv_archives_read_both_directories_once(tmp_path):
    from adapters_read_vocal import cv_archives

    a = tmp_path / "commonvoice_27_0" / "ARCHIVES"
    b = tmp_path / "commonvoice_spontaneous_5_0" / "ARCHIVES"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    for n in ("x-27.tar.gz", "sps-amba.tar.gz"):
        (a / n).write_bytes(b"")
    for n in ("sps-amba.tar.gz", "sps-dani.tar.gz"):
        (b / n).write_bytes(b"")
    got = [(p.parent.parent.name, p.name) for p in cv_archives(a.parent)]
    assert got == [
        ("commonvoice_27_0", "sps-amba.tar.gz"),
        ("commonvoice_spontaneous_5_0", "sps-dani.tar.gz"),
        ("commonvoice_27_0", "x-27.tar.gz"),
    ]
    assert ADAPTERS["commonvoice"].directory == "commonvoice_27_0"


def add_member(t, name, data):
    import tarfile

    info = tarfile.TarInfo(name)
    info.size = len(data)
    t.addfile(info, io.BytesIO(data))


def test_raddromur_mafia_filter(tmp_path):
    a = tmp_path / "ARCHIVES"
    a.mkdir()
    meta = (
        "id\tfilename\tpodcast_id\tsegment_num\tstart_time\tsentence_norm\tlanguage"
        "\tcreated_at\tmafia_score\tduration\tsample_rate\n"
        "ep1-0001\tep1-0001.flac\tep1\t0001\t0\tgóð setning\tIcelandic\tx"
        "\t0.1\t1\t16000\n"
        "ep1-0002\tep1-0002.flac\tep1\t0002\t0\tslæm\tIcelandic\tx\t0.9\t1\t16000\n"
    )
    with zipfile.ZipFile(a / "RADDROMUR_22.09.zip", "w") as z:
        z.writestr("RADDROMUR_22.09/metadata.tsv", meta)
        for k in (1, 2):
            z.writestr(
                f"RADDROMUR_22.09/speech/p/ep1/ep1-000{k}.flac", audio(fmt="FLAC")
            )
    w = run("raddromur", tmp_path)
    assert [x["text"] for x in w.added()] == ["góð setning"]
    assert any("mafia" in r for r in w.skipped())


def test_speechocean762_train_only(tmp_path):
    import tarfile

    a = tmp_path / "ARCHIVES"
    a.mkdir()
    with tarfile.open(a / "speechocean762.tar.gz", "w:gz") as t:
        add_member(t, "speechocean762/WAVE/SPEAKER0001/000010011.WAV", audio())
        add_member(t, "speechocean762/WAVE/SPEAKER0002/000020011.WAV", audio())
        add_member(t, "speechocean762/train/text", b"000010011 WE CALL IT BEAR\n")
        add_member(t, "speechocean762/train/utt2spk", b"000010011 0001\n")
        add_member(t, "speechocean762/test/text", b"000020011 TEST\n")
    w = run("speechocean762", tmp_path)
    assert [(x["rec_id"], x["text"]) for x in w.added()] == [
        ("000010011", "we call it bear")
    ]


def test_mc_speech(tmp_path):
    import tarfile

    a = tmp_path / "ARCHIVES"
    a.mkdir()
    with tarfile.open(a / "mcspeech.tar.gz", "w:gz") as t:
        add_member(t, "mcspeech/wavs/abc.wav", audio())
        add_member(
            t, "mcspeech/transcripts.tsv", "id\ttranscript\nabc\tZdanie.\n".encode()
        )
    w = run("mc_speech", tmp_path)
    assert [(x["rec_id"], x["lang_sym"]) for x in w.added()] == [("abc", "<pol>")]


def test_spjallromur_clips(tmp_path):
    import json

    words = [
        dict(word="Hæ,", start=0.5, end=0.8),
        dict(word="heyrirðu", start=1.0, end=1.4),
        dict(word="já", start=4.0, end=4.3),
    ]
    clips = r5.spjall_clips(words, 1.0)
    assert clips == [(0.5, 1.4, "Hæ, heyrirðu"), (4.0, 4.3, "já")]
    a = tmp_path / "ARCHIVES"
    a.mkdir()
    with zipfile.ZipFile(a / "spjallromur_2026-10.zip", "w") as z:
        z.writestr("spjallromur/half_conversations/c1/a_c1_20-29_f.wav", audio(5))
        z.writestr(
            "spjallromur/half_conversations/c1/a_c1_20-29_f.json",
            json.dumps({"words": words}),
        )
    w = run("spjallromur", tmp_path)
    got = [(x["text"], round(x["seconds"], 1)) for x in w.added()]
    assert got == [("Hæ, heyrirðu", 0.9), ("já", 0.3)]


def test_raw_sample_cells_and_stereo_become_mono(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = tmp_path / "ARCHIVES" / "dataset"
    d.mkdir(parents=True)
    samples = (np.random.default_rng(1).standard_normal(8000) * 0.1).tolist()
    rows = [
        {
            "file name": "a_1",
            "transcript": "سلام",
            "CER": 0.0,
            "audio": samples,
            "samplerate": 16000,
        }
    ]
    pq.write_table(pa.Table.from_pylist(rows), d / "dataset_part_001.parquet")
    w = run("manatts", tmp_path)
    assert [round(x["seconds"], 2) for x in w.added()] == [0.5]
    stereo = np.stack([np.ones(100), np.zeros(100)], 1).astype(np.float32)
    x, rate = r5._decode_cell(FakeWriter(), "s", (stereo, 16000))
    assert x.shape == (100,) and float(x[0]) == 0.5


def test_malromur_names_and_urls_only():
    from adapters_read_vocal import malromur_prompt_ok

    assert malromur_prompt_ok("Þórdís")
    assert malromur_prompt_ok("seltjarnarnes.is")
    assert malromur_prompt_ok("blog.is")
    assert not malromur_prompt_ok("Eldur kviknaði í dýnu")
    assert not malromur_prompt_ok("Klukkan fjögur")
    assert not malromur_prompt_ok("")


def test_download_only_corpora_out_of_training(tmp_path):
    import json

    for name in ("zeroth_korean", "aishell3"):
        assert name in adapters.NOT_USED
        # an ALLOW sheet does not bring a NOT_USED corpus back
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"verdict": "ALLOW", "decided_by": "Shinji Watanabe"})
        )
        assert name not in adapters.training_corpora(tmp_path)


def test_new_corpus_needs_a_shinji_allow_sheet(tmp_path, monkeypatch):
    import json

    monkeypatch.delenv(adapters.SHEETS_ENV, raising=False)
    name = "ruv"
    monkeypatch.delitem(adapters.NOT_USED, name)
    assert name not in adapters.training_corpora()
    sheet = tmp_path / f"{ADAPTERS[name].directory}.json"
    sheet.write_text(
        json.dumps(
            {"verdict": "ALLOW", "decided_by": "Claude (proposal, not yet decided)"}
        )
    )
    assert name not in adapters.training_corpora(tmp_path)
    sheet.write_text(
        json.dumps({"verdict": "ALLOW", "decided_by": "Shinji Watanabe (2026-12-05)"})
    )
    assert name in adapters.training_corpora(tmp_path)
    monkeypatch.setenv(adapters.SHEETS_ENV, str(tmp_path))
    assert name in adapters.training_corpora()
    sheet.write_text(
        json.dumps({"verdict": "DOWNLOAD_ONLY", "decided_by": "Shinji Watanabe"})
    )
    assert name not in adapters.training_corpora(tmp_path)


def test_established_corpora_need_no_sheet(monkeypatch):
    monkeypatch.delenv(adapters.SHEETS_ENV, raising=False)
    used = set(adapters.training_corpora())
    assert used == adapters.ESTABLISHED - set(adapters.NOT_USED)
