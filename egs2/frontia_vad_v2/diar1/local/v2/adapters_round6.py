"""Corpora with an ALLOW verdict decided by Shinji on 2026-12-05.

Each reader applies the subset condition of the corpus's provenance sheet
(data-provenance-check, decided_by Shinji):

- commonvoice_13_0: validated clips only, the official test split left out,
  the locales of the Common Voice 27.0 corpus (commonvoice) left out;
- emns, kannada: all clips;
- vibravox_speech, vibravox_speechless: the clean subsets only (speech_noisy
  and speechless_noisy are left out);
- aid_interferers: the human vocal classes left out (non-speech use);
- recanvo: all clips, but registered in adapters.NOT_USED until the labels
  are decided (some of its vocalization labels are words);
- ipse_dixit, technische_aufklaerung: the episode filters only; the
  podcasts have no transcripts, so no reader writes them yet.
"""

import csv
import io
import re
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from adapters_farfield_read import _add_text
from adapters_nonspeech import _add_clips
from adapters_read_vocal import CV_LANGS, lang_sym, mine_key
from adapters_round5 import _audio_of, _decode_cell, _parquet_rows
from registry import corpus, split_by_hash
from sources import decode

# ---------------------------------------------------------------- Common Voice 13.0

CV13_RELEASE = "cv-corpus-13.0-2023-03-09"
# Locales that the Common Voice 27.0 corpus (commonvoice) holds: left out here,
# so that no clip or speaker is in both corpora.
# (the "lang" values of corpus commonvoice in the clean6 training lists)
CV13_SKIP_LOCALES: Tuple[str, ...] = (
    "ba", "bas", "en", "gn", "ky", "mrj", "nl", "ps", "skr",
)  # fmt: skip
# Training hours per language (adapters.MAX_HOURS_PER_LANG): the largest cap
# with which the validated clips without test.tsv of the other locales sum to
# 2,000 h at most (43.0 h, measured from metadata.parquet durations on ABCI).
CV13_HOURS_PER_LANG = 43.0
# A shard stops reading a locale once the clips it read sum to this factor times
# its share of the cap (dev clips and the per-language sum of locales such as
# zh-CN/zh-HK/zh-TW stay below it); the writers apply the cap itself.
CV13_READ_FACTOR = 1.25


def cv13_rows(validated: str, test: str) -> Dict[str, Tuple[str, str]]:
    """{clip file name: (client_id, sentence)} of validated.tsv without test.tsv."""

    def rows(text):
        return csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)

    test_clips = {r["path"] for r in rows(test) if r.get("path")}
    return {
        r["path"]: (r["client_id"], r["sentence"])
        for r in rows(validated)
        if r.get("path") and r.get("sentence") and r["path"] not in test_clips
    }


@corpus("commonvoice_13_0", "commonvoice_13_0", "read", "A", "CC0-1.0")
def commonvoice_13_0(
    root,
    writers,
    shard: int,
    nshards: int,
    skip_locales=CV13_SKIP_LOCALES,
    read_hours_per_locale: Optional[float] = CV13_READ_FACTOR * CV13_HOURS_PER_LANG,
):
    """Common Voice 13.0 (cv-corpus-13.0-2023-03-09), from its Omni-IO copy.

    OMNIIO/text/commonvoice_13_0/<locale>/{validated,test}.tsv are the
    release's lists; OMNIIO/audio/commonvoice_13_0/<locale>/metadata.parquet
    gives each clip's blob file (blob_<bin_index>.bin) and byte range of the
    original MP3. Only validated clips are used, without those of test.tsv;
    locales in skip_locales and locales without an OWSM language are left
    out. Clips are the shard units; train/dev by speaker (client_id). The
    hours per language are capped by adapters.MAX_HOURS_PER_LANG; a shard
    reads a locale's clips only until their metadata durations sum to
    read_hours_per_locale / nshards (None: all clips).
    """
    budget = (
        None
        if read_hours_per_locale is None
        else read_hours_per_locale * 3600.0 / nshards
    )
    base = Path(root) / "OMNIIO"
    for tdir in sorted((base / "text" / "commonvoice_13_0").iterdir()):
        loc = tdir.name
        if loc in skip_locales:
            continue
        code = CV_LANGS.get(loc)
        if lang_sym(code) is None:
            writers["train"].skip(loc, "no OWSM language")
            continue
        listed = cv13_rows(
            (tdir / "validated.tsv").read_text(encoding="utf-8"),
            (tdir / "test.tsv").read_text(encoding="utf-8"),
        )
        adir = base / "audio" / "commonvoice_13_0" / loc
        cols = ["id", "bin_index", "start_byte", "end_byte", "duration"]
        blobs = {}
        read = 0.0
        try:
            for r in _parquet_rows(adir / "metadata.parquet", cols):
                clip = r["id"].rsplit("/", 1)[-1]
                if clip not in listed or not mine_key(clip, shard, nshards):
                    continue
                if budget is not None and read >= budget:
                    break
                read += r["duration"]
                client, text = listed[clip]
                w = writers[split_by_hash(client)]
                k = r["bin_index"]
                if k not in blobs:
                    blobs[k] = open(adir / f"blob_{k}.bin", "rb")
                f = blobs[k]
                f.seek(r["start_byte"])
                source = f"{CV13_RELEASE}/{loc}/clips/{clip}"
                x, rate = _decode_cell(
                    w, source, f.read(r["end_byte"] - r["start_byte"])
                )
                if x is not None:
                    _add_text(
                        w, f"{loc}-{Path(clip).stem}", x, rate, text, lang_sym(code),
                        source, loc, mic="device",
                    )  # fmt: skip
        finally:
            for f in blobs.values():
                f.close()


# ---------------------------------------------------------------- EMNS


@corpus("emns", "emns", "read", "A", "Apache-2.0")
def emns(root, writers, shard: int, nshards: int):
    """EMNS /Imz/ (OpenSLR 136): one actor's emotive English prompts.

    metadata.csv ("|"-separated: id, utterance, ..., status, ...,
    audio_recording) lists the clips; the audio is cleaned_webm/<file name of
    audio_recording>. Rows whose status is not "Complete" are skipped. One
    speaker: all clips are in one group.
    """
    root = Path(root)
    with open(root / "metadata.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="|", quoting=csv.QUOTE_NONE))
    for r in rows:
        name = Path(r.get("audio_recording") or "").name
        if not name or not mine_key(name, shard, nshards):
            continue
        w = writers[split_by_hash(f"emns_user{r.get('user_id', '')}")]
        source = f"cleaned_webm/{name}"
        if (r.get("status") or "").strip() != "Complete":
            w.skip(source, f"status {r.get('status')}")
            continue
        path = root / "cleaned_webm" / name
        if not path.exists():
            w.skip(source, "audio missing")
            continue
        x, rate = _decode_cell(w, source, path.read_bytes())
        if x is not None:
            _add_text(
                w, Path(name).stem, x, rate, r["utterance"], "<eng>", source, "eng"
            )


# ---------------------------------------------------------------- Vibravox

VIBRAVOX_SPLITS = ("train", "validation")  # the official test split stays out
VIBRAVOX_SENSORS = ("headset_microphone",)  # the airborne microphone


def vibravox_files(root, subset: str):
    """The parquet files of a clean subset (speech_clean or speechless_clean)."""
    if subset not in ("speech_clean", "speechless_clean"):
        raise ValueError(f"vibravox: {subset} is not used (only the clean subsets)")
    return [
        p
        for split in VIBRAVOX_SPLITS
        for p in sorted((Path(root) / subset).glob(f"{split}-*.parquet"))
    ]


def _vibravox(root, writers, shard, nshards, subset, sensors):
    for i, p in enumerate(vibravox_files(root, subset)):
        if not mine_key(p.name, shard, nshards):
            continue
        cols = [f"audio.{s}" for s in sensors] + [
            "speaker_id",
            "sentence_id",
            "raw_text",
        ]
        for k, r in enumerate(_parquet_rows(p, cols)):
            w = writers[split_by_hash(f"vibravox_{r['speaker_id']}")]
            for s in sensors:
                source = f"{subset}/{p.name}:{k}:{s}"
                x, rate = _decode_cell(w, source, _audio_of(r, f"audio.{s}"))
                if x is None:
                    continue
                rec = f"{r['speaker_id']}_{p.stem}_{k}_{s}"
                if subset == "speech_clean":
                    _add_text(w, rec, x, rate, r.get("raw_text") or "", "<fra>",
                              source, "fra", mic="close")  # fmt: skip
                else:
                    w.add(rec, x, rate, negative_type="room_silence", mic="close",
                          source=source)  # fmt: skip


@corpus("vibravox_speech", "vibravox", "read", "A", "CC BY 4.0")
def vibravox_speech(root, writers, shard: int, nshards: int, sensors=VIBRAVOX_SENSORS):
    """Vibravox speech_clean: French sentences read in a quiet room.

    Parquet rows with one audio column per sensor (audio.<sensor>), speaker_id
    and raw_text. Only the headset microphone is read by default (the others
    are body-conduction sensors). The train and validation splits are used,
    test is not; speech_noisy (in-house concert and street recordings mixed
    in) is never read. Parquet files are the shard units; groups: speakers.
    """
    _vibravox(root, writers, shard, nshards, "speech_clean", sensors)


@corpus("vibravox_speechless", "vibravox", "quiet_closemic", "D", "CC BY 4.0")
def vibravox_speechless(
    root, writers, shard: int, nshards: int, sensors=VIBRAVOX_SENSORS
):
    """Vibravox speechless_clean: the participants silent in a quiet room.

    Non-speech (room silence through the worn microphone). speechless_noisy
    (AudioSet clips replayed) is never read.
    """
    _vibravox(root, writers, shard, nshards, "speechless_clean", sensors)


# ---------------------------------------------------------------- Kannada

# The six sentences of the Zenodo record 6345107 (file name AA-EE-SS.wav:
# actor, emotion, sentence)
KANNADA_SENTENCES = {
    "01": "ರೋಗಿಗಳಿಗೆ ಚಿಕಿತ್ಸೆ ನೀಡಿ ಉಪಚರಿಸುವುದು",
    "02": "ಈ ಕಾದಂಬರಿಯು ಎರಡು ಪಾತ್ರಗಳನ್ನು ಒಳಗೊಂಡಿದೆ",
    "03": "ಖಾಸಗಿ ವಿಮಾನಗಳೆಂದೂ ಸಾರ್ವಜನಿಕ ವಿಮಾನಗಳೆಂದೂ ವಿಂಗಡಿಸಿದ್ದಾರೆ",
    "04": "ನಿಮ್ಮನ್ನು ಬೀಟಿಯಾಗಿ ಬಹಳ ಸಂತೋಶ ಆಯಿತು",
    "05": "ರಾಮನ ಎಡಬಲ ದಲ್ಲಿ ಸೀತಾ ಲಕ್ಷ್ಮಣ ರಿದ್ದಾರೆ",
    "06": "ಕನ್ನಡವನ್ನು ಕಲಿಯಬೆಕು",
}


@corpus("kannada", "kannada", "read", "A", "CC BY 4.0")
def kannada(root, writers, shard: int, nshards: int):
    """A Kannada Emotional Speech Dataset (Zenodo 6345107): 13 volunteers.

    <actor>-<emotion>-<sentence>.wav, six sentences (KANNADA_SENTENCES) in
    six emotions. Groups: actors.
    """
    for p in sorted(Path(root).glob("*.wav")):
        m = re.fullmatch(r"(\d\d)-(\d\d)-(\d\d)", p.stem)
        if not m or not mine_key(p.name, shard, nshards):
            continue
        w = writers[split_by_hash(f"kannada_{m.group(1)}")]
        text = KANNADA_SENTENCES.get(m.group(3))
        if text is None:
            w.skip(p.name, "unknown sentence number")
            continue
        x, rate = _decode_cell(w, p.name, p.read_bytes())
        if x is not None:
            _add_text(w, f"kannada_{p.stem}", x, rate, text, "<kan>", p.name, "kan")


# ---------------------------------------------------------------- ReCANVo


@corpus("recanvo", "recanvo", "vocal_nonspeech", "D", "CC BY 3.0 US")
def recanvo(root, writers, shard: int, nshards: int, speech_labels=()):
    """ReCANVo: nonverbal vocalizations of minimally speaking people (Zenodo 5786860).

    dataset_file_directory.csv (Filename, Participant, Label) lists the clips.
    A clip whose label is in speech_labels is speech as a whole; every other
    clip is a non-speech vocal sound (negative_type "recanvo:<label>"). Which
    labels count as speech (self-talk, "yes", "help", ...) is not decided:
    the corpus stays in adapters.NOT_USED until it is. Groups: participants.
    """
    root = Path(root)
    with open(root / "dataset_file_directory.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        name = r["Filename"]
        if not mine_key(name, shard, nshards):
            continue
        w = writers[split_by_hash(f"recanvo_{r['Participant']}")]
        path = root / name
        if not path.exists():
            w.skip(name, "audio missing")
            continue
        try:
            x, rate = decode(path)
        except Exception as e:  # noqa: BLE001 - one bad clip must not stop a corpus
            w.skip(name, f"decode: {e}")
            continue
        label = r["Label"].strip()
        rec = f"recanvo_{Path(name).stem}"
        if label in speech_labels:
            w.add(rec, x, rate, channels=[0], speech=[(0.0, len(x) / rate)],
                  mic="close", source=name)  # fmt: skip
        else:
            w.add(rec, x, rate, channels=[0], negative_type=f"recanvo:{label}",
                  mic="close", source=name)  # fmt: skip


# ---------------------------------------------------------------- AID

# Human vocal classes of AID, left out for a non-speech use (provenance sheet)
AID_VOCAL = ("breath", "cough", "consonant", "lip_flabber", "whistle")


def aid_class(member: str) -> Optional[str]:
    """The class of an AID file AID/wavs/<class>_<take>_<microphone>.wav."""
    m = re.fullmatch(r"AID/wavs/(.+?)_(\d+)_[^/]+\.wav", member)
    return m.group(1) if m else None


@corpus("aid_interferers", "aid_interferers", "environment", "D", "CC BY 4.0")
def aid_interferers(root, writers, shard: int, nshards: int, drop=AID_VOCAL):
    """AID: anechoic recordings of everyday interferer sounds (Zenodo 6974033).

    ARCHIVES/AID.zip has AID/wavs/<class>_<take>_<microphone>.wav, each take
    on two microphones. The human vocal classes (AID_VOCAL) are left out.
    Groups: takes (both microphones of a take in one split).
    """
    path = Path(root) / "ARCHIVES" / "AID.zip"
    with zipfile.ZipFile(path) as z:
        items = []
        for n in sorted(z.namelist()):
            cls = aid_class(n)
            if cls is None or cls in drop:
                continue
            take = re.fullmatch(r"AID/wavs/(.+?_\d+)_.*", n).group(1)
            items.append((f"aid_{Path(n).stem}", n, split_by_hash(f"aid_{take}"), cls))
        _add_clips(writers, items, z.read, shard, nshards, mic="close")


# ---------------------------------------------------------------- podcasts

# Ipse Dixit series that are not interviews: third-party archive audio and
# murder ballads (provenance sheet), and the other non-interview series of the feed
IPSE_DIXIT_DROP = (
    "From the Archives",
    "The Homicide Squad",
    "Lex Phonographica",
    "Coronavirus Cocktail Hour",
    "Ipse Dixit Happy Hour",
    "Parasite Press Advertisement",
)


def ipse_dixit_kept(title: str) -> bool:
    """Whether an Ipse Dixit episode is an interview ("<guest> on <topic>")."""
    t = title.strip()
    if any(t.startswith(s) for s in IPSE_DIXIT_DROP):
        return False
    return re.search(r"\S \bon\b \S", t) is not None


# Technische Aufklärung episodes left out (provenance sheet): TA007 is CC BY-SA
# 3.0 DE, the others play third-party recordings
TA_DROP = ("ta007", "ta011", "ta044", "ta061", "ta062")


def technische_aufklaerung_kept(file_name: str) -> bool:
    """Whether an episode file (ta<NNN>-<slug>.mp3) is in the allowed subset."""
    m = re.match(r"(ta\d{3})", Path(file_name).name.lower())
    return m is not None and m.group(1) not in TA_DROP


def episode_hours(rows: Iterable[Tuple[str, str]], kept) -> Tuple[float, float]:
    """(kept, all) hours of (key, "H:MM:SS" or "MM:SS") episode rows."""

    def seconds(d):
        s = 0
        for part in d.split(":"):
            s = s * 60 + int(part or 0)
        return s

    rows = list(rows)
    total = sum(seconds(d) for _, d in rows) / 3600
    return sum(seconds(d) for k, d in rows if kept(k)) / 3600, total
