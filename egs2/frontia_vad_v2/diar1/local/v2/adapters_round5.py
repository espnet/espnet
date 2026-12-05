"""Speech corpora of the download rounds 2-4 (2026-11), label source A.

Readers of the transcribed corpora in the shared corpora directory that the
recipe did not read yet (Shinji 2026-12-03: adopt the usable data). Each
recording is one transcribed utterance; align.py finds the speech in it.
Whether a corpus enters a training list is decided separately (its provenance
verdict and adapters.NOT_USED).
"""

import csv
import io
from pathlib import Path
from typing import Dict, List

from adapters_farfield_read import _add_text, _decode
from adapters_nonspeech import SplitZip, licence_ok
from adapters_read_vocal import mine_key
from registry import corpus, split_by_hash

DOWNLOADS = Path(__file__).resolve().parent / "downloads"


def _parquet_rows(path: Path, columns: List[str]):
    """Rows of a parquet file (the given columns), one row group at a time."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    names = set(f.schema_arrow.names)
    cols = [c for c in columns if c in names]
    for g in range(f.num_row_groups):
        yield from f.read_row_group(g, columns=cols).to_pylist()


def _audio_of(row: dict, column: str = "audio"):
    """Bytes or (samples, rate) of a Hugging Face audio cell.

    The cell is encoded audio (bytes, or a dict with "bytes"), or samples: a
    dict with "array", or a plain list of samples whose rate is the row's
    sampling_rate or samplerate column.
    """
    import numpy as np

    a = row.get(column)
    rate = row.get("sampling_rate") or row.get("samplerate")
    if isinstance(a, dict):
        if a.get("bytes"):
            return a["bytes"]
        if a.get("array") is not None:
            rate = a.get("sampling_rate") or rate
            return np.asarray(a["array"], dtype=np.float32), int(rate)
    if isinstance(a, (bytes, bytearray)):
        return bytes(a)
    if isinstance(a, (list, tuple, np.ndarray)) and len(a) and rate:
        return np.asarray(a, dtype=np.float32), int(rate)
    raise ValueError(f"no audio in column {column}: {type(a).__name__}")


def _mono(x):
    """The mean of the channels of samples x (samples first), as one channel."""
    return x if x.ndim == 1 else x.mean(axis=1)


def _decode_cell(w, source: str, cell):
    """Mono (signal, rate) of _audio_of(), or (None, None) with a skip entry."""
    x, rate = cell if isinstance(cell, tuple) else _decode(w, source, cell)
    return (None, None) if x is None else (_mono(x), rate)


# ---------------------------------------------------------------- RÚV


@corpus("ruv", "ruv", "broadcast", "A", "CC BY 4.0")
def ruv(root, writers, shard: int, nshards: int):
    """Icelandic broadcast speech (RÚV) of Reykjavik University, CLARIN-IS.

    ARCHIVES/metadata.tsv (seg_id, utt_id, speaker_id, duration, text) lists the
    utterances, cut from the programmes and stored as audio_RELEASE/<utt_id> in
    the split zip ARCHIVES/cut_audio_RELEASE.z01..zip. Group: the programme
    (seg_id). Utterances are the shard units.
    """
    root = Path(root) / "ARCHIVES"
    z = SplitZip(root / "cut_audio_RELEASE.zip")
    with open(root / "metadata.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    for r in rows:
        utt = r["utt_id"]
        if not mine_key(utt, shard, nshards):
            continue
        w = writers[split_by_hash(r["seg_id"])]
        name = f"audio_RELEASE/{utt}"
        source = f"cut_audio_RELEASE.zip:{name}"
        if name not in z.entries:
            w.skip(source, "not in the archive")
            continue
        x, rate = _decode_cell(w, source, z.read(name))
        if x is not None:
            _add_text(w, Path(utt).stem, x, rate, r["text"], "<isl>", source, "isl")


# ---------------------------------------------------------------- ManaTTS


@corpus("manatts", "manatts", "read", "A", "CC0-1.0")
def manatts(root, writers, shard: int, nshards: int, max_cer: float = 0.2):
    """ManaTTS (Persian), Nasl-e-Mana magazine read aloud, ARCHIVES/dataset/*.parquet.

    Rows: file name, transcript, audio, samplerate, and the match of the
    transcript to ASR output (CER); a row whose CER is above max_cer (the
    transcript may not be what was read) is skipped. Group: the article (file
    name without its last "_<k>"). Parquet files are the shard units.
    """
    paths = sorted((Path(root) / "ARCHIVES" / "dataset").glob("*.parquet"))
    for i, p in enumerate(paths):
        if not mine_key(p.name, shard, nshards):
            continue
        cols = ["file name", "transcript", "CER", "audio", "samplerate"]
        for r in _parquet_rows(p, cols):
            name = str(r.get("file name"))
            w = writers[split_by_hash(name.rsplit("_", 1)[0])]
            source = f"dataset/{p.name}:{name}"
            cer = r.get("CER")
            if cer is not None and float(cer) > max_cer:
                w.skip(source, f"CER {cer} > {max_cer}")
                continue
            x, rate = _decode_cell(w, source, _audio_of(r))
            if x is not None:
                _add_text(
                    w, name, x, rate, r.get("transcript") or "", "<fas>", source, "fas"
                )


# ---------------------------------------------------------------- ClArTTS


@corpus("clartts", "clartts", "read", "A", "CC BY 4.0 (LibriVox recordings)")
def clartts(root, writers, shard: int, nshards: int):
    """ClArTTS (Classical Arabic), one male reader, from a LibriVox audiobook.

    ARCHIVES/{train,test}-*.parquet rows: text, file, audio, sampling_rate.
    Both splits are read (no ASR test use here). Group: the file. Parquet files
    are the shard units.
    """
    for p in sorted((Path(root) / "ARCHIVES").glob("*.parquet")):
        if not mine_key(p.name, shard, nshards):
            continue
        for r in _parquet_rows(p, ["text", "file", "audio", "sampling_rate"]):
            name = Path(str(r.get("file"))).stem
            w = writers[split_by_hash(name)]
            source = f"{p.name}:{name}"
            x, rate = _decode_cell(w, source, _audio_of(r))
            if x is not None:
                _add_text(w, name, x, rate, r.get("text") or "", "<ara>", source, "ara")


# ---------------------------------------------------------------- Tatoeba


def tatoeba_tables() -> Dict[str, dict]:
    """{audio file: {lang, text, licence, creator}} from the recipe's manifests."""
    out: Dict[str, dict] = {}
    with open(DOWNLOADS / "tatoeba_audio.text.tsv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            out[r["relative_path"]] = dict(lang=r["lang"], text=r["text"])
    with open(
        DOWNLOADS / "tatoeba_audio.licences.tsv", encoding="utf-8", newline=""
    ) as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r["relative_path"] in out:
                out[r["relative_path"]].update(
                    licence=r["licence"], creator=r["creator"]
                )
    return out


@corpus("tatoeba_audio", "tatoeba_audio", "read", "A", "CC BY 4.0 (per clip; CC0)")
def tatoeba_audio(root, writers, shard: int, nshards: int):
    """Tatoeba sentence recordings, ARCHIVES/<audio id>.mp3.

    The sentence, its language (ISO 639-3, the OWSM token) and the clip's
    licence and creator are in local/v2/downloads/tatoeba_audio.{text,licences}.tsv;
    a clip whose licence is not CC0/CC BY (licence_ok) is skipped. Group: the
    creator (the speaker). Clips are the shard units.
    """
    root = Path(root)
    for rel, t in sorted(tatoeba_tables().items()):
        if not mine_key(rel, shard, nshards):
            continue
        w = writers[split_by_hash(t.get("creator") or rel)]
        if not licence_ok(t.get("licence", "")):
            w.skip(rel, f"licence {t.get('licence')}")
            continue
        path = root / rel
        if not path.exists():
            w.skip(rel, "missing")
            continue
        x, rate = _decode_cell(w, rel, path)
        if x is not None:
            lang = t["lang"]
            _add_text(w, Path(rel).stem, x, rate, t["text"], f"<{lang}>", rel, lang)


# ---------------------------------------------------------------- Raddrómur


@corpus("raddromur", "raddromur", "broadcast", "A", "CC BY 4.0")
def raddromur(root, writers, shard: int, nshards: int, max_mafia: float = 0.5):
    """Raddrómur 22.09 (Icelandic podcasts), ARCHIVES/RADDROMUR_22.09.zip.

    RADDROMUR_22.09/metadata.tsv (id, filename, podcast_id, sentence_norm,
    mafia_score, ...) and speech/<podcast>/<episode>/<filename>. The transcripts
    come from the shows' scripts and forced alignment; mafia_score estimates
    their errors (close to 0: better), and a segment above max_mafia is skipped.
    Group: the episode (the id up to its segment number). Segments are the
    shard units.
    """
    import zipfile

    path = Path(root) / "ARCHIVES" / "RADDROMUR_22.09.zip"
    with zipfile.ZipFile(path) as z:
        names = {Path(n).name: n for n in z.namelist() if n.endswith(".flac")}
        meta = z.read("RADDROMUR_22.09/metadata.tsv").decode("utf-8")
        for r in csv.DictReader(
            io.StringIO(meta), delimiter="\t", quoting=csv.QUOTE_NONE
        ):
            fn = r["filename"]
            if not mine_key(fn, shard, nshards):
                continue
            w = writers[split_by_hash(r["id"].split("-")[0])]
            source = f"RADDROMUR_22.09.zip:{names.get(fn, fn)}"
            score = r.get("mafia_score") or ""
            if score and float(score) > max_mafia:
                w.skip(source, f"mafia_score {score} > {max_mafia}")
                continue
            if fn not in names:
                w.skip(source, "not in the archive")
                continue
            x, rate = _decode_cell(w, source, z.read(names[fn]))
            if x is not None:
                _add_text(
                    w,
                    Path(fn).stem,
                    x,
                    rate,
                    r["sentence_norm"],
                    "<isl>",
                    source,
                    "isl",
                )


# ---------------------------------------------------------------- speechocean762


@corpus("speechocean762", "speechocean762", "read", "A", "CC BY 4.0")
def speechocean762(root, writers, shard: int, nshards: int):
    """speechocean762: non-native English read by Mandarin speakers (adults, children).

    ARCHIVES/speechocean762.tar.gz holds train/{text,wav.scp,utt2spk} (Kaldi
    style) and WAVE/SPEAKER<k>/<utt>.WAV. Only train is read (test stays out).
    Group: the speaker. The archive is streamed once; utterances are the shard
    units.
    """
    from adapters_farfield_read import _iter_tar_labelled

    path = Path(root) / "ARCHIVES" / "speechocean762.tar.gz"
    text, spk = {}, {}

    def is_text(name):
        return name.endswith("/train/text") or name.endswith("/train/utt2spk")

    def add_table(name, data):
        table = text if name.endswith("/text") else spk
        for line in data.decode("utf-8").splitlines():
            if line.strip():
                k, v = line.split(maxsplit=1)
                table[k] = v.strip()

    def utt(name):
        return Path(name).stem

    def wanted(name):
        return mine_key(utt(name), shard, nshards)

    def lookup(name):
        return text.get(utt(name)) if spk else None

    for name, data, t in _iter_tar_labelled(
        path, is_text, add_table, wanted, lookup, suffixes=(".WAV", ".wav")
    ):
        u = utt(name)
        if t is None:
            continue  # a test utterance
        w = writers[split_by_hash(spk.get(u, u))]
        source = f"speechocean762.tar.gz:{name}"
        x, rate = _decode_cell(w, source, data)
        if x is not None:
            _add_text(w, u, x, rate, t.lower(), "<eng>", source, "eng")


# ---------------------------------------------------------------- MC Speech


@corpus("mc_speech", "mc_speech", "read", "A", "CC0-1.0")
def mc_speech(root, writers, shard: int, nshards: int):
    """MC Speech (Polish, one reader), OpenSLR 142, ARCHIVES/mcspeech.tar.gz.

    mcspeech/transcripts.tsv (id, transcript) and mcspeech/wavs/<id>.wav.
    Group: the utterance (one speaker: dev takes a share of utterances). The
    archive is streamed once; utterances are the shard units.
    """
    from adapters_farfield_read import _iter_tar_labelled

    path = Path(root) / "ARCHIVES" / "mcspeech.tar.gz"
    text: Dict[str, str] = {}

    def add_table(name, data):
        rows = csv.DictReader(io.StringIO(data.decode("utf-8")), delimiter="\t")
        text.update({r["id"]: r["transcript"] for r in rows})

    def utt(name):
        return Path(name).stem

    for name, data, t in _iter_tar_labelled(
        path,
        lambda n: n.endswith("/transcripts.tsv"),
        add_table,
        lambda n: mine_key(utt(n), shard, nshards),
        lambda n: text.get(utt(n)),
        suffixes=(".wav",),
    ):
        u = utt(name)
        w = writers[split_by_hash(u)]
        source = f"mcspeech.tar.gz:{name}"
        if t is None:
            w.skip(source, "no transcript")
            continue
        x, rate = _decode_cell(w, source, data)
        if x is not None:
            _add_text(w, u, x, rate, t, "<pol>", source, "pol")


# ---------------------------------------------------------------- Spjallrómur


def spjall_clips(words: List[dict], max_gap: float = 1.0) -> List[tuple]:
    """(start, end, text) of the stretches of a half conversation's timed words.

    Words follow each other within a stretch with gaps up to max_gap seconds;
    the text is the words as written.
    """
    out, cur = [], None
    for wd in words:
        if wd.get("start") is None or wd.get("end") is None:
            continue
        a, b, t = float(wd["start"]), float(wd["end"]), wd.get("word", "")
        if cur and a - cur[1] <= max_gap:
            cur = [cur[0], max(cur[1], b), cur[2] + " " + t]
        else:
            if cur:
                out.append(tuple(cur))
            cur = [a, b, t]
    if cur:
        out.append(tuple(cur))
    return out


@corpus("spjallromur", "spjallromur", "conversation", "A", "CC BY 4.0")
def spjallromur(root, writers, shard: int, nshards: int, max_gap: float = 1.0):
    """Spjallrómur (Icelandic conversations over the phone app), one side per file.

    ARCHIVES/spjallromur_2026-10.zip: half_conversations/<conv>/<side>.wav with
    <side>.json (words with start and end from the corpus's Kaldi alignment).
    Each stretch of words with gaps up to max_gap seconds (spjall_clips) is a
    clip, cut with its text; align.py finds the speech in it. Group: the
    conversation. Conversations are the shard units.
    """
    import json
    import zipfile

    from adapters_parliament import _add_cut

    path = Path(root) / "ARCHIVES" / "spjallromur_2026-10.zip"
    with zipfile.ZipFile(path) as z:
        wavs = sorted(n for n in z.namelist() if n.endswith(".wav"))
        for name in wavs:
            conv = name.split("/")[-2]
            if not mine_key(conv, shard, nshards):
                continue
            w = writers[split_by_hash(conv)]
            source = f"spjallromur_2026-10.zip:{name}"
            js = name[: -len(".wav")] + ".json"
            try:
                words = json.loads(z.read(js)).get("words", [])
            except KeyError:
                w.skip(source, "no json")
                continue
            x, rate = _decode_cell(w, source, z.read(name))
            if x is None:
                continue
            for a, b, t in spjall_clips(words, max_gap):
                _add_cut(
                    w,
                    f"{Path(name).stem}_{int(a * 1000):07d}",
                    x,
                    rate,
                    a,
                    b,
                    t,
                    "<isl>",
                    f"{source}@{a:.2f}-{b:.2f}",
                    "isl",
                    mic="device",
                )
