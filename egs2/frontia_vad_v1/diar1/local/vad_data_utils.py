"""Shared helpers for writing voice-activity data directories.

A VAD data directory is a Kaldi diarization directory with one pseudo
speaker per recording: every recording gets the union of all speakers'
speech as its only "speaker", so that diar.sh with ``--num_spk 1`` trains a
single speech/non-speech output.

    wav.scp   <rec-id> <path or command |>
    segments  <seg-id> <rec-id> <start> <end>
    utt2spk   <seg-id> <rec-id>

and, for the category labels of v2 (local/v2/categories.py), optionally

    segment_tags  <seg-id> <speech category> <tags>   (speech/utterance, or
                  speech/blank for a segment without words; tags: the
                  transcript tags or sounds inside it)
    categories    <rec-id> <start> <end> <category> <tags> <layer>
                  (annotated vocal and other sounds, layer 1; word spans and
                  other speech details, layer 2)
"""

import logging
import re
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# categories.py is in frontia_vad_v2/diar1/local/v2 (this file is shared with that
# recipe by a symlink; resolve() gives the frontia_vad_v1 location)
sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "frontia_vad_v2/diar1/local/v2")
)
from categories import vocal_label_category  # noqa: E402

Interval = Tuple[float, float]


def merge_intervals(intervals: Iterable[Interval]) -> List[Interval]:
    """Union of possibly overlapping intervals, sorted by start time.

    Intervals that touch (end == next start) are merged; empty or inverted
    intervals are dropped.
    """
    merged: List[Interval] = []
    for start, end in sorted(i for i in intervals if i[1] > i[0]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def clip_intervals(intervals: Iterable[Interval], duration: float) -> List[Interval]:
    """Clip intervals to [0, duration]; intervals left empty are dropped."""
    out = []
    for start, end in intervals:
        start, end = max(0.0, start), min(duration, end)
        if end > start:
            out.append((start, end))
    return out


def write_vad_dir(
    out_dir: Path,
    recordings: Dict[str, str],
    speech: Dict[str, List[Interval]],
    utterances: Optional[Dict[str, List[tuple]]] = None,
    categories: Optional[Dict[str, List[tuple]]] = None,
) -> int:
    """Write wav.scp, segments and utt2spk; return the number of recordings.

    Args:
        out_dir: Output data directory.
        recordings: rec-id -> wav.scp entry (a path or a command ending in "|").
        speech: rec-id -> merged speech intervals in seconds. Recordings with
            no speech left at the 10 ms resolution of segments are skipped:
            diar.sh would give them a label with zero speakers.
        utterances: rec-id -> the annotated utterances (start, end, has_words,
            tags) behind its speech; with it, segment_tags gives each segment
            speech/utterance (an overlapping utterance has words) or
            speech/blank, and the tags of the utterances it overlaps.
        categories: rec-id -> (start, end, category, tags, layer) segments,
            written to categories (clipped to nothing; times as given).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Each interval at the 10 ms resolution of segments, in centiseconds; the
    # same values give the segment id and the written times. An interval empty
    # at that resolution is dropped, and a recording left with none is skipped.
    centis = {}
    for rec in recordings:
        rounded = [(round(s * 100), round(e * 100)) for s, e in speech.get(rec, [])]
        rounded = [(s, e) for s, e in rounded if e > s]
        if rounded:
            centis[rec] = rounded
    kept = sorted(centis)
    with (
        (out_dir / "wav.scp").open("w") as wav,
        (out_dir / "segments").open("w") as seg,
        (out_dir / "utt2spk").open("w") as u2s,
    ):
        tag_lines = []
        for rec in kept:
            wav.write(f"{rec} {recordings[rec]}\n")
            for start, end in centis[rec]:
                # rec-id prefix keeps utt2spk and spk2utt in the same sort order
                utt = f"{rec}-{start:08d}-{end:08d}"
                seg.write(f"{utt} {rec} {start / 100:.2f} {end / 100:.2f}\n")
                u2s.write(f"{utt} {rec}\n")
                if utterances is not None:
                    cat, tags = segment_category(
                        utterances.get(rec, []), start / 100, end / 100
                    )
                    tag_lines.append(f"{utt} {cat} {tags}\n")
    if utterances is not None:
        (out_dir / "segment_tags").write_text("".join(tag_lines))
    if categories is not None:
        (out_dir / "categories").write_text(
            "".join(
                f"{rec} {a:.3f} {b:.3f} {c} {format_tags(t)} {layer}\n"
                for rec in kept
                for a, b, c, t, layer in sorted(categories.get(rec, []))
                if b > a
            )
        )
    return len(kept)


def format_tags(tags) -> str:
    """Tags as one field, comma joined (no blanks or commas in a tag); <NA> if none."""
    if isinstance(tags, str):
        tags = tags.split(",")
    out = []
    for t in tags:
        t = re.sub(r"[\s,]+", "_", (t or "").strip())
        if t and t != "<NA>" and t not in out:
            out.append(t)
    return ",".join(out) if out else "<NA>"


def segment_category(utts: List[tuple], start: float, end: float) -> Tuple[str, str]:
    """(speech category, tags) of a speech segment from the utterances it overlaps."""
    words, tags = False, []
    for a, b, has_words, t in utts:
        if a < end and b > start:
            words = words or has_words
            tags += list(t)
    return ("speech/utterance" if words else "speech/blank"), format_tags(tags)


# Tags of meeting transcripts (CHiME-6 [laughs], DiPCo [laugh], NOTSOFAR <filllaugh/>,
# ...), lower-cased without brackets and digits: the category of a timed or
# tag-only stretch, or None for a tag that is not a sound (markup, a filler or an
# unintelligible word, which are speech).
TAG_CATEGORIES = {
    "laugh": "vocal/laughter",
    "laughs": "vocal/laughter",
    "laughter": "vocal/laughter",
    "filllaugh": "vocal/laughter",
    "noise": "vocal/speaker_noise",
    "cough": "vocal/cough",
    "coughs": "vocal/cough",
    "breath": "vocal/breath",
    "breathing": "vocal/breath",
    "sigh": "vocal/sigh",
    "sneeze": "vocal/sneeze",
    "throat": "vocal/throat_clear",
}
# tags that stand for spoken words (an utterance with only these has words)
SPOKEN_TAGS = ("inaudible", "unintelligible", "unknown", "pname", "fill", "fl")
TAG_RE = re.compile(r"\[[^\]]*\]|<[^>]*>")


def tag_name(tag: str) -> str:
    """ "[inaudible 0:12:31.3]" -> "inaudible", "<FILLlaugh/>" -> "filllaugh"."""
    t = re.sub(r"[\[\]<>/]", " ", tag).strip().lower()
    t = re.sub(r"[\d:.;\-\s]+$", "", t.split()[0] if t.split() else "")
    return t


def transcript_info(text: str) -> Tuple[bool, List[str]]:
    """(has words, tag names) of a transcript with [..] or <..> tags."""
    tags = [tag_name(t) for t in TAG_RE.findall(text or "")]
    rest = TAG_RE.sub(" ", text or "")
    words = bool(re.search(r"\w", rest)) or any(t in SPOKEN_TAGS for t in tags)
    return words, [t for t in tags if t]


def tag_only_categories(start: float, end: float, tags: List[str]) -> List[tuple]:
    """(start, end, category, tags, 1) of a wordless utterance, one per sound tag."""
    out = []
    for c in sorted({TAG_CATEGORIES[t] for t in tags if t in TAG_CATEGORIES}):
        out.append((start, end, c, [t for t in tags if TAG_CATEGORIES.get(t) == c], 1))
    return out


def audio_info(path: Path) -> Tuple[float, int]:
    """(duration in seconds, number of channels) of a wav/flac or NIST SPHERE file.

    SPHERE headers are read directly, since SPHERE files may be compressed
    (shorten), which libsndfile cannot open; wav.scp decodes them with sph2pipe.
    """
    if path.suffix.lower() == ".sph":
        with path.open("rb") as f:
            header = f.read(1024).decode("latin-1")
        fields = {}
        for line in header.splitlines()[2:]:
            parts = line.split()
            if len(parts) == 3:
                fields[parts[0]] = parts[2]
        rate = int(fields["sample_rate"])
        return int(fields["sample_count"]) / rate, int(fields.get("channel_count", 1))
    import soundfile

    info = soundfile.info(str(path))
    return info.duration, info.channels


def readable_audio_info(path: Path, skipped: List[str]) -> Optional[Tuple[float, int]]:
    """audio_info(), or None (and `path` appended to `skipped`) if unreadable.

    Corpus copies can hold empty or truncated files from interrupted
    downloads; those are listed instead of stopping the whole preparation.
    """
    try:
        duration, channels = audio_info(path)
    except Exception as e:  # noqa: BLE001 - any decoder error means unreadable
        logging.warning("unreadable audio %s: %s", path, e)
        skipped.append(str(path))
        return None
    if duration <= 0:
        logging.warning("empty audio %s", path)
        skipped.append(str(path))
        return None
    return duration, channels


def check_expected_files(
    root: Path, meetings: List[str], listing: Path, allow_missing: bool
):
    """Stop if a file that `listing` gives for one of `meetings` is not under `root`.

    `listing` has one path per line, relative to `root` and starting with the
    meeting (lines starting with # are comments): the audio files of a complete
    copy of the corpus. A copy that is still being downloaded lacks some of
    them, and the data prepared from it would silently lose those channels.
    With `allow_missing`, the missing files are only logged.
    """
    wanted = set(meetings)
    expected = [
        line.strip()
        for line in listing.read_text().splitlines()
        if line.strip() and not line.startswith("#") and line.split("/")[0] in wanted
    ]
    missing = [p for p in expected if not (root / p).exists()]
    if not missing:
        logging.info(
            "all %d audio files listed in %s are present", len(expected), listing
        )
        return
    message = (
        f"{len(missing)} of {len(expected)} audio files listed in {listing} are "
        f"missing under {root} (an incomplete download?), e.g. "
        f"{', '.join(missing[:5])}"
    )
    if not allow_missing:
        raise SystemExit(message + "; pass --allow_missing to prepare the data anyway")
    logging.warning(message)


def write_skipped(out_dir: Path, skipped: List[str]):
    """Record the unreadable files of this directory in skipped_audio.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "skipped_audio.txt").write_text("".join(f"{s}\n" for s in skipped))
    if skipped:
        logging.warning("%d unreadable files listed in %s", len(skipped), out_dir)


def wav_scp_entry(path: Path, sph2pipe: str = "sph2pipe") -> str:
    """wav.scp entry for a single-channel file, decoding SPHERE with sph2pipe."""
    if path.suffix.lower() == ".sph":
        return f"{sph2pipe} -f wav -p {shlex.quote(str(path))} |"
    return str(path)


def iter_annotation_files(source: Path, suffix: str):
    """Yield (file name, text) of every file ending in `suffix`.

    `source` is either a directory (searched recursively) or a zip archive, so
    corpus annotations can be read without unpacking them.
    """
    import zipfile

    if source.is_dir():
        for path in sorted(source.glob(f"**/*{suffix}")):
            yield path.name, path.read_text(encoding="latin-1")
    else:
        with zipfile.ZipFile(source) as z:
            for name in sorted(z.namelist()):
                if name.endswith(suffix):
                    yield Path(name).name, z.read(name).decode("latin-1")


# AMI / ICSI NXT words XML: <w>, <vocalsound>, <nonvocalsound> with starttime,
# endtime and a type (AMI) or description (ICSI)
NXT_ELEM_RE = re.compile(r"<(w|vocalsound|nonvocalsound)\b([^>]*?)/?>", re.IGNORECASE)


def _xml_attr(attrs: str, name: str) -> str:
    m = re.search(rf'\b{name}="([^"]*)"', attrs)
    return m.group(1) if m else ""


UNTIMED_MAX_GAP = 2.0  # seconds: longest gap an untimed NXT sound is placed in


def nxt_words_and_sounds(
    text: str, max_gap: float = UNTIMED_MAX_GAP
) -> Tuple[List[Interval], List[tuple], List[tuple]]:
    """(word spans, sounds) of one NXT words file.

    Word spans are the timed <w> elements that are not punctuation. A sound is
    (start, end, category, tags, 1): a <vocalsound> by its type or description
    (categories.vocal_label_category), a <nonvocalsound> as sound/other_sound.
    A sound without times takes the gap between the timed elements around it,
    with the tag "untimed", if the gap is at most max_gap; in a longer gap its
    place is unknown, so it is returned in the third list (start, end, tags) of
    the gap only, for the tags of the speech around it; with no gap it is left
    out.
    """
    events = []
    for m in NXT_ELEM_RE.finditer(text):
        kind, attrs = m.group(1).lower(), m.group(2)
        if kind == "w" and _xml_attr(attrs, "punc") == "true":
            continue
        s, e = _xml_attr(attrs, "starttime"), _xml_attr(attrs, "endtime")
        label = _xml_attr(attrs, "type") or _xml_attr(attrs, "description")
        try:
            start, end = (float(s) if s else None), (float(e) if e else None)
        except ValueError:
            start = end = None
        events.append((kind, start, end, label))
    words, sounds, loose = [], [], []
    for i, (kind, start, end, label) in enumerate(events):
        tags = [label]
        if start is None or end is None:
            if kind == "w":
                continue
            before = [ev[2] for ev in events[:i] if ev[2] is not None]
            after = [ev[1] for ev in events[i + 1 :] if ev[1] is not None]
            if not before or not after or after[0] <= before[-1]:
                continue
            start, end, tags = before[-1], after[0], tags + ["untimed"]
            if end - start > max_gap:
                loose.append((start, end, tags))
                continue
        if end <= start:
            continue
        if kind == "w":
            words.append((start, end))
        elif kind == "vocalsound":
            sounds.append((start, end, vocal_label_category(label), tags, 1))
        else:
            sounds.append((start, end, "sound/other_sound", ["nonvocal"] + tags, 1))
    return merge_intervals(words), sounds, loose


def nxt_meeting_labels(annotations: Path, suffix: str = ".words.xml"):
    """meeting -> (utterances, categories) from the NXT words files of all speakers.

    utterances (for write_vad_dir): the word spans (with words) and the sounds
    (without), so a speech segment with no word is speech/blank. categories:
    the sounds (layer 1) and the word spans as speech/words (layer 2).
    """
    out = defaultdict(lambda: ([], []))
    for name, text in iter_annotation_files(annotations, suffix):
        meeting = name.split(".")[0]
        words, sounds, loose = nxt_words_and_sounds(text)
        utts, cats = out[meeting]
        utts += [(a, b, True, []) for a, b in words]
        utts += [(a, b, False, [t for t in tags if t]) for a, b, _, tags, _ in sounds]
        utts += [(a, b, False, [t for t in tags if t]) for a, b, tags in loose]
        cats += sounds
        cats += [(a, b, "speech/words", [], 2) for a, b in words]
    return dict(out)
