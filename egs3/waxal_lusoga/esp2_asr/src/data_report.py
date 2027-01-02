#!/usr/bin/env python3
"""Recompute every number in DATA.md from the pinned corpus files and the manifests.

Run from the recipe directory after ``create_dataset``::

    python src/data_report.py --out-json data/data_report.json

The corpus files are found like ``create_dataset`` finds them
(``--source_dir``, else ``$WAXAL_LUSOGA``, else ``download/``) and are checked
against their pinned sha256 first. Every clip is decoded once (about a minute
with 8 workers) for its duration and audio hashes, with the builder's own
reader, so the numbers use exactly the recipe's definitions.

Sections of the output (JSON, also printed):
  files      revision and the 8 pinned files, all verified
  versions   per split of v1 (the parquet file names), official v2 (the v2
             split map) and ours (the manifests): clips, hours, speakers,
             speakers and hours per recorded gender value, duration
             statistics and 5 s bins, words and unique words
  overlap    for each version, the share of test (and validation) clips that
             share a speaker, a normalized transcript or the audio (encoded
             bytes) with a train clip of the same version
  speaking_rate
             the median speaking rate of v2 train after step 2 and the
             step 4c band (factors from dataset/config.yaml), recomputed
             here and compared with the band recorded in that file
  cleaning   clips removed per filter step and split (manifests' removed.tsv)
  spelling   the n/nh finding in train_clean: word pairs written with both
             spellings, counts of example pairs, and speakers per spelling

Metadata is reported as recorded in the corpus: gender values are counted as
they are (including an empty value); the corpus has no age field.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import statistics
from pathlib import Path

import pyarrow.parquet as pq

from egs3.waxal_lusoga.esp2_asr.dataset.builder import (
    PARQUET_FILES,
    PINNED_FILES,
    REVISION,
    SPLIT_MAP,
    get_file_problem,
    read_clips,
    resolve_source_root,
)
from egs3.waxal_lusoga.esp2_asr.dataset.filters import (
    calculate_speaking_rate,
    normalize,
    parse_id_number,
)
from espnet3.utils.config_utils import load_config_with_defaults

RECIPE = Path(__file__).resolve().parents[1]
OUR_SPLITS = ("train_clean", "valid_clean", "test_clean", "test_official")
#: Example word pairs shown in DATA.md (spelled with n, spelled with nh).
EXAMPLE_PAIRS = (
    ("kino", "kinho"),
    ("ne", "nhe"),
    ("eno", "enho"),
    ("einuma", "einhuma"),
)
#: Example phrase pair: one word or two.
PHRASES = ("mu ibbanga", "mwibbanga")


def get_v1_split(parquet_file: str) -> str:
    """v1 split of a clip: the split named in its parquet file name."""
    return Path(parquet_file).name.split("-")[1]  # sog-<split>-0000N.parquet


def calculate_duration_stats(durations: list[float]) -> dict:
    """Mean, median, min, max (s) and counts in 5 s bins (lower edge inclusive)."""
    bins = collections.Counter(min(int(d // 5), 10) for d in durations)
    labels = [f"{5 * i}-{5 * i + 5}" for i in range(10)] + ["50+"]
    return dict(
        mean_s=round(statistics.fmean(durations), 2),
        median_s=round(statistics.median(durations), 2),
        min_s=round(min(durations), 2),
        max_s=round(max(durations), 2),
        bins={labels[i]: bins.get(i, 0) for i in range(11)},
    )


def describe(records: list[dict]) -> dict:
    """Clips, hours, speakers, gender, durations and words of one split."""
    by_gender_spk = collections.defaultdict(set)
    by_gender_s = collections.Counter()
    for r in records:
        g = r["gender"] if r["gender"] else "(empty)"
        by_gender_spk[g].add(r["speaker_id"])
        by_gender_s[g] += r["duration_s"]
    words = [w for r in records for w in r["norm_text"].split()]
    return dict(
        clips=len(records),
        hours=round(sum(r["duration_s"] for r in records) / 3600, 2),
        speakers=len({r["speaker_id"] for r in records}),
        gender={
            g: dict(
                speakers=len(by_gender_spk[g]), hours=round(by_gender_s[g] / 3600, 2)
            )
            for g in sorted(by_gender_spk)
        },
        durations=calculate_duration_stats([r["duration_s"] for r in records]),
        words=len(words),
        unique_words=len(set(words)),
    )


def calculate_overlap(evaluation: list[dict], train: list[dict]) -> dict:
    """Share of evaluation clips sharing speaker / transcript / audio with train."""
    spk = {r["speaker_id"] for r in train}
    txt = {r["norm_text"] for r in train if r["norm_text"]}
    aud = {r["audio_sha256"] for r in train}
    n = len(evaluation)

    def calculate_share(hits):
        """Return ``hits`` as a count, its denominator and a percentage."""
        return dict(clips=hits, of=n, pct=round(100 * hits / n, 2))

    return dict(
        speaker=calculate_share(sum(r["speaker_id"] in spk for r in evaluation)),
        transcript=calculate_share(sum(r["norm_text"] in txt for r in evaluation)),
        audio=calculate_share(sum(r["audio_sha256"] in aud for r in evaluation)),
        distinct_speakers_in_train=len({r["speaker_id"] for r in evaluation} & spk),
        distinct_speakers=len({r["speaker_id"] for r in evaluation}),
    )


def calculate_rate_band(clips: dict[str, dict], v2: dict[str, str]) -> dict:
    """Recompute the speaking-rate median and the step 4c band of DATA.md.

    The median is over v2 train clips after step 2 (of the v2 clips with the
    same audio bytes, only the lowest id is kept); rates are normalized
    characters per second, spaces counted.
    """
    labeled = [
        r for r in clips.values() if v2.get(r["id"]) in ("train", "validation", "test")
    ]
    first = {}
    for r in sorted(labeled, key=lambda r: parse_id_number(r["id"])):
        first.setdefault(r["audio_sha256"], r["id"])
    median = statistics.median(
        calculate_speaking_rate(r["norm_text"], r["duration_s"])
        for r in labeled
        if v2[r["id"]] == "train" and first[r["audio_sha256"]] == r["id"]
    )
    cfg = load_config_with_defaults(
        str(RECIPE / "dataset" / "config.yaml"), resolve=False
    )["builder"]
    low_factor, high_factor = (float(f) for f in cfg["rate_band_factors"])
    band = [round(low_factor * median, 2), round(high_factor * median, 2)]
    recorded = [float(x) for x in cfg["expected_rate_band"]]
    return dict(
        train_median_after_step2=round(median, 4),
        factors=[low_factor, high_factor],
        band=band,
        recorded_band=recorded,
        band_matches_recorded=band == recorded,
    )


def read_manifest(path: Path) -> list[dict]:
    """Rows of one manifest (or removed.tsv)."""
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def analyze_spelling(train: list[dict]) -> dict:
    """Count words written both with 'n' and with 'nh' in train_clean."""
    counts = collections.Counter(w for r in train for w in r["norm_text"].split())
    pairs = [
        (w.replace("nh", "n"), w)
        for w in counts
        if "nh" in w and w.replace("nh", "n") in counts
    ]
    users = collections.defaultdict(set)
    for r in train:
        for w in set(r["norm_text"].split()) & {"kino", "kinho"}:
            users[w].add(r["speaker_id"])
    phrase = {
        p: sum(
            len(re.findall(rf"(?<!\S){re.escape(p)}(?!\S)", r["norm_text"]))
            for r in train
        )
        for p in PHRASES
    }
    return dict(
        word_pairs_n_vs_nh=len(pairs),
        examples={f"{a}/{b}": [counts[a], counts[b]] for a, b in EXAMPLE_PAIRS},
        kino_kinho_speakers=dict(
            only_kino=len(users["kino"] - users["kinho"]),
            only_kinho=len(users["kinho"] - users["kino"]),
            both=len(users["kino"] & users["kinho"]),
        ),
        phrase_occurrences=phrase,
    )


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source_dir", default=None, help="directory of the pinned files")
    ap.add_argument("--manifest_dir", type=Path, default=RECIPE / "data/manifests")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--out-json", type=Path, default=None)
    a = ap.parse_args()

    root = resolve_source_root(RECIPE, a.source_dir)
    problems = {rel: get_file_problem(root, rel) for rel in PINNED_FILES}
    bad = {k: v for k, v in problems.items() if v}
    if bad:
        raise SystemExit(f"Pinned files missing or changed in {root}: {bad}")

    clips = read_clips(root, a.num_workers)
    for rel in PARQUET_FILES:
        table = pq.read_table(root / rel, columns=["id", "gender"])
        for cid, gender in zip(
            table.column("id").to_pylist(), table.column("gender").to_pylist()
        ):
            clips[cid]["gender"] = gender
    for r in clips.values():
        r["norm_text"] = normalize(r["raw_text"])
        r["v1"] = get_v1_split(r["parquet_file"])
    with (root / SPLIT_MAP).open(newline="", encoding="utf-8") as fh:
        v2 = {m["id"]: m["v2_split"] for m in csv.DictReader(fh)}

    v1 = {
        s: [r for r in clips.values() if r["v1"] == s]
        for s in ("train", "validation", "test")
    }
    off = {
        s: [r for r in clips.values() if v2.get(r["id"]) == s]
        for s in ("train", "validation", "test")
    }
    ours = {
        s: [clips[m["id"]] for m in read_manifest(a.manifest_dir / f"{s}.tsv")]
        for s in OUR_SPLITS
    }
    removed = read_manifest(a.manifest_dir / "removed.tsv")
    by_step = collections.Counter(
        (m["step"].split("+")[0], m["split"]) for m in removed
    )

    report = dict(
        files=dict(revision=REVISION, verified=len(PINNED_FILES)),
        clips_total=len(clips),
        clips_without_v2_split=sum(1 for c in clips if c not in v2 or v2[c] not in off),
        versions=dict(
            v1={s: describe(r) for s, r in v1.items()},
            official_v2={s: describe(r) for s, r in off.items()},
            ours={s: describe(r) for s, r in ours.items()},
        ),
        overlap=dict(
            v1=dict(
                test=calculate_overlap(v1["test"], v1["train"]),
                validation=calculate_overlap(v1["validation"], v1["train"]),
            ),
            official_v2=dict(
                test=calculate_overlap(off["test"], off["train"]),
                validation=calculate_overlap(off["validation"], off["train"]),
            ),
            ours=dict(
                test_clean=calculate_overlap(ours["test_clean"], ours["train_clean"]),
                test_official=calculate_overlap(
                    ours["test_official"], ours["train_clean"]
                ),
                valid_clean=calculate_overlap(ours["valid_clean"], ours["train_clean"]),
            ),
            v1_speakers_in_two_or_more_splits=sum(
                1
                for spk in {r["speaker_id"] for r in clips.values()}
                if sum(any(r["speaker_id"] == spk for r in v1[s]) for s in v1) > 1
            ),
        ),
        speaking_rate=calculate_rate_band(clips, v2),
        cleaning=dict(
            removed=len(removed),
            by_first_step={f"{st} {sp}": n for (st, sp), n in sorted(by_step.items())},
        ),
        spelling=analyze_spelling(ours["train_clean"]),
    )
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
