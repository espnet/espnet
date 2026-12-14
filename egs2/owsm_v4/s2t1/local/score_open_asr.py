#!/usr/bin/env python3
"""Score decoded test sets the way the Open ASR Leaderboard does.

For every decoded set in ``--sets`` (default: the 7 public Open ASR Leaderboard
sets) under ``<exp>/<inference_tag>/<set>`` that has a ``text_nospecial``, the
hypotheses and the references in ``<data_feats>/<set>/text`` are normalized with
Whisper's EnglishTextNormalizer, references that normalize to nothing are
dropped, and the WER is the total number of word edits over the total number of
reference words (corpus WER, as jiwer computes it). A missing hypothesis counts
as an empty one.

For chunked datasets with session-level references (e.g.
``openasr_earnings22_chunked``), when ``utt2session`` and ``session_text`` exist in
``<data_feats>/<set>/`` or ``<data_dir>/<set>/``, chunk hypotheses are concatenated
in chunk order per session before scoring against ``session_text``.

Writes <exp>/<inference_tag>/<set>/score_open_asr/result.txt for every set and
<exp>/RESULTS_open_asr.md with one table per inference_tag.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import editdistance
except ImportError:
    editdistance = None

OPENASR_PUBLIC_SETS = (
    "openasr_ami_cleaned",
    "openasr_earnings22_chunked",
    "openasr_gigaspeech_cleaned",
    "openasr_monsoon_en_in",
    "openasr_spgispeech",
    "openasr_urgent2024",
    "openasr_voxpopuli_cleaned_aa",
)


def read_text(path: Path) -> Dict[str, str]:
    """Read a Kaldi text file into {utterance id: text}."""
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            utt, _, text = line.rstrip("\n").partition(" ")
            if utt:
                out[utt] = text
    return out


def read_utt2session(path: Path) -> List[Tuple[str, str, int]]:
    """Read an utt2session file with '<utt_id> <session_id> <chunk_idx>' lines.

    Example input:
        sessA_00000 sessA 0
        sessA_00001 sessA 1

    Returns:
        [("sessA_00000", "sessA", 0), ("sessA_00001", "sessA", 1)]
    """
    rows: List[Tuple[str, str, int]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                rows.append((parts[0], parts[1], int(parts[2])))
    return rows


def word_edits(ref: List[str], hyp: List[str]) -> int:
    """Return the Levenshtein distance between two word sequences."""
    if editdistance is not None:
        return int(editdistance.eval(ref, hyp))
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def score_pairs(
    refs: Dict[str, str], hyps: Dict[str, str], normalizer
) -> Dict[str, float]:
    """Return the corpus WER of {id: ref} against {id: hyp} and the counts."""
    errors = words = utts = dropped = missing = 0
    for utt, ref in refs.items():
        ref_words = normalizer(ref).split()
        if not ref_words:
            dropped += 1
            continue
        if utt not in hyps:
            missing += 1
        errors += word_edits(ref_words, normalizer(hyps.get(utt, "")).split())
        words += len(ref_words)
        utts += 1
    return dict(
        wer=100.0 * errors / words if words else float("nan"),
        errors=errors,
        words=words,
        utts=utts,
        dropped_refs=dropped,
        missing_hyps=missing,
    )


def find_session_files(
    set_name: str, data_feats: Path, data_dir: Path
) -> Optional[Tuple[Path, Path]]:
    """Return (utt2session, session_text) if present for a chunked dataset."""
    for root in (data_feats, data_dir):
        u2s = root / set_name / "utt2session"
        stext = root / set_name / "session_text"
        if u2s.is_file() and stext.is_file():
            return u2s, stext
    return None


def score_set(
    ref_file: Path,
    hyp_file: Path,
    normalizer,
    session_files: Optional[Tuple[Path, Path]] = None,
) -> Dict[str, float]:
    """Return the corpus WER of one set, merging chunked sessions when present."""
    hyps = read_text(hyp_file)
    if session_files is not None:
        u2s_path, stext_path = session_files
        session_refs = read_text(stext_path)
        by_session: Dict[str, List[Tuple[int, str]]] = {}
        for utt_id, sess_id, chunk_idx in read_utt2session(u2s_path):
            by_session.setdefault(sess_id, []).append((chunk_idx, utt_id))
        session_hyps = {}
        for sess_id, chunks in by_session.items():
            chunks.sort(key=lambda x: (x[0], x[1]))
            session_hyps[sess_id] = " ".join(
                hyps.get(utt_id, "").strip() for _, utt_id in chunks
            ).strip()
        return score_pairs(session_refs, session_hyps, normalizer)
    refs = read_text(ref_file)
    return score_pairs(refs, hyps, normalizer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True, help="the s2t_exp directory")
    parser.add_argument("--data_feats", type=Path, default=Path("dump/raw"))
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--sets",
        nargs="+",
        default=list(OPENASR_PUBLIC_SETS),
        help=(
            "Decoded test set names to score with EnglishTextNormalizer"
            " (default: the 7 public Open ASR Leaderboard sets)"
        ),
    )
    args = parser.parse_args()

    try:
        from whisper.normalizers import EnglishTextNormalizer
    except ImportError:
        print(
            "Warning: openai-whisper is not installed; skipping Open ASR Leaderboard"
            " scoring (install with `pip install openai-whisper`).",
            file=sys.stderr,
        )
        return

    normalizer = EnglishTextNormalizer()
    target_sets = set(args.sets)
    tables = {}
    for hyp_file in sorted(args.exp.glob("*/*/text_nospecial")):
        set_dir = hyp_file.parent
        if set_dir.name not in target_sets:
            continue
        ref_file = args.data_feats / set_dir.name / "text"
        if not ref_file.is_file():
            continue
        session_files = find_session_files(set_dir.name, args.data_feats, args.data_dir)
        r = score_set(ref_file, hyp_file, normalizer, session_files=session_files)
        out = set_dir / "score_open_asr"
        out.mkdir(exist_ok=True)
        (out / "result.txt").write_text(
            " ".join(f"{k}={v:.2f}" if k == "wer" else f"{k}={v}" for k, v in r.items())
            + "\n"
        )
        tables.setdefault(set_dir.parent.name, []).append((set_dir.name, r))

    if not tables:
        print(
            f"Warning: no decoded sets with references under {args.data_feats};"
            " skipping RESULTS_open_asr.md.",
            file=sys.stderr,
        )
        return

    lines = [
        "<!-- Generated by local/score_open_asr.py -->",
        "# RESULTS (Open ASR Leaderboard scoring)",
        "",
        "Whisper EnglishTextNormalizer on references and hypotheses, references that"
        " normalize to nothing dropped, corpus WER.",
        "",
    ]
    for tag, rows in tables.items():
        lines += [
            f"## {args.exp}/{tag}",
            "",
            "|dataset|Snt|Wrd|WER|",
            "|---|---|---|---|",
        ]
        lines += [f"|{s}|{r['utts']}|{r['words']}|{r['wer']:.2f}|" for s, r in rows]
        by_name = dict(rows)
        if all(s in by_name for s in OPENASR_PUBLIC_SETS):
            avg = sum(by_name[s]["wer"] for s in OPENASR_PUBLIC_SETS) / len(
                OPENASR_PUBLIC_SETS
            )
            lines.append(f"|**openasr 7-set average**|||**{avg:.2f}**|")
        lines.append("")
    (args.exp / "RESULTS_open_asr.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
