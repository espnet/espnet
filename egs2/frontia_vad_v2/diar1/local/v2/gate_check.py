#!/usr/bin/env python3
"""Check that every corpus directory to be combined is a training corpus.

    python3 local/v2/gate_check.py <v1 corpora, comma separated> <corpus dir> ...

A corpus passes if it is one of the v1 meeting corpora or in
adapters.training_corpora() (not in NOT_USED; in ESTABLISHED or with an ALLOW
sheet decided by Shinji in $VAD_PROVENANCE_SHEETS). Exits with status 1 and
lists the others.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import adapters  # noqa: E402


def bad_corpora(v1_corpora, corpus_dirs, sheets=None):
    """Names of the corpus directories that are not training corpora, sorted."""
    ok = set(adapters.training_corpora(sheets)) | {c for c in v1_corpora if c}
    names = {Path(d).name for d in corpus_dirs}
    return sorted(names - ok)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    bad = bad_corpora(argv[0].split(","), argv[1:])
    if bad:
        print(
            "not training corpora (NOT_USED, or new without a Shinji ALLOW sheet): "
            + ",".join(bad),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
