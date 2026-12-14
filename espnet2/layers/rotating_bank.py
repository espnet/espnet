"""Pools of additive recordings from which BatchWavAugment draws a capped bank.

A pool is a TSV, one row per file (e.g. a pack of noise pieces of one source), with
the columns id, path, kind, source, licence, duration_s and flagged (1: the file holds
speech, singing or vocals). ``caps`` gives the hours to draw per kind, e.g.
{"noise": 150, "babble": 50}. A pool refuses a flagged row of any kind other than
"babble", and a kind it has no cap for: nothing that is speech can enter a noise or
music bank by accident.

subset(seed, k) returns subset k, whose hours per kind reach the kind's cap, drawn
source by source in turn, so that no source fills the cap alone. Each source is walked
without replacement across subsets: its files come in a random order (a permutation per
pass, from the seed, the kind, the source and the pass), and a file comes again only
after every file of its source has come once, and a source with fewer hours than the
others starts its next pass sooner. A subset holds each file at most once: when a pass
starts within a subset, the files already in the subset go last in it. The turn of
the sources also carries over from one subset to the next. The same seed and k give
the same subset, whatever subsets were drawn before (a resumed training replays the
walk up to k).
"""

import collections
import csv
import math
import threading
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

COLUMNS = ("id", "path", "kind", "source", "licence", "duration_s", "flagged")
SPEECH_KINDS = ("babble",)


@dataclass(frozen=True)
class PoolRow:
    """One file of a pool."""

    id: str
    path: str
    kind: str
    source: str
    licence: str
    duration_s: float


def parse_caps(caps) -> Dict[str, float]:
    """{"noise": 150} from a dict or from the string "noise=150,babble=50" (hours)."""
    if isinstance(caps, dict):
        return {str(k): float(v) for k, v in caps.items()}
    out = {}
    for item in str(caps).split(","):
        if item.strip():
            k, v = item.split("=")
            out[k.strip()] = float(v)
    return out


class Pool:
    """The files of a pool TSV and the caps in hours per kind."""

    def __init__(self, path: str, caps):
        """Read the pool at ``path`` and check its rows against ``caps``."""
        self.path = path
        self.caps = parse_caps(caps)
        if not self.caps or not all(
            math.isfinite(v) and v > 0 for v in self.caps.values()
        ):
            raise ValueError(
                f"{path}: give a positive, finite cap in hours per kind: {caps}"
            )
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        missing = [c for c in COLUMNS if not rows or c not in rows[0]]
        if missing:
            raise ValueError(f"{path}: no column {missing}")
        self.rows: List[PoolRow] = []
        for r in rows:
            raw_flagged = str(r["flagged"]).strip().lower()
            if raw_flagged not in ("0", "false", "no", "1", "true", "yes"):
                raise ValueError(
                    f"{path}: {r['id']} has flagged={r['flagged']!r}: use 0 or 1"
                )
            flagged = raw_flagged in ("1", "true", "yes")
            if flagged and r["kind"] not in SPEECH_KINDS:
                raise ValueError(
                    f"{path}: {r['id']} ({r['kind']}) is flagged as speech, singing "
                    "or vocals and cannot be in a noise or music pool"
                )
            if r["kind"] not in self.caps:
                raise ValueError(f"{path}: no cap for kind {r['kind']} ({r['id']})")
            duration = float(r["duration_s"])
            if not (math.isfinite(duration) and duration > 0):
                raise ValueError(
                    f"{path}: {r['id']} has duration_s={r['duration_s']!r}: "
                    "give a positive, finite number of seconds"
                )
            self.rows.append(
                PoolRow(
                    r["id"],
                    r["path"],
                    r["kind"],
                    r["source"],
                    r["licence"],
                    duration,
                )
            )
        if not self.rows:
            raise ValueError(f"{path}: empty pool")
        ids = [r.id for r in self.rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{path}: duplicate ids")
        self.kinds = sorted(self.caps)
        self.hours = sum(r.duration_s for r in self.rows) / 3600

        # by kind: the sources (sorted) and their files in pool order
        self._sources: Dict[str, List[List[PoolRow]]] = {}
        for kind in self.kinds:
            by = collections.defaultdict(list)
            for r in self.rows:
                if r.kind == kind:
                    by[r.source].append(r)
            self._sources[kind] = [by[src] for src in sorted(by)]
        self._walks: Dict[tuple, tuple] = {}  # seed -> (next k, walk state)
        self._lock = threading.Lock()

    def __getstate__(self):
        """The state without the lock, which cannot be copied or pickled.

        The walk state (_walks) is copied: a copy continues each walk where
        the original was, independently of it.
        """
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def subset(self, seed: Sequence[int], k: int) -> List[PoolRow]:
        """Return subset k (k = 0, 1, ...) of the walk of this seed (ints)."""
        if k < 0:
            raise ValueError(f"subset index k must be >= 0: {k}")
        seed = tuple(int(x) for x in seed)
        with self._lock:
            next_k, state = self._walks.get(seed, (0, None))
            if state is None or next_k > k:
                next_k, state = 0, self._start(seed)
            while next_k < k:
                self._next(seed, state)
                next_k += 1
            out = self._next(seed, state)
            self._walks[seed] = (k + 1, state)
        return out

    def _start(self, seed):
        """Return the walk state before subset 0.

        Per kind: the turn, and each source's [pass, position in the pass, order of
        the pass].
        """
        return {
            kind: {
                "turn": 0,
                "sources": [
                    [0, 0, self._order(seed, ki, si, 0, len(files))]
                    for si, files in enumerate(self._sources[kind])
                ],
            }
            for ki, kind in enumerate(self.kinds)
        }

    @staticmethod
    def _order(seed, ki, si, npass, n):
        rng = np.random.default_rng(
            np.random.SeedSequence(list(seed) + [ki, si, npass])
        )
        return rng.permutation(n)

    def _next(self, seed, state) -> List[PoolRow]:
        """Draw the next subset and advance the walk."""
        out = []
        for ki, kind in enumerate(self.kinds):
            files, st = self._sources[kind], state[kind]
            cap, total = self.caps[kind] * 3600, 0.0
            # a subset holds each file at most once: a source stops for this
            # subset when it has given all its files
            taken = [set() for _ in files]  # indices of each source in this subset
            turn = st["turn"]
            active = [
                si for si in (*range(turn, len(files)), *range(turn)) if files[si]
            ]
            while total < cap and active:
                next_active = []
                for si in active:
                    st["turn"] = (si + 1) % len(files)
                    src = st["sources"][si]
                    if src[1] == len(files[si]):  # the pass is over: start the next
                        src[0] += 1
                        src[1] = 0
                        order = self._order(seed, ki, si, src[0], len(files[si]))
                        # files already in this subset go last in the new pass
                        src[2] = np.array(
                            [i for i in order if i not in taken[si]]
                            + [i for i in order if i in taken[si]]
                        )
                    i = int(src[2][src[1]])
                    src[1] += 1
                    taken[si].add(i)
                    out.append(files[si][i])
                    total += files[si][i].duration_s
                    if total >= cap:
                        break
                    if len(taken[si]) < len(files[si]):
                        next_active.append(si)
                else:
                    active = next_active
                    continue
                break
        return out


def composition(rows: Sequence[PoolRow]) -> Dict[tuple, List[float]]:
    """{(kind, source, licence): [files, hours]} of a subset."""
    out = collections.defaultdict(lambda: [0, 0.0])
    for r in rows:
        c = out[(r.kind, r.source, r.licence)]
        c[0] += 1
        c[1] += r.duration_s / 3600
    return dict(out)
