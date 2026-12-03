#!/usr/bin/env python3
# ########## ASVspoof5 scoring extension; public workflow unchanged ##########
import argparse
import json
import math
from pathlib import Path
import numpy as np
import sys
p = argparse.ArgumentParser()
p.add_argument("--scores", nargs="+", type=Path, required=True)
p.add_argument("--token-list", type=Path, required=True)
p.add_argument("--protocol", type=Path, required=True)
p.add_argument("--utt2original", type=Path)
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--official-dir", type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.official_dir.resolve()))
from calculate_modules import compute_eer, compute_mindcf
tokens = [t for t in a.token_list.read_text().splitlines() if t != "<unk>"]
assert len(tokens) == 2 and set(tokens) == {"bonafide", "spoof"}
mapping = {}
if a.utt2original:
    for line in a.utt2original.read_text().splitlines():
        key, original = line.split()
        assert key not in mapping
        mapping[key] = original
labels = {}
for line in a.protocol.read_text().splitlines():
    f = line.split()
    assert len(f) == 10 and f[8] in ("bonafide", "spoof") and f[1] not in labels
    labels[f[1]] = f[8]
scores = {}
for file in a.scores:
    for line in file.read_text().splitlines():
        uid, *values = line.split()
        if a.utt2original:
            uid = mapping[uid]
        assert uid not in scores and len(values) == 2
        v = list(map(float, values))
        assert all(math.isfinite(x) and 0 < x <= 1 for x in v), "Zero/invalid probability"
        assert abs(sum(v) - 1) < 1e-5
        scores[uid] = math.log(v[tokens.index("bonafide")]) - math.log(v[tokens.index("spoof")])
assert scores.keys() == labels.keys(), "Prediction/protocol IDs differ"
b = np.array([scores[k] for k in labels if labels[k] == "bonafide"])
s = np.array([scores[k] for k in labels if labels[k] == "spoof"])
assert len(b) and len(s)
eer, frr, far, thresholds, _ = compute_eer(b, s)
dcf, _ = compute_mindcf(frr, far, thresholds, .05, 1, 10)
a.output_dir.mkdir(parents=True, exist_ok=True)
with (a.output_dir / "scores.tsv").open("w") as out:
    for uid in labels:
        out.write(f"{uid}\t{scores[uid]:.17g}\n")
result = dict(utterances=len(scores), EER_percent=float(eer*100), minDCF=float(dcf),
              score="log(P_bonafide)-log(P_spoof)", Pspoof=.05, Cmiss=1, Cfa=10)
(a.output_dir / "metrics.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
# ########## END scoring extension ##########
