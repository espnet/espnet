#!/usr/bin/env python3
# ASVSPOOF5: format conversion only; all metrics are computed by evaluation.py.
import argparse
import math
import sys
from pathlib import Path

import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--scores", type=Path, required=True)
token_source = parser.add_mutually_exclusive_group(required=True)
token_source.add_argument("--token-list", type=Path)
token_source.add_argument("--train-config", type=Path)
parser.add_argument("--protocol", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()
# ASVSPOOF5: floor exact zeros only; preserve all positive scores.
# Smallest positive normal float64; do not clip valid positive probabilities.
probability_floor = sys.float_info.min
zero_count = 0
# ASVSPOOF5: use inference model order, including token-list file references.
if args.train_config is not None:
    tokens = yaml.safe_load(args.train_config.read_text())["token_list"]
    if isinstance(tokens, str):
        # Match CLSTask: relative token paths resolve from the working directory.
        tokens = Path(tokens).read_text(encoding="utf-8").splitlines()
else:
    tokens = args.token_list.read_text(encoding="utf-8").splitlines()
if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
    raise ValueError("Expected a token list or token-list file in model config")
tokens = [t for t in tokens if t != "<unk>"]
if len(tokens) != 2 or set(tokens) != {"bonafide", "spoof"}:
    raise ValueError("Expected bonafide/spoof token list")
labels = {}
for line in args.protocol.read_text().splitlines():
    fields = line.split()
    if len(fields) != 10 or fields[8] not in tokens or fields[1] in labels:
        raise ValueError("Invalid or duplicate protocol entry")
    labels[fields[1]] = fields[8]
scores = {}
for line in args.scores.read_text().splitlines():
    uid, *values = line.split()
    probs = list(map(float, values))
    if uid in scores or len(probs) != 2:
        raise ValueError(f"Duplicate ID or invalid score columns: {uid}")
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in probs):
        raise ValueError(f"Invalid probability: {uid}")
    if abs(sum(probs) - 1) > 1e-5:
        raise ValueError(f"Probabilities do not sum to one: {uid}")
    zero_count += sum(v == 0 for v in probs)
    scores[uid] = math.log(
        probs[tokens.index("bonafide")] or probability_floor
    ) - math.log(probs[tokens.index("spoof")] or probability_floor)
if scores.keys() != labels.keys():
    raise ValueError("Prediction/protocol IDs differ")
if zero_count:
    print(
        f"Replaced {zero_count} zero probabilities with {probability_floor:.17g} "
        "for log-score conversion; original logits cannot be recovered.",
        file=sys.stderr,
    )
args.output_dir.mkdir(parents=True, exist_ok=True)
with (args.output_dir / "scores.tsv").open("w") as out:
    out.write("filename\tcm-score\n")
    for uid in labels:
        out.write(f"{uid}\t{scores[uid]:.17g}\n")
with (args.output_dir / "keys.tsv").open("w") as out:
    out.write("filename\tcm-label\n")
    for uid, label in labels.items():
        out.write(f"{uid}\t{label}\n")
