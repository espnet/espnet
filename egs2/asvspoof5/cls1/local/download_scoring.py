#!/usr/bin/env python3
# ASVSPOOF5: download the official entry point and dependencies unchanged.
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "fe23d3053a0889b305d98c9e4cadf418c213d972"
SHA256 = {
    "evaluation.py": "f89dc3a702186f0ac98a48cca60d54b08ad1ae7a67701cd277a9772fc0a5b311",
    "calculate_metrics.py": (
        "4437332f460ba82c598d9782684389a8" "8e983f135c007bfed39670d0f19a2c84"
    ),
    "calculate_modules.py": (
        "1118b9e0bc045f22196b249d950fc50e" "fd0af741bd0488b0164f8a23d1d39e3c"
    ),
    "util.py": "87412b33f97ec20a7c747ed187fa059504f13249362f0ccedc35ee5ae064b95e",
    "a_dcf.py": "1eccb043ec85e32bd82c37413276691f9b8d258752d8d918200b3effebf49daf",
}
BASE = (
    "https://raw.githubusercontent.com/asvspoof-challenge/asvspoof5/"
    + REVISION
    + "/evaluation-package/"
)

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
for name, expected in SHA256.items():
    path = args.output_dir / name
    content = (
        path.read_bytes() if path.exists() else urlopen(BASE + name, timeout=60).read()
    )
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Official scoring checksum mismatch: {path}")
    if not path.exists():
        path.write_bytes(content)
print(args.output_dir)
