#!/usr/bin/env python3
# ##### ASVSPOOF5: fetch unchanged, version-pinned official scoring code. #####
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "fe23d3053a0889b305d98c9e4cadf418c213d972"
SHA256 = "1118b9e0bc045f22196b249d950fc50efd0af741bd0488b0164f8a23d1d39e3c"
URL = ("https://raw.githubusercontent.com/asvspoof-challenge/asvspoof5/"
       + REVISION + "/evaluation-package/calculate_modules.py")
parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()
content = urlopen(URL, timeout=60).read()
if hashlib.sha256(content).hexdigest() != SHA256:
    raise ValueError("Official scoring module checksum mismatch")
args.output_dir.mkdir(parents=True, exist_ok=True)
destination = args.output_dir / "calculate_modules.py"
if destination.exists() and destination.read_bytes() != content:
    raise FileExistsError("Refusing to overwrite a different scoring module")
destination.write_bytes(content)
print(destination)
