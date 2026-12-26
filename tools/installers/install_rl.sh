#!/usr/bin/env bash
# Install the optional RL dependencies into the active Python 3.12 / CUDA 13
# environment: SGLang (espnet/sglang), Ray, and a pinned Miles checkout.
set -euo pipefail
prefix=${1:?usage: install_rl.sh SOURCE_DIR}
sglang_commit=b993cbc32b4219276bfee7a152e30a0a54d3d798
miles_commit=a22fd824191c64ba7c5d6c531f125406e4ce9cc6

mkdir -p "${prefix}"
[ -d "${prefix}/sglang" ] || git clone https://github.com/espnet/sglang.git "${prefix}/sglang"
git -C "${prefix}/sglang" checkout -q "${sglang_commit}"
[ -d "${prefix}/miles" ] || git clone https://github.com/radixark/miles.git "${prefix}/miles"
git -C "${prefix}/miles" checkout -q "${miles_commit}"

python -m pip install -e "${prefix}/sglang/python" ray==2.58.0 sglang-router==0.3.2
PYTHONPATH="${prefix}/miles" python -c "import ray, sglang, miles.utils.types"
echo "Done. Set miles_source=${prefix}/miles and sglang_source=${prefix}/sglang."
