#!/usr/bin/env bash
# Prepare MMAU test-mini (1,000 items, CC BY-NC 4.0) as the held-out manifest of
# the QA RL stage. The parquet is taken at a pinned revision and checked by its
# hash, so every evaluation scores the same items.
set -euo pipefail

recipe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
espnet_root=$(cd -- "${recipe_dir}/../../.." && pwd)
export PYTHONPATH="${espnet_root}${PYTHONPATH:+:${PYTHONPATH}}"

repository=gamma-lab-umd/MMAU-test-mini
revision=ccd9696c0111ea7060827598f310558df0b71b0a
parquet_sha256=54b76f440db843546f9ad49a1518cc22371f63a266f034ba6bd4343b7b6fde86

python_cmd=${PYTHON:-python}
output_dir=
data_input=
qa_template=bagpiper
while [[ $# -gt 0 ]]; do
    [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
    case "$1" in
        --output-dir) output_dir=$2 ;;
        --data-input) data_input=$2 ;;
        --qa-template) qa_template=$2 ;;
        --python) python_cmd=$2 ;;
        *) echo "Unknown option $1" >&2; exit 2 ;;
    esac
    shift 2
done
if [[ -z "${output_dir}" ]]; then
    echo "Usage: $0 --output-dir DIR [--data-input test_mini.parquet]" \
        "[--qa-template bagpiper|default|think]" >&2
    exit 2
fi
mkdir -p "${output_dir}"

# --data-input reuses an existing copy of the same file instead of downloading.
if [[ -z "${data_input}" ]]; then
    "${python_cmd}" - "${repository}" "${revision}" "${output_dir}/source" <<'PY'
import sys

from huggingface_hub import hf_hub_download

hf_hub_download(
    sys.argv[1],
    "test_mini.parquet",
    repo_type="dataset",
    revision=sys.argv[2],
    local_dir=sys.argv[3],
)
PY
    data_input=${output_dir}/source/test_mini.parquet
fi
echo "${parquet_sha256}  ${data_input}" | sha256sum -c -

# Writes test_mini.jsonl, its audit and the decoded audio under the output
# directory; an existing manifest is never replaced.
"${python_cmd}" -m espnet2.speechlm.model.speechlm.rl.bagpiper.data \
    --dataset mmau --input "${data_input}" \
    --output "${output_dir}/test_mini.jsonl" --qa-template "${qa_template}"
