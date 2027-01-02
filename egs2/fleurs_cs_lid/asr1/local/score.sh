#!/usr/bin/env bash
# Unordered language-set accuracy of the decoded token sequences.
# Called by asr.sh stage 13 (run.sh sets --local_score_opts):
#   local/score.sh <inference_tag> <test_set>... <asr_exp>
# Scores <asr_exp>/<inference_tag>/<test_set>/text against
# data/<test_set>/utt2langs, and the union of the four CS-FLEURS test sets
# when all of them are given.
set -e
set -u
set -o pipefail

if [ $# -lt 3 ]; then
    echo "Usage: $0 <inference_tag> <test_set>... <asr_exp>" >&2
    exit 1
fi
decode_dir=${*: -1}/$1
test_sets=("${@:2:$#-2}")

cs_refs=()
cs_hyps=()
for dset in "${test_sets[@]}"; do
    python3 local/score_lidseq.py --ref "data/${dset}/utt2langs" \
        --hyp "${decode_dir}/${dset}/text" --out "${decode_dir}/${dset}/lang_set_results.tsv"
    if [[ "${dset}" =~ ^test_fleurscs_cs_(read|xtts1|xtts2|mms)$ ]]; then
        cs_refs+=("data/${dset}/utt2langs")
        cs_hyps+=("${decode_dir}/${dset}/text")
    fi
done
if [ "${#cs_refs[@]}" -eq 4 ]; then
    python3 local/score_lidseq.py --ref "${cs_refs[@]}" --hyp "${cs_hyps[@]}" \
        --out "${decode_dir}/test_fleurscs_cs_all/lang_set_results.tsv"
fi
