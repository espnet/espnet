#!/usr/bin/env bash
# Unordered language-set accuracy of the decoded token sequences.
# Called by asr.sh stage 13: local/score.sh <asr_exp>
# Scores every <asr_exp>/<inference_tag>/<test_set>/text that has a
# data/<test_set>/utt2langs, and the union of the four CS-FLEURS test sets.
set -e
set -u
set -o pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 <asr_exp>" >&2
    exit 1
fi
asr_exp=$1

for hyp in "${asr_exp}"/*/*/text; do
    [ -f "${hyp}" ] || continue
    dset=$(basename "$(dirname "${hyp}")")
    [ -f "data/${dset}/utt2langs" ] || continue
    python3 local/score_lidseq.py --ref "data/${dset}/utt2langs" \
        --hyp "${hyp}" --out "$(dirname "${hyp}")/lang_set_results.tsv"
done

for decode_dir in "${asr_exp}"/*/; do
    cs_refs=()
    cs_hyps=()
    for subset in read xtts1 xtts2 mms; do
        dset=test_fleurscs_cs_${subset}
        [ -f "${decode_dir}${dset}/text" ] || continue 2
        cs_refs+=("data/${dset}/utt2langs")
        cs_hyps+=("${decode_dir}${dset}/text")
    done
    python3 local/score_lidseq.py --ref "${cs_refs[@]}" --hyp "${cs_hyps[@]}" \
        --out "${decode_dir}test_fleurscs_cs_all/lang_set_results.tsv"
done
