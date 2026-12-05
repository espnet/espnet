#!/usr/bin/env bash
# s2t.sh stage 13 runs this as "local/score.sh <s2t_exp>" after sclite. It adds the
# Open ASR Leaderboard WER (Whisper's English normalizer, corpus WER) for the 7 public
# Open ASR Leaderboard test sets:
# <s2t_exp>/<inference_tag>/<set>/score_open_asr/result.txt and
# <s2t_exp>/RESULTS_open_asr.md.
set -euo pipefail

data_feats=${data_feats:-dump/raw}

. ./path.sh
. utils/parse_options.sh

if [ $# -ne 1 ]; then
    echo "Usage: $0 [--data_feats dump/raw] <s2t_exp>"
    exit 1
fi

python3 local/score_open_asr.py --data_feats "${data_feats}" --exp "$1"
