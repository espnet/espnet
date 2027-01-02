#!/usr/bin/env bash
# VAD scoring of diar.sh stage 7 for frontia_vad_v2: the scoring of frontia_vad_v1
# (../../frontia_vad_v1/diar1/local/score.sh, same options) for every set that has a
# reference rttm in <data_feats>/<set>/rttm.
#
#   local/score.sh [options] <diar_exp> <data_feats> <set> [<set> ...]
#
# The training validation set (dump/raw/dev, --valid_set dev) has only the
# espnet_rttm that local/v2/combine.py writes for training, so stage 7 leaves it
# out with a log line instead of failing on the missing rttm.
set -euo pipefail

log() {
    local fname=${BASH_SOURCE[1]##*/}
    echo -e "$(date '+%Y-%m-%dT%H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

# --name value pairs come first; they are passed on unchanged
opts=()
while [ $# -gt 0 ] && [[ "$1" == --* ]]; do
    [ $# -ge 2 ] || { echo "$0: $1 has no value" >&2; exit 1; }
    opts+=("$1" "$2")
    shift 2
done
if [ $# -lt 3 ]; then
    echo "Usage: $0 [options] <diar_exp> <data_feats> <set> [<set> ...]"
    exit 1
fi
diar_exp=$1
data_feats=$2
shift 2

sets=()
for dset in "$@"; do
    if [ -f "${data_feats}/${dset}/rttm" ]; then
        sets+=("${dset}")
    else
        log "${dset}: no ${data_feats}/${dset}/rttm (a training set), not scored"
    fi
done
if [ ${#sets[@]} -eq 0 ]; then
    log "No set with a reference rttm: nothing to score"
    exit 0
fi
exec "$(dirname "$0")/../../../frontia_vad_v1/diar1/local/score.sh" \
    ${opts[@]+"${opts[@]}"} "${diar_exp}" "${data_feats}" "${sets[@]}"
