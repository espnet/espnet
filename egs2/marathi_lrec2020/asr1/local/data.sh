#!/bin/bash
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

. ./path.sh || exit 1;
. ./cmd.sh || exit 1;
. ./db.sh || exit 1;

stage=0
stop_stage=1
SECONDS=0

log() {
    local fname=${BASH_SOURCE[1]##*/}
    echo -e "$(date '+%Y-%m-%dT%H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

set -e
set -u
set -o pipefail

. utils/parse_options.sh

log "Data preparation started"

if [ -z "${MARATHI_LREC2020}" ]; then
    log "Variable MARATHI_LREC2020 not set in db.sh"
    exit 2
fi

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    log "Preparing data for Marathi LREC2020"
    python3 local/data_prep.py -d ${MARATHI_LREC2020} -o data/marathi_all
    utils/fix_data_dir.sh data/marathi_all

    # 80/10/10 split by transcript (from egs2/voxforge), so all recordings
    # of a transcript go to the same set
    local/split_tr_dt_et.sh data/marathi_all \
        data/marathi_train data/marathi_dev data/marathi_test

    # Fail if a set is empty or a transcript appears in more than one set
    for x in train dev test; do
        if [ ! -s data/marathi_${x}/text ]; then
            log "Error: data/marathi_${x}/text is empty"
            exit 1
        fi
    done
    for pair in "train dev" "train test" "dev test"; do
        read -r a b <<< "${pair}"
        n=$(comm -12 \
            <(cut -f 2- -d" " data/marathi_${a}/text | tr -s " " | sort -u) \
            <(cut -f 2- -d" " data/marathi_${b}/text | tr -s " " | sort -u) | wc -l)
        if [ "${n}" -gt 0 ]; then
            log "Error: ${n} transcripts appear in both marathi_${a} and marathi_${b}"
            exit 1
        fi
    done
    log "No transcript is shared between marathi_train, marathi_dev and marathi_test"
fi

log "Successfully finished. [elapsed=${SECONDS}s]"
