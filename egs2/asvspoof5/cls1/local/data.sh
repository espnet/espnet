#!/usr/bin/env bash
set -e
set -u
set -o pipefail

log() {
    local fname=${BASH_SOURCE[1]##*/}
    echo -e "$(date '+%Y-%m-%dT%H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}
SECONDS=0


stage=1
stop_stage=100

##### ASVSPOOF5: use existing audio/protocols; MELD download URLs do not apply. #####
# Source: egs2/meld/cls1 at ESPnet 9bc42799b8643a7c3233b45f845f7277d68c3811.
# No download stage. Stage 2 prepares the existing ASVspoof5 data.
##### END ASVSPOOF5 INPUT POLICY #####


log "$0 $*"
. utils/parse_options.sh

. ./db.sh
. ./path.sh
. ./cmd.sh

if [ $# -ne 1 ]; then
    log "Usage: $0 <datadir>"
    exit 2
fi

DATA_PREP_ROOT=$1

##### ASVSPOOF5: replace MELD download and CSV preparation with Track 1 protocols. #####
if [ -z "${ASVSPOOF5}" ]; then
    log "Fill the value of 'ASVSPOOF5' of db.sh"
    exit 1
fi

protocol_root=${ASVSPOOF5_PROTOCOLS:-${ASVSPOOF5}/ASVspoof5_protocols}

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    log "stage 2: Data Preparation"
    mkdir -p ${DATA_PREP_ROOT}/{train,dev,eval}
    python3 local/data.py --audio-root "${ASVSPOOF5}" \
        --protocol-root "${protocol_root}" --output "${DATA_PREP_ROOT}"
    ##### ASVSPOOF5: official split names; keep MELD sorting and validation below. #####
    for x in eval dev train; do
        for f in text wav.scp utt2spk; do
            sort ${DATA_PREP_ROOT}/${x}/${f} -o ${DATA_PREP_ROOT}/${x}/${f}
        done
        utils/utt2spk_to_spk2utt.pl ${DATA_PREP_ROOT}/${x}/utt2spk > "${DATA_PREP_ROOT}/${x}/spk2utt"
        utils/validate_data_dir.sh --no-feats ${DATA_PREP_ROOT}/${x} || exit 1
    done
fi
##### END ASVSPOOF5 DATA PREPARATION #####

log "Successfully finished. [elapsed=${SECONDS}s]"
