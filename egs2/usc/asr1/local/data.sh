#!/usr/bin/env bash
# Data preparation for the ISSAI Uzbek Speech Corpus (USC).
# Apache 2.0

set -e
set -u
set -o pipefail

log() {
    local fname=${BASH_SOURCE[1]##*/}
    echo -e "$(date '+%Y-%m-%dT%H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}
SECONDS=0

log "$0 $*"
. ./utils/parse_options.sh

. ./db.sh
. ./path.sh
. ./cmd.sh


if [ -z "${USC}" ]; then
  log "Error: \$USC is not set in db.sh."
  exit 2
fi

log "Download data to ${USC}"
if [ ! -d "${USC}" ]; then
    mkdir -p "${USC}"
fi

# absolute path
USC=$(cd ${USC}; pwd)

echo local/download_data.sh
local/download_data.sh "${USC}"

echo local/prepare_data.sh
local/prepare_data.sh "${USC}"

log "Successfully finished. [elapsed=${SECONDS}s]"
