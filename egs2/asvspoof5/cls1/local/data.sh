#!/usr/bin/env bash
##### ASVSPOOF5 ADDITION: this file is not provided by TEMPLATE/cls1; reused from cls_beta. #####
set -euo pipefail
. ./path.sh
. ./db.sh
##### DATA INTERFACE: output directory, ASVSPOOF5 audio root and optional protocol root. #####
output=${1:?data directory required}
shift
: "${ASVSPOOF5:?Set ASVSPOOF5 to the audio root}"
protocol_root=${ASVSPOOF5_PROTOCOLS:-${ASVSPOOF5}/ASVspoof5_protocols}
python3 local/data.py --audio-root "$ASVSPOOF5" --protocol-root "$protocol_root" --output "$output" "$@"
##### END ASVSPOOF5 DATA ENTRY POINT. #####
