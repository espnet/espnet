#!/usr/bin/env bash
set -euo pipefail

python=$1
expdir=$2
cls_exp=$3
output_all_probabilities=$4
shift 4

if ! "${output_all_probabilities}"; then
    echo "$0: ASVspoof5 scoring requires --output_all_probabilities true" >&2
    exit 1
fi

. ./db.sh
protocol_root=${ASVSPOOF5_PROTOCOLS:-${ASVSPOOF5:?Set ASVSPOOF5 or ASVSPOOF5_PROTOCOLS}/ASVspoof5_protocols}
official_dir=${expdir}/asvspoof5_official_scoring

# Keep the interpreter and coverage paths valid in the scorer's working directory.
case "${python%% *}" in
    /*) ;;
    */*) python="${PWD}/${python}" ;;
esac
export COVERAGE_FILE=${COVERAGE_FILE:-.coverage}
case "${COVERAGE_FILE}" in
    /*) ;;
    *) COVERAGE_FILE="${PWD}/${COVERAGE_FILE}" ;;
esac
case "${COVERAGE_RCFILE:-}" in
    ''|/*) ;;
    *) export COVERAGE_RCFILE="${PWD}/${COVERAGE_RCFILE}" ;;
esac

# shellcheck disable=SC2086
${python} local/download_scoring.py --output-dir "${official_dir}"
official_dir=$(cd "${official_dir}" && pwd)

scored_sets=" "
for split in "$@"; do
    [[ "${scored_sets}" == *" ${split} "* ]] && continue
    scored_sets+="${split} "
    case "${split}" in
        train) protocol="${protocol_root}/ASVspoof5.train.tsv" ;;
        dev|eval) protocol="${protocol_root}/ASVspoof5.${split}.track_1.tsv" ;;
        *) echo "$0: No official protocol mapping for split '${split}'" >&2; exit 1 ;;
    esac
    echo "ASVspoof5 official scoring: ${split}"
    prediction_dir="${cls_exp}/cls_${split}"
    scoring_dir="${prediction_dir}/scoring_asvspoof5"
    # shellcheck disable=SC2086
    ${python} local/convert_scores.py \
        --train-config "${cls_exp}/config.yaml" \
        --scores "${prediction_dir}/score" \
        --protocol "${protocol}" \
        --output-dir "${scoring_dir}"
    (
        cd "${scoring_dir}"
        # shellcheck disable=SC2086
        ${python} "${official_dir}/evaluation.py" --m t1 --cm scores.tsv --cm_keys keys.tsv
    )
done
