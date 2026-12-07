#!/usr/bin/env bash
# Set bash to 'debug' mode, it will exit on :
# -e 'error', -u 'undefined variable', -o ... 'error in pipeline', -x 'print commands',
set -e
set -u
set -o pipefail

##### ASVSPOOF5: structure adapted from MELD; keep existing run settings. #####
# Source: egs2/meld/cls1 at ESPnet 9bc42799b8643a7c3233b45f845f7277d68c3811.
train_set="train"
valid_set="dev"
test_sets="eval"
cls_config=conf/train.yaml
mynametag=wavlm_base_transformer
##### END ASVSPOOF5 SETTINGS #####

storage_dir=. # change this to where you have space, if needed
mkdir -p "${storage_dir}"

##### ASVSPOOF5: existing audio, batching and inference options; no MELD-specific overrides. #####
cls_options=(
    --cls_tag "${mynametag}" \
    --datadir "${storage_dir}/data" \
    --dumpdir "${storage_dir}/dump" \
    --expdir "${storage_dir}/exp" \
    --fs 16k \
    --audio_format flac \
    --nj 8 \
    --inference_nj 2 \
    --speech_fold_length 80000 \
    --label_fold_length 1 \
    --inference_model latest.pth \
    --output_all_probabilities true \
    --skip_upload true \
    --cls_config "${cls_config}" \
    --train_set "${train_set}" \
    --valid_set "${valid_set}" \
    --test_sets "${test_sets}" "$@"
)
./cls.sh "${cls_options[@]}"
##### END ASVSPOOF5 OPTIONS #####


##### ASVSPOOF5: read relevant options using the official parser; preserve cls.sh arguments. #####
# Keep the defaults above and honor command-line overrides when locating scores.
stage=1
stop_stage=10000
skip_eval=false
# Retained for sourced configs and the official option parser.
# shellcheck disable=SC2034
datadir=${storage_dir}/data
expdir=${storage_dir}/exp
cls_tag=${mynametag}
cls_args=
download_model=
python=python3
output_all_probabilities=true
##### ASVSPOOF5: replay the same explicit defaults, configs and CLI precedence. #####
set -- "${cls_options[@]}"
score_options=()
while [ $# -gt 0 ]; do
    ##### ASVSPOOF5: normalize option aliases exactly as parse_options.sh does. #####
    score_option="$1"
    if [[ "${score_option}" == --* ]]; then
        score_option="${score_option#--}"
        score_option="--${score_option//-/_}"
    fi
    case "${score_option}" in
        --help|-h)
            exit 0
            ;;
        --config|--stage|--stop_stage|--skip_eval|--datadir|--expdir|--cls_tag|--cls_config|--cls_args|--valid_set|--test_sets|--download_model|--python|--output_all_probabilities)
            score_options+=("$1" "$2")
            shift
            ;;
    esac
    shift
done
. utils/parse_options.sh "${score_options[@]}"

# Run after stage 7 inference or stage 8 native scoring, including scoring-only runs.
if ! "${skip_eval}" && [ "${stage}" -le 8 ] && [ "${stop_stage}" -ge 7 ]; then
    . ./path.sh
    . ./db.sh
    if ! "${output_all_probabilities}"; then
        echo "$0: ASVspoof5 scoring requires --output_all_probabilities true" >&2
        exit 1
    fi
    protocol_root=${ASVSPOOF5_PROTOCOLS:-${ASVSPOOF5:?Set ASVSPOOF5 or ASVSPOOF5_PROTOCOLS}/ASVspoof5_protocols}
    if [ -z "${cls_tag}" ]; then
        if [ -n "${cls_config}" ]; then
            cls_tag="$(basename "${cls_config}" .yaml)"
        else
            cls_tag=train
        fi
        if [ -n "${cls_args}" ]; then
            cls_tag+="$(echo "${cls_args}" | sed -e 's/--/\_/g' -e 's/[ |=/]//g')"
        fi
    fi
    cls_exp="${expdir}/cls_${cls_tag}"
    if [ -n "${download_model}" ]; then
        cls_exp="${expdir}/$(basename "${download_model}")"
    fi
    official_dir="${expdir}/asvspoof5_official_scoring"
    ##### ASVSPOOF5: verify the cached official package; fetch missing pinned files. #####
    ##### ASVSPOOF5: match cls.sh command expansion; anchor paths before changing directory. #####
    case "${python%% *}" in
        /*) ;;
        */*) python="${PWD}/${python}" ;;
    esac
    COVERAGE_FILE="$(realpath -m "${COVERAGE_FILE:-.coverage}")"
    export COVERAGE_FILE
    if [ -n "${COVERAGE_RCFILE:-}" ]; then
        COVERAGE_RCFILE="$(realpath -m "${COVERAGE_RCFILE}")"
        export COVERAGE_RCFILE
    fi
    # shellcheck disable=SC2086
    ${python} local/download_scoring.py --output-dir "${official_dir}"
    official_dir="$(cd "${official_dir}" && pwd)"
    scored_sets=" "
    for dset in "${valid_set}" ${test_sets}; do
        [[ "${scored_sets}" == *" ${dset} "* ]] && continue
        scored_sets+="${dset} "
        case "${dset}" in
            train) protocol="${protocol_root}/ASVspoof5.train.tsv" ;;
            dev|eval) protocol="${protocol_root}/ASVspoof5.${dset}.track_1.tsv" ;;
            *) echo "$0: No official protocol mapping for split '${dset}'" >&2; exit 1 ;;
        esac
        echo "$0: ASVspoof5 official scoring: ${dset}"
        ##### ASVSPOOF5: convert inputs, then call the unchanged official Track 1 entry point. #####
        # shellcheck disable=SC2086
        ${python} local/convert_scores.py \
            --train-config "${cls_exp}/config.yaml" \
            --scores "${cls_exp}/cls_${dset}/score" \
            --protocol "${protocol}" \
            --output-dir "${cls_exp}/cls_${dset}/scoring_asvspoof5"
        (
            cd "${cls_exp}/cls_${dset}/scoring_asvspoof5"
            # shellcheck disable=SC2086
            ${python} "${official_dir}/evaluation.py" \
                --m t1 --cm scores.tsv --cm_keys keys.tsv
        )
        ##### END OFFICIAL ENTRY POINT #####
    done
fi
##### END ASVSPOOF5 AUTOMATIC SCORING #####
