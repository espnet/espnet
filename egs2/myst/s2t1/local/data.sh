#!/usr/bin/env bash
# Set bash to 'debug' mode, it will exit on :
# -e 'error', -u 'undefined variable', -o ... 'error in pipeline', -x 'print commands',
set -e
set -u
set -o pipefail

log() {
    local fname=${BASH_SOURCE[1]##*/}
    echo -e "$(date '+%Y-%m-%dT%H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}
SECONDS=0

stage=1
stop_stage=100000
dsets=train,dev,test # data sets of stages 2-4; a name that ends in "test" is a test set
nj=8                 # number of GPU jobs per data set in stage 2
whisper_tag=large-v2
whisper_dir=downloads/whisper
max_wer=0.5
min_words=3
owsm_repo=espnet/owsm_v3.1_ebf
owsm_revision=059604e0f950d49f0eb1672e2e166b4a85405ecb
owsm_dir=exp/owsm_v3.1_ebf
token_dir=data/token_list/bpe_unigram50000
# The small OWSM that aligns the words in stage 6.
align_model=espnet/owsm_v4_base_102M@b1895fccb0af5ad22465d04053a74fa26cab772e
align_nj=64          # number of CPU jobs per data set in stage 6

log "$0 $*"
. utils/parse_options.sh

. ./db.sh
. ./path.sh
. ./cmd.sh

if [ $# -ne 0 ]; then
    log "Error: No positional arguments are required."
    exit 2
fi

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    log "stage 1: Prepare data/{train,dev,test} as in asr1"
    local/data_asr1.sh
fi

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    log "stage 2: Transcribe with Whisper ${whisper_tag}"
    # Download the model once, before the jobs start.
    python3 -c "import sys, whisper; whisper._download(whisper._MODELS[sys.argv[1]], sys.argv[2], False)" \
        "${whisper_tag}" "${whisper_dir}"
    for dset in ${dsets//,/ }; do
        logdir=data/${dset}/whisper
        mkdir -p "${logdir}"
        split_scps=""
        for n in $(seq "${nj}"); do
            split_scps+=" ${logdir}/keys.${n}.scp"
        done
        # shellcheck disable=SC2086
        utils/split_scp.pl "data/${dset}/wav.scp" ${split_scps}
        # shellcheck disable=SC2154
        ${cuda_cmd} --gpu 1 JOB=1:"${nj}" "${logdir}/whisper.JOB.log" \
            python3 pyscripts/utils/evaluate_whisper_inference.py \
                --ngpu 1 \
                --data_path_and_name_and_type "data/${dset}/wav.scp" \
                --key_file "${logdir}/keys.JOB.scp" \
                --model_tag "${whisper_tag}" \
                --model_dir "${whisper_dir}" \
                --output_dir "${logdir}/output.JOB" \
                --decode_options "{task: transcribe, language: en, beam_size: 1}"
        for n in $(seq "${nj}"); do
            cat "${logdir}/output.${n}/1best_recog/text"
        done | LC_ALL=C sort > "data/${dset}/text.whisper"
    done
fi

if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    log "stage 3: Remove utterances with a wrong or very short transcript"
    for dset in ${dsets//,/ }; do
        python3 local/filter_utterances.py \
            --ref "data/${dset}/text" \
            --hyp "data/${dset}/text.whisper" \
            --max_wer "${max_wer}" \
            --min_words "${min_words}" \
            --out "data/${dset}/utt_list.filter"
        utils/subset_data_dir.sh --utt-list "data/${dset}/utt_list.filter" \
            "data/${dset}" "data/${dset}_filter"
    done
fi

if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
    log "stage 4: Write text, text.prev and text.ctc in the OWSM format"
    for dset in ${dsets//,/ }; do
        dir=data/${dset}_filter
        utils/filter_scp.pl "${dir}/utt2spk" "data/${dset}/text" > "${dir}/text.ctc"
        awk '{ print $1 " <na>" }' "${dir}/text.ctc" > "${dir}/text.prev"
        if [[ "${dset}" == *test ]]; then
            # The test text is only the reference of the scoring.
            cp "${dir}/text.ctc" "${dir}/text"
        else
            awk '{ utt = $1; $1 = ""; print utt " <eng><asr><notimestamps>" $0 }' \
                "${dir}/text.ctc" > "${dir}/text"
        fi
        utils/validate_data_dir.sh --no-feats --non-print "${dir}"
    done
fi

if [ ${stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
    log "stage 5: Get ${owsm_repo}, its BPE model and its token list"
    python3 local/prepare_owsm.py \
        --repo_id "${owsm_repo}" \
        --revision "${owsm_revision}" \
        --out_dir "${owsm_dir}" \
        --token_dir "${token_dir}"
fi

if [ ${stage} -le 6 ] && [ ${stop_stage} -ge 6 ]; then
    log "stage 6: Add timestamps to the training and development data"
    # Download the model once, before the jobs start.
    python3 -c "import sys; from espnet2.utils.pretrained import download_pretrained; download_pretrained(sys.argv[1])" \
        "${align_model}"
    for dset in ${dsets//,/ }; do
        if [[ "${dset}" == *test ]]; then
            continue
        fi
        src=data/${dset}_filter
        dst=${src}_time
        logdir=${dst}/align
        mkdir -p "${logdir}"
        split_scps=""
        for n in $(seq "${align_nj}"); do
            split_scps+=" ${logdir}/keys.${n}.scp"
        done
        # shellcheck disable=SC2086
        utils/split_scp.pl "${src}/wav.scp" ${split_scps}
        # shellcheck disable=SC2154
        ${train_cmd} JOB=1:"${align_nj}" "${logdir}/align.JOB.log" \
            python3 local/add_timestamps.py \
                --data_dir "${src}" \
                --key_file "${logdir}/keys.JOB.scp" \
                --out_dir "${logdir}/output.JOB" \
                --model_tag "${align_model}"
        for f in segments utt2spk text text.ctc text.prev; do
            for n in $(seq "${align_nj}"); do
                cat "${logdir}/output.${n}/${f}"
            done | LC_ALL=C sort > "${dst}/${f}"
        done
        awk '{ print $2 }' "${dst}/segments" | sort -u \
            | utils/filter_scp.pl - "${src}/wav.scp" > "${dst}/wav.scp"
        utils/utt2spk_to_spk2utt.pl "${dst}/utt2spk" > "${dst}/spk2utt"
        utils/validate_data_dir.sh --no-feats --non-print "${dst}"
    done
fi

log "Successfully finished. [elapsed=${SECONDS}s]"
