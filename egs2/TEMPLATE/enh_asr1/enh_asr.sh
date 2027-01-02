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
min() {
  local a b
  a=$1
  for b in "$@"; do
      if [ "${b}" -le "${a}" ]; then
          a="${b}"
      fi
  done
  echo "${a}"
}
SECONDS=0

# General configuration
stage=1              # Processes starts from the specified stage.
stop_stage=10000     # Processes is stopped at the specified stage.
skip_data_prep=false # Skip data preparation stages.
skip_train=false     # Skip training stages.
skip_eval=false      # Skip decoding and evaluation stages.
skip_packing=true    # Skip the packing stage.
skip_upload_hf=true  # Skip uploading to huggingface stage.
ngpu=1               # The number of gpus ("0" uses cpu, otherwise use gpu).
num_nodes=1          # The number of nodes.
nj=32                # The number of parallel jobs.
inference_nj=32      # The number of parallel jobs in decoding.
gpu_inference=false  # Whether to perform gpu decoding.
dumpdir=dump         # Directory to dump features.
expdir=exp           # Directory to save experiments.
python=python3       # Specify python to execute espnet commands.
split_by_length=true # Split collect-stats and inference jobs by total utt2num_samples, not line count.

# Data preparation related
local_data_opts= # The options given to local/data.sh.

# Speed perturbation related
speed_perturb_factors=  # perturbation factors, e.g. "0.9 1.0 1.1" (separated by space).

# Feature extraction related
feats_type=raw       # Feature type (raw or fbank_pitch).
audio_format=flac    # Audio format: wav, flac, wav.ark, flac.ark, omniio  (only in feats_type=raw).
fs=16k               # Sampling rate.
min_wav_duration=0.1 # Minimum duration in second.
max_wav_duration=20  # Maximum duration in second.

# Tokenization related
token_type=bpe      # Tokenization type (char or bpe).
nbpe=30             # The number of BPE vocabulary.
bpemode=unigram     # Mode of BPE (unigram or bpe).
oov="<unk>"         # Out of vocabulary symbol.
blank="<blank>"     # CTC blank symbol
sos_eos="<sos/eos>" # sos and eos symbole
bpe_input_sentence_size=100000000 # Size of input sentence for BPE.
bpe_nlsyms=         # non-linguistic symbols list, separated by a comma, for BPE
bpe_char_cover=1.0  # character coverage when modeling BPE

# Ngram model related
use_ngram=false
ngram_exp=
ngram_num=3

# Language model related
use_lm=true       # Use language model for ASR decoding.
lm_tag=           # Suffix to the result dir for language model training.
lm_exp=           # Specify the directory path for LM experiment.
                  # If this option is specified, lm_tag is ignored.
lm_stats_dir=     # Specify the directory path for LM statistics.
lm_config=        # Config for language model training.
lm_args=          # Arguments for language model training, e.g., "--max_epoch 10".
                  # Note that it will overwrite args in lm config.
use_word_lm=false # Whether to use word language model.
num_splits_lm=1   # Number of splitting for lm corpus.
# shellcheck disable=SC2034
word_vocab_size=10000 # Size of word vocabulary.

# ASR model related
enh_asr_tag=       # Suffix to the result dir for asr model training.
enh_asr_exp=       # Specify the directory path for ASR experiment.
                   # If this option is specified, enh_asr_tag is ignored.
enh_asr_stats_dir= # Specify the directory path for ASR statistics.
enh_asr_config=    # Config for asr model training.
enh_asr_args=      # Arguments for asr model training, e.g., "--max_epoch 10".
                   # Note that it will overwrite args in asr config.
pretrained_model=          # Pretrained model to load
ignore_init_mismatch=false # Ignore initial mismatch
feats_normalize=global_mvn # Normalizaton layer type.
num_splits_asr=1           # Number of splitting for lm corpus.

# Upload model related
hf_repo=
hf_license=

# Decoding related
use_k2=false      # Whether to use k2 based decoder
batch_size=1
inference_tag=    # Suffix to the result dir for decoding.
inference_config= # Config for decoding.
asr_inference_args= # Arguments for decoding, e.g., "--lm_weight 0.1".
                    # Note that it will overwrite args in inference config.
enh_inference_args="--normalize_output_wav true --output_format wav"
inference_lm=valid.loss.ave.pth       # Language model path for decoding.
inference_ngram=${ngram_num}gram.bin
inference_enh_asr_model=valid.acc.ave.pth # ASR model path for decoding.
                                          # e.g.
                                          # inference_enh_asr_model=train.loss.best.pth
                                          # inference_enh_asr_model=3epoch.pth
                                          # inference_enh_asr_model=valid.acc.best.pth
                                          # inference_enh_asr_model=valid.loss.ave.pth
download_model= # Download a model from Model Zoo and use it for decoding.

# Enhancement related arguments
spk_num=1   # Number of speakers
noise_type_num=1
dereverb_ref_num=1
# Evaluation related
scoring_protocol="STOI SDR SAR SIR SI_SNR"
ref_channel=0
inference_enh_tag=      # Prefix to the result dir for ENH inference.
inference_enh_config=   # Config for enhancement.

# Enh Training data related
use_dereverb_ref=false
use_noise_ref=false
use_speech_ref=true

# [Task dependent] Set the datadir name created by local/data.sh
train_set=       # Name of training set.
valid_set=       # Name of validation set used for monitoring/tuning network training.
test_sets=       # Names of test sets. Multiple items (e.g., both dev and eval sets) can be specified.
bpe_train_text=  # Text file path of bpe training set.
lm_train_text=   # Text file path of language model training set.
lm_dev_text=     # Text file path of language model development set.
lm_test_text=    # Text file path of language model evaluation set.
nlsyms_txt=none  # Non-linguistic symbol list if existing.
cleaner=none     # Text cleaner.
g2p=none         # g2p method (needed if token_type=phn).
lang=noinfo      # The language type of corpus.
local_score_opts=          # The options given to local/score.sh.
enh_asr_speech_fold_length=800 # fold_length for speech data during ASR training.
enh_asr_text_fold_length=150   # fold_length for text data during ASR training.
lm_fold_length=150         # fold_length for LM training.

help_message=$(cat << EOF
Usage: $0 --train-set "<train_set_name>" --valid-set "<valid_set_name>" --test_sets "<test_set_names>"

Options:
    # General configuration
    --stage          # Processes starts from the specified stage (default="${stage}").
    --stop_stage     # Processes is stopped at the specified stage (default="${stop_stage}").
    --skip_data_prep # Skip data preparation stages (default="${skip_data_prep}").
    --skip_train     # Skip training stages (default="${skip_train}").
    --skip_eval      # Skip decoding and evaluation stages (default="${skip_eval}").
    --skip_packing   # Skip the packing stage (default="${skip_packing}").
    --skip_upload_hf # Skip uploading to huggingface stage (default="${skip_upload_hf}").
    --hf_repo            # Hugging Face repository for upload (default="${hf_repo}").
    --hf_license         # Hugging Face license identifier for the model card (default="${hf_license}").
    --ngpu           # The number of gpus ("0" uses cpu, otherwise use gpu, default="${ngpu}").
    --num_nodes      # The number of nodes (default="${num_nodes}").
    --nj             # The number of parallel jobs (default="${nj}").
    --inference_nj   # The number of parallel jobs in decoding (default="${inference_nj}").
    --gpu_inference  # Whether to perform gpu decoding (default="${gpu_inference}").
    --dumpdir        # Directory to dump features (default="${dumpdir}").
    --expdir         # Directory to save experiments (default="${expdir}").
    --python         # Specify python to execute espnet commands (default="${python}").
    --split_by_length # Split collect-stats and inference jobs by total utt2num_samples, not line count (default="${split_by_length}").

    # Data preparation related
    --local_data_opts # The options given to local/data.sh (default="${local_data_opts}").

    # Speed perturbation related
    --speed_perturb_factors # speed perturbation factors, e.g. "0.9 1.0 1.1" (separated by space, default="${speed_perturb_factors}").

    # Feature extraction related
    --feats_type       # Feature type (raw, fbank_pitch or extracted, default="${feats_type}").
    --audio_format     # Audio format: wav, flac, wav.ark, flac.ark, omniio  (only in feats_type=raw, default="${audio_format}").
    --fs               # Sampling rate (default="${fs}").
    --min_wav_duration # Minimum duration in second (default="${min_wav_duration}").
    --max_wav_duration # Maximum duration in second (default="${max_wav_duration}").

    # Tokenization related
    --token_type              # Tokenization type (char or bpe, default="${token_type}").
    --nbpe                    # The number of BPE vocabulary (default="${nbpe}").
    --bpemode                 # Mode of BPE (unigram or bpe, default="${bpemode}").
    --oov                     # Out of vocabulary symbol (default="${oov}").
    --blank                   # CTC blank symbol (default="${blank}").
    --sos_eos                 # sos and eos symbole (default="${sos_eos}").
    --bpe_input_sentence_size # Size of input sentence for BPE (default="${bpe_input_sentence_size}").
    --bpe_nlsyms              # Non-linguistic symbol list for sentencepiece, separated by a comma. (default="${bpe_nlsyms}").
    --bpe_char_cover          # Character coverage when modeling BPE (default="${bpe_char_cover}").

    # Language model related
    --lm_tag          # Suffix to the result dir for language model training (default="${lm_tag}").
    --lm_exp          # Specify the directory path for LM experiment.
                      # If this option is specified, lm_tag is ignored (default="${lm_exp}").
    --lm_stats_dir    # Specify the directory path for LM statistics (default="${lm_stats_dir}").
    --lm_config       # Config for language model training (default="${lm_config}").
    --lm_args         # Arguments for language model training (default="${lm_args}").
                      # e.g., --lm_args "--max_epoch 10"
                      # Note that it will overwrite args in lm config.
    --use_word_lm     # Whether to use word language model (default="${use_word_lm}").
    --word_vocab_size # Size of word vocabulary (default="${word_vocab_size}").
    --num_splits_lm   # Number of splitting for lm corpus (default="${num_splits_lm}").

    # ASR model related
    --enh_asr_tag          # Suffix to the result dir for asr model training (default="${enh_asr_tag}").
    --enh_asr_exp          # Specify the directory path for ASR experiment.
                       # If this option is specified, enh_asr_tag is ignored (default="${enh_asr_exp}").
    --enh_asr_stats_dir    # Specify the directory path for ASR statistics (default="${enh_asr_stats_dir}").
    --enh_asr_config       # Config for asr model training (default="${enh_asr_config}").
    --enh_asr_args         # Arguments for asr model training (default="${enh_asr_args}").
                           # e.g., --enh_asr_args "--max_epoch 10"
                           # Note that it will overwrite args in asr config.
    --pretrained_model=          # Pretrained model to load (default="${pretrained_model}").
    --ignore_init_mismatch=      # Ignore mismatch parameter init with pretrained model (default="${ignore_init_mismatch}").
    --feats_normalize  # Normalizaton layer type (default="${feats_normalize}").
    --num_splits_asr   # Number of splitting for lm corpus  (default="${num_splits_asr}").

    # Decoding related
    --inference_tag       # Suffix to the result dir for decoding (default="${inference_tag}").
    --inference_config    # Config for decoding (default="${inference_config}").
    --asr_inference_args      # Arguments for decoding (default="${asr_inference_args}").
                              # e.g., --asr_inference_args "--lm_weight 0.1"
                              # Note that it will overwrite args in inference config.
    --enh_inference_args      # Arguments for enhancement (default="${enh_inference_args}").
    --inference_lm        # Language model path for decoding (default="${inference_lm}").
    --inference_enh_asr_model # ASR model path for decoding (default="${inference_enh_asr_model}").
    --download_model      # Download a model from Model Zoo and use it for decoding (default="${download_model}").

    --spk_num             # number of speakers
    --noise_type_num   # Number of noise types in the input audio (default="${noise_type_num}")
    --dereverb_ref_num # Number of references for dereverberation (default="${dereverb_ref_num}")
    --use_dereverb_ref # Whether or not to use dereverberated signal as an additional reference
                         for training a dereverberation model (default="${use_dereverb_ref}")
    --use_noise_ref    # Whether or not to use noise signal as an additional reference
                         for training a denoising model (default="${use_noise_ref}")
    --use_speech_ref   # Whether or not to use clean speech signals for training the enh model
                         (default="${use_speech_ref}")
    # Enhancement Evaluation related
    --scoring_protocol    # Metrics to be used for scoring (default="${scoring_protocol}")
    --ref_channel         # Reference channel of the reference speech will be used if the model
                            output is single-channel and reference speech is multi-channel
                            (default="${ref_channel}")
    # [Task dependent] Set the datadir name created by local/data.sh
    --train_set     # Name of training set (required).
    --valid_set     # Name of validation set used for monitoring/tuning network training (required).
    --test_sets     # Names of test sets.
                    # Multiple items (e.g., both dev and eval sets) can be specified (required).
    --bpe_train_text # Text file path of bpe training set.
    --lm_train_text  # Text file path of language model training set.
    --lm_dev_text   # Text file path of language model development set (default="${lm_dev_text}").
    --lm_test_text  # Text file path of language model evaluation set (default="${lm_test_text}").
    --nlsyms_txt    # Non-linguistic symbol list if existing (default="${nlsyms_txt}").
    --cleaner       # Text cleaner (default="${cleaner}").
    --g2p           # g2p method (default="${g2p}").
    --lang          # The language type of corpus (default=${lang}).
    --local_score_opts       # The options given to local/score.sh (default="{local_score_opts}").
    --enh_asr_speech_fold_length # fold_length for speech data during ASR training (default="${enh_asr_speech_fold_length}").
    --enh_asr_text_fold_length   # fold_length for text data during ASR training (default="${enh_asr_text_fold_length}").
    --lm_fold_length         # fold_length for LM training (default="${lm_fold_length}").
EOF
)

log "$0 $*"
# Save command line args for logging (they will be lost after utils/parse_options.sh)
run_args=$(scripts/utils/print_args.sh $0 "$@")
. utils/parse_options.sh

if [ $# -ne 0 ]; then
    log "${help_message}"
    log "Error: No positional arguments are required."
    exit 2
fi

. ./path.sh
. ./cmd.sh


# Check required arguments
[ -z "${train_set}" ] && { log "${help_message}"; log "Error: --train_set is required"; exit 2; };
[ -z "${valid_set}" ] && { log "${help_message}"; log "Error: --valid_set is required"; exit 2; };
[ -z "${test_sets}" ] && { log "${help_message}"; log "Error: --test_sets is required"; exit 2; };

# Check feature type
if [ "${feats_type}" = raw ]; then
    data_feats=${dumpdir}/raw
elif [ "${feats_type}" = fbank_pitch ]; then
    data_feats=${dumpdir}/fbank_pitch
elif [ "${feats_type}" = fbank ]; then
    data_feats=${dumpdir}/fbank
elif [ "${feats_type}" == extracted ]; then
    data_feats=${dumpdir}/extracted
else
    log "${help_message}"
    log "Error: not supported: --feats_type ${feats_type}"
    exit 2
fi

# Extra files for enhancement process
utt_extra_files="utt2category utt2lang"
for n in $(seq "${spk_num}"); do
    utt_extra_files+=" text_spk${n}"
done

# Preprocessor related
text_names=""
for n in $(seq ${spk_num}); do
    text_names+="text_spk${n} "
done

# Use the same text as ASR for bpe training if not specified.
[ -z "${bpe_train_text}" ] && bpe_train_text="${data_feats}/${train_set}/text"
# Use the same text as ASR for lm training if not specified.
[ -z "${lm_train_text}" ] && lm_train_text="${data_feats}/${train_set}/text"
# Use the same text as ASR for lm training if not specified.
[ -z "${lm_dev_text}" ] && lm_dev_text="${data_feats}/${valid_set}/text"
# Use the text of the 1st evaldir if lm_test is not specified
[ -z "${lm_test_text}" ] && lm_test_text="${data_feats}/${test_sets%% *}/text"

# Check tokenization type
if [ "${lang}" != noinfo ]; then
    token_listdir=data/${lang}_token_list
else
    token_listdir=data/token_list
fi
bpedir="${token_listdir}/bpe_${bpemode}${nbpe}"
bpeprefix="${bpedir}"/bpe
bpemodel="${bpeprefix}".model
bpetoken_list="${bpedir}"/tokens.txt
chartoken_list="${token_listdir}"/char/tokens.txt
# NOTE: keep for future development.
# shellcheck disable=SC2034
wordtoken_list="${token_listdir}"/word/tokens.txt

if [ "${token_type}" = bpe ]; then
    token_list="${bpetoken_list}"
elif [ "${token_type}" = char ]; then
    token_list="${chartoken_list}"
    bpemodel=none
elif [ "${token_type}" = word ]; then
    token_list="${wordtoken_list}"
    bpemodel=none
else
    log "Error: not supported --token_type '${token_type}'"
    exit 2
fi
if ${use_word_lm}; then
    log "Error: Word LM is not supported yet"
    exit 2

    lm_token_list="${wordtoken_list}"
    lm_token_type=word
else
    lm_token_list="${token_list}"
    lm_token_type="${token_type}"
fi


# Set tag for naming of model directory
if [ -z "${enh_asr_tag}" ]; then
    if [ -n "${enh_asr_config}" ]; then
        enh_asr_tag="$(basename "${enh_asr_config}" .yaml)_${feats_type}"
    else
        enh_asr_tag="train_${feats_type}"
    fi
    if [ "${lang}" != noinfo ]; then
        enh_asr_tag+="_${lang}_${token_type}"
    else
        enh_asr_tag+="_${token_type}"
    fi
    if [ "${token_type}" = bpe ]; then
        enh_asr_tag+="${nbpe}"
    fi
    # Add overwritten arg's info
    if [ -n "${enh_asr_args}" ]; then
        enh_asr_tag+="$(echo "${enh_asr_args}" | sed -e "s/--/\_/g" -e "s/[ |=/]//g")"
    fi
    if [ -n "${speed_perturb_factors}" ]; then
        enh_asr_tag+="_sp"
    fi
fi
if [ -z "${lm_tag}" ]; then
    if [ -n "${lm_config}" ]; then
        lm_tag="$(basename "${lm_config}" .yaml)"
    else
        lm_tag="train"
    fi
    if [ "${lang}" != noinfo ]; then
        lm_tag+="_${lang}_${lm_token_type}"
    else
        lm_tag+="_${lm_token_type}"
    fi
    if [ "${lm_token_type}" = bpe ]; then
        lm_tag+="${nbpe}"
    fi
    # Add overwritten arg's info
    if [ -n "${lm_args}" ]; then
        lm_tag+="$(echo "${lm_args}" | sed -e "s/--/\_/g" -e "s/[ |=/]//g")"
    fi
fi

# The directory used for collect-stats mode
if [ -z "${enh_asr_stats_dir}" ]; then
    if [ "${lang}" != noinfo ]; then
        enh_asr_stats_dir="${expdir}/enh_asr_stats_${feats_type}_${lang}_${token_type}"
    else
        enh_asr_stats_dir="${expdir}/enh_asr_stats_${feats_type}_${token_type}"
    fi
    if [ "${token_type}" = bpe ]; then
        enh_asr_stats_dir+="${nbpe}"
    fi
    if [ -n "${speed_perturb_factors}" ]; then
        enh_asr_stats_dir+="_sp"
    fi
fi
if [ -z "${lm_stats_dir}" ]; then
    if [ "${lang}" != noinfo ]; then
        lm_stats_dir="${expdir}/lm_stats_${lang}_${lm_token_type}"
    else
        lm_stats_dir="${expdir}/lm_stats_${lm_token_type}"
    fi
    if [ "${lm_token_type}" = bpe ]; then
        lm_stats_dir+="${nbpe}"
    fi
fi
# The directory used for training commands
if [ -z "${enh_asr_exp}" ]; then
    enh_asr_exp="${expdir}/enh_asr_${enh_asr_tag}"
fi
if [ -z "${lm_exp}" ]; then
    lm_exp="${expdir}/lm_${lm_tag}"
fi
if [ -z "${ngram_exp}" ]; then
    ngram_exp="${expdir}/ngram_${token_type}"
    if [ "${token_type}" = bpe ]; then
        ngram_exp+="${nbpe}"
    fi
fi


if [ -z "${inference_tag}" ]; then
    if [ -n "${inference_config}" ]; then
        inference_tag="$(basename "${inference_config}" .yaml)"
    else
        inference_tag=inference
    fi
    # Add overwritten arg's info
    if [ -n "${asr_inference_args}" ]; then
        inference_tag+="$(echo "${asr_inference_args}" | sed -e "s/--/\_/g" -e "s/[ |=]//g")"
    fi
    if [ -n "${enh_inference_args}" ]; then
        inference_tag+="$(echo "${enh_inference_args}" | sed -e "s/--/\_/g" -e "s/[ |=]//g")"
    fi
    if "${use_lm}"; then
        inference_tag+="_lm_$(basename "${lm_exp}")_$(echo "${inference_lm}" | sed -e "s/\//_/g" -e "s/\.[^.]*$//g")"
    fi
    if "${use_ngram}"; then
        inference_tag+="_ngram_$(basename "${ngram_exp}")_$(echo "${inference_ngram}" | sed -e "s/\//_/g" -e "s/\.[^.]*$//g")"
    fi
    inference_tag+="_enh_asr_model_$(echo "${inference_enh_asr_model}" | sed -e "s/\//_/g" -e "s/\.[^.]*$//g")"

    if "${use_k2}"; then
      inference_tag+="_use_k2"
    fi
fi

if [ -z "${inference_enh_tag}" ]; then
    if [ -n "${inference_enh_config}" ]; then
        inference_enh_tag="$(basename "${inference_enh_config}" .yaml)"
    else
        inference_enh_tag=enhanced
    fi
fi

# ========================== Main stages start from here. ==========================

if ! "${skip_data_prep}"; then
    if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
        log "Stage 1: Data preparation for data/${train_set}, data/${valid_set}, etc."
        # [Task dependent] Need to create data.sh for new corpus
        local/data.sh ${local_data_opts}
    fi

    if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
        if [ -n "${speed_perturb_factors}" ]; then
           log "Stage 2: Speed perturbation: data/${train_set} -> data/${train_set}_sp"

            _scp_list="wav.scp "
            if ${use_speech_ref}; then
                for i in $(seq ${spk_num}); do
                    _scp_list+="spk${i}.scp "
                done
            fi

           for factor in ${speed_perturb_factors}; do
               if python3 -c "assert ${factor} != 1.0" 2>/dev/null; then
                   scripts/utils/perturb_enh_data_dir_speed.sh --utt_extra_files "${utt_extra_files}" "${factor}" "data/${train_set}" "data/${train_set}_sp${factor}" "${_scp_list}"
                   _dirs+="data/${train_set}_sp${factor} "
               else
                   # If speed factor is 1, same as the original
                   _dirs+="data/${train_set} "
               fi
           done
           utils/combine_data.sh --extra-files "${_scp_list}" "data/${train_set}_sp" ${_dirs}
           for extra_file in ${utt_extra_files}; do
               python pyscripts/utils/remove_duplicate_keys.py data/"${train_set}_sp"/${extra_file} > data/"${train_set}_sp"/${extra_file}.tmp
               mv data/"${train_set}_sp"/${extra_file}.tmp data/"${train_set}_sp"/${extra_file}
            done
        else
           log "Skip stage 2: Speed perturbation"
        fi
    fi

    if [ -n "${speed_perturb_factors}" ]; then
        train_set="${train_set}_sp"
    fi

    if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
        if [ "${feats_type}" = raw ]; then
            log "Stage 3: Format wav.scp: data/ -> ${data_feats}"

            # ====== Recreating "wav.scp" ======
            # Kaldi-wav.scp, which can describe the file path with unix-pipe, like "cat /some/path |",
            # shouldn't be used in training process.
            # "format_wav_scp.sh" dumps such pipe-style-wav to real audio file
            # and it can also change the audio-format and sampling rate.
            # If nothing is need, then format_wav_scp.sh does nothing:
            # i.e. the input file format and rate is same as the output.

            for dset in "${train_set}" "${valid_set}" ${test_sets}; do
                if [ "${dset}" = "${train_set}" ] || [ "${dset}" = "${valid_set}" ]; then
                    _suf="/org"
                else
                    _suf=""
                fi
                utils/copy_data_dir.sh --validate_opts --non-print data/"${dset}" "${data_feats}${_suf}/${dset}"

                # expand the utt_extra_files for multi-references
                expand_utt_extra_files=""
                for extra_file in ${utt_extra_files}; do
                    # with regex to suuport multi-references
                    for single_file in "data/${dset}/${extra_file}"*; do
                        if [ ! -f "${single_file}" ]; then
                            continue
                        fi
                        cp ${single_file} "${data_feats}${_suf}/${dset}"
                        expand_utt_extra_files="${expand_utt_extra_files} $(basename ${single_file})"
                    done
                done
                echo "${expand_utt_extra_files}"

                rm -f ${data_feats}${_suf}/${dset}/{segments,wav.scp,reco2file_and_channel,reco2dur}
                _opts=
                if [ -e data/"${dset}"/segments ]; then
                    # "segments" is used for splitting wav files which are written in "wav".scp
                    # into utterances. The file format of segments:
                    #   <segment_id> <record_id> <start_time> <end_time>
                    #   "e.g. call-861225-A-0050-0065 call-861225-A 5.0 6.5"
                    # Where the time is written in seconds.
                    _opts+="--segments data/${dset}/segments "
                fi

                _spk_list=" "
                if ${use_speech_ref}; then
                    for i in $(seq ${spk_num}); do
                        _spk_list+="spk${i} "
                    done
                fi
                if $use_noise_ref && [ -n "${_suf}" ]; then
                    # references for denoising ("noise1 noise2 ... niose${noise_type_num} ")
                    _spk_list+=$(for n in $(seq $noise_type_num); do echo -n "noise$n "; done)
                fi
                if $use_dereverb_ref && [ -n "${_suf}" ]; then
                    # references for dereverberation
                    _spk_list+=$(for n in $(seq $dereverb_ref_num); do echo -n "dereverb$n "; done)
                fi

                for spk in ${_spk_list} "wav" ; do
                    # shellcheck disable=SC2086
                    scripts/audio/format_wav_scp.sh --nj "${nj}" --cmd "${train_cmd}" \
                        --out-filename "${spk}.scp" \
                        --audio-format "${audio_format}" --fs "${fs}" ${_opts} \
                        "data/${dset}/${spk}.scp" "${data_feats}${_suf}/${dset}" \
                        "${data_feats}${_suf}/${dset}/logs/${spk}" "${data_feats}${_suf}/${dset}/data/${spk}"

                done

                echo "${feats_type}" > "${data_feats}${_suf}/${dset}/feats_type"

            done

        else
            log "Error: not supported: --feats_type ${feats_type}"
            exit 2
        fi
    fi


    if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
        log "Stage 4: Remove long/short data: ${data_feats}/org -> ${data_feats}"

        # NOTE(kamo): Not applying to test_sets to keep original data
        for dset in "${train_set}" "${valid_set}"; do

            _spk_list=" "
            _scp_list=" "
            if ${use_speech_ref}; then
                for i in $(seq ${spk_num}); do
                    _spk_list+="spk${i} "
                    _scp_list+="spk${i}.scp "
                done
            fi
            if $use_noise_ref; then
                # references for denoising ("noise1 noise2 ... niose${noise_type_num} ")
                _spk_list+=$(for n in $(seq $noise_type_num); do echo -n "noise$n "; done)
                _scp_list+=$(for n in $(seq $noise_type_num); do echo -n "noise$n.scp "; done)
            fi
            if $use_dereverb_ref; then
                # references for dereverberation
                _spk_list+=$(for n in $(seq $dereverb_ref_num); do echo -n "dereverb$n "; done)
                _scp_list+=$(for n in $(seq $dereverb_ref_num); do echo -n "dereverb$n.scp "; done)
            fi

            # Copy data dir
            utils/copy_data_dir.sh --validate_opts --non-print "${data_feats}/org/${dset}" "${data_feats}/${dset}"
            cp "${data_feats}/org/${dset}/feats_type" "${data_feats}/${dset}/feats_type"

            for utt_extra_file in ${utt_extra_files}; do
                if [ -f "${data_feats}/org/${dset}/${utt_extra_file}" ]; then
                    cp "${data_feats}/org/${dset}/${utt_extra_file}" "${data_feats}/${dset}"
                fi
            done

            # Remove short utterances
            _feats_type="$(<${data_feats}/${dset}/feats_type)"
            if [ "${_feats_type}" = raw ]; then
                _fs=$(python3 -c "import humanfriendly as h;print(h.parse_size('${fs}'))")
                _min_length=$(python3 -c "print(int(${min_wav_duration} * ${_fs}))")
                _max_length=$(python3 -c "print(int(${max_wav_duration} * ${_fs}))")

                # utt2num_samples is created by format_wav_scp.sh
                <"${data_feats}/org/${dset}/utt2num_samples" \
                    awk -v min_length="${_min_length}" -v max_length="${_max_length}" \
                        '{ if ($2 > min_length && $2 < max_length ) print $0; }' \
                        >"${data_feats}/${dset}/utt2num_samples"
                for spk in ${_spk_list} "wav"; do
                    <"${data_feats}/org/${dset}/${spk}.scp" \
                        utils/filter_scp.pl "${data_feats}/${dset}/utt2num_samples"  \
                        >"${data_feats}/${dset}/${spk}.scp"
                done
            else
                # Get frame shift in ms from conf/fbank.conf
                _frame_shift=
                if [ -f conf/fbank.conf ] && [ "$(<conf/fbank.conf grep -c frame-shift)" -gt 0 ]; then
                    # Assume using conf/fbank.conf for feature extraction
                    _frame_shift="$(<conf/fbank.conf grep frame-shift | sed -e 's/[-a-z =]*\([0-9]*\)/\1/g')"
                fi
                if [ -z "${_frame_shift}" ]; then
                    # If not existing, use the default number in Kaldi (=10ms).
                    # If you are using different number, you have to change the following value manually.
                    _frame_shift=10
                fi

                _min_length=$(python3 -c "print(int(${min_wav_duration} / ${_frame_shift} * 1000))")
                _max_length=$(python3 -c "print(int(${max_wav_duration} / ${_frame_shift} * 1000))")

                cp "${data_feats}/org/${dset}/feats_dim" "${data_feats}/${dset}/feats_dim"
                <"${data_feats}/org/${dset}/feats_shape" awk -F, ' { print $1 } ' \
                    | awk -v min_length="${_min_length}" -v max_length="${_max_length}" \
                        '{ if ($2 > min_length && $2 < max_length) print $0; }' \
                        >"${data_feats}/${dset}/feats_shape"
                <"${data_feats}/org/${dset}/feats.scp" \
                    utils/filter_scp.pl "${data_feats}/${dset}/feats_shape"  \
                    >"${data_feats}/${dset}/feats.scp"
            fi

            # Remove empty text
            for n in $(seq "${spk_num}"); do
                <"${data_feats}/org/${dset}/text_spk${n}" \
                    awk ' { if( NF != 1 ) print $0; } ' >"${data_feats}/${dset}/text_spk${n}"
                # filter utt2spk to match the filtered text files
                <"${data_feats}/${dset}/utt2spk" \
                    utils/filter_scp.pl "${data_feats}/${dset}/text_spk${n}" \
                    >"${data_feats}/${dset}/tmp"
                mv "${data_feats}/${dset}/tmp" "${data_feats}/${dset}/utt2spk"
            done
            # fix_data_dir.sh leaves only utts which exist in all files
            utils/fix_data_dir.sh --utt_extra_files "${utt_extra_files}" "${data_feats}/${dset}"
        done

        if [ "$lm_train_text" = "${data_feats}/${train_set}/text" ]; then
            for n in $(seq ${spk_num}); do
                awk -v spk=$n '{$1=$1 "_spk" spk; print $0}' "${data_feats}/${train_set}/text_spk${n}"
            done | awk ' { if( NF != 1 ) print $0; } ' > "${data_feats}/lm_train.txt"
        else
            # in case that text_spk1, text_spk2 files are manully specified
            read -ra train_texts <<<"${lm_train_text}"
            for f in "${train_texts[@]}"; do
                fname="$(basename ${f})"
                if [[ "$fname" =~ text_spk[[:digit:]]+ ]]; then
                    awk -v spk=${fname#text_spk} '{$1=$1 "_spk" spk; print $0}' ${f}
                else
                    cat ${f}
                fi
            done | awk ' { if( NF != 1 ) print $0; } ' > "${data_feats}/lm_train.txt"
        fi
        if [ "$lm_dev_text" = "${data_feats}/${valid_set}/text" ]; then
            for n in $(seq ${spk_num}); do
                awk -v spk=$n '{$1=$1 "_spk" spk; print $0}' "${data_feats}/${valid_set}/text_spk${n}"
            done | awk ' { if( NF != 1 ) print $0; } '  > "${data_feats}/lm_dev.txt"
            lm_dev_text="${data_feats}/lm_dev.txt"
        fi
    fi


    if [ ${stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
        if [ "${token_type}" = bpe ]; then
            log "Stage 5: Generate token_list from ${bpe_train_text} using BPE"

            mkdir -p "${bpedir}"
            if [ "$bpe_train_text" = "${data_feats}/${train_set}/text" ]; then
                for n in $(seq ${spk_num}); do
                    cat "${data_feats}/${train_set}/text_spk${n}"
                done | cut -f 2- -d" "  > "${bpedir}"/train.txt
            else
                # shellcheck disable=SC2002
                cat ${bpe_train_text} | cut -f 2- -d" "  > "${bpedir}"/train.txt
            fi

            if [ -n "${bpe_nlsyms}" ]; then
                _opts_spm="--user_defined_symbols=${bpe_nlsyms}"
            else
                _opts_spm=""
            fi

            spm_train \
                --input="${bpedir}"/train.txt \
                --vocab_size="${nbpe}" \
                --model_type="${bpemode}" \
                --model_prefix="${bpeprefix}" \
                --character_coverage=${bpe_char_cover} \
                --input_sentence_size="${bpe_input_sentence_size}" \
                ${_opts_spm}

            {
            echo "${blank}"
            echo "${oov}"
            # Remove <unk>, <s>, </s> from the vocabulary
            <"${bpeprefix}".vocab awk '{ if( NR != 1 && NR != 2 && NR != 3 ){ print $1; } }'
            echo "${sos_eos}"
            } > "${token_list}"

        elif [ "${token_type}" = char ] || [ "${token_type}" = word ]; then
            log "Stage 5: Generate character level token_list from ${lm_train_text}"

            _opts="--non_linguistic_symbols ${nlsyms_txt}"

            # The first symbol in token_list must be "<blank>" and the last must be also sos/eos:
            # 0 is reserved for CTC-blank for ASR and also used as ignore-index in the other task
            ${python} -m espnet2.bin.tokenize_text  \
                --token_type "${token_type}" \
                --input "${data_feats}/lm_train.txt" --output "${token_list}" ${_opts} \
                --field 2- \
                --cleaner "${cleaner}" \
                --g2p "${g2p}" \
                --write_vocabulary true \
                --add_symbol "${blank}:0" \
                --add_symbol "${oov}:1" \
                --add_symbol "${sos_eos}:-1"

        else
            log "Error: not supported --token_type '${token_type}'"
            exit 2
        fi

        # Create word-list for word-LM training
        if ${use_word_lm} && [ "${token_type}" != word ]; then
            log "Generate word level token_list from ${data_feats}/lm_train.txt"
            ${python} -m espnet2.bin.tokenize_text \
                --token_type word \
                --input "${data_feats}/lm_train.txt" --output "${lm_token_list}" \
                --field 2- \
                --cleaner "${cleaner}" \
                --g2p "${g2p}" \
                --write_vocabulary true \
                --vocabulary_size "${word_vocab_size}" \
                --add_symbol "${blank}:0" \
                --add_symbol "${oov}:1" \
                --add_symbol "${sos_eos}:-1"
        fi

    fi
else
    log "Skip the stages for data preparation"
fi


# ========================== Data preparation is done here. ==========================


if ! "${skip_train}"; then
    if "${use_lm}"; then
        if [ ${stage} -le 6 ] && [ ${stop_stage} -ge 6 ]; then
            log "Stage 6: LM collect stats: train_set=${data_feats}/lm_train.txt, dev_set=${lm_dev_text}"

            _opts=
            if [ -n "${lm_config}" ]; then
                # To generate the config file: e.g.
                #   % python3 -m espnet2.bin.lm_train --print_config --optim adam
                _opts+="--config ${lm_config} "
            fi

            # 1. Split the key file
            _logdir="${lm_stats_dir}/logdir"
            mkdir -p "${_logdir}"
            # Get the minimum number among ${nj} and the number lines of input files
            _nj=$(min "${nj}" "$(<${data_feats}/lm_train.txt wc -l)" "$(<${lm_dev_text} wc -l)")

            key_file="${data_feats}/lm_train.txt"
            split_scps=""
            for n in $(seq ${_nj}); do
                split_scps+=" ${_logdir}/train.${n}.scp"
            done
            # shellcheck disable=SC2086
            utils/split_scp.pl "${key_file}" ${split_scps}

            key_file="${lm_dev_text}"
            split_scps=""
            for n in $(seq ${_nj}); do
                split_scps+=" ${_logdir}/dev.${n}.scp"
            done
            # shellcheck disable=SC2086
            utils/split_scp.pl "${key_file}" ${split_scps}

            # 2. Generate run.sh
            log "Generate '${lm_stats_dir}/run.sh'. You can resume the process from stage 6 using this script"
            mkdir -p "${lm_stats_dir}"; echo "${run_args} --stage 6 \"\$@\"; exit \$?" > "${lm_stats_dir}/run.sh"; chmod +x "${lm_stats_dir}/run.sh"

            # 3. Submit jobs
            log "LM collect-stats started... log: '${_logdir}/stats.*.log'"
            # NOTE: --*_shape_file doesn't require length information if --batch_type=unsorted,
            #       but it's used only for deciding the sample ids.
            # shellcheck disable=SC2046,SC2086
            ${train_cmd} JOB=1:"${_nj}" "${_logdir}"/stats.JOB.log \
                ${python} -m espnet2.bin.lm_train \
                    --collect_stats true \
                    --use_preprocessor true \
                    --bpemodel "${bpemodel}" \
                    --token_type "${lm_token_type}"\
                    --token_list "${lm_token_list}" \
                    --non_linguistic_symbols "${nlsyms_txt}" \
                    --cleaner "${cleaner}" \
                    --g2p "${g2p}" \
                    --train_data_path_and_name_and_type "${data_feats}/lm_train.txt,text,text" \
                    --valid_data_path_and_name_and_type "${lm_dev_text},text,text" \
                    --train_shape_file "${_logdir}/train.JOB.scp" \
                    --valid_shape_file "${_logdir}/dev.JOB.scp" \
                    --output_dir "${_logdir}/stats.JOB" \
                    ${_opts} ${lm_args} || { cat $(grep -l -i error "${_logdir}"/stats.*.log) ; exit 1; }

            # 4. Aggregate shape files
            _opts=
            for i in $(seq "${_nj}"); do
                _opts+="--input_dir ${_logdir}/stats.${i} "
            done
            # shellcheck disable=SC2086
            ${python} -m espnet2.bin.aggregate_stats_dirs ${_opts} --output_dir "${lm_stats_dir}"

            # Append the num-tokens at the last dimensions. This is used for batch-bins count
            <"${lm_stats_dir}/train/text_shape" \
                awk -v N="$(<${lm_token_list} wc -l)" '{ print $0 "," N }' \
                >"${lm_stats_dir}/train/text_shape.${lm_token_type}"

            <"${lm_stats_dir}/valid/text_shape" \
                awk -v N="$(<${lm_token_list} wc -l)" '{ print $0 "," N }' \
                >"${lm_stats_dir}/valid/text_shape.${lm_token_type}"
        fi


        if [ ${stage} -le 7 ] && [ ${stop_stage} -ge 7 ]; then
            log "Stage 7: LM Training: train_set=${data_feats}/lm_train.txt, dev_set=${lm_dev_text}"

            _opts=
            if [ -n "${lm_config}" ]; then
                # To generate the config file: e.g.
                #   % python3 -m espnet2.bin.lm_train --print_config --optim adam
                _opts+="--config ${lm_config} "
            fi

            if [ "${num_splits_lm}" -gt 1 ]; then
                # If you met a memory error when parsing text files, this option may help you.
                # The corpus is split into subsets and each subset is used for training one by one in order,
                # so the memory footprint can be limited to the memory required for each dataset.

                _split_dir="${lm_stats_dir}/splits${num_splits_lm}"
                if [ ! -f "${_split_dir}/.done" ]; then
                    rm -f "${_split_dir}/.done"
                    ${python} -m espnet2.bin.split_scps \
                      --scps "${data_feats}/lm_train.txt" "${lm_stats_dir}/train/text_shape.${lm_token_type}" \
                      --num_splits "${num_splits_lm}" \
                      --output_dir "${_split_dir}"
                    touch "${_split_dir}/.done"
                else
                    log "${_split_dir}/.done exists. Spliting is skipped"
                fi

                _opts+="--train_data_path_and_name_and_type ${_split_dir}/lm_train.txt,text,text "
                _opts+="--train_shape_file ${_split_dir}/text_shape.${lm_token_type} "
                _opts+="--multiple_iterator true "

            else
                _opts+="--train_data_path_and_name_and_type ${data_feats}/lm_train.txt,text,text "
                _opts+="--train_shape_file ${lm_stats_dir}/train/text_shape.${lm_token_type} "
            fi

            # NOTE(kamo): --fold_length is used only if --batch_type=folded and it's ignored in the other case

            log "Generate '${lm_exp}/run.sh'. You can resume the process from stage 7 using this script"
            mkdir -p "${lm_exp}"; echo "${run_args} --stage 7 \"\$@\"; exit \$?" > "${lm_exp}/run.sh"; chmod +x "${lm_exp}/run.sh"

            log "LM training started... log: '${lm_exp}/train.log'"
            if echo "${cuda_cmd}" | grep -e queue.pl -e queue-freegpu.pl &> /dev/null; then
                # SGE can't include "/" in a job name
                jobname="$(basename ${lm_exp})"
            else
                jobname="${lm_exp}/train.log"
            fi

            # shellcheck disable=SC2086
            ${python} -m espnet2.bin.launch \
                --cmd "${cuda_cmd} --name ${jobname}" \
                --log "${lm_exp}"/train.log \
                --ngpu "${ngpu}" \
                --num_nodes "${num_nodes}" \
                --init_file_prefix "${lm_exp}"/.dist_init_ \
                --multiprocessing_distributed true -- \
                ${python} -m espnet2.bin.lm_train \
                    --ngpu "${ngpu}" \
                    --use_preprocessor true \
                    --bpemodel "${bpemodel}" \
                    --token_type "${lm_token_type}"\
                    --token_list "${lm_token_list}" \
                    --non_linguistic_symbols "${nlsyms_txt}" \
                    --cleaner "${cleaner}" \
                    --g2p "${g2p}" \
                    --valid_data_path_and_name_and_type "${lm_dev_text},text,text" \
                    --valid_shape_file "${lm_stats_dir}/valid/text_shape.${lm_token_type}" \
                    --fold_length "${lm_fold_length}" \
                    --resume true \
                    --output_dir "${lm_exp}" \
                    ${_opts} ${lm_args}

        fi


        if [ ${stage} -le 8 ] && [ ${stop_stage} -ge 8 ]; then
            log "Stage 8: Calc perplexity: ${lm_test_text}"
            _opts=
            # TODO(kamo): Parallelize?
            log "Perplexity calculation started... log: '${lm_exp}/perplexity_test/lm_calc_perplexity.log'"
            # shellcheck disable=SC2086
            ${cuda_cmd} --gpu "${ngpu}" "${lm_exp}"/perplexity_test/lm_calc_perplexity.log \
                ${python} -m espnet2.bin.lm_calc_perplexity \
                    --ngpu "${ngpu}" \
                    --data_path_and_name_and_type "${lm_test_text},text,text" \
                    --train_config "${lm_exp}"/config.yaml \
                    --model_file "${lm_exp}/${inference_lm}" \
                    --output_dir "${lm_exp}/perplexity_test" \
                    ${_opts}
            log "PPL: ${lm_test_text}: $(cat ${lm_exp}/perplexity_test/ppl)"

        fi

    else
        log "Stage 6-8: Skip lm-related stages: use_lm=${use_lm}"
    fi


    if "${use_ngram}"; then
        mkdir -p ${ngram_exp}
    fi
    if [ ${stage} -le 9 ] && [ ${stop_stage} -ge 9 ]; then
        if "${use_ngram}"; then
            log "Stage 9: Ngram Training: train_set=${data_feats}/lm_train.txt"
            # The n-gram model scores the tokens of the ASR model, so it is trained on them
            ${python} -m espnet2.bin.tokenize_text \
                --token_type "${token_type}" \
                --bpemodel "${bpemodel}" \
                --non_linguistic_symbols "${nlsyms_txt}" \
                --cleaner "${cleaner}" \
                --g2p "${g2p}" \
                --field 2- \
                --input "${data_feats}/lm_train.txt" --output - \
                | lmplz -S "20%" --discount_fallback -o ${ngram_num} - >${ngram_exp}/${ngram_num}gram.arpa
            build_binary -s ${ngram_exp}/${ngram_num}gram.arpa ${ngram_exp}/${ngram_num}gram.bin
        else
            log "Stage 9: Skip ngram stages: use_ngram=${use_ngram}"
        fi
    fi


    if [ ${stage} -le 10 ] && [ ${stop_stage} -ge 10 ]; then
        _enh_asr_train_dir="${data_feats}/${train_set}"
        _enh_asr_valid_dir="${data_feats}/${valid_set}"
        log "Stage 10: ASR collect stats: train_set=${_enh_asr_train_dir}, valid_set=${_enh_asr_valid_dir}"

        _opts=
        if [ -n "${enh_asr_config}" ]; then
            # To generate the config file: e.g.
            #   % python3 -m espnet2.bin.enh_s2t_train --print_config --optim adam
            _opts+="--config ${enh_asr_config} "
        fi

        _feats_type="$(<${_enh_asr_train_dir}/feats_type)"
        if [ "${_feats_type}" = raw ]; then
            _scp=wav.scp
            if [[ "${audio_format}" == *ark* ]]; then
                _type=kaldi_ark
            elif [[ "${audio_format}" == omniio ]]; then
                _type=omniio
            else
                # "sound" supports "wav", "flac", etc.
                _type=sound
            fi
            _opts+="--frontend_conf fs=${fs} "
        else
            _scp=feats.scp
            _type=kaldi_ark
            _input_size="$(<${_enh_asr_train_dir}/feats_dim)"
            _opts+="--input_size=${_input_size} "
        fi

        # 1. Split the key file
        _logdir="${enh_asr_stats_dir}/logdir"
        mkdir -p "${_logdir}"

        # Get the minimum number among ${nj} and the number lines of input files
        _nj=$(min "${nj}" "$(<${_enh_asr_train_dir}/${_scp} wc -l)" "$(<${_enh_asr_valid_dir}/${_scp} wc -l)")

        key_file="${_enh_asr_train_dir}/${_scp}"
        split_scps=""
        for n in $(seq "${_nj}"); do
            split_scps+=" ${_logdir}/train.${n}.scp"
        done
        # shellcheck disable=SC2086
        scripts/utils/split_by_length.sh --split_by_length "${split_by_length}" --python "${python}" \
            "${key_file}" "$(dirname "${key_file}")/utt2num_samples" ${split_scps}

        key_file="${_enh_asr_valid_dir}/${_scp}"
        split_scps=""
        for n in $(seq "${_nj}"); do
            split_scps+=" ${_logdir}/valid.${n}.scp"
        done
        # shellcheck disable=SC2086
        scripts/utils/split_by_length.sh --split_by_length "${split_by_length}" --python "${python}" \
            "${key_file}" "$(dirname "${key_file}")/utt2num_samples" ${split_scps}

        # 2. Generate run.sh
        log "Generate '${enh_asr_stats_dir}/run.sh'. You can resume the process from stage 10 using this script"
        mkdir -p "${enh_asr_stats_dir}"; echo "${run_args} --stage 10 \"\$@\"; exit \$?" > "${enh_asr_stats_dir}/run.sh"; chmod +x "${enh_asr_stats_dir}/run.sh"

        # 3. Submit jobs
        log "ASR collect-stats started... log: '${_logdir}/stats.*.log'"

        # NOTE: --*_shape_file doesn't require length information if --batch_type=unsorted,
        #       but it's used only for deciding the sample ids.

        # prepare train and valid data parameters
        _train_data_param="--train_data_path_and_name_and_type ${_enh_asr_train_dir}/${_scp},speech,${_type} "
        _valid_data_param="--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/${_scp},speech,${_type} "
        for n in $(seq "${spk_num}"); do
            if ${use_speech_ref}; then
                _train_data_param+="--train_data_path_and_name_and_type ${_enh_asr_train_dir}/spk${n}.scp,speech_ref${n},${_type} "
                _valid_data_param+="--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/spk${n}.scp,speech_ref${n},${_type} "
            fi
            _train_data_param+="--train_data_path_and_name_and_type ${_enh_asr_train_dir}/text_spk${n},text_spk${n},text "
            _valid_data_param+="--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/text_spk${n},text_spk${n},text "
        done

        if $use_dereverb_ref; then
            # references for dereverberation
            _train_data_param+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                "--train_data_path_and_name_and_type ${_enh_asr_train_dir}/dereverb${n}.scp,dereverb_ref${n},${_type} "; done)
            _valid_data_param+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                "--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/dereverb${n}.scp,dereverb_ref${n},${_type} "; done)
        fi

        if $use_noise_ref; then
            # references for denoising
            _train_data_param+=$(for n in $(seq $noise_type_num); do echo -n \
                "--train_data_path_and_name_and_type ${_enh_asr_train_dir}/noise${n}.scp,noise_ref${n},${_type} "; done)
            _valid_data_param+=$(for n in $(seq $noise_type_num); do echo -n \
                "--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/noise${n}.scp,noise_ref${n},${_type} "; done)
        fi

        # shellcheck disable=SC2086
        ${train_cmd} JOB=1:"${_nj}" "${_logdir}"/stats.JOB.log \
            ${python} -m espnet2.bin.enh_s2t_train \
                --collect_stats true \
                --use_preprocessor true \
                --text_name ${text_names} \
                --bpemodel "${bpemodel}" \
                --token_type "${token_type}" \
                --token_list "${token_list}" \
                --non_linguistic_symbols "${nlsyms_txt}" \
                --cleaner "${cleaner}" \
                --g2p "${g2p}" \
                ${_train_data_param} \
                ${_valid_data_param} \
                --train_shape_file "${_logdir}/train.JOB.scp" \
                --valid_shape_file "${_logdir}/valid.JOB.scp" \
                --output_dir "${_logdir}/stats.JOB" \
                ${_opts} ${enh_asr_args} || { cat "${_logdir}"/stats.1.log; exit 1; }

        # 4. Aggregate shape files
        _opts=
        for i in $(seq "${_nj}"); do
            _opts+="--input_dir ${_logdir}/stats.${i} "
        done
        if [ "${feats_normalize}" != global_mvn ]; then
            # Skip summerizaing stats if not using global MVN
            _opts+="--skip_sum_stats"
        fi
        # shellcheck disable=SC2086
        ${python} -m espnet2.bin.aggregate_stats_dirs ${_opts} --output_dir "${enh_asr_stats_dir}"

        # Append the num-tokens at the last dimensions. This is used for batch-bins count
        for i in $(seq "${spk_num}"); do
            <"${enh_asr_stats_dir}/train/text_spk${i}_shape" \
                awk -v N="$(<${token_list} wc -l)" '{ print $0 "," N }' \
                >"${enh_asr_stats_dir}/train/text_spk${i}_shape.${token_type}"

            <"${enh_asr_stats_dir}/valid/text_spk${i}_shape" \
                awk -v N="$(<${token_list} wc -l)" '{ print $0 "," N }' \
                >"${enh_asr_stats_dir}/valid/text_spk${i}_shape.${token_type}"
        done
    fi


    if [ ${stage} -le 11 ] && [ ${stop_stage} -ge 11 ]; then
        _enh_asr_train_dir="${data_feats}/${train_set}"
        _enh_asr_valid_dir="${data_feats}/${valid_set}"
        log "Stage 11: ASR Training: train_set=${_enh_asr_train_dir}, valid_set=${_enh_asr_valid_dir}"

        _opts=
        if [ -n "${enh_asr_config}" ]; then
            # To generate the config file: e.g.
            #   % python3 -m espnet2.bin.enh_s2t_train --print_config --optim adam
            _opts+="--config ${enh_asr_config} "
        fi

        _feats_type="$(<${_enh_asr_train_dir}/feats_type)"
        if [ "${_feats_type}" = raw ]; then
            _scp=wav.scp
            # "sound" supports "wav", "flac", etc.
            if [[ "${audio_format}" == *ark* ]]; then
                _type=kaldi_ark
            elif [[ "${audio_format}" == omniio ]]; then
                _type=omniio
            else
                _type=sound
            fi
            _fold_length="$((enh_asr_speech_fold_length * 100))"
            _opts+="--frontend_conf fs=${fs} "
        else
            _scp=feats.scp
            _type=kaldi_ark
            _fold_length="${enh_asr_speech_fold_length}"
            _input_size="$(<${_enh_asr_train_dir}/feats_dim)"
            _opts+="--input_size=${_input_size} "

        fi
        if [ "${feats_normalize}" = global_mvn ]; then
            # Default normalization is utterance_mvn and changes to global_mvn
            _opts+="--normalize=global_mvn --normalize_conf stats_file=${enh_asr_stats_dir}/train/feats_stats.npz "
        fi

        if [ "${num_splits_asr}" -gt 1 ]; then
            # If you met a memory error when parsing text files, this option may help you.
            # The corpus is split into subsets and each subset is used for training one by one in order,
            # so the memory footprint can be limited to the memory required for each dataset.

            _split_dir="${enh_asr_stats_dir}/splits${num_splits_asr}"
            if [ ! -f "${_split_dir}/.done" ]; then
                rm -f "${_split_dir}/.done"
                _scp_list="${_enh_asr_train_dir}/${_scp} "
                if ${use_speech_ref}; then
                    for i in $(seq ${spk_num}); do
                        _scp_list+=" ${_enh_asr_train_dir}/spk${i}.scp"
                        _scp_list+=" ${_enh_asr_train_dir}/text_spk${i}"
                    done
                fi
                if $use_dereverb_ref; then
                    # references for dereverberation
                    _scp_list+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                        " ${_enh_asr_train_dir}/dereverb${n}.scp"; done)
                fi
                if $use_noise_ref; then
                    # references for denoising
                    _scp_list+=$(for n in $(seq $noise_type_num); do echo -n \
                        " ${_enh_asr_train_dir}/noise${n}.scp"; done)
                fi

                _scp_list+=" ${enh_asr_stats_dir}/train/speech_shape"
                for i in $(seq ${spk_num}); do
                    if ${use_speech_ref}; then
                        _scp_list+=" ${enh_asr_stats_dir}/train/speech_ref${i}_shape"
                    fi
                    _scp_list+=" ${enh_asr_stats_dir}/train/text_spk${i}_shape.${token_type}"
                done
                if $use_dereverb_ref; then
                    # references for dereverberation
                    _scp_list+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                        " ${enh_asr_stats_dir}/train/dereverb_ref${n}_shape"; done)
                fi
                if $use_noise_ref; then
                    # references for denoising
                    _scp_list+=$(for n in $(seq $noise_type_num); do echo -n \
                        " ${enh_asr_stats_dir}/train/noise_ref${n}_shape"; done)
                fi


                ${python} -m espnet2.bin.split_scps \
                  --scps "${_scp_list}" \
                  --num_splits "${num_splits_asr}" \
                  --output_dir "${_split_dir}"
                touch "${_split_dir}/.done"
            else
                log "${_split_dir}/.done exists. Spliting is skipped"
            fi

            _train_param+="--train_data_path_and_name_and_type ${_split_dir}/${_scp},speech,${_type} "
            _train_param+="--train_shape_file ${_split_dir}/speech_shape "
            for i in $(seq ${spk_num}); do
                if ${use_speech_ref}; then
                    _opts+="--train_data_path_and_name_and_type ${_split_dir}/spk${i}.scp,speech_ref${i},${_type} "
                    _opts+="--train_shape_file ${_split_dir}/speech_ref${i}_shape "
                fi
                _opts+="--train_data_path_and_name_and_type ${_split_dir}/text_spk${i},text_spk${i},text "
                _opts+="--train_shape_file ${_split_dir}/text_spk${i}_shape.${token_type} "
            done
            if $use_dereverb_ref; then
                # references for dereverberation
                _opts+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                    "--train_data_path_and_name_and_type ${_split_dir}/dereverb${n}.scp,dereverb_ref${n},${_type} "; done)
                _opts+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                    "--train_shape_file ${_split_dir}/dereverb_ref${n}_shape "; done)
            fi

            if $use_noise_ref; then
                # references for denoising
                _opts+=$(for n in $(seq $noise_type_num); do echo -n \
                    "--train_data_path_and_name_and_type ${_split_dir}/noise${n}.scp,noise_ref${n},${_type} "; done)
                _opts+=$(for n in $(seq $noise_type_num); do echo -n \
                    "--train_shape_file ${_split_dir}/noise_ref${n}_shape "; done)
            fi
            _opts+="--multiple_iterator true "

        else
            _opts+="--train_data_path_and_name_and_type ${_enh_asr_train_dir}/${_scp},speech,${_type} "
            _opts+="--train_shape_file ${enh_asr_stats_dir}/train/speech_shape "
            for i in $(seq ${spk_num}); do
                if ${use_speech_ref}; then
                    _opts+="--train_data_path_and_name_and_type ${_enh_asr_train_dir}/spk${i}.scp,speech_ref${i},${_type} "
                    _opts+="--train_shape_file ${enh_asr_stats_dir}/train/speech_ref${i}_shape "
                fi
                _opts+="--train_data_path_and_name_and_type ${_enh_asr_train_dir}/text_spk${i},text_spk${i},text "
                _opts+="--train_shape_file ${enh_asr_stats_dir}/train/text_spk${i}_shape.${token_type} "
            done

            if $use_dereverb_ref; then
                # references for dereverberation
                _opts+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                    "--train_data_path_and_name_and_type ${_enh_asr_train_dir}/dereverb${n}.scp,dereverb_ref${n},${_type} "; done)
                _opts+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                    "--train_shape_file ${enh_asr_stats_dir}/train/dereverb_ref${n}_shape "; done)
            fi

            if $use_noise_ref; then
                # references for denoising
                _opts+=$(for n in $(seq $noise_type_num); do echo -n \
                    "--train_data_path_and_name_and_type ${_enh_asr_train_dir}/noise${n}.scp,noise_ref${n},${_type} "; done)
                _opts+=$(for n in $(seq $noise_type_num); do echo -n \
                    "--train_shape_file ${enh_asr_stats_dir}/train/noise_ref${n}_shape "; done)
            fi
        fi
        _opts+="--fold_length ${_fold_length} "
        if ${use_speech_ref}; then
            for i in $(seq ${spk_num}); do
                _opts+="--fold_length ${_fold_length} "
                _opts+="--fold_length ${enh_asr_text_fold_length} "
            done
        fi
        if $use_dereverb_ref; then
            _opts+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                "--fold_length ${_fold_length} "; done)
        fi
        if $use_noise_ref; then
            _opts+=$(for n in $(seq $noise_type_num); do echo -n \
                "--fold_length ${_fold_length} "; done)
        fi

        # Prepare _opts for the valid set
        _opts+="--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/${_scp},speech,${_type} "
        _opts+="--valid_shape_file ${enh_asr_stats_dir}/valid/speech_shape "
        for i in $(seq ${spk_num}); do
            if ${use_speech_ref}; then
                _opts+="--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/spk${i}.scp,speech_ref${i},${_type} "
                _opts+="--valid_shape_file ${enh_asr_stats_dir}/valid/speech_ref${i}_shape "
            fi
            _opts+="--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/text_spk${i},text_spk${i},text "
            _opts+="--valid_shape_file ${enh_asr_stats_dir}/valid/text_spk${i}_shape.${token_type} "
        done
        if $use_dereverb_ref; then
            # references for dereverberation
            _opts+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                "--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/dereverb${n}.scp,dereverb_ref${n},${_type} "; done)
            _opts+=$(for n in $(seq $dereverb_ref_num); do echo -n \
                "--valid_shape_file ${enh_asr_stats_dir}/valid/dereverb_ref${n}_shape "; done)
        fi
        if $use_noise_ref; then
            # references for denoising
            _opts+=$(for n in $(seq $noise_type_num); do echo -n \
                "--valid_data_path_and_name_and_type ${_enh_asr_valid_dir}/noise${n}.scp,noise_ref${n},${_type} "; done)
            _opts+=$(for n in $(seq $noise_type_num); do echo -n \
                "--valid_shape_file ${enh_asr_stats_dir}/valid/noise_ref${n}_shape "; done)
        fi

        log "Generate '${enh_asr_exp}/run.sh'. You can resume the process from stage 11 using this script"
        mkdir -p "${enh_asr_exp}"; echo "${run_args} --stage 11 \"\$@\"; exit \$?" > "${enh_asr_exp}/run.sh"; chmod +x "${enh_asr_exp}/run.sh"

        # NOTE(kamo): --fold_length is used only if --batch_type=folded and it's ignored in the other case
        log "ASR training started... log: '${enh_asr_exp}/train.log'"
        if echo "${cuda_cmd}" | grep -e queue.pl -e queue-freegpu.pl &> /dev/null; then
            # SGE can't include "/" in a job name
            jobname="$(basename ${enh_asr_exp})"
        else
            jobname="${enh_asr_exp}/train.log"
        fi

        # shellcheck disable=SC2086
        ${python} -m espnet2.bin.launch \
            --cmd "${cuda_cmd} --name ${jobname}" \
            --log "${enh_asr_exp}"/train.log \
            --ngpu "${ngpu}" \
            --num_nodes "${num_nodes}" \
            --init_file_prefix "${enh_asr_exp}"/.dist_init_ \
            --multiprocessing_distributed true -- \
            ${python} -m espnet2.bin.enh_s2t_train \
                --use_preprocessor true \
                --text_name ${text_names} \
                --bpemodel "${bpemodel}" \
                --token_type "${token_type}" \
                --token_list "${token_list}" \
                --non_linguistic_symbols "${nlsyms_txt}" \
                --cleaner "${cleaner}" \
                --g2p "${g2p}" \
                --resume true \
                ${pretrained_model:+--init_param $pretrained_model} \
                --ignore_init_mismatch ${ignore_init_mismatch} \
                --output_dir "${enh_asr_exp}" \
                ${_opts} ${enh_asr_args}

    fi
else
    log "Skip the training stages"
fi


if [ -n "${download_model}" ]; then
    log "Use ${download_model} for decoding and evaluation"
    enh_asr_exp="${expdir}/${download_model}"
    mkdir -p "${enh_asr_exp}"

    # If the model already exists, you can skip downloading
    espnet_model_zoo_download --unpack true "${download_model}" > "${enh_asr_exp}/config.txt"

    # Get the path of each file
    _enh_asr_model_file=$(<"${enh_asr_exp}/config.txt" sed -e "s/.*'enh_s2t_model_file': '\([^']*\)'.*$/\1/")
    _enh_asr_train_config=$(<"${enh_asr_exp}/config.txt" sed -e "s/.*'enh_s2t_train_config': '\([^']*\)'.*$/\1/")

    # Create symbolic links
    ln -sf "${_enh_asr_model_file}" "${enh_asr_exp}"
    ln -sf "${_enh_asr_train_config}" "${enh_asr_exp}/config.yaml"
    inference_enh_asr_model=$(basename "${_enh_asr_model_file}")

    if [ "$(<${enh_asr_exp}/config.txt grep -c lm_file)" -gt 0 ]; then
        _lm_file=$(<"${enh_asr_exp}/config.txt" sed -e "s/.*'lm_file': '\([^']*\)'.*$/\1/")
        _lm_train_config=$(<"${enh_asr_exp}/config.txt" sed -e "s/.*'lm_train_config': '\([^']*\)'.*$/\1/")

        lm_exp="${expdir}/${download_model}/lm"
        mkdir -p "${lm_exp}"

        ln -sf "${_lm_file}" "${lm_exp}"
        ln -sf "${_lm_train_config}" "${lm_exp}/config.yaml"
        inference_lm=$(basename "${_lm_file}")
    fi

fi


if ! "${skip_eval}"; then
    if [ ${stage} -le 12 ] && [ ${stop_stage} -ge 12 ]; then
        log "Stage 12: Decoding: training_dir=${enh_asr_exp}"

        if ${gpu_inference}; then
            _cmd="${cuda_cmd}"
            _ngpu=1
        else
            _cmd="${decode_cmd}"
            _ngpu=0
        fi

        _opts=
        if [ -n "${inference_config}" ]; then
            _opts+="--config ${inference_config} "
        fi
        if "${use_lm}"; then
            if "${use_word_lm}"; then
                _opts+="--word_lm_train_config ${lm_exp}/config.yaml "
                _opts+="--word_lm_file ${lm_exp}/${inference_lm} "
            else
                _opts+="--lm_train_config ${lm_exp}/config.yaml "
                _opts+="--lm_file ${lm_exp}/${inference_lm} "
            fi
        fi
        if "${use_ngram}"; then
             _opts+="--ngram_file ${ngram_exp}/${inference_ngram}"
        fi

        # 2. Generate run.sh
        log "Generate '${enh_asr_exp}/${inference_tag}/run.sh'. You can resume the process from stage 12 using this script"
        mkdir -p "${enh_asr_exp}/${inference_tag}"; echo "${run_args} --stage 12 \"\$@\"; exit \$?" > "${enh_asr_exp}/${inference_tag}/run.sh"; chmod +x "${enh_asr_exp}/${inference_tag}/run.sh"

        for dset in ${test_sets}; do
            _data="${data_feats}/${dset}"
            _dir="${enh_asr_exp}/${inference_tag}/${dset}"
            _logdir="${_dir}/logdir"
            mkdir -p "${_logdir}"

            _feats_type="$(<${_data}/feats_type)"
            if [ "${_feats_type}" = raw ]; then
                _scp=wav.scp
                if [[ "${audio_format}" == *ark* ]]; then
                    _type=kaldi_ark
                elif [[ "${audio_format}" == omniio ]]; then
                    _type=omniio
                else
                    _type=sound
                fi
            else
                _scp=feats.scp
                _type=kaldi_ark
            fi

            # 1. Split the key file
            key_file=${_data}/${_scp}
            split_scps=""
            _nj=$(min "${inference_nj}" "$(<${key_file} wc -l)")
            asr_inference_tool="espnet2.bin.asr_inference"

            for n in $(seq "${_nj}"); do
                split_scps+=" ${_logdir}/keys.${n}.scp"
            done
            # shellcheck disable=SC2086
            scripts/utils/split_by_length.sh --split_by_length "${split_by_length}" --python "${python}" \
                "${key_file}" "$(dirname "${key_file}")/utt2num_samples" ${split_scps}

            # 2. Submit decoding jobs
            log "Decoding started... log: '${_logdir}/asr_inference.*.log'"
            # shellcheck disable=SC2086
            ${_cmd} --gpu "${_ngpu}" JOB=1:"${_nj}" "${_logdir}"/asr_inference.JOB.log \
                ${python} -m ${asr_inference_tool} \
                    --enh_s2t_task true \
                    --batch_size ${batch_size} \
                    --ngpu "${_ngpu}" \
                    --data_path_and_name_and_type "${_data}/${_scp},speech,${_type}" \
                    --key_file "${_logdir}"/keys.JOB.scp \
                    --asr_train_config "${enh_asr_exp}"/config.yaml \
                    --asr_model_file "${enh_asr_exp}"/"${inference_enh_asr_model}" \
                    --output_dir "${_logdir}"/output.JOB \
                    ${_opts} ${asr_inference_args}

            # 3. Concatenates the output files from each jobs
            for spk in $(seq "${spk_num}"); do
                for f in token token_int score text; do
                    for i in $(seq "${_nj}"); do
                        cat "${_logdir}/output.${i}/1best_recog/${f}_spk${spk}"
                    done | LC_ALL=C sort -k1 >"${_dir}/${f}_spk${spk}"
                done
            done

        done
    fi


    if [ ${stage} -le 13 ] && [ ${stop_stage} -ge 13 ]; then
        log "Stage 13: Enhance Speech: training_dir=${enh_asr_exp}"

        if ${gpu_inference}; then
            _cmd="${cuda_cmd}"
            _ngpu=1
        else
            _cmd="${decode_cmd}"
            _ngpu=0
        fi

        _opts=

        # 2. Generate run.sh
        log "Generate '${enh_asr_exp}/run_enhance.sh'. You can resume the process from stage 13 using this script"
        mkdir -p "${enh_asr_exp}"; echo "${run_args} --stage 13 \"\$@\"; exit \$?" > "${enh_asr_exp}/run_enhance.sh"; chmod +x "${enh_asr_exp}/run_enhance.sh"

        for dset in ${test_sets}; do
            _data="${data_feats}/${dset}"
            _dir="${enh_asr_exp}/${inference_enh_tag}_${dset}"
            _logdir="${_dir}/logdir"
            mkdir -p "${_logdir}"

            _scp=wav.scp
            if [[ "${audio_format}" == *ark* ]]; then
                _type=kaldi_ark
            elif [[ "${audio_format}" == omniio ]]; then
                _type=omniio
            else
                _type=sound
            fi

            # 1. Split the key file
            key_file=${_data}/${_scp}
            split_scps=""
            _nj=$(min "${inference_nj}" "$(<${key_file} wc -l)")
            for n in $(seq "${_nj}"); do
                split_scps+=" ${_logdir}/keys.${n}.scp"
            done
            # shellcheck disable=SC2086
            scripts/utils/split_by_length.sh --split_by_length "${split_by_length}" --python "${python}" \
                "${key_file}" "$(dirname "${key_file}")/utt2num_samples" ${split_scps}

            # 2. Submit inference jobs
            log "Enhancement started... log: '${_logdir}/enh_inference.*.log'"
            # shellcheck disable=SC2046,SC2086
            ${_cmd} --gpu "${_ngpu}" JOB=1:"${_nj}" "${_logdir}"/enh_inference.JOB.log \
                ${python} -m espnet2.bin.enh_inference \
                    --enh_s2t_task true \
                    --ngpu "${_ngpu}" \
                    --fs "${fs}" \
                    --data_path_and_name_and_type "${_data}/${_scp},speech_mix,${_type}" \
                    --key_file "${_logdir}"/keys.JOB.scp \
                    --train_config "${enh_asr_exp}"/config.yaml \
                    ${inference_enh_config:+--inference_config "$inference_enh_config"} \
                    --model_file "${enh_asr_exp}"/"${inference_enh_asr_model}" \
                    --output_dir "${_logdir}"/output.JOB \
                    ${_opts} ${enh_inference_args} || { cat $(grep -l -i error "${_logdir}"/enh_inference.*.log) ; exit 1; }

            # 3. Concatenates the output files from each jobs
            _spk_list=" "
            for i in $(seq ${spk_num}); do
                _spk_list+="spk${i} "
            done

            for spk in ${_spk_list}; do
                for i in $(seq "${_nj}"); do
                    cat "${_logdir}/output.${i}/${spk}.scp"
                done | LC_ALL=C sort -k1 > "${_dir}/${spk}.scp"
            done
        done
    fi

    if [ ${stage} -le 14 ] && [ ${stop_stage} -ge 14 ]; then
        log "Stage 14: Scoring ASR"
        if [ "${token_type}" = phn ]; then
            log "Error: Not implemented for token_type=phn"
            exit 1
        fi

        for dset in ${test_sets}; do
            _data="${data_feats}/${dset}"
            _dir="${enh_asr_exp}/${inference_tag}/${dset}"

            for _type in cer wer ter; do
                [ "${_type}" = ter ] && [ ! -f "${bpemodel}" ] && continue

                _scoredir="${_dir}/score_${_type}"
                mkdir -p "${_scoredir}"

                for i in $(seq "${spk_num}"); do
                    if [ "${_type}" = wer ]; then
                        # Tokenize text to word level
                        paste \
                            <(<"${_data}/text_spk${i}" \
                                ${python} -m espnet2.bin.tokenize_text  \
                                    -f 2- --input - --output - \
                                    --token_type word \
                                    --non_linguistic_symbols "${nlsyms_txt}" \
                                    --remove_non_linguistic_symbols true \
                                    --cleaner "${cleaner}" \
                                    ) \
                            <(<"${_data}/utt2spk" awk '{ print "(" $2 "-" $1 ")" }') \
                                >"${_scoredir}/ref_spk${i}.trn"

                        # NOTE(kamo): Don't use cleaner for hyp
                        paste \
                            <(<"${_dir}/text_spk${i}"  \
                                ${python} -m espnet2.bin.tokenize_text  \
                                    -f 2- --input - --output - \
                                    --token_type word \
                                    --non_linguistic_symbols "${nlsyms_txt}" \
                                    --remove_non_linguistic_symbols true \
                                    ) \
                            <(<"${_data}/utt2spk" awk '{ print "(" $2 "-" $1 ")" }') \
                                >"${_scoredir}/hyp_spk${i}.trn"


                    elif [ "${_type}" = cer ]; then
                        # Tokenize text to char level
                        paste \
                            <(<"${_data}/text_spk${i}" \
                                ${python} -m espnet2.bin.tokenize_text  \
                                    -f 2- --input - --output - \
                                    --token_type char \
                                    --non_linguistic_symbols "${nlsyms_txt}" \
                                    --remove_non_linguistic_symbols true \
                                    --cleaner "${cleaner}" \
                                    ) \
                            <(<"${_data}/utt2spk" awk '{ print "(" $2 "-" $1 ")" }') \
                                >"${_scoredir}/ref_spk${i}.trn"

                        # NOTE(kamo): Don't use cleaner for hyp
                        paste \
                            <(<"${_dir}/text_spk${i}"  \
                                ${python} -m espnet2.bin.tokenize_text  \
                                    -f 2- --input - --output - \
                                    --token_type char \
                                    --non_linguistic_symbols "${nlsyms_txt}" \
                                    --remove_non_linguistic_symbols true \
                                    ) \
                            <(<"${_data}/utt2spk" awk '{ print "(" $2 "-" $1 ")" }') \
                                >"${_scoredir}/hyp_spk${i}.trn"

                    elif [ "${_type}" = ter ]; then
                        # Tokenize text using BPE
                        paste \
                            <(<"${_data}/text_spk${i}" \
                                ${python} -m espnet2.bin.tokenize_text  \
                                    -f 2- --input - --output - \
                                    --token_type bpe \
                                    --bpemodel "${bpemodel}" \
                                    --cleaner "${cleaner}" \
                                    ) \
                            <(<"${_data}/utt2spk" awk '{ print "(" $2 "-" $1 ")" }') \
                                >"${_scoredir}/ref_spk${i}.trn"

                        # NOTE(kamo): Don't use cleaner for hyp
                        paste \
                            <(<"${_dir}/text_spk${i}" \
                                ${python} -m espnet2.bin.tokenize_text  \
                                    -f 2- --input - --output - \
                                    --token_type bpe \
                                    --bpemodel "${bpemodel}" \
                                    ) \
                            <(<"${_data}/utt2spk" awk '{ print "(" $2 "-" $1 ")" }') \
                                >"${_scoredir}/hyp_spk${i}.trn"

                    fi
                done

                # PIT scoring
                for r_spk in $(seq "${spk_num}"); do
                    for h_spk in $(seq "${spk_num}"); do
                        sclite \
                            -r "${_scoredir}/ref_spk${r_spk}.trn" trn \
                            -h "${_scoredir}/hyp_spk${h_spk}.trn" trn \
                            -i rm -o all stdout > "${_scoredir}/result_r${r_spk}h${h_spk}.txt"
                    done
                done

                pyscripts/utils/eval_perm_free_error.py --num-spkrs ${spk_num} \
                    --results-dir ${_scoredir}

                sclite \
                    -r "${_scoredir}/ref.trn" trn \
                    -h "${_scoredir}/hyp.trn" trn \
                    -i rm -o all stdout > "${_scoredir}/result.txt"

                log "Write ${_type} result in ${_scoredir}/result.txt"
                grep -e Avg -e SPKR -m 2 "${_scoredir}/result.txt"

            done
        done

        [ -f local/score.sh ] && local/score.sh ${local_score_opts} "${enh_asr_exp}"

        # Show results in Markdown syntax
        scripts/utils/show_asr_result.sh "${enh_asr_exp}" > "${enh_asr_exp}"/RESULTS.md
        cat "${enh_asr_exp}"/RESULTS.md

    fi

    if [ ${stage} -le 15 ] && [ ${stop_stage} -ge 15 ]; then
        log "Stage 15: Scoring Enhancement"
        if ! ${use_speech_ref}; then
            log "Error: --use_speech_ref must be true for evaluating enhancement performance"
            exit 1
        fi

        _cmd=${decode_cmd}

        # score_obs=true: Scoring for observation signal
        # score_obs=false: Scoring for enhanced signal
        for score_obs in true false; do
            # Peform only at the first time for observation
            if "${score_obs}" && [ -e "${data_feats}/RESULTS_enh.md" ]; then
                log "${data_feats}/RESULTS_enh.md already exists. The scoring for observation will be skipped"
                continue
            fi

            for dset in ${test_sets}; do
                _data="${data_feats}/${dset}"
                if "${score_obs}"; then
                    _dir="${data_feats}/${dset}/scoring"
                else
                    _dir="${enh_asr_exp}/${inference_enh_tag}_${dset}/scoring"
                fi

                _logdir="${_dir}/logdir"
                mkdir -p "${_logdir}"

                # 1. Split the key file
                key_file=${_data}/wav.scp
                split_scps=""
                _nj=$(min "${inference_nj}" "$(<${key_file} wc -l)")
                for n in $(seq "${_nj}"); do
                    split_scps+=" ${_logdir}/keys.${n}.scp"
                done
                # shellcheck disable=SC2086
                utils/split_scp.pl "${key_file}" ${split_scps}

                _ref_scp=
                for spk in $(seq "${spk_num}"); do
                    _ref_scp+="--ref_scp ${_data}/spk${spk}.scp "
                done
                _inf_scp=
                for spk in $(seq "${spk_num}"); do
                    if "${score_obs}"; then
                        # To compute the score of observation, input original wav.scp
                        _inf_scp+="--inf_scp ${data_feats}/${dset}/wav.scp "
                    else
                        _inf_scp+="--inf_scp ${enh_asr_exp}/${inference_enh_tag}_${dset}/spk${spk}.scp "
                    fi
                done

                # 2. Submit scoring jobs
                log "Scoring started... log: '${_logdir}/enh_scoring.*.log'"
                # shellcheck disable=SC2086
                ${_cmd} JOB=1:"${_nj}" "${_logdir}"/enh_scoring.JOB.log \
                    ${python} -m espnet2.bin.enh_scoring \
                        --key_file "${_logdir}"/keys.JOB.scp \
                        --output_dir "${_logdir}"/output.JOB \
                        ${_ref_scp} \
                        ${_inf_scp} \
                        --ref_channel ${ref_channel}

                for spk in $(seq "${spk_num}"); do
                    for protocol in ${scoring_protocol} wav; do
                        for i in $(seq "${_nj}"); do
                            cat "${_logdir}/output.${i}/${protocol}_spk${spk}"
                        done | LC_ALL=C sort -k1 > "${_dir}/${protocol}_spk${spk}"
                    done
                done


                for protocol in ${scoring_protocol}; do
                    # shellcheck disable=SC2046
                    paste $(for j in $(seq ${spk_num}); do echo "${_dir}"/"${protocol}"_spk"${j}" ; done)  |
                    awk 'BEGIN{sum=0}
                        {n=0;score=0;for (i=2; i<=NF; i+=2){n+=1;score+=$i}; sum+=score/n}
                        END{printf ("%.2f\n",sum/NR)}' > "${_dir}/result_${protocol,,}.txt"
                done
            done

            ./scripts/utils/show_enh_score.sh "${_dir}/../.." > "${_dir}/../../RESULTS_enh.md"
        done
        log "Evaluation result for observation: ${data_feats}/RESULTS_enh.md"
        log "Evaluation result for enhancement: ${enh_asr_exp}/RESULTS_enh.md"

    fi
else
    log "Skip the evaluation stages"
fi


packed_model="${enh_asr_exp}/${enh_asr_exp##*/}_${inference_enh_asr_model%.*}.zip"
if ! "${skip_packing}"; then
    if [ ${stage} -le 16 ] && [ ${stop_stage} -ge 16 ]; then
        log "Stage 16: Pack model: ${packed_model}"

        _opts=
        if "${use_lm}"; then
            _opts+="--lm_train_config ${lm_exp}/config.yaml "
            _opts+="--lm_file ${lm_exp}/${inference_lm} "
            _opts+="--option ${lm_exp}/perplexity_test/ppl "
            _opts+="--option ${lm_exp}/images "
        fi
        if [ "${feats_normalize}" = global_mvn ]; then
            _opts+="--option ${enh_asr_stats_dir}/train/feats_stats.npz "
        fi
        if [ "${token_type}" = bpe ]; then
            _opts+="--option ${bpemodel} "
        fi
        if [ "${nlsyms_txt}" != none ]; then
            _opts+="--option ${nlsyms_txt} "
        fi
        # shellcheck disable=SC2086
        ${python} -m espnet2.bin.pack enh_s2t \
            --enh_s2t_train_config "${enh_asr_exp}"/config.yaml \
            --enh_s2t_model_file "${enh_asr_exp}"/"${inference_enh_asr_model}" \
            ${_opts} \
            --option "${enh_asr_exp}"/RESULTS.md \
            --option "${enh_asr_exp}"/RESULTS_enh.md \
            --option "${enh_asr_exp}"/images \
            --outpath "${packed_model}"
    fi
else
    log "Skip the packing stage"
fi

if ! "${skip_upload_hf}"; then
    if [ ${stage} -le 17 ] && [ ${stop_stage} -ge 17 ]; then
        [ -z "${hf_repo}" ] && \
            log "ERROR: You need to setup the variable hf_repo with the name of the repository located at HuggingFace" && \
            exit 1
        [ -z "${hf_license}" ] && \
            log "ERROR: You need to setup the variable hf_license with the Hugging Face license identifier for the model card (for example apache-2.0, mit, cc-by-4.0, or other)" && \
            exit 1
        log "Stage 17: Upload model to HuggingFace: ${hf_repo}"

        if [ ! -f "${packed_model}" ]; then
            log "ERROR: ${packed_model} does not exist. Please run stage 16 first."
            exit 1
        fi

        gitlfs=$(git lfs --version 2> /dev/null || true)
        [ -z "${gitlfs}" ] && \
            log "ERROR: You need to install git-lfs first" && \
            exit 1

        dir_repo=${expdir}/hf_${hf_repo//"/"/"_"}
        [ ! -d "${dir_repo}" ] && git clone https://huggingface.co/${hf_repo} ${dir_repo}

        if command -v git &> /dev/null; then
            _creator_name="$(git config user.name)"
            _checkout="git checkout $(git show -s --format=%H)"
        else
            _creator_name="$(whoami)"
            _checkout=""
        fi
        # /some/where/espnet/egs2/foo/asr1/ -> foo/asr1
        _task="$(pwd | rev | cut -d/ -f2 | rev)"
        # foo/asr1 -> foo
        _corpus="${_task%/*}"
        _model_name="${_creator_name}/${_corpus}_$(basename ${packed_model} .zip)"

        # copy files in ${dir_repo}
        unzip -o ${packed_model} -d ${dir_repo}
        # Generate description file
        # shellcheck disable=SC2034
        hf_task=speech-enhancement-recognition
        # shellcheck disable=SC2034
        espnet_task=EnhS2T
        # shellcheck disable=SC2034
        task_exp=${enh_asr_exp}
        eval "echo \"$(cat scripts/utils/TEMPLATE_HF_Readme.md)\"" > "${dir_repo}"/README.md

        this_folder=${PWD}
        cd ${dir_repo}
        if [ -n "$(git status --porcelain)" ]; then
            git add .
            git commit -m "Update model"
        fi
        git push
        cd ${this_folder}
    fi
else
    log "Skip uploading to HuggingFace stage"
fi


log "Successfully finished. [elapsed=${SECONDS}s]"
