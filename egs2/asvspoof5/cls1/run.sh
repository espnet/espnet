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
mynametag=wavlm_transformer
##### END ASVSPOOF5 SETTINGS #####

storage_dir=. # change this to where you have space, if needed
mkdir -p "${storage_dir}"

##### ASVSPOOF5: existing audio, batching and inference options; no MELD-specific overrides. #####
./cls.sh \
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
##### END ASVSPOOF5 OPTIONS #####
