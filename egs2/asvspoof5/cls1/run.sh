#!/usr/bin/env bash
##### ASVSPOOF5 ADDITION: this file is not provided by TEMPLATE/cls1; reused from cls_beta. #####
set -euo pipefail
##### TASK OPTIONS: train/dev/eval, train.yaml, 16 kHz FLAC, job counts and fold lengths. #####
##### INFERENCE: latest.pth, both class probabilities; disable model upload. #####
./cls.sh --train_set train --valid_set dev --test_sets eval \
    --cls_config conf/train.yaml --cls_tag wavlm_transformer \
    --fs 16k --audio_format flac --nj 8 --inference_nj 2 \
    --speech_fold_length 80000 --label_fold_length 1 \
    --inference_model latest.pth --output_all_probabilities true \
    --skip_upload true "$@"
##### END ASVSPOOF5 ENTRY POINT; the shared cls.sh is unchanged. #####
