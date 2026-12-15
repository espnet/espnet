#!/usr/bin/env bash
./cls.sh \
    --cls_tag wavlm_base_transformer \
    --nj 8 \
    --inference_nj 2 \
    --speech_fold_length 80000 \
    --inference_model latest.pth \
    --skip_upload true \
    --cls_config conf/train.yaml \
    --train_set train \
    --valid_set dev \
    --test_sets eval "$@"
