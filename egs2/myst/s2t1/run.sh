#!/usr/bin/env bash
# Set bash to 'debug' mode, it will exit on :
# -e 'error', -u 'undefined variable', -o ... 'error in pipeline', -x 'print commands',
set -e
set -u
set -o pipefail

train_set="train_filter_time"
valid_set="dev_filter_time"
test_sets="test_filter"

# conf/tuning/peft_tuning_owsm_{lora,dora,pissa,svft,ssvd}.yaml
s2t_config=conf/train_s2t.yaml
inference_config=conf/decode_s2t.yaml

# Stage 5 would train a new BPE model. local/data.sh prepares that of OWSM.
# feats_normalize is none here because the configs set normalize to global_mvn
# with the statistics of OWSM, and s2t.sh would replace them by those of MyST.
./s2t.sh \
    --skip_stages "5 " \
    --stop_stage 13 \
    --ngpu 1 \
    --nj 16 \
    --gpu_inference true \
    --inference_nj 8 \
    --use_lm false \
    --token_type bpe \
    --nbpe 50000 \
    --feats_normalize none \
    --max_wav_duration 30 \
    --audio_format "flac.ark" \
    --feats_type raw \
    --s2t_config "${s2t_config}" \
    --s2t_args "--model_conf extract_feats_in_collect_stats=false" \
    --inference_config "${inference_config}" \
    --inference_s2t_model 15epoch.pth \
    --train_set "${train_set}" \
    --valid_set "${valid_set}" \
    --test_sets "${test_sets}" "$@"
