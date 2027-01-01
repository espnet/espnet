#!/usr/bin/env bash

set -euo pipefail

task="asr"
if [ $# -gt 1 ]; then
    echo "Usage: $0 [task]"
    exit 1;
elif [ $# -eq 1 ]; then
    task="$1"
elif [ $# -eq 0 ]; then
    task="asr"
fi

source tools/activate_python.sh
PYTHONPATH="${PYTHONPATH:-}:$(pwd)/tools/s3prl"
export PYTHONPATH
# Use sysmon core on Python 3.12+ to avoid sys.settrace performance regression
# (CPython gh-107674: tracing overhead ~7x on 3.12 vs ~3x on 3.10)
if python3 -c "import sys; exit(0 if sys.version_info >= (3,12) else 1)"; then
    export COVERAGE_CORE=sysmon
fi
python="coverage run --append"
cwd=$(pwd)

gen_dummy_coverage(){
    # To avoid a problem when parallel running for `coverage run`.
    # Please put this command after cd ./egs2/foo/bar
    touch empty.py; ${python} empty.py
}

uninstall_extra_deps(){
    # Uninstall extra dependency
    echo "::group::uninstall extra dependencies ==="
    python3 test_utils/uninstall_extra.py
    echo "::endgroup::"
}

# First uninstall all espnet-related dependencies including all extras.
# I use toml and load the pyproject.toml
python3 -m pip install toml
python3 test_utils/uninstall_extra.py

# The asr recipe used to be one config-task taking 53 min - the longest job in
# the matrix by a wide margin, and so the critical path of an entire run. It is
# now three, sized from measured per-block timings to come out near 19 min each.
#
# Each task redoes the stage 1-5 data preparation, and two of them additionally
# train the LMs that used to fall out of the asr loop (see train_asr_lms). That
# is the cost of splitting and it is small: mini_an4 is tiny, and it buys back
# roughly 33 min of critical path. It only became worth paying once the prebuilt image dropped environment
# setup from 8.5 min to under 90 s - before that the extra jobs cost more in
# runner-minutes than the split was worth.
#
# feats_types and token_types are set here rather than inside prepare_asr_data
# because the task blocks below read them too.
feats_types="raw fbank_pitch"
token_types="bpe char"

prepare_asr_data() {
    cd ./egs2/mini_an4/asr1
    gen_dummy_coverage
    echo "==== [ESPnet2] ASR: prepare data ==="
    ./run.sh --stage 1 --stop-stage 1
    for t in ${feats_types}; do
        ./run.sh --stage 2 --stop-stage 4 --feats-type "${t}" --python "${python}"
    done
    cp -r dump/raw data/
    ./run.sh --stage 2 --stop-stage 4 --feats-type "raw_copy" \
        --train_set raw/train_nodev --valid_set raw/train_dev --test_sets raw/test --python "${python}"
    for t in ${token_types}; do
        ./run.sh --stage 5 --stop-stage 5 --token-type "${t}" --python "${python}"
    done
}

finish_asr() {
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    cd "${cwd}"
    uninstall_extra_deps
}

# Stages 6-9 train the LM that stage 12's decoding loads. When the asr recipe was
# one job this happened as a side effect: the feats x token loop below starts at
# stage 6, so by the time anything ran from stage 10 the LMs were already on
# disk. Split apart, the transducer and misc tasks start at stage 10 and looked
# for an LM nothing had trained:
#
#   FileNotFoundError: exp/lm_train_lm_rnn_debug_en_bpe30/config.yaml
#
# so they now train it themselves. Both token types, in both tasks: the
# standalone transducer loop decodes with bpe and char, and training the pair
# unconditionally means adding a char-based case to either task later does not
# reintroduce this. Measured on 3.10/2.9.1, stages 6-9 take about 50 s per token
# type, so this is ~100 s against the ~19 min each task now targets.
train_asr_lms() {
    for t in ${token_types}; do
        echo "::group::==== [ESPnet2] ASR: LM for token_type=${t} ==="
        ./run.sh --use_lm true --ngpu 0 --stage 6 --stop-stage 9 \
            --feats-type "raw" --token-type "${t}" --python "${python}"
        echo "::endgroup::"
    done
}

if [ "${task}" == "asr" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test asr recipe: the feats_type x token_type matrix
    python3 -m pip install -e '.[asr]'
    prepare_asr_data
    use_lm=true
    for t in ${feats_types}; do
        for t2 in ${token_types}; do
            echo "::group::==== feats_type=${t}, token_types=${t2} ==="
            ./run.sh --use_lm ${use_lm} --ngpu 0 --stage 6 --stop-stage 13 --skip-packing false --feats-type "${t}" --token-type "${t2}" --python "${python}" --asr-args "--num_workers 0"
            echo "::endgroup::"
        done
        use_lm=false
        echo "::group::==== feats_type=raw_copy, token_types=bpe ==="
        cp -r dump/raw data/
        ./run.sh --use_lm ${use_lm} --ngpu 0 --stage 4 --stop-stage 13 --skip-packing false --feats-type "raw_copy" --token-type "${t2}" \
            --train_set raw/train_nodev --valid_set raw/train_dev --test_sets raw/test --python "${python}" --asr-args "--num_workers 0"
        echo "::endgroup::"
    done

    # Decoding several utterances in one beam search. Needs a decoder whose
    # scorers are all batch scorers, so the RNN decoder that the other asr1
    # cases use will not do. inference_nj=1 keeps the test sets in one job, so
    # that a batch really holds more than one utterance.
    # NOTE: this only checks that batch decoding runs and writes a result for
    # every key. The output is deliberately not compared against --batch_size 1:
    # an utterance's encoder output length depends on the longest utterance
    # beside it, because Conv1dSubsampling* subsamples the padding mask
    # relative to the padded width of the batch.
    echo "::group::==== batch decoding, feats_type=raw, token_types=bpe ==="
    ./run.sh --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --token-type "bpe" \
        --python "${python}" \
        --asr_config "conf/train_asr_transformer_debug.yaml" \
        --asr-tag "train_raw_bpe_batch_decode" \
        --asr-args "--num_workers 0" \
        --inference_nj 1 \
        --inference_args "--batch_size 2"
    echo "::endgroup::"
    finish_asr
fi

if [ "${task}" == "asr_transducer" ] || [ "${task}" == "all" ]; then
    # Transducer in the asr task, k2, and the standalone asr_transducer task
    python3 -m pip install -e '.[asr]'
    prepare_asr_data
    train_asr_lms
    if python3 -c "from warprnnt_pytorch import RNNTLoss" &> /dev/null; then
        echo "::group::==== Transducer, feats_type=raw, token_types=bpe ==="
        ./run.sh --asr-tag "espnet_model_transducer" --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false \
            --feats-type "raw" --token-type "bpe" --python "${python}" \
            --asr-args "--decoder transducer --decoder_conf hidden_size=2 --model_conf ctc_weight=0.0 --joint_net_conf joint_space_size=2 --num_workers 0 \
            --best_model_criterion '(valid, loss, min)'" --inference_asr_model "valid.loss.best.pth"
        echo "::endgroup::"

        if [ "$(python3 -c "import torch; print(torch.cuda.is_available())")" == "True" ]; then
            echo "::group::==== Multi-Blank Transducer, feats_type=raw, token_types=bpe ==="
            ./run.sh --asr-tag "espnet_model_multi_blank_transducer" --ngpu 1 --stage 10 --stop-stage 13 --skip-packing false \
                --feats-type "raw" --token-type "bpe" --python "${python}" \
                --asr-tag "train_multi_black_transducer" \
                --asr_args "--decoder transducer --decoder_conf hidden_size=2 --model_conf ctc_weight=0.0 --joint_net_conf joint_space_size=2 \
                            --best_model_criterion '(valid, loss, min)' --model_conf transducer_multi_blank_durations=[2] \
                            --max_epoch 1 --num_iters_per_epoch 1 --batch_size 2 --batch_type folded --num_workers 0" \
                --inference_asr_model "valid.loss.best.pth" --inference_config "conf/decode_multi_blank_transducer_debug.yaml"
            echo "::endgroup::"
        fi
    fi

    # These two decode with the utterance_mvn / extract_feats_in_collect_stats=false
    # model. In the single asr job that model came from a training run earlier in
    # the same job; after the split that run lives in asr_misc, so the first of
    # these starts at stage 10 and trains it, and the second decodes at stage 12
    # against what the first left behind.
    #
    # The note that used to sit here said a latent cross-task dependency was
    # harmless because k2 was never installed, and that whoever installed it would
    # have to train the model here. That happened, and it failed exactly as
    # described:
    #
    #   FileNotFoundError: exp/asr_train_asr_rnn_debug_raw_en_bpe30_model_conf...
    #                      /config.yaml
    if python3 -c "import k2" &> /dev/null; then
        echo "::group::==== use_k2, num_paths > nll_batch_size, feats_type=raw, token_types=bpe, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn ==="
        ./run.sh --num_paths 4 --nll_batch_size 2 --use_k2 true --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --token-type "bpe" \
            --feats_normalize "utterance_mvn" --python "${python}" --asr-args "--model_conf extract_feats_in_collect_stats=false --num_workers 0"
        echo "::endgroup::"

        echo "::group::==== use_k2, num_paths == nll_batch_size, feats_type=raw, token_types=bpe, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn ==="
        ./run.sh --num_paths 2 --nll_batch_size 2 --use_k2 true --ngpu 0 --stage 12 --stop-stage 13 --skip-packing false --feats-type "raw" --token-type "bpe" \
            --feats_normalize "utterance_mvn" --python "${python}" --asr-args "--model_conf extract_feats_in_collect_stats=false --num_workers 0"
        echo "::endgroup::"
    fi

    if python3 -c "from warprnnt_pytorch import RNNTLoss" &> /dev/null; then
        echo "==== [ESPnet2] ASR Transducer (standalone) ==="

        for t in ${token_types}; do
            asr_tag="transducer_${t}"

            echo "::group::==== [Conformer-RNN-T] feats_type=raw, token_types=${t}, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn ==="
            ./run.sh --asr_config "" --asr_task "asr_transducer" --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --token-type ${t} \
                --feats_normalize "utterance_mvn" --python "${python}" --inference_asr_model "valid.loss.best.pth" \
                --asr-tag "${asr_tag}_conformer" \
                --asr-args "--model_conf extract_feats_in_collect_stats=false \
                            --encoder_conf body_conf='[{'block_type': 'conformer', 'hidden_size': 2, 'linear_size': 4, 'heads': 2, 'conv_mod_kernel_size': 3}]' \
                            --decoder_conf='{'embed_size': 4, 'hidden_size': 4}' --joint_network_conf joint_space_size=4 \
                            --max_epoch 1 --num_iters_per_epoch 1 --batch_size 2 --batch_type folded --num_workers 0"
            echo "::endgroup::"

            echo "::group::==== [Streaming Conformer-RNN-T] feats_type=raw, token_types=${t}, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn ==="
            ./run.sh --asr_config "" --asr_task "asr_transducer" --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --token-type ${t} \
                --feats_normalize "utterance_mvn" --python "${python}" --inference_asr_model "valid.loss.best.pth" \
                --asr-tag "${asr_tag}_conformer_streaming" \
                --asr-args "--model_conf extract_feats_in_collect_stats=false \
                            --encoder_conf main_conf='{'dynamic_chunk_training': True}' \
                            --encoder_conf body_conf='[{'block_type': 'conformer', 'hidden_size': 2, 'linear_size': 4, 'heads': 2, 'conv_mod_kernel_size': 3}]' \
                            --decoder_conf='{'embed_size': 4, 'hidden_size': 4}' --joint_network_conf joint_space_size=4 \
                            --max_epoch 1 --num_iters_per_epoch 1 --batch_size 2 --batch_type folded --num_workers 0" \
                --inference-args "--streaming true --decoding_window 160 --left_context 2"
            echo "::endgroup::"
        done
    fi
    finish_asr
fi

if [ "${task}" == "asr_misc" ] || [ "${task}" == "all" ]; then
    # Everything else the asr recipe covers: collect-stats variants, streaming,
    # and multi-speaker PIT.
    python3 -m pip install -e '.[asr]'
    prepare_asr_data
    train_asr_lms
    echo "::group::==== feats_type=raw, token_types=bpe, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn ==="
    ./run.sh --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --token-type "bpe" \
        --feats_normalize "utterance_mvn" --python "${python}" \
        --asr-args "--model_conf extract_feats_in_collect_stats=false --num_workers 0"
    echo "::endgroup::"

    echo "::group::==== feats_type=raw, token_types=bpe, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn, with data augmentation ==="
    ./run.sh --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --token-type "bpe" \
        --asr_config "conf/train_asr_rnn_data_aug_debug.yaml" \
        --feats_normalize "utterance_mvn" --python "${python}" \
        --asr-args "--model_conf extract_feats_in_collect_stats=false --num_workers 0"
    echo "::endgroup::"

    echo "::group::==== use_streaming, feats_type=raw, token_types=bpe, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn ==="
    ./run.sh --use_streaming true --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --token-type "bpe" \
        --feats_normalize "utterance_mvn"  --python "${python}" \
        --asr_config "" --asr-tag "train_raw_bpe_streaming" \
        --asr-args "--model_conf extract_feats_in_collect_stats=false --encoder=contextual_block_transformer
                    --encoder_conf='{'block_size': 40, 'hop_size': 16, 'look_ahead': 16, 'output_size': 2, 'attention_heads': 2, 'linear_units': 2, 'num_blocks': 1}'
                    --decoder=transformer --decoder_conf='{'attention_heads': 2, 'linear_units': 2, 'num_blocks': 1}'
                    --max_epoch 1 --num_iters_per_epoch 1 --batch_size 2 --batch_type folded --num_workers 0"
    echo "::endgroup::"

    echo "::group::==== [PIT_ASR] feats_type=raw, token_types=bpe, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn ==="
    for i in $(seq 2); do
        for rr in raw raw/org; do
            cp dump/${rr}/train_nodev/text dump/${rr}/train_nodev/text_spk${i}
            cp dump/${rr}/train_dev/text dump/${rr}/train_dev/text_spk${i}
        done
        cp dump/raw/test/text dump/raw/test/text_spk${i}
        cp dump/raw/test_seg/text dump/raw/test_seg/text_spk${i}
    done
    ./run_multispkr.sh --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --token-type "bpe" \
        --feats_normalize "utterance_mvn" --python "${python}" \
        --asr_config "" \
        --asr_tag "train_multispkr_raw_en_bpe30" \
        --asr-args "--model_conf extract_feats_in_collect_stats=false \
                    --ctc_conf reduce=False --encoder transformer_multispkr \
                    --encoder_conf '{'num_blocks': 2, 'num_blocks_sd': 2, 'num_inf': 2, 'output_size': 2, 'attention_heads': 2, 'linear_units': 2}' \
                    --decoder rnn \
                    --model pit_espnet --model_conf '{'num_inf': 2, 'num_ref': 2}' \
                    --preprocessor multi --preprocessor_conf text_name='['text', 'text_spk2']' \
                    --max_epoch 1 --num_iters_per_epoch 1 --batch_size 2 --batch_type folded --num_workers 0" \
        --inference-args "--multi_asr true"
    echo "::endgroup::"
    finish_asr
fi

if [ "${task}" == "tts" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test tts recipe
    # Install TTS dependency
    python3 -m pip install -e '.[tts]'

    # Run tests
    cd ./egs2/mini_an4/tts1
    gen_dummy_coverage
    echo "==== [ESPnet2] TTS ==="
    echo "::group::=== TTS ==="
    ./run.sh --ngpu 0 --stage 1 --stop-stage 7 --skip-packing false --python "${python}" --train-args "--num_workers 0"
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    echo "::endgroup::"

    # [ESPnet2] test gan-tts recipe
    # NOTE(kan-bayashi): pytorch 1.4 - 1.6 works but 1.6 has a problem with CPU,
    #   so we test this recipe using only pytorch > 1.6 here.
    #   See also: https://github.com/pytorch/pytorch/issues/42446
    echo "::group::=== TTS task: gan_tts ==="
        if python3 -c 'import torch as t; from packaging.version import parse as L; assert L(t.__version__) > L("1.6")' &> /dev/null; then
            ./run.sh --fs 22050 --tts_task gan_tts --feats_extract linear_spectrogram --feats_normalize none --inference_model latest.pth \
                --ngpu 0 --stop-stage 7 --skip-packing false --python "${python}" \
                --train-config "" --train-args "--max_epoch 1 --num_iters_per_epoch 1 --batch_size 1 --batch_type folded --num_workers 0"
            rm -rf exp dump data
        fi
    echo "::endgroup::"
    cd "${cwd}"

    uninstall_extra_deps
fi

if [ "${task}" == "asr2" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test asr2 recipe
    # Install ASR2 dependency
    python3 -m pip install -e '.[asr]'
    cd ./egs2/mini_an4/asr2
    gen_dummy_coverage
    echo "::group::=== [ESPnet2] ASR2 ==="
    ./run.sh --ngpu 0 --stage 1 --stop-stage 15 --skip-packing false --use-lm false --python "${python}" --asr-args "--num_workers 0"
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    cd "${cwd}"
    echo "::endgroup::"

    uninstall_extra_deps
fi

if [ "${task}" == "enh" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test enh recipe
    # Install ENH dependency
    # ENH + Speech2Text requires s2t dependency
    echo "::group::Installing ENH dependencies (including Speech2Text) ==="
    python3 -m pip install -e '.[enh]'
    python3 -m pip install -e '.[st]'
    echo "::endgroup::"

    # Run tests
    if python -c 'import torch as t; from packaging.version import parse as L; assert L(t.__version__) >= L("1.2.0")' &> /dev/null; then
        cd ./egs2/mini_an4/enh1
        gen_dummy_coverage
        echo "==== [ESPnet2] ENH ==="
        ./run.sh --stage 1 --stop-stage 1 --python "${python}"
        feats_types="raw"
        for t in ${feats_types}; do
            echo "==== feats_type=${t} with preprocessor ==="
            ./run.sh --ngpu 0 --stage 2 --stop-stage 10 --skip-packing false --feats-type "${t}" --ref-num 1 --python "${python}" \
                --extra_wav_list "rirs.scp noises.scp" --enh_config ./conf/train_with_preprocessor_debug.yaml --enh-args "--num_workers 0"
            ./run.sh --ngpu 0 --stage 5 --stop-stage 10 --skip-packing false --feats-type "${t}" --ref-num 1 --python "${python}" \
                --enh_config conf/train_with_data_aug_debug.yaml --enh-args "--num_workers 0"
            ./run.sh --ngpu 0 --stage 2 --stop-stage 10 --skip-packing false --feats-type "${t}" --ref-num 2 --python "${python}" \
                --enh_config conf/train_with_dynamic_mixing_debug.yaml --enh-args "--num_workers 0"
        done
        rm data/**/utt2category 2>/dev/null || true
        rm -r dump
        for t in ${feats_types}; do
            echo "==== feats_type=${t} without preprocessor ==="
            ./run.sh --ngpu 0 --stage 2 --stop-stage 10 --skip-packing false --feats-type "${t}" --ref-num 1 --python "${python}" --enh-args "--num_workers 0"
            ./run.sh --ngpu 0 --stage 6 --stop-stage 10 --skip-packing false --feats-type "${t}" --ref-num 1 --python "${python}" \
                --enh_config conf/train_with_chunk_iterator_debug.yaml --enh-args "--num_workers 0"

            echo "==== feats_type=${t} diffusion model: inference split by line count ==="
            # A diffusion model draws its noise sequentially within a job, so enh.sh
            # splits its inference by line count also with --split_by_length true.
            # On train_nodev (4 keys) with 3 jobs the line and the length split differ.
            ./run.sh --ngpu 0 --stage 6 --stop-stage 7 --skip-packing false --feats-type "${t}" --ref-num 1 --python "${python}" \
                --enh_config conf/train_diffusion_debug.yaml --enh_tag diffusion_debug --enh-args "--num_workers 0" \
                --test_sets train_nodev --inference_nj 3
            _dset=dump/${t}/train_nodev
            _logdir=exp/enh_diffusion_debug/enhanced_train_nodev/logdir
            utils/split_scp.pl "${_dset}/wav.scp" "${_logdir}"/by_line.{1,2,3}.scp
            scripts/utils/split_by_length.sh "${_dset}/wav.scp" "${_dset}/utt2num_samples" "${_logdir}"/by_length.{1,2,3}.scp
            _splits_differ=false
            for n in 1 2 3; do
                diff "${_logdir}/keys.${n}.scp" "${_logdir}/by_line.${n}.scp"
                cmp -s "${_logdir}/by_line.${n}.scp" "${_logdir}/by_length.${n}.scp" || _splits_differ=true
            done
            if ! "${_splits_differ}"; then
                echo "The line and the length split of ${_dset} coincide; the check above proves nothing" >&2
                exit 1
            fi
        done
        # Remove generated files in order to reduce the disk usage
        rm -rf exp dump data
        cd "${cwd}"
    fi

    # [ESPnet2] test enh_tse recipe
    if python -c 'import torch as t; from packaging.version import parse as L; assert L(t.__version__) >= L("1.2.0")' &> /dev/null; then
        cd ./egs2/mini_an4/tse1
        gen_dummy_coverage
        echo "==== [ESPnet2] ENH_TSE ==="
        feats_types="raw"
        for t in ${feats_types}; do
            echo "==== feats_type=${t} ==="
            ./run.sh --ngpu 0 --stage 1 --stop-stage 10 --skip-packing false --feats-type "${t}" --ref-num 1 --python "${python}" --enh-args "--num_workers 0"
            ./run.sh --ngpu 0 --stage 3 --stop-stage 6 --skip-packing false --feats-type "${t}" --ref-num 1 --python "${python}" \
                --train_set train_nodev_unk_nspk --valid_set test_unk_nspk --test_sets "train_dev_unk_nspk" \
                --enh_config ./conf/train_variable_nspk_debug.yaml --enh-args "--num_workers 0" --variable_num_refs true
            ./run.sh --ngpu 0 --stage 1 --stop-stage 10 --skip-packing false --feats-type "${t}" --ref-num 1 --python "${python}" \
                --local_data_opts "--random-enrollment true" --enh_config ./conf/train_random_enrollment_debug.yaml --enh-args "--num_workers 0"
            ./run.sh --ngpu 0 --stage 3 --stop-stage 6 --skip-packing false --feats-type "${t}" --ref-num 1 --python "${python}" \
                --train_set train_nodev_unk_nspk --valid_set test_unk_nspk --test_sets "train_dev_unk_nspk" \
                --enh_config ./conf/train_variable_nspk_random_enrollment_debug.yaml --enh-args "--num_workers 0" --variable_num_refs true
        done
        # Remove generated files in order to reduce the disk usage
        rm -rf exp dump data
        cd "${cwd}"
    fi

    # [ESPnet2] test enh_asr1 recipe
    python3 -m pip install -e '.[asr]'
    if python -c 'import torch as t; from packaging.version import parse as L; assert L(t.__version__) >= L("1.2.0")' &> /dev/null; then
    cd ./egs2/mini_an4/enh_asr1
    gen_dummy_coverage
    echo "==== [ESPnet2] ENH_ASR ==="
    ./run.sh --ngpu 0 --stage 0 --stop-stage 15 --skip-packing false --skip-upload_hf false --feats-type "raw" --spk-num 1 --enh_asr_args "--enh_separator_conf num_spk=1 --num_workers 0" --python "${python}"
        # Remove generated files in order to reduce the disk usage
        rm -rf exp dump data
        cd "${cwd}"
    fi

    uninstall_extra_deps
fi

if [ "${task}" == "ssl" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test ssl1 recipe
    if python3 -c 'import torch as t; from packaging.version import parse as L; assert L(t.__version__) >= L("1.12.0")' &> /dev/null; then
        cd ./egs2/mini_an4/ssl1
        gen_dummy_coverage
        echo "==== [ESPnet2] SSL1/HUBERT ==="
        ./run.sh --ngpu 0 --stage 1 --stop-stage 7 --feats-type "raw" --token_type "word" --skip_upload_hf false --python "${python}" --hubert-args "--num_workers 0"
        # Remove generated files in order to reduce the disk usage
        rm -rf exp dump data
        cd "${cwd}"
    fi
fi

if [ "${task}" == "st" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test st recipe
    # Install ST dependency
    python3 -m pip install -e '.[st]'

    # Run tests
    cd ./egs2/mini_an4/st1
    echo "==== [ESPnet2] ST ==="
    ./run.sh --stage 1 --stop-stage 1
    feats_types="raw fbank_pitch"
    token_types="bpe char"
    for t in ${feats_types}; do
        ./run.sh --stage 2 --stop-stage 4 --feats-type "${t}" --python "${python}"
    done
    for t in ${token_types}; do
        ./run.sh --stage 5 --stop-stage 5 --tgt_token_type "${t}" --src_token_type "${t}" --python "${python}"
    done
    use_lm=true
    for t in ${feats_types}; do
        for t2 in ${token_types}; do
            echo "==== feats_type=${t}, token_types=${t2} ==="
            ./run.sh --use_lm ${use_lm} --ngpu 0 --stage 6 --stop-stage 13 --skip-packing false --feats-type "${t}" --tgt_token_type "${t2}" --src_token_type "${t2}" --python "${python}" --st-args "--num_workers 0"
        done
        use_lm=false
    done
    echo "==== feats_type=raw, token_types=bpe, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn ==="
    ./run.sh --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --tgt_token_type "bpe" --src_token_type "bpe" \
        --feats_normalize "utterance_mvn" --python "${python}" --st-args "--model_conf extract_feats_in_collect_stats=false --num_workers 0"

    echo "==== use_streaming, feats_type=raw, token_types=bpe, model_conf.extract_feats_in_collect_stats=False, normalize=utt_mvn ==="
    ./run.sh --use_streaming true --ngpu 0 --stage 10 --stop-stage 13 --skip-packing false --feats-type "raw" --tgt_token_type "bpe" --src_token_type "bpe" \
        --feats_normalize "utterance_mvn" --python "${python}" \
        --st-config conf/train_st_streaming_debug.yaml --st-args "--model_conf extract_feats_in_collect_stats=false --num_workers 0"

    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    cd "${cwd}"

    uninstall_extra_deps
fi

if [ "${task}" == "spk" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test spk1 recipe
    # Install SPK dependency
    python3 -m pip install -e '.[spk]'

    # Run tests
    cd ./egs2/mini_an4/spk1
    gen_dummy_coverage
    echo "==== [ESPnet2] SPK ==="
    ./run.sh --ngpu 0 --stage 0 --stop-stage 4 --feats-type "raw" --python "${python}" --spk-args "--num_workers 0"
    ./run.sh --ngpu 0 --stage 5 --stop-stage 5 --feats-type "raw" --python "${python}" --spk_config conf/train_rawnet3_dataaug_debug.yaml --spk-args "--num_workers 0"
    ./run.sh --ngpu 0 --stage 5 --stop-stage 5 --feats-type "raw" --python "${python}" --spk_config conf/train_rawnet3_sampler.yaml --spk-args "--num_workers 0"
    ./run.sh --ngpu 0 --stage 5 --stop-stage 5 --feats-type "raw" --python "${python}" --spk_config conf/train_ecapa.yaml --spk-args "--num_workers 0"
    ./run.sh --ngpu 0 --stage 5 --stop-stage 5 --feats-type "raw" --python "${python}" --spk_config conf/train_xvector.yaml --spk-args "--num_workers 0"
    ./run.sh --ngpu 0 --stage 5 --stop-stage 5 --feats-type "raw" --python "${python}" --spk_config conf/train_ska.yaml --spk-args "--num_workers 0"
    ./run.sh --ngpu 0 --stage 5 --stop-stage 5 --feats-type "raw" --python "${python}" --spk_config conf/train_identity.yaml --spk-args "--num_workers 0"
    ./run.sh --ngpu 0 --stage 5 --stop-stage 5 --feats-type "raw" --python "${python}" --spk_config conf/train_conformer.yaml --spk-args "--num_workers 0"
    ./run.sh --ngpu 0 --stage 6 --stop-stage 7 --feats-type "raw" --python "${python}" --spk_config conf/train_rawnet3_sampler.yaml --spk-args "--num_workers 0" --inference_model "valid.eer.ave.pth"
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    cd "${cwd}"

    uninstall_extra_deps
fi

if [ "${task}" == "lid" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test lid1 recipe
    cd ./egs2/mini_an4/lid1
    gen_dummy_coverage
    echo "==== [ESPnet2] LID ==="
    ./run.sh --stage 1 --stop_stage 4 --python "${python}"
    ./run.sh --stage 5 --stop_stage 8 --python "${python}"
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    cd "${cwd}"
fi

if [ "${task}" == "diar" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test diar1 recipe: two-speaker mixtures simulated from mini_an4
    cd ./egs2/mini_an4/diar1
    gen_dummy_coverage
    echo "==== [ESPnet2] DIAR ==="
    # EEND: data, training, inference, scoring and packing
    ./run.sh --ngpu 0 --stage 1 --stop-stage 8 --skip_packing false --python "${python}" \
        --diar-args "--num_workers 0"
    # EEND-EDA: the number of speakers is estimated by the attractors
    ./run.sh --ngpu 0 --stage 5 --stop-stage 7 --python "${python}" \
        --diar_config conf/train_diar_eda_debug.yaml --inference_config conf/decode_diar_eda.yaml \
        --diar-args "--num_workers 0"
    # Batched inference gives every recording what it gets alone (11 recordings
    # of different lengths, batches of 4)
    local/check_batch_inference.sh --python "${python}" \
        exp/diar_train_diar_debug_raw_num_workers0 conf/decode_diar.yaml dump/raw/train
    local/check_batch_inference.sh --python "${python}" \
        exp/diar_train_diar_eda_debug_raw_num_workers0 conf/decode_diar_eda.yaml dump/raw/train
    # Causal VAD (num_spk 1, causal TCN, STFT without centring) on the same
    # mixtures labelled with the union of the speech. It recomputes the feature
    # statistics in exp/diar_stats_16k, so it runs after the EEND models.
    ./run.sh --ngpu 0 --stage 2 --stop-stage 7 --python "${python}" --num_spk 1 \
        --train_set train_vad --valid_set test_vad --test_sets test_vad \
        --diar_config conf/train_vad_tcn_causal_debug.yaml --inference_config conf/decode_vad.yaml \
        --diar-args "--num_workers 0"
    local/check_batch_inference.sh --python "${python}" \
        exp/diar_train_vad_tcn_causal_debug_raw_num_workers0 conf/decode_vad.yaml dump/raw/train_vad
    # The prediction of a frame does not change when later samples are removed
    ${python} local/check_causal_inference.py \
        exp/diar_train_vad_tcn_causal_debug_raw_num_workers0 dump/raw/train_vad/wav.scp
    # frontia_vad_v1's scoring on this VAD: --collar reaches the report, and a
    # smaller threshold grid leaves no result of the larger one
    vad_exp=$(pwd)/exp/diar_train_vad_tcn_causal_debug_raw_num_workers0
    vad_dump=$(pwd)/dump/raw
    (
        cd ../../frontia_vad_v1/diar1
        # path.sh puts utils/ (run.pl) on PATH, then activates the venv, whose
        # activate restores the PATH it saved at the first activation and drops
        # utils/ again; tools/extra_path.sh (md-eval.pl) comes after and stays
        . ./path.sh
        export PATH="${PWD}/utils:${PATH}"
        local/score.sh --nj 2 --collar 0.25 --thresholds "0.4 0.6" --medians 1 \
            --tune_set test_vad "${vad_exp}" "${vad_dump}" test_vad
        grep -q "collar 0.25" "${vad_exp}/RESULTS_vad.md"
        local/score.sh --nj 1 --collar 0.25 --thresholds 0.6 --medians 1 \
            --tune_set test_vad "${vad_exp}" "${vad_dump}" test_vad
        results=("${vad_exp}"/diarized_test_vad/scoring/result_th*_med*_collar0.25)
        [ "${#results[@]}" -eq 1 ] && [ "${results[0]##*/}" = result_th0.6_med1_collar0.25 ]
    )
    # Dual-mode VAD (one set of weights, look-ahead 0 and 6 frames): online it reads
    # no future sample; offline it reads exactly 6 frames ahead
    ./run.sh --ngpu 0 --stage 5 --stop-stage 7 --python "${python}" --num_spk 1 \
        --train_set train_vad --valid_set test_vad --test_sets test_vad \
        --diar_config conf/train_vad_tcn_dualmode_debug.yaml --inference_config conf/decode_vad.yaml \
        --diar-args "--num_workers 0"
    for look_ahead in 0 6; do
        ${python} local/check_causal_inference.py --look_ahead "${look_ahead}" \
            exp/diar_train_vad_tcn_dualmode_debug_raw_num_workers0 dump/raw/train_vad/wav.scp
    done
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    cd "${cwd}"
fi

if [ "${task}" == "s2t" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test s2t1 recipe
    # # Install s2t dependency
    python3 -m pip install -e '.[s2t]'

    cd ./egs2/mini_an4/s2t1
    gen_dummy_coverage
    echo "==== [ESPnet2] S2T ==="
    ./run.sh --ngpu 0 --stage 1 --stop_stage 13 --use_lm false --feats_type raw --audio_format flac.ark --token_type bpe --python "${python}"
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    cd "${cwd}"

    uninstall_extra_deps
fi

if [ "${task}" == "s2st" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test s2st1 recipe
    # # Install s2st dependency
    python3 -m pip install -e '.[s2st]'

    # [ESPnet2] test s2st1 recipe
    cd ./egs2/mini_an4/s2st1
    gen_dummy_coverage
    echo "==== [ESPnet2] S2ST ==="
    ./run.sh --ngpu 0 --stage 1 --stop_stage 8 --use_discrete_unit false --s2st_config conf/s2st_spec_debug.yaml --python "${python}"
    if python3 -c "import s3prl" &> /dev/null; then
        ./run.sh --ngpu 0 --stage 1 --stop_stage 8 --python "${python}" --use_discrete_unit true --s2st_config conf/train_s2st_discrete_unit_debug.yaml --clustering_num_threads 2 --feature_num_clusters 5
    fi
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data ckpt .cache
    cd "${cwd}"

    uninstall_extra_deps
fi

if [ "${task}" == "lm" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test lm1 recipe
    cd ./egs2/mini_an4/lm1
    gen_dummy_coverage
    echo "==== [ESPnet2] LM ==="
    ./run.sh --ngpu 0 --stage 1 --stop-stage 12 --python "${python}"
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    cd "${cwd}"
fi

if [ "${task}" == "codec" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test codec1 recipe
    cd ./egs2/mini_an4/codec1
    gen_dummy_coverage
    echo "==== [ESPnet2] Codec ==="
    ./run.sh --ngpu 0 --stage 1 --stop_stage 6 --python "${python}"
    # Reuse the prepared mini_an4 data for iterative codec inference.
    ./run.sh --ngpu 0 --stage 4 --stop_stage 6 --python "${python}" \
        --train_config conf/train_wavervq_debug.yaml \
        --target_iters "1 2"
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data
    cd "${cwd}"
fi

if [ "${task}" == "rst" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test rst1 recipe: feature predictor, vocoder pretraining and
    # finetuning, and inference, with a tiny w2v-BERT 2.0
    echo "::group::Installing RST dependencies ==="
    python3 -m pip install -e '.[rst]'
    echo "::endgroup::"
    cd ./egs2/mini_an4/rst1
    gen_dummy_coverage
    echo "==== [ESPnet2] RST ==="
    ./run.sh --stage 1 --stop_stage 9 --python "${python}"
    # Remove generated files in order to reduce the disk usage
    rm -rf exp dump data downloads
    cd "${cwd}"
fi

if [ "${task}" == "aqa" ] || [ "${task}" == "all" ]; then
    # [ESPnet2] test AQA training and inference with synthetic metric labels
    cd ./egs2/mini_an4/aqa1
    gen_dummy_coverage
    echo "==== [ESPnet2] AQA ==="
    ./run.sh --ngpu 0 --stage 1 --stop_stage 9 --python "${python}"
    rm -rf exp dump data downloads
    cd "${cwd}"
fi

echo "::group::=== report ==="
if compgen -G "egs2/*/*/.coverage" > /dev/null; then
    coverage combine egs2/*/*/.coverage
    coverage report -i
    coverage xml -i
else
    echo "No coverage files found to combine"
fi
echo "::endgroup::"
