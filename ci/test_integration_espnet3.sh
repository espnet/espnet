#!/usr/bin/env bash

set -euo pipefail

. tools/activate_python.sh
. tools/extra_path.sh

python="coverage run --append"
cwd=$(pwd)
export COVERAGE_FILE="${cwd}/.coverage"
clone_workdir=""

gen_dummy_coverage(){
    touch empty.py
    ${python} empty.py
}

cleanup() {
    if [ -n "${clone_workdir}" ] && [ -d "${clone_workdir}" ]; then
        rm -rf "${clone_workdir}"
    fi
}

trap cleanup EXIT

python3 -m pip install -e '.[asr]'

clone_workdir=$(mktemp -d)
espnet3 clone mini_an4/esp2_asr --project "${clone_workdir}/recipe"
# The tiny integration-test corpus is a fixture, not recipe source.
cp egs3/mini_an4/esp2_asr/downloads.tar.gz "${clone_workdir}/recipe/"
cd "${clone_workdir}/recipe" || exit
gen_dummy_coverage
echo "==== [ESPnet3] ASR ===="
run_with_training_config() {
    local training_config=$1
    local runner=$2
    local inference_config=$3

    ln -sfn "${training_config}" conf/training.yaml
    ${python} "${runner}" \
        --stages create_dataset train_tokenizer collect_stats train infer measure \
        --training_config conf/training.yaml \
        --inference_config "${inference_config}" \
        --metrics_config conf/metrics.yaml
    rm -rf exp data
}

training_configs=(
    training_asr_streaming.yaml
    training_asr_transformer.yaml
    training_asr_transducer.yaml
)

for training_config in "${training_configs[@]}"; do
    run_with_training_config "${training_config}" run.py conf/inference.yaml
done

# We need separate inference config for transducer task
run_with_training_config \
    training_transducer_asr_conformer_rnnt.yaml \
    run.py \
    conf/inference_transducer.yaml

# The runs above use one worker, which is one shard: nothing is split, built in
# a worker process or merged. Run collect_stats, infer and measure again on two
# CPU workers and check the results are the one-worker runs' own.
# The streaming config applies no random augmentation, so collect_stats is
# deterministic and the two statistics can be compared exactly.
echo "==== [ESPnet3] ASR on multiple CPU workers ===="
ln -sfn training_asr_streaming.yaml conf/training.yaml
${python} run.py \
    --stages create_dataset train_tokenizer collect_stats train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference_serial.yaml \
    --metrics_config conf/metrics.yaml
for training_config in \
    conf/training_asr_streaming_serial.yaml \
    conf/training_asr_streaming_parallel.yaml; do
    ${python} run.py --stages collect_stats --training_config "${training_config}"
done
${python} run.py \
    --stages infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference_parallel.yaml \
    --metrics_config conf/metrics.yaml
python3 "${cwd}/ci/check_espnet3_parallel_workers.py" \
    --inference exp/training/inference_serial \
    --inference-parallel exp/training/inference_parallel \
    --stats exp/stats_serial \
    --stats-parallel exp/stats_parallel
rm -rf exp data

cd "${cwd}" || exit

# Keep the TSE recipe and its outputs in the same disposable workspace as ASR.
echo "==== [ESPnet3] TSE ===="
espnet3 clone mini_an4/esp2_tse --project "${clone_workdir}/tse"
cp egs3/mini_an4/esp2_asr/downloads.tar.gz "${clone_workdir}/tse/"
cd "${clone_workdir}/tse" || exit
${python} run.py \
    --stages create_dataset collect_stats train infer measure pack_model pack_demo \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml \
    --publication_config conf/publication.yaml \
    --demo_config conf/demo.yaml
# Validate bundle portability from outside the recipe directory.
cd "${clone_workdir}" || exit
${python} "${cwd}/ci/check_espnet3_tse.py" --recipe "${clone_workdir}/tse"
rm -rf ${clone_workdir}/tse/exp ${clone_workdir}/tse/data

cd "${cwd}" || exit

python3 -m pip install -e '.[cls]'

cd ./egs3/mini_an4/esp2_cls || exit
gen_dummy_coverage
echo "==== [ESPnet3] CLS ===="
source path.sh
${python} run.py \
    --stages create_dataset remove_long_short prepare_labels collect_stats \
             train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
rm -rf exp data downloads

cd "${cwd}" || exit

python3 -m pip install -e '.[st]'

cd ./egs3/mini_an4/esp2_st || exit
gen_dummy_coverage
echo "==== [ESPnet3] ST ===="
source path.sh
${python} run.py \
    --stages create_dataset train_tokenizer collect_stats train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
rm -rf exp data

cd "${cwd}" || exit

cd ./egs3/mini_an4/esp2_lid || exit
gen_dummy_coverage
echo "==== [ESPnet3] LID ===="
source path.sh

${python} run.py \
    --stages create_dataset collect_stats train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
    rm -rf exp data downloads

cd "${cwd}" || exit

python3 -m pip install -e '.[spk]'

cd ./egs3/mini_an4/esp2_spk || exit
gen_dummy_coverage
echo "==== [ESPnet3] SPK ===="
source path.sh
# No collect_stats: ESP2SPKSystem trains on raw waveform crops.
${python} run.py \
    --stages create_dataset train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
rm -rf exp data downloads

cd "${cwd}" || exit

python3 -m pip install -e '.[enh]'

cd ./egs3/mini_an4/esp2_enh || exit
gen_dummy_coverage
echo "==== [ESPnet3] ENH ===="
source path.sh
# The 3.13 image has no versa (tools/installers/install_versa.sh installs it
# with bare `pip`, which is not the venv's pip there). Install it here with
# its dependencies; the signal metrics also need these three (`pesq` and
# `pystoi` come from `.[enh]`).
python3 -m pip install \
    "versa-speech-audio-toolkit @ git+https://github.com/wavlab-speech/versa.git@v1.2.0" \
    ci-sdr fast-bss-eval mir-eval==0.8.2
# No train_tokenizer: ESP2EnhSystem does not implement it.

${python} run.py \
    --stages create_dataset collect_stats train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml

rm -rf exp data

cd "${cwd}" || exit

python3 -m pip install -e '.[tts]'

cd ./egs3/mini_an4/f5tts || exit
gen_dummy_coverage
echo "==== [ESPnet3] F5-TTS ===="
source path.sh
# The 3.13 image has no versa (tools/installers/install_versa.sh installs it
# with bare `pip`, which is not the venv's pip there). Install it here with
# its dependencies; the signal metrics also need these three.
python3 -m pip install \
    "versa-speech-audio-toolkit @ git+https://github.com/wavlab-speech/versa.git@v1.2.0" \
    ci-sdr fast-bss-eval mir-eval==0.8.2
${python} run.py \
    --stages create_dataset remove_long_short create_token_list collect_stats \
             train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
rm -rf exp data

cd "${cwd}" || exit

cd ./egs3/mini_an4/esp2_codec || exit
gen_dummy_coverage
echo "==== [ESPnet3] Codec ===="
source path.sh
# The 3.13 image has no versa (tools/installers/install_versa.sh installs it
# with bare `pip`, which is not the venv's pip there). Install it here with
# its dependencies; the signal metrics also need these three.
python3 -m pip install \
    "versa-speech-audio-toolkit @ git+https://github.com/wavlab-speech/versa.git@v1.2.0" \
    ci-sdr fast-bss-eval mir-eval==0.8.2
${python} run.py \
    --stages create_dataset collect_stats train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
rm -rf exp data

cd "${cwd}" || exit

cd ./egs3/mini_an4/lace || exit
gen_dummy_coverage
echo "==== [ESPnet3] LACE ===="
source path.sh
# The 3.13 image has no versa (tools/installers/install_versa.sh installs it
# with bare `pip`, which is not the venv's pip there). Install it here with
# its dependencies; the signal metrics also need these three.
python3 -m pip install \
    "versa-speech-audio-toolkit @ git+https://github.com/wavlab-speech/versa.git@v1.2.0" \
    ci-sdr fast-bss-eval mir-eval==0.8.2
${python} run.py \
    --stages create_dataset collect_stats train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
rm -rf exp data

cd "${cwd}" || exit

python3 -m pip install -e '.[s2t]'

cd ./egs3/mini_an4/esp2_s2t || exit
gen_dummy_coverage
echo "==== [ESPnet3] S2T ===="
source path.sh
# No train_tokenizer: ESP2S2TSystem uses the vocabulary of the pretrained
# checkpoint.
${python} run.py \
    --stages create_dataset collect_stats train infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
rm -rf exp data downloads

cd "${cwd}" || exit
