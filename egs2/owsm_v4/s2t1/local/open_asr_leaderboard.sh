#!/usr/bin/env bash
# Evaluate an OWSM checkpoint the way the Open ASR Leaderboard does: its data loading,
# results manifests, text normalizer, WER and RTFx (huggingface/open_asr_leaderboard at
# ${leaderboard_commit}, cloned into ${leaderboard_dir}), with ESPnet decoding
# (local/eval_open_asr_leaderboard.py). One GPU job per dataset through cmd.sh's
# cuda_cmd, all at the same time; each prints its WER and RTFx at the end of its log.
#
#   local/open_asr_leaderboard.sh --model espnet/owsm_v4_medium_1B --ctc_weight 0.1
set -euo pipefail

model=espnet/owsm_v4_medium_1B
batch_size=16
beam_size=5
ctc_weight=0.0
dtype=float32
leaderboard_dir=downloads/open_asr_leaderboard
leaderboard_commit=b8062fcb25390105385e1b29c84415b9c80e8986
# <dataset repo>:<config>:<split>; an empty config for repos without one. The default
# is the leaderboard's English short-form average, without VoiceCodeBench (scored by an
# LLM judge) and the private sets.
datasets="hf-audio/open-asr-leaderboard:ami_cleaned:test
hf-audio/open-asr-leaderboard:gigaspeech_cleaned:test
hf-audio/open-asr-leaderboard:voxpopuli_cleaned_aa:test
ArtificialAnalysis/Earnings22-Cleaned-AA-chunked::test
hf-audio/open-asr-leaderboard:spgispeech:test
hf-audio/open-asr-leaderboard:urgent2024:test
VoiceArena/Monsoon_en_IN_test::test"
outdir=

. ./path.sh
. ./cmd.sh
. utils/parse_options.sh

[ -n "${outdir}" ] || outdir=exp/open_asr_leaderboard/${model##*/}_ctc${ctc_weight}_beam${beam_size}_bs${batch_size}
mkdir -p "${outdir}/logs"

if [ ! -d "${leaderboard_dir}/.git" ]; then
    git clone -q https://github.com/huggingface/open_asr_leaderboard.git "${leaderboard_dir}"
fi
git -C "${leaderboard_dir}" checkout -q "${leaderboard_commit}"
# Resolve leaderboard_dir to an absolute path so both relative and absolute
# values work for the normalizer symlink and PYTHONPATH.
leaderboard_dir=$(cd "${leaderboard_dir}" && pwd)
# Only its normalizer package goes on PYTHONPATH: the repository root also holds a
# directory per model library (transformers/, espnet/, ...) that would shadow them.
mkdir -p "${leaderboard_dir}_path"
ln -sfn "${leaderboard_dir}/normalizer" "${leaderboard_dir}_path/normalizer"
export PYTHONPATH=${leaderboard_dir}_path${PYTHONPATH:+:${PYTHONPATH}}

# Under the default local backend (run.pl), run datasets sequentially so they do
# not all contend for GPU 0 and OOM or skew RTFx; cluster backends (slurm/pbs/queue)
# submit each dataset as its own GPU job in parallel.
run_parallel=true
case "${cuda_cmd}" in
    *run.pl*) run_parallel=false ;;
esac

pids=()
failed=0
for entry in ${datasets}; do
    IFS=: read -r path config split <<<"${entry}"
    name=$(echo "${path##*/}_${config}" | tr -c 'A-Za-z0-9_\n' '_' | sed 's/_*$//')
    if "${run_parallel}"; then
        ${cuda_cmd} --gpu 1 "${outdir}/logs/${name}.log" \
            python3 local/eval_open_asr_leaderboard.py --model_id "${model}" \
                --dataset_path "${path}" --dataset "${config}" --split "${split}" \
                --batch_size "${batch_size}" --beam_size "${beam_size}" \
                --ctc_weight "${ctc_weight}" --dtype "${dtype}" \
                --output_dir "${outdir}" &
        pids+=($!)
    else
        ${cuda_cmd} --gpu 1 "${outdir}/logs/${name}.log" \
            python3 local/eval_open_asr_leaderboard.py --model_id "${model}" \
                --dataset_path "${path}" --dataset "${config}" --split "${split}" \
                --batch_size "${batch_size}" --beam_size "${beam_size}" \
                --ctc_weight "${ctc_weight}" --dtype "${dtype}" \
                --output_dir "${outdir}" || failed=1
    fi
done
for p in "${pids[@]}"; do
    wait "${p}" || failed=1
done
grep -H "^WER:" "${outdir}"/logs/*.log
exit "${failed}"
