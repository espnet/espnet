#!/usr/bin/env bash
# Prepare all data of frontia_vad_v2: the training and validation dumps, the
# augmentation lists, the test sets, and a report per corpus.
#
# The training corpora are read straight from their archives under ${VAD_CORPORA}
# (db.sh) and written into 16 kHz Omni-IO dumps, one per corpus and split, with
# labels and domains (local/v2/vad_dump.py). Outputs:
#   dump/raw/train, dump/raw/dev    all training corpora, combined, with
#                                   utt2category (domain) and domains.tsv
#   data/<corpus>_{dev,eval}         the test sets (Kaldi directories; diar.sh
#                                   stage 2 dumps them)
#   data/noise.scp, data/rir.scp     augmentation noise and room impulse responses
#   data/music.scp, data/noise_aug.scp  music and noise+effects banks (aug_banks.py)
#   dump/v2/reports/<corpus>.json    what was read, kept and left out, and why
#
# Stages:
#   0  download the corpora listed in local/v2/downloads/*.tsv (verified by size
#      and checksum; Common Voice, OpenYAP and the v1 corpora: see README.md)
#   1  v1 meeting corpora (AMI, ICSI, CHiME-6, NOTSOFAR-1) and the test sets, as
#      Kaldi directories (local/data_v1.sh); then the training splits of the
#      meeting corpora as v2 dumps (local/v2/from_kaldi.py)
#   2  augmentation lists: noise (local/v2/noise_list.py) and room impulse
#      responses (local/v2/rir_list.py)
#   3  every corpus in --corpora from its archives (local/v2/prep.py), --nshards
#      jobs each
#   4  CTC forced alignment of the transcribed corpora (label source "A") with
#      OWSM-CTC at --align_revision, one GPU job per dump (local/v2/align.py)
#   5  combine into dump/raw/{train,dev} (local/v2/combine.py) and write the
#      corpus reports (local/v2/corpus_report.py)
#   6  standard VAD benchmarks as test sets dump/raw/<set>, read from their archives
#      (local/v2/bench_test_sets.py, --bench_sets): libricss_eval, aishell5_eval
#      (AISHELL-5 is CC BY-SA: evaluation only); chime6_{dev,eval}_track2 (CHiME-6
#      U06 with the Track 2 SAD reference and UEM) and chime6_{dev,eval}_u06ann
# Each stage skips the corpora it has finished (.done / .aligned markers), so a
# stage can be rerun, or run for some corpora at a time (--corpora).
#
# Everything that changes the output is an option below or is in local/v2:
# adapters.py (corpora left out, reader options, hour caps), registry.py and
# adapters_*.py (licence filters, splits, labels), prep.py (--pack_seconds).
# --nshards also changes the output: recordings are packed within a shard.

set -e
set -u
set -o pipefail

log() {
    local fname=${BASH_SOURCE[1]##*/}
    echo -e "$(date '+%Y-%m-%dT%H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

stage=0
stop_stage=5
corpora=""            # comma separated corpus names; empty: adapters.training_corpora()
provenance_sheets=""  # directory of the provenance sheets (<corpus>.json); a corpus outside
                      # adapters.ESTABLISHED trains only with an ALLOW sheet decided by Shinji
label_source=""       # with corpora empty: only the training corpora of this label source (e.g. A)
download_jobs=8       # parallel downloads in stage 0
v1_train="ami,chime6,notsofar,icsi"
v1_test="dipco,ami_mh,alimeeting,aishell4,voxconverse,earnings21,ava_speech,ten_vad"
v1_nshards=8          # jobs per v1 corpus split in stage 1
nshards=8             # shards per corpus in stage 3 (changes the packing; keep 8)
prep_tasks=1          # stage 3 tasks (${train_cmd} JOB=1:N), each the shards of its corpora in parallel
pack_seconds=30       # recordings shorter than this are packed (training chunks: 10 s)
pack_by_group=listed  # stage 3: packs hold one group each in the corpora of adapters.PACK_BY_GROUP
                      # (listed), in those and a comma separated list of corpora, or in all
align_model=espnet/owsm_ctc_v4_1B
align_revision=6075bf3d42e6037d1ef7abd7c5558ade886e6eaa
align_min_pause=0.2         # pauses between words shorter than this are speech
align_min_word_score=-15.0  # a recording with a word scored lower is dropped
align_batch_seconds=3840    # audio per GPU forward (0: one recording at a time)
align_dtype=float32         # encoder precision of the alignment
align_use_sdpa=true         # encoder attention through scaled_dot_product_attention (same alignments, 32 % less memory)
align_tf32=false            # TF32 matrix multiplication in the alignment
align_word_timing=segmentation  # word spans: CTC segmentation's segments, "tokens" (the
                                # frames of each word's tokens) or "forced_align" (torchaudio
                                # CTC forced alignment); see local/v2/align.py
align_word_pad=0.0          # seconds added on each side of every word span (not with clip mode)
align_clip_mode=false       # align and label every transcript clip on its own (file "clips"):
                            # no merging across clips, padding clipped to the clip's edges
align_pad_start=0.0         # clip mode: seconds of speech added before every segment
align_pad_end=0.0           # clip mode: seconds of speech added after every segment
align_tasks=1               # stage 4 tasks (${cuda_cmd} --gpu 1 JOB=1:N), one GPU each
align_max_jobs=""           # stage 4 GPU tasks at once (--max-jobs-run); empty: cuda_cmd's cap
align_shards=""             # stage 4 for these shard numbers only, e.g. "0 1"; empty: all
dumpdir=dump/v2
reuse_dumpdir=""      # stage 5: also combine the corpus dumps of these directories (space
                      # separated, the first that has a corpus wins) that are not in
                      # ${dumpdir} (a label version that redoes only some corpora)
raw_dir=dump/raw      # stage 5: the combined train/dev sets (diar.sh --dumpdir is its parent)
bench_sets="libricss_eval aishell5_eval"  # stage 6: benchmark test sets (dump/raw/<set>)
exclude_corpora=""    # stage 5: comma separated corpora left out of ${raw_dir} (their dumps stay)
dev_pick=units          # stage 5: dev units of corpora split by group (local/v2/splits.py):
                        # about 2 % of the units, or one when 50 or fewer (units: v2, v2.1),
                        # or about 2 % of the hours, at most 3 % (hours: v2.2)
dev_exclude_corpora=""  # stage 5: comma separated corpora whose dev recordings are left out
                        # of ${raw_dir}/dev (their train recordings stay in train)
categories_dir=""     # stage 5: combine categories_rttm too; a corpus dump without one is
                      # mirrored here (symbolic links to its files) and backfilled there
                      # (local/v2/categories.py backfill), so the reused dumps stay as they are

log "$0 $*"
. utils/parse_options.sh
. ./path.sh
. ./db.sh
. ./cmd.sh

export VAD_PROVENANCE_SHEETS=${provenance_sheets}
[ -n "${VAD_CORPORA:-}" ] || {
    log "Set VAD_CORPORA (the root of the frontia_vad_v2 training corpora) in db.sh"
    exit 1
}
v2=local/v2

if [ -z "${corpora}" ]; then
    corpora=$(python3 -c "import sys; sys.path.insert(0, '${v2}'); import adapters; \
print(','.join(c for c in adapters.training_corpora() \
if not '${label_source}' or adapters.ADAPTERS[c].label_source == '${label_source}'))")
fi
# the corpus directories the corpora are read from
directories=$(python3 -c "import sys; sys.path.insert(0, '${v2}'); import adapters; \
print(','.join(sorted({adapters.ADAPTERS[c].directory for c in '${corpora}'.split(',') \
if adapters.ADAPTERS[c].directory})))")

if [ ${stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
    log "Stage 0: download into ${VAD_CORPORA}: ${directories}"
    # libriheavy holds the transcripts of librilight; fuss reads the FSD50K labels
    # (FSD50K.ground_truth.zip of fsd50k)
    extra=""
    [[ ",${directories}," == *",librilight,"* ]] && extra=",libriheavy"
    [[ ",${directories}," == *",fuss,"* && ",${directories}," != *",fsd50k,"* ]] &&
        extra+=",fsd50k"
    python3 ${v2}/download.py --root "${VAD_CORPORA}" \
        --corpora "${directories}${extra}" --jobs ${download_jobs}
fi

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    log "Stage 1: v1 meeting corpora and the test sets"
    # local/data_v1.sh (the v1 recipe's data.sh) also writes data/noise.scp with
    # every MUSAN file; v2's list is stage 2's, with the per-file licence filter,
    # so the v1 list is put back or removed here (run after stage 2, it replaced
    # the filtered list for the v2-v2.2 trainings)
    # data/noise.scp.stage2 already there: an earlier stage 1 failed before putting it
    # back, and data/noise.scp is that run's v1 list
    if [ -e data/noise.scp.stage2 ]; then
        rm -f data/noise.scp
    elif [ -e data/noise.scp ]; then
        mv data/noise.scp data/noise.scp.stage2
    fi
    if ! local/data_v1.sh --corpora "${v1_train},${v1_test}" --splits train,dev,eval; then
        rm -f data/noise.scp
        [ -e data/noise.scp.stage2 ] && mv data/noise.scp.stage2 data/noise.scp
        exit 1
    fi
    rm -f data/noise.scp
    [ -e data/noise.scp.stage2 ] && mv data/noise.scp.stage2 data/noise.scp
    declare -A licence=(
        [ami]="CC BY 4.0" [chime6]="CC BY-SA 4.0 (SA to be removed)"
        [notsofar]="CC BY 4.0" [icsi]="CC BY 4.0"
    )
    for corpus in ${v1_train//,/ }; do
        for split in train dev; do
            out=${dumpdir}/${corpus}/${split}
            [ -f "${out}/.done" ] && continue
            ${train_cmd} JOB=1:${v1_nshards} "${dumpdir}/log/${corpus}_${split}.JOB.log" \
                python3 ${v2}/from_kaldi.py "data/${corpus}_${split}" "${out}" \
                    --corpus "${corpus}" --domain meeting --licence "${licence[${corpus}]}" \
                    --shard "\$((JOB-1))" --nshards ${v1_nshards}
            touch "${out}/.done"
        done
    done
fi

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    log "Stage 2: augmentation noise and room impulse responses"
    mkdir -p data
    # licence-filtered MUSAN noise and music without vocals, CHiME-3 backgrounds
    # (replaces the list local/data_v1.sh wrote)
    python3 ${v2}/noise_list.py "${VAD_CORPORA}/musan" "${VAD_CORPORA}/chime3_background" \
        > data/noise.scp
    log "data/noise.scp: $(wc -l < data/noise.scp) noise files"
    if [ ! -s data/rir.scp ]; then
        python3 ${v2}/rir_list.py "${VAD_CORPORA}" data/rir > data/rir.scp.tmp
        mv data/rir.scp.tmp data/rir.scp
    fi
    log "data/rir.scp: $(wc -l < data/rir.scp) impulse responses"
    # music and effects banks with their licences (conf/tuning/*aug*.yaml):
    # data/music.scp, data/noise_aug.scp, data/aug_banks/licences.tsv
    if [ ! -s data/aug_banks/licences.tsv ]; then
        python3 ${v2}/aug_banks.py "${VAD_CORPORA}" data/aug_banks \
            --music_scp data/music.scp --noise_scp data/noise_aug.scp
    fi
    log "data/music.scp: $(wc -l < data/music.scp) music files;" \
        "data/noise_aug.scp: $(wc -l < data/noise_aug.scp) noise files"
    # every entry by its own licence: stop on SA, ND, NC or unknown
    python3 ${v2}/licence_audit.py lists "${VAD_CORPORA}" data/noise.scp data/rir.scp \
        data/music.scp data/noise_aug.scp || { log "licence audit of the lists failed"; exit 1; }
fi

if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    log "Stage 3: corpora from their archives: ${corpora}"
    mkdir -p "${dumpdir}/log"
    echo "${corpora}" | tr , '\n' > "${dumpdir}/log/prep_corpora.txt"
    ${train_cmd} JOB=1:${prep_tasks} "${dumpdir}/log/prep.JOB.log" \
        ${v2}/prep_task.sh "${dumpdir}/log/prep_corpora.txt" JOB ${prep_tasks} \
            "${VAD_CORPORA}" "${dumpdir}" ${nshards} ${pack_seconds} ${pack_by_group}
    for corpus in ${corpora//,/ }; do
        [ -f "${dumpdir}/${corpus}/.done" ] || { log "${corpus} failed: see ${dumpdir}/log"; exit 1; }
    done
fi

if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
    log "Stage 4: CTC alignment (${align_model}@${align_revision})"
    # the dump directories of --corpora with transcripts and no .aligned yet,
    # spread over --align_tasks GPU tasks
    todo=()
    for corpus in ${corpora//,/ }; do
        [ -d "${dumpdir}/${corpus}" ] || continue
        while read -r d; do
            [ -f "${d}/.aligned" ] && continue
            # --align_shards: only those shards (a corpus split over several GPU jobs)
            if [ -n "${align_shards}" ] && [[ " ${align_shards} " != *" ${d##*shard} "* ]]; then
                continue
            fi
            todo+=("${d}")
        done < <(find "${dumpdir}/${corpus}" -name text -not -path '*/before_align/*' -printf '%h\n' | sort)
    done
    # dumps to tasks by their encoder work, longest first to the lightest task
    # (local/v2/assign_tasks.py): "<task> <dump>" per line
    printf '%s\n' "${todo[@]}" | python3 ${v2}/assign_tasks.py ${align_tasks} \
        > "${dumpdir}/log/align_dumps.txt"
    max_jobs=""
    [ -n "${align_max_jobs}" ] && max_jobs="--max-jobs-run ${align_max_jobs}"
    if [ ${#todo[@]} -gt 0 ]; then
        # shellcheck disable=SC2086
        ${cuda_cmd} ${max_jobs} --gpu 1 JOB=1:${align_tasks} "${dumpdir}/log/align.JOB.log" \
            ${v2}/align_task.sh "${dumpdir}/log/align_dumps.txt" JOB ${align_tasks} \
                --model_tag "${align_model}" --revision "${align_revision}" \
                --min_pause "${align_min_pause}" \
                --min_word_score "${align_min_word_score}" \
                --batch_seconds "${align_batch_seconds}" --dtype "${align_dtype}" \
                --use_sdpa "${align_use_sdpa}" --tf32 "${align_tf32}" \
                --word_timing "${align_word_timing}" --word_pad "${align_word_pad}" \
                --clip_mode "${align_clip_mode}" --pad_start "${align_pad_start}" \
                --pad_end "${align_pad_end}" || true
    fi
    for d in "${todo[@]}"; do
        [ -f "${d}/.aligned" ] || { log "${d} is not aligned: see ${dumpdir}/log"; exit 1; }
    done
fi

if [ ${stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
    log "Stage 5: combine into ${raw_dir}/{train,dev}, and the corpus reports"
    # the corpus directories (not log, reports, or q: pbs.pl/queue.pl/slurm.pl
    # write the job scripts of the ${dumpdir}/log tasks to ${dumpdir}/q)
    corpus_dirs=$(find "${dumpdir}" -mindepth 1 -maxdepth 1 -type d \
        ! -name log ! -name reports ! -name q | sort | tr '\n' ' ')
    for reuse in ${reuse_dumpdir}; do
        # -H: a reused directory may be a symbolic link to another tree's dumps
        for d in $(find -H "${reuse}" -mindepth 1 -maxdepth 1 -type d \
                ! -name log ! -name reports ! -name q | sort); do
            [[ " ${corpus_dirs} " == *"/${d##*/} "* ]] || corpus_dirs+=" ${d}"
        done
    done
    if [ -n "${exclude_corpora}" ]; then
        kept_dirs=""
        for d in ${corpus_dirs}; do
            [[ ",${exclude_corpora}," == *",${d##*/},"* ]] || kept_dirs+=" ${d}"
        done
        log "left out of ${raw_dir}: ${exclude_corpora}"
        corpus_dirs=${kept_dirs}
    fi
    # every corpus is a v1 meeting corpus or a training corpus of the provenance gate
    # (adapters.training_corpora: NOT_USED left out, new corpora need a Shinji ALLOW)
    # shellcheck disable=SC2086
    python3 ${v2}/gate_check.py "${v1_train}" ${corpus_dirs} || exit 1
    # a transcribed dump must have been aligned
    for d in ${corpus_dirs}; do
        while read -r t; do
            [ -f "${t}/.aligned" ] || { log "${t} is not aligned: run stage 4"; exit 1; }
        done < <(find "${d}" -name text -not -path '*/before_align/*' -printf '%h\n')
    done
    combine_opts=""
    if [ -n "${categories_dir}" ]; then
        combine_opts=--categories
        mirrored=""
        for d in ${corpus_dirs}; do
            missing=$(find "${d}" -name espnet_rttm -not -path '*/before_align/*' -printf '%h\n' |
                while read -r t; do [ -f "${t}/categories_rttm" ] || echo "${t}"; done)
            if [ -z "${missing}" ]; then
                mirrored+=" ${d}"
                continue
            fi
            m=${categories_dir}/${d##*/}
            if [ ! -f "${m}/.backfilled" ]; then
                [ -e "${m}" ] && { log "${m}: incomplete mirror; remove it and rerun"; exit 1; }
                mkdir -p "${categories_dir}"
                cp -rs "$(realpath "${d}")" "${m}"
                # shellcheck disable=SC2046
                python3 ${v2}/categories.py backfill \
                    $(find "${m}" -name espnet_rttm -not -path '*/before_align/*' -printf '%h\n' | sort)
                touch "${m}/.backfilled"
            fi
            mirrored+=" ${m}"
        done
        corpus_dirs=${mirrored}
    fi
    # the final train/dev split of each recording: official splits kept, the dev
    # groups of the other corpora chosen over all their groups (local/v2/splits.py)
    # shellcheck disable=SC2086
    python3 ${v2}/combine.py "${raw_dir}" ${corpus_dirs} --dev_exclude "${dev_exclude_corpora}" \
        --dev_pick "${dev_pick}" ${combine_opts}
    if [ -n "${categories_dir}" ]; then
        # the default label map gives espnet_rttm back byte for byte
        python3 ${v2}/categories.py check --map conf/label_map/v2x.yaml \
            "${raw_dir}/train" "${raw_dir}/dev" || exit 1
    fi
    for split in train dev; do
        # diar.sh skips stage 2 for a set marked done in <raw_dir>/org/<set>
        mkdir -p "${raw_dir}/org/${split}"
        for f in wav.scp utt2num_samples espnet_rttm feats_type utt2category; do
            cp "${raw_dir}/${split}/${f}" "${raw_dir}/org/${split}/${f}"
        done
        echo "omniio 16k" > "${raw_dir}/org/${split}/.stage2_done"
        log "${raw_dir}/${split}: $(wc -l < "${raw_dir}/${split}/wav.scp") recordings"
        column -t -s $'\t' "${raw_dir}/${split}/domains.tsv"
    done
    python3 ${v2}/corpus_report.py "${dumpdir}" "${dumpdir}/reports" "${dev_pick}"
    log "corpus reports: ${dumpdir}/reports"
fi

if [ ${stage} -le 6 ] && [ ${stop_stage} -ge 6 ]; then
    log "Stage 6: benchmark test sets: ${bench_sets}"
    mkdir -p exp/bench_test_sets/log
    if [[ " ${bench_sets} " == *" chime6_"* ]]; then
        # the CHiME-6 Track 2 SAD references (local/v2/downloads/chime6_track2.tsv)
        python3 ${v2}/download.py --root "${VAD_CORPORA}" --corpora chime6_track2 --jobs 1
    fi
    printf '%s\n' ${bench_sets} > exp/bench_test_sets/sets.txt
    n=$(wc -l < exp/bench_test_sets/sets.txt)
    # shellcheck disable=SC2016
    ${train_cmd} JOB=1:${n} exp/bench_test_sets/log/bench.JOB.log \
        python3 ${v2}/bench_test_sets.py --set '$(sed -n JOBp exp/bench_test_sets/sets.txt)' \
            --root "${VAD_CORPORA}" --out dump/raw \
            --mfa "${VAD_CORPORA}/librispeech_mfa/ARCHIVES/librispeech_alignments.zip" \
            --chime6 "${CHIME6:-}" --chime6_refs "${VAD_CORPORA}/chime6_track2"
    for s in ${bench_sets}; do
        [ -f "dump/raw/${s}/.done" ] || { log "${s} failed: see exp/bench_test_sets/log"; exit 1; }
        log "dump/raw/${s}: $(wc -l < "dump/raw/${s}/wav.scp") recordings"
    done
fi

log "Successfully finished. [elapsed=${SECONDS}s]"
