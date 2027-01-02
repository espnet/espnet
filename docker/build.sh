#!/usr/bin/env bash
# Build, test and push the development images.
# 2019, Nelson Yalta
# 2019, Ludwig Kürzinger, Technische Universität München
set -euo pipefail

ubuntu_ver=24.04
cuda_ver=12.6  # The version that prebuilt/gpu.dockerfile installs
build_ver=cpu
th_ver=2.11.0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] <mode>

Modes
  build            build the base images and cpu-latest and gpu-latest from
                   the master branch on GitHub; images that exist are kept
  test             run the mini_an4 recipes of egs2 and egs3 on CPU and GPU
  push             push the images to Docker Hub
  build_and_push   build, test and push
  local            build <cpu|gpu>-latest-local from the last commit of this
                   checkout, on the base image of Docker Hub
  fully_local      like local, but also build the base image

Options
  --build-ver      cpu or gpu, for local and fully_local (default: ${build_ver})
  --ubuntu-ver     Ubuntu version, for fully_local (default: ${ubuntu_ver})
  --th-ver         PyTorch version (default: ${th_ver})
EOF
}

log() {
    echo "$(date '+%Y-%m-%dT%H:%M:%S') $*"
}

# build_image <tag> <dockerfile> [docker build options]
build_image() {
    local tag=$1 dockerfile=$2
    shift 2
    log "Building espnet/espnet:${tag}"
    docker build "$@" -f "prebuilt/${dockerfile}" -t "espnet/espnet:${tag}" .
}

# build_missing <the arguments of build_image>
build_missing() {
    if docker image inspect "espnet/espnet:$1" > /dev/null 2>&1; then
        log "espnet/espnet:$1 exists"
    else
        build_image "$@"
    fi
}

build() {
    build_missing runtime-latest runtime.dockerfile --build-arg FROM_TAG="${ubuntu_ver}"
    build_missing cuda-latest gpu.dockerfile --build-arg FROM_TAG=runtime-latest
    build_missing cpu-latest devel.dockerfile --target devel \
        --build-arg FROM_TAG=runtime-latest --build-arg TH_VERSION="${th_ver}"
    build_missing gpu-latest devel.dockerfile --target devel \
        --build-arg FROM_TAG=cuda-latest --build-arg TH_VERSION="${th_ver}" \
        --build-arg CUDA_VER="${cuda_ver}"
}

# build_local <suffix of the base image: latest or local>
build_local() {
    local base=$1 from_tag=runtime-$1
    local args=(--target devel --build-arg FROM_STAGE=builder_local
                --build-arg TH_VERSION="${th_ver}")

    if [ "${base}" = local ]; then
        build_image runtime-local runtime.dockerfile --build-arg FROM_TAG="${ubuntu_ver}"
    fi
    if [ "${build_ver}" = gpu ]; then
        if [ "${base}" = local ]; then
            build_image cuda-local gpu.dockerfile --build-arg FROM_TAG=runtime-local
        fi
        from_tag=cuda-${base}
        args+=(--build-arg CUDA_VER="${cuda_ver}")
    fi

    trap 'rm -f espnet-local.tar' EXIT
    git -C .. archive -o docker/espnet-local.tar HEAD
    build_image "${build_ver}-latest-local" devel.dockerfile \
        --build-arg FROM_TAG="${from_tag}" "${args[@]}"
}

run_tests() {
    local gpu training_config
    for gpu in -1 0; do
        log "Testing mini_an4 of egs2 with --docker-gpu ${gpu}"
        ./run.sh --docker-gpu "${gpu}" --docker-egs mini_an4/asr1 \
            --ngpu $((gpu + 1)) --asr_tag "docker_gpu${gpu}" --lm_tag "docker_gpu${gpu}"

        # The experiment directory has the name of the training config
        training_config=training_asr_transformer
        if [ "${gpu}" = 0 ]; then
            training_config=training_asr_streaming
        fi
        log "Testing mini_an4 of egs3 with --docker-gpu ${gpu}"
        ./run.sh --docker-gpu "${gpu}" --is-egs3 --docker-egs mini_an4/esp2_asr \
            --docker-extras asr \
            --stages create_dataset train_tokenizer collect_stats train infer measure \
            --training_config "conf/${training_config}.yaml" \
            --inference_config conf/inference.yaml \
            --metrics_config conf/metrics.yaml
    done
}

push() {
    local tag
    for tag in runtime-latest cuda-latest cpu-latest gpu-latest; do
        log "Pushing espnet/espnet:${tag}"
        docker push "espnet/espnet:${tag}"
    done
}

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --build-ver|--ubuntu-ver|--th-ver)
            [ $# -ge 2 ] || { echo "$1 needs a value." >&2; exit 1; }
            name=${1#--}
            printf -v "${name//-/_}" '%s' "$2"
            shift 2 ;;
        --*) echo "bad option $1" >&2; exit 1 ;;
        *) break ;;
    esac
done

if [ "${build_ver}" != cpu ] && [ "${build_ver}" != gpu ]; then
    echo "--build-ver must be cpu or gpu, not ${build_ver}." >&2
    exit 1
fi
mode=${1:-}
if [ "${ubuntu_ver}" != 24.04 ] && [ "${mode}" != fully_local ]; then
    echo "--ubuntu-ver is only for fully_local." >&2
    exit 1
fi

cd "$(dirname "$0")"
case "${mode}" in
    build) build ;;
    test) run_tests ;;
    push) push ;;
    build_and_push) build; run_tests; push ;;
    local) build_local latest ;;
    fully_local) build_local local ;;
    *) usage >&2; exit 1 ;;
esac
log "$(basename "$0") done."
