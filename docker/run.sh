#!/usr/bin/env bash
# Run a recipe of this checkout inside a development image.
set -euo pipefail

usage() {
    cat <<EOF
Usage: $(basename "$0") --docker-egs <recipe> [options] [arguments of the recipe]

  --docker-egs <recipe>      recipe directory in egs2 (egs3 with --is-egs3), e.g., an4/asr1
  --docker-gpu <ids>         GPU IDs, e.g., 0,1; -1 uses the CPU image (default: 0)
  --docker-cmd <script>      script of the recipe (default: run.sh, or run.py with --is-egs3)
  --docker-folders <dirs>    comma-separated directories to mount at the same path
  --docker-env <vars>        comma-separated environment variables, e.g., foo=x,bar=y
  --docker-extras <extras>   comma-separated extras of pyproject.toml to install, e.g., asr,st
  --docker-tag <tag>         tag of the image after cpu- or gpu- (default: latest)
  --is-egs3                  run an ESPnet3 recipe
  --is-egs2                  run an ESPnet2 recipe (default)
  --is-extras                run "make extra" of tools/Makefile in the image
  --is-local                 use the image built with "build.sh local"
  --is-root                  run as root instead of your user

The first option that is not listed here starts the arguments of the recipe.
EOF
}

docker_gpu=0
docker_egs=
docker_folders=
docker_tag=latest
docker_env=
docker_cmd=
docker_extras=
is_root=false
is_local=false
is_extras=false
egs=egs2

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --docker-gpu|--docker-egs|--docker-folders|--docker-tag|--docker-env|--docker-cmd|--docker-extras)
            [ $# -ge 2 ] || { echo "$1 needs a value." >&2; exit 1; }
            name=${1#--}
            printf -v "${name//-/_}" '%s' "$2"
            shift 2 ;;
        --is-egs2) egs=egs2; shift ;;
        --is-egs3) egs=egs3; shift ;;
        --is-root) is_root=true; shift ;;
        --is-local) is_local=true; shift ;;
        --is-extras) is_extras=true; shift ;;
        --docker*|--is-*) echo "bad option $1" >&2; exit 1 ;;
        *) break ;;
    esac
done

cd "$(dirname "$0")/.."

if [ -z "${docker_egs}" ] || [ ! -d "${egs}/${docker_egs}" ]; then
    echo "Select a recipe of ${egs} by setting --docker-egs." >&2
    exit 1
fi

if [ "${docker_gpu}" = -1 ]; then
    from_tag=cpu-${docker_tag}
else
    from_tag=gpu-${docker_tag}
fi
if [ "${is_local}" = true ]; then
    from_tag+=-local
    if ! docker image inspect "espnet/espnet:${from_tag}" > /dev/null 2>&1; then
        echo "Build the image first: ./build.sh --build-ver ${from_tag%%-*} local" >&2
        exit 1
    fi
fi

if [ "${UID}" -eq 0 ] || [ "${is_root}" = true ]; then
    user=root
    uid=0
else
    user=${HOME##*/}
    uid=${UID}
fi

# Add the user and the extras to the image. Docker reuses the cached layers
# unless the base image or the options changed.
image=espnet/espnet:${from_tag}-user-${user}${docker_extras:+-${docker_extras//,/-}}
docker build \
    --build-arg FROM_TAG="${from_tag}" \
    --build-arg THIS_USER="${user}" \
    --build-arg THIS_UID="${uid}" \
    --build-arg EXTRA_LIBS="${is_extras}" \
    --build-arg PIP_EXTRAS="${docker_extras}" \
    -t "${image}" - < docker/espnet.dockerfile

container=espnet_${from_tag%%-*}_$(date '+%Y%m%dT%H%M%S')_$$
# -e without a value passes the variable of the host, if it is set
run_args=(--rm --name "${container}" -w "/espnet/${egs}/${docker_egs}"
          -v /dev/shm:/dev/shm -e HTTP_PROXY -e http_proxy)
for dir in "${egs}" espnet espnet2 espnet3 test utils; do
    run_args+=(-v "${PWD}/${dir}:/espnet/${dir}")
done
if [ "${docker_gpu}" != -1 ]; then
    # docker needs the double quotes to accept more than one ID
    run_args+=(--gpus "\"device=${docker_gpu}\"")
fi
IFS=, read -ra folders <<< "${docker_folders}"
for folder in ${folders[@]+"${folders[@]}"}; do
    run_args+=(-v "${folder}:${folder}")
done
IFS=, read -ra envs <<< "${docker_env}"
for env in ${envs[@]+"${envs[@]}"}; do
    run_args+=(-e "${env}")
done

if [ "${egs}" = egs3 ]; then
    script=". ./path.sh && python ${docker_cmd:-run.py} \"\$@\""
else
    script="./${docker_cmd:-run.sh} \"\$@\""
fi
if [ "${user}" = root ]; then
    # Let the user of the host access the files that root created
    script+="; status=\$?; chmod -R 777 .; exit \${status}"
fi

# The container runs in the background so that Ctrl-C can remove it
trap 'docker rm -f "${container}"' INT TERM
docker run "${run_args[@]}" "${image}" bash -c "${script}" bash "$@" &
wait $!
