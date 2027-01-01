#!/usr/bin/env bats

# With --download_model, a pipeline script links the files of the downloaded
# model into its experiment directory, and the later stages read config.yaml
# there. espnet_model_zoo returns config.yaml for a Zenodo archive and
# config.resolved.yaml for a Hugging Face model.

setup() {
    repo=$(cd "$BATS_TEST_DIRNAME/../.." && pwd)
    cd "$BATS_TEST_TMPDIR" || return 1
    mkdir bin
    # Print the file list in the format of espnet_model_zoo_download.
    cat << 'EOS' > bin/espnet_model_zoo_download
#!/usr/bin/env bash
cat "$FILE_LIST"
EOS
    chmod +x bin/espnet_model_zoo_download
    PATH=$PWD/bin:$PATH
}

# download_block <script>: print the "if" block that downloads the model
download_block() {
    awk '
        /^ *if \[ -n "\$\{download_model\}" \]; then$/ {
            indent = $0; sub(/if.*/, "", indent); block = ""; inside = 1
        }
        inside && ($0 == indent "fi" || index($0, indent "elif ") == 1) {
            if (block ~ /espnet_model_zoo_download/) { print block "fi"; exit }
            inside = 0
        }
        inside { block = block $0 "\n" }
    ' "$1"
}

# check_links <config file name>: run the block of every pipeline script
check_links() {
    n=0
    for script in $(cd "$repo" && grep -l 'espnet_model_zoo_download.*config\.txt' egs2/TEMPLATE/*/*.sh egs2/galaxy/vs2t1/vs2t.sh); do
        echo "$script"
        work=$PWD/work/$script
        mkdir -p "$work/zoo/lm"
        download_block "$repo/$script" > "$work/block.sh"
        [ -s "$work/block.sh" ]

        # Return a file for each name that the script looks up.
        list=
        for key in $(grep -o "'[a-z0-9_]*': '" "$work/block.sh" | cut -d"'" -f2); do
            case $key in
                lm_file) file=$work/zoo/lm/model.pth ;;
                lm_train_config) file=$work/zoo/lm/$1 ;;
                *_file) file=$work/zoo/model.pth ;;
                *train_config) file=$work/zoo/$1 ;;
                *) false ;;
            esac
            echo "$key" > "$file"
            list+="'$key': '$file', "
        done
        echo "{${list%, }}" > "$work/files.txt"

        FILE_LIST=$work/files.txt bash -euo pipefail -c '
            log() { :; }
            expdir=$1/exp download_model=user/model last_iter_ssl_model=
            . "$1/block.sh"
        ' _ "$work"

        exp=$work/exp/user/model
        grep -q 'train_config$' "$exp/config.yaml"
        [ -e "$exp/model.pth" ]
        if grep -q lm_train_config "$work/block.sh"; then
            [ "$(cat "$exp/lm/config.yaml")" = lm_train_config ]
            [ -e "$exp/lm/model.pth" ]
        fi
        n=$((n + 1))
    done
    echo "$n scripts"
    [ "$n" -gt 0 ]
}

@test "--download_model links the config of a Hugging Face model as config.yaml" {
    check_links config.resolved.yaml
}

@test "--download_model links the config of a Zenodo model as config.yaml" {
    check_links config.yaml
}
