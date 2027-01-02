## Docker

This page covers the development images, which exist to run recipes and to
train. Running a *published* model on an audio file needs none of that: the
`espnet/espnet:inference-cpu-latest` and `espnet/espnet:inference-gpu-latest`
images are one `docker run` and no checkout. The
three images, and what each is for, are listed in
[docker/README.md](https://github.com/espnet/espnet/tree/master/docker/README.md).

### Execute in docker
To run a recipe inside a docker container, execute `run.sh` located inside the `docker` directory.
It downloads the requested image, adds your user to it, and runs the recipe's own `run.sh` with the GPU, the recipe, and the outside directories given by the following options:
```sh
$ cd docker
$ ./run.sh --docker-gpu 0 --docker-egs chime4/asr1 --docker-folders /export/corpora4/CHiME4/CHiME3 --ngpu 1
```
`--docker-egs` is a recipe in `egs2`. For the ESPnet3 recipes in `egs3`, see [below](#espnet3-recipes). `./run.sh --help` lists all options.

The options for docker itself have the prefix `--docker` (e.g., `--docker-gpu`, `--docker-egs`, `--docker-folders`) or `--is` (e.g., `--is-root`, `--is-local`). They come first; everything after them is passed to the recipe.
All docker containers are executed using the same user as your login account. If you want to run the docker in root access, add the flag `--is-root` to command line. In addition, you can pass any environment variable using `--docker-env` (e.g., `--docker-env "foo=path"`)

### Using GPU-based containers

`--docker-gpu` takes the GPU ID, and the image is `espnet/espnet:gpu-latest` (CUDA 12.6). The CUDA version is not an option. The host needs the NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

You can run any bash script of the recipe using `--docker-cmd`:
```sh
$ cd docker
$ ./run.sh --docker-gpu 0 --docker-egs chime4/asr1 --docker-cmd foo.sh --arg_1 <arg_1> --arg_2 <arg_2>
```
The arguments for the desired script should follow the docker arguments. `run.sh` is the default script to be executed.

Multiple GPUs should be specified with the following options:
```sh
$ cd docker
$ ./run.sh --docker-gpu 0,1,2 --docker-egs chime6/asr1 --docker-folders /export/corpora/CHiME6 --ngpu 3
```
Note that all experimental files and results are created under the normal recipe directories (`egs2/<recipe>/`).

Multiple folders and environment variables should be specified with commas and without spaces:
```sh
$ cd docker
$ ./run.sh --docker-gpu 0 --docker-egs chime4/asr1 --docker-folders /export/corpus/CHiME4,/export/corpus/LDC/LDC93S6B,/export/corpus/LDC/LDC94S13B --docker-env "foo=path,bar=path" --ngpu 1
```
Each folder is mounted at the same path inside the container.

Remember that for some recipes, you first need to download the corpus before running the experiments, such as CHiME, WSJ, and LDC corpora. Set the directories where these were downloaded in the `db.sh` of the recipe (e.g., `CHIME4=/<dir_where_chime4_was_downloaded>/CHiME4/CHiME3`), and give the same directories to `--docker-folders`.

### Using CPU-based container

You can train a model in CPU using the following command:
```sh
$ cd docker
$ ./run.sh --docker-gpu -1 --docker-egs an4/asr1 --ngpu 0
```

### ESPnet3 recipes

Add `--is-egs3` to run a recipe in `egs3`. It sources the recipe's `path.sh` and runs its `run.py`, or the Python script given by `--docker-cmd`:
```sh
$ cd docker
$ ./run.sh --docker-gpu 0 --is-egs3 --docker-egs mini_an4/esp2_asr --docker-extras asr \
    --stages create_dataset train_tokenizer collect_stats train infer measure \
    --training_config conf/training_asr_transformer.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

The images contain the packages for training (the `train` extra in `pyproject.toml`), but not those of each task. `--docker-extras` adds other extras, separated by commas, e.g., `--docker-extras asr,st`. ASR needs `asr` for the WER and CER of the `measure` stage. The option also works for the recipes in `egs2`.


### Local builds

When building the docker container on a local machine, the espnet source is downloaded from the github espnet master branch.
However, in some cases, "local" builds are preferable, that are built based on the source code from the local repository:

1. After writing own modifications on the espnet code, the build environment, etc., and to test it in the docker container. Prebuilt docker containers do not import these.

2. Reproducibility: It is possible to go back to an espnet version at a certain commit and test the neural network with an older version of a library.

The script `build.sh` supports making local builds for this purpose. During the docker build process, the local espnet source code is imported through a git archive based on git HEAD (the previous commit), and copied over within a file.

`local` starts from the base image on Docker Hub, which already contains a Kaldi installation: `espnet/espnet:runtime-latest` for the CPU and `espnet/espnet:cuda-latest` for the GPU. `./build.sh --help` lists all options, which come before the mode:
```sh
$ ./build.sh --build-ver cpu local
$ ./build.sh --build-ver gpu local
```

`fully_local` also builds the base image, from `prebuilt/runtime.dockerfile` (Ubuntu 24.04 by default, see `--ubuntu-ver`):
```sh
$ ./build.sh --build-ver cpu fully_local
```

The images are named `espnet/espnet:cpu-latest-local` and `espnet/espnet:gpu-latest-local`. Add the flag `--is-local` to start them with `run.sh`, e.g., for the GPU image:
```sh
$ ./run.sh --is-local --docker-gpu 0 --docker-egs an4/asr1 --ngpu 1
```


### Tags

The current images are based on Ubuntu 24.04:

- `runtime-latest`: Base image for ESPnet. It includes libraries and Kaldi installation.
- `cuda-latest`: `runtime-latest` with CUDA 12.6.
- `cpu-latest`: Image to execute only in CPU.
- `gpu-latest`: Image to execute recipes with GPU support.

### Deprecated

Two images based on Ubuntu 18.04 from 2020 remain on Docker Hub. They are no longer updated, and `run.sh` does not use them:

- `gpu-cuda10.1-cudnn7-u18`
- `gpu-cuda10.0-cudnn7-u18`
