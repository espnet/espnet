# ESPnet document generation

## Install

We use [sphinx](https://www.sphinx-doc.org) to generate HTML documentation.

```sh
# Clean conda env for docs
$ cd <espnet_root>
$ conda create -p ./envs python=3.10
$ conda activate ./envs

# Requirements
$ pip install -e ".[all]"
$ pip install -e ".[doc]"
$ conda install conda-forge::ffmpeg
$ conda install conda-forge::nodejs==22.6.0
```

If you used the above clean conda environment, you have write your own `. tools/activate_python.sh`.
The example will be:
```sh
#!/usr/bin/env bash

# You might check $CONDA_EXE to find the <conda_root>
. <conda_root>/miniconda/etc/profile.d/conda.sh && conda activate <espnet_root>/envs
```

## Docstring style check

`ci/test_ruff.sh` checks docstrings with ruff's pydocstyle rules (`D`). They apply in full to
`espnet3/` and `splet/`; `espnet2/`, `test/` and `utils/` are held to the layout rules D205,
D209, D210 and D212 only. The rules are in `[tool.ruff]` in `pyproject.toml`.

```bash
bash ci/test_ruff.sh
```

## Generate HTML

You can generate and test the webpage using sphinx Makefile.
```sh
$ cd <espnet_root>
$ ./ci/doc.sh
$ npm run docs:dev
```

## Deploy

When your PR is merged into `master` branch, our [CI](https://github.com/espnet/espnet/blob/master/.github/workflows/publish_doc.yml) will automatically deploy your sphinx html into https://espnet.github.io/espnet/.
