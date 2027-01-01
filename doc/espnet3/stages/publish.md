---
title: ESPnet3 Publication Stages
author:
- name: "Masao Someki"
- name: "Elias Naske"
date: 2026-05-26
---

# ESPnet3 Publication Stages

The publication stage packages a trained model for distribution, and
optionally uploads it to Hugging Face Hub.

This is a two-step process:

| Step           | Description                        | Implementation                              |
| -------------- | ----------------------------------- | -------------------------------------------- |
| `pack_model`   | Builds a self-contained bundle.     | `espnet3.utils.publication_utils.pack_model`  |
| `upload_model` | Uploads the bundle to Hugging Face. | `espnet3.utils.publication_utils.upload_model`|

## 1. Run

`pack_model` selects artifacts from an existing experiment tree. The training
node supplies the model/checkpoint identity; one or more completed metrics
leaves may be selected for publication:

```bash
python run.py --stages pack_model \
  --training_config conf/tuning/training_e_branchformer.yaml \
  --inference_config conf/inference.yaml \
  --metrics_config conf/metrics.yaml \
  --publication_config conf/publication.yaml
```

The publication config may list several `pack_model.results` paths. The first
selected metrics leaf is the primary result and is copied to bundle-root
`metrics.json`; additional results are kept under `results/`. Select the
inference branch explicitly as well when its config should be bundled.
Add `upload_model` to `--stages` to also push the bundle to Hugging Face Hub:

```bash
python run.py --stages pack_model upload_model \
  --training_config conf/tuning/training_e_branchformer.yaml \
  --publication_config conf/publication.yaml
```

## 2. Configuration

The stage is configured in `conf/publication.yaml`, under the `pack_model`
and `upload_model` sections:

| Section                                  | Description                                                     |
| ----------------------------------------- | ---------------------------------------------------------------- |
| `pack_model.out_dir`                      | output bundle directory (default `${exp_dir}/model_pack`)         |
| `pack_model.allow_overwrite`               | overwrite an existing `out_dir` (default `false`)                 |
| `pack_model.results`                       | ordered metrics leaf directories/files to publish                  |
| `pack_model.include`, `exclude`            | extra paths to copy, and patterns skipped during the bulk copy   |
| `pack_model.files`, `yaml_files`           | named artifacts, always copied and registered in `meta.yaml`      |
| `pack_model.include_model_detail`          | include `repr(model)` in the README                               |
| `pack_model.readme`                       | README template path                                              |
| `upload_model.hf_repo`                     | target Hugging Face repo, e.g. `espnet/my-model`                  |
| `upload_model.update`                      | allow uploading over an existing repo (default `false`)          |

For a full list of options, see [Publication Configuration](../config/publish_config.html).

## 3. `pack_model`

`pack_model` builds the bundle in this order:

1. **Bulk copy** — copies `${exp_dir}` into the bundle, then each path in
   `include`. `exclude` patterns apply only to this step. With
   `model.normalize: global_mvn`, the statistics file named by
   `model.normalize_conf.stats_file` in the training config is copied too.
2. **Named artifacts (`files`)** — copies each entry individually and
   registers it in `meta.yaml`; `exclude` does not apply here.
3. **Named YAML artifacts (`yaml_files`)** — same as `files`, but paths
   inside the YAML are rewritten to bundle-relative form.
4. **Configs** — the training/inference/metrics/publication configs are
   written into `conf/` with paths rewritten to be bundle-relative.
5. **`meta.yaml`** is written at the bundle root, recording the copied
   `files`/`yaml_files` and other bundle metadata consumed by
   `InferenceModel.from_packed()`.

Add recipe-local Python code to `pack_model.include` when the packed
`conf/inference.yaml` refers to it.

::: important
`pack_model.allow_overwrite: true` runs an unguarded `shutil.rmtree(out_dir)`
before repacking. Keep `out_dir` pointed at a dedicated subdirectory such as
the default `${exp_dir}/model_pack` — never at `exp_dir` or the recipe root
itself — since nothing currently checks that `out_dir` isn't an ancestor of
`exp_dir`
([`publication_utils.py`](https://github.com/espnet/espnet/blob/master/espnet3/utils/publication_utils.py)'s
`pack_model`).
:::

A typical packed bundle looks like:

```text
model_pack/
├── conf/
│   ├── training.yaml
│   ├── inference.yaml     # only if --inference_config was passed
│   ├── metrics.yaml       # only if --metrics_config was passed
│   └── publication.yaml
├── exp/            # copied `exp_dir` contents (checkpoints, logs, ...)
├── src/            # if included via `pack_model.include`
├── metrics.json    # primary selected metrics leaf
├── results/        # optional additional selected metrics leaves
├── meta.yaml
└── README.md
```

## 4. Packaged model inference

The external consumer of a packed bundle is
`espnet3.publication.InferenceModel`:

```python
from espnet3.publication import InferenceModel

# From a local directory produced by pack_model:
model = InferenceModel.from_packed("exp/my_run/model_pack")

# From a model uploaded to Hugging Face Hub via upload_model:
model = InferenceModel.from_pretrained("espnet/my-model")

result = model(audio_array)
batch_result = model.forward_batch([audio_a, audio_b])
```

`InferenceModel` loads the packed `conf/inference.yaml` (located through
`meta.yaml`), reconstructs the configured provider/runner backend, and applies
the inference contract for validation and processing (resample, channel check,
output validation). It then calls the same optional recipe `output_fn` used during inference for legacy recipes. Set
`trust_user_code=True` when the packed `inference.yaml` references bundled
`src.*` modules (e.g., custom kinds/normalizers via `contract.imports`); the
bundle root is then added to `sys.path`.

With the default `trust_user_code=False`, a bundle may build only the classes
listed in `espnet3.utils.untrusted_targets.UNTRUSTED_ALLOWED_TARGETS`: the
ESPnet2 inference backends in `espnet2.bin` (ASR, transducer ASR, S2T,
classification, codec), `InferenceProvider`, and the runners that format their
outputs. Hydra calls every `_target_` with arguments the bundle chooses, and
ESPnet3 system backends such as F5-TTS, LACE and SNOAR rebuild their models
from further bundled configs, so their bundles load only with
`trust_user_code=True`. The README usage example `pack_model` writes never
sets the flag: trusting a bundle's publisher is the reader's decision, and
`InferenceModel` refuses a bundle that needs it with an error that says how to
load it. The `dataset` block of `inference.yaml` is removed
before an untrusted bundle is built, since `InferenceModel` never uses it.
Hydra `_args_` and `_partial_` are refused. While the model is built,
every training config and model file the ESPnet2 backend reads, including the
`config.yaml` it picks next to the model file, must lie in the bundle once
resolved the way the operating system opens it, and that resolved path is the
one read (a Hugging Face snapshot file may link into its own blob store),
and the training configs may not select S3PRL, whose upstreams evaluate
strings from the checkpoint they load.

## 5. `upload_model`

`upload_model` uploads `pack_model.out_dir` to Hugging Face Hub.

Required field:

- `publication_config.upload_model.hf_repo`

The packed directory must already exist (run `pack_model` first). By
default `update: false`, so uploading over an existing repo raises an
error; set `upload_model.update: true` to upload over it.

## Related pages

**Stage API:** [`pack_model`](../../guide/espnet3/utils/pack_model.html),
[`upload_model`](../../guide/espnet3/utils/upload_model.html), and
[`InferenceModel`](../../guide/espnet3/publication/InferenceModel.html).
Run these after [training](./train.html), normally after [measurement](./metrics.html);
then use [demo packaging](./demo.html) when publishing an interactive UI.

<DocCards :cols="3">
  <DocCard
    title="Publication configuration"
    desc="All options for configuring the publication stage"
    icon="tabler:file-code"
    href="../config/publish_config.html"
  />
</DocCards>
