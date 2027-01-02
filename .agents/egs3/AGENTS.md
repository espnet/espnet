# `egs3/` recipes

See [the shared contributor guide](../AGENTS.md) for cross-cutting conventions
and [the systems guide](../espnet3/systems/AGENTS.md) for System boundaries.
This guide keeps the recipe-creation workflow and the important contracts; for
current filenames and implementation details, inspect the referenced recipes
and source rather than maintaining a second exhaustive inventory here.

## Start from the right reference

For a new, full-scale ASR recipe using a standard System, use
[`egs3/librispeech_100/esp2_asr/`](../../egs3/librispeech_100/esp2_asr/) as the
primary working reference. It demonstrates a real corpus-specific `dataset/`,
self-contained configs, a thin `run.py`, and runnable stage commands. For a
small, fast CI fixture, inspect
[`egs3/mini_an4/esp2_asr/`](../../egs3/mini_an4/esp2_asr/); it is not a
substitute for a full-scale recipe. [`egs3/TEMPLATE/`](../../egs3/TEMPLATE/)
contains starter configs and shared run helpers, but is not a runnable recipe.
Check the current tree for a closer task-family or data-loading example when
LibriSpeech is not a good fit.

## Recipe structure and boundaries

A shipped recipe normally lives at `egs3/<corpus_name>/<system_name>/`. The
recipe owns corpus-specific preparation, dataset loading, configs, and local
helpers. A System owns reusable staged pipeline behavior. Use an existing
System whenever it provides the needed stages; add a recipe-local System only
for genuinely recipe-specific behavior. Put behavior shared by multiple
recipes in `espnet3/`, not in one recipe's `src/`.

Follow the existing README templates and conventions:

- System documentation: `egs3/TEMPLATE/<system>/README.md`.
- Recipe documentation: follow the recipe README structure below and the
  [LibriSpeech 100h example](../../egs3/librispeech_100/esp2_asr/README.md).
- Published model card: `egs3/TEMPLATE/<system>/src/hf_model_readme.md`.
- Hugging Face Space README: `egs3/TEMPLATE/<system>/src/hf_demo_readme.md`.

Every System TEMPLATE that supports publication must provide its model card
template and reference it from `conf/publication.yaml`. Include a copyable
`InferenceModel.from_pretrained()` example with inputs and outputs matching the
System's inference contract. Every System TEMPLATE that supports a demo must
provide its Space README template with local launch commands and reference it
from `conf/demo.yaml`. Keep these shared templates in `egs3/TEMPLATE/<system>/src/`;
use a recipe's `src/` for a README template only when the recipe needs its own
additional content. Do not duplicate the shared templates in each recipe.

Keep the recipe layout recognizable:

```text
egs3/<corpus_name>/<system_name>/
  conf/                 # training.yaml, inference.yaml, metrics.yaml, etc.
                        # variants use names such as training_*.yaml
  dataset/
    __init__.py
    builder.py          # source download/preparation and task-ready cache
    config.yaml         # corpus paths, URLs, environment variables, splits
    dataset.py          # recipe Dataset implementation
  src/
    __init__.py
    *.py                # recipe-specific, config-wired helpers
  run.py
  path.sh
  README.md
```

Use stage nouns for config filenames (`training.yaml`, `inference.yaml`,
`metrics.yaml`) and keep variants identifiable with a suffix. The TEMPLATE
sets `exp_tag: ${self_name:}`, so a variant's experiment directory already
follows its filename; override `exp_tag` only for a deliberately shorter name,
and use that name in the README results and publication configs. Keep both
`dataset/` and `src/` importable with their `__init__.py` files so recipe
datasets and config-wired helpers can be resolved by Python.

The LibriSpeech reference is a useful guide to how the pieces fit together:

- `dataset/` contains the corpus builder and `torch.utils.data.Dataset`.
- `conf/` contains stage configs such as `training.yaml`, `inference.yaml`,
  and `metrics.yaml` (plus publication/demo configs where used).
- `src/` contains recipe-specific helpers wired by config.
- `run.py` dispatches stages; `path.sh` sets up the checkout environment; and
  `README.md` documents data preparation and runnable commands.

Keep recipe configs self-contained: do not make one recipe's Hydra `defaults`
silently supply another recipe's settings. Use block-style YAML mappings, not
flow-style one-line mappings, for any mapping with content (`{"factor": 0.9}`
must be written as nested `factor: 0.9`). The one exception is a mapping that
is intentionally empty by default (`fit: {}`, `create_dataset: {}`): block
style cannot express an empty mapping at all, and these stay present (not
omitted) so a recipe author can see the key, read its own comment, and add
entries under it, rather than needing to know it from the Python source. Keep
the README name exactly `README.md`.

## Creating a recipe

For a new shipped recipe, copy the closest working recipe (for standard ASR,
start with `egs3/librispeech_100/esp2_asr/`) into
`egs3/<corpus_name>/<system_name>/`, then adapt corpus-specific code and
settings. Inspect imports from `egs3.TEMPLATE` and `path.sh`: a copied recipe
may still depend on helpers in this checkout and is not automatically
standalone. Run the baseline/reference recipe first when feasible, so errors
introduced by the new data path are distinguishable from environment issues.

### Dataset implementation

Corpus-specific work usually belongs in `dataset/`. Its `__init__.py` must
expose the exact names `Dataset` and `DatasetBuilder` (they may alias
corpus-specific class names), because `BaseSystem.create_dataset()` resolves
those names. Follow the reference recipe's exports and the current
`DatasetBuilder` contract in
[`espnet3/components/data/dataset_builder.py`](../../espnet3/components/data/dataset_builder.py).
Recipe `Dataset` classes should inherit `BaseDataset` and declare the item
schema with `fields = (Field(...), ...)`. Every returned sample must include
the required declared fields with values matching their kinds; optional fields
must be marked optional in the declaration. See
[`espnet3/contract/data.py`](../../espnet3/contract/data.py) and the mini_an4
dataset for the working pattern. When adding or changing sample fields, update
the contract declaration and focused dataset/contract tests along with the
model, preprocessor, and metrics configs that consume them.

The builder separates raw-source availability from task-ready artifacts:

- `is_source_prepared` / `prepare_source` check for and obtain the raw corpus.
- `is_built` / `build` check for and create any manifests or converted data
  needed by the Dataset.

The `is_*` methods must be cheap, side-effect-free existence checks. Do not
download, create directories, or write caches in them. `prepare_source` should
download/extract data when appropriate, or clearly tell users how to obtain and
place data that cannot be redistributed. `build` should only create
task-ready artifacts. Keep these responsibilities separate; inspect the
LibriSpeech builder for a raw-layout passthrough and mini_an4 for a
manifest-building example. Prefer shared helpers in `espnet3.utils` for
downloads and extraction over ad-hoc network/archive code.

Training samples should contain only fields consumed by the model and
preprocessor. In inference datasets, expose scoring metadata such as `utt_id`,
`reco`, or reference labels only when the metrics config reads those columns via
`dataset:<column>`; keep them out of `input_key` and training batches unless the
model or preprocessor consumes them. Trace each field through the actual
training, inference, and metrics paths before adding it, because unsupported
training fields can break downstream consumers. Put corpus paths, split names,
and other builder-specific settings in `dataset/config.yaml` when that matches
the existing recipe pattern, and load them using the shared config helper
rather than hard-coding them in builder logic.

Code that depends on one corpus or one recipe's data layout (a corpus cache
builder, a recipe-specific remixing dataset) belongs in that recipe's
`dataset/` package, not in the System. A second dataset class a recipe needs,
such as a whole-recording dataset for `infer`, is exported from the recipe's
`dataset/` package and named by its class path in `data_src`
(`egs3.<corpus>.<system>.dataset.<ClassName>`) rather than through an alias
module.

External dataset libraries (for example Lhotse or Hugging Face Datasets) can
be used behind a normal importable `Dataset` class selected through the
recipe's `data_src` config. Check the current dataset module-loading code and a
working recipe before adding framework support; a recipe-local adapter is
often sufficient.

### Dataset and Builder tests

Follow the [ESPnet3 recipe data test policy](../../CONTRIBUTING.md#espnet3-recipe-data-tests)
when writing or reviewing Dataset and Builder tests.

### Configs, helpers, and stage dispatch

Start from the corresponding configs in the working reference or
`egs3/TEMPLATE/<system_name>/conf/`, then update the dataset source, tokenizer,
model, and recipe-specific settings. Check how the config is instantiated
before changing Hydra `_target_`, `_recursive_`, or interpolation behavior.
Keep each experiment understandable from its own YAML. Put tunable default
values in the appropriate TEMPLATE config and let recipes override them; do
not hide recipe or run defaults in module-level global variables.

Keep `run.py` as a thin dispatcher, following the selected System's working
recipe and the helpers under `egs3/TEMPLATE/`. Use the existing System class
and default stages whenever possible. If a genuinely recipe-specific stage is
needed, implement it in `src/system.py`, pass that System from `run.py`, and
follow the shared guidance for adding and testing stages. Do not add a wrapper
System just to pass config or select a model.

Helpers in `src/` should be added only when the recipe needs them and should
remain config-wired. Examples include custom inference-output construction,
training-text collection for a tokenizer, or a recipe-specific demo app. Check
the working recipe's call sites and the target interface before implementing
one; do not assume every recipe needs these hooks.

### Stage directories

Stage outputs are nested as `exp_dir/inference_dir/metrics_dir`, and a completed
stage cannot run again. When adding or updating a recipe:

- Do not set `exp_tag` or `exp_dir` in `inference.yaml`, `metrics.yaml`, or
  `publication.yaml`; they come from the training run. A recipe without a
  training config sets `exp_dir` in `inference.yaml`.
- Set `pack_model.results` in `publication.yaml` to the metrics directories to
  publish, or to `[]`. Scores are in `${metrics_dir}/metrics.json`.
- List each stage once per run in the README.
- Run `pytest test/egs3/test_recipe_stage_layout.py -k "<corpus>/<system>"`. It
  checks the nesting and `results`, and runs the README commands with empty
  stages.

See [the migration guide](../../doc/espnet3/stages_migration.md), section 7, to
update a recipe or open PR written for the older layout.

### README and validation

Use the following structure in each recipe's `README.md`: a `# <corpus>
<system> recipe` title, `## Data Preparation`, `## Commands`, and `## Results`.
Describe how to obtain or locate the corpus under data preparation. Show
copy-pasteable stage commands under commands, grouped by configuration when
needed. Under results, list each model configuration in its own `###` section
with its config paths, evaluation results, checkpoint and decoding settings,
and a pretrained model link when available. If a result or pretrained model is
unavailable, say so rather than inventing one. Identify results obtained with a
different version or configuration and do not claim they reproduce the current
config without verification.

Commands should run from the documented directory, source `path.sh` where
needed, and prepare the dataset before stages that consume it. Keep `path.sh`
portable and avoid machine-specific paths or resource settings.

Add focused tests for non-trivial dataset preparation and recipe helpers. Run
the closest existing recipe test and relevant shared tests. Before committing
recipe changes, inspect YAML, Python, shell, and README files for hard-coded
local paths, credentials, and host-specific worker settings; resolve paths via
config/environment variables or documented overrides instead.
