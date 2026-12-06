# ESPnet3 components

See [shared contributor guidance](../../AGENTS.md) and inspect `espnet3/components/`
for current modules. Components are reusable building blocks; stage orchestration
belongs in [Systems](../systems/AGENTS.md), and work distribution belongs in
[parallel execution](../parallel/AGENTS.md).

## Data

Data components organize configured datasets, instantiate recipe-provided
`Dataset`/`DatasetBuilder` implementations, and build the iterators consumed by
training and inference. Preserve the loader and iterator contracts when changing
batching or sharding. A recipe sample should contain only fields the configured
model and preprocessor consume; trace the sample through its full path before
adding metadata.

`DataLoaderBuilder.build()` selects the iterator-factory path when
`dataloader.<mode>.iter_factory` is configured; its `_target_` names the factory
class. The standard-loader path currently constructs `torch.utils.data.DataLoader`
directly. If a task needs a distinct DataLoader class, add an explicit config
class path and a corresponding selection branch in `DataLoaderBuilder` rather
than silently substituting it in a recipe. Preserve the existing default and
train/valid behavior, and cover both selection and iteration in focused tests.

Dataset item declarations are runtime contracts. Read
[`espnet3/contract/`](../../contract/) and `components/data/base_dataset.py`
before changing them: implement recipe datasets with `BaseDataset`, declare
their `fields` as `Field` tuples, and make returned items satisfy those field
names and kinds. Update the declaration, dataset implementation, configs, and
contract tests together when the sample interface changes.

Recipe-specific source preparation and cache generation belong in the recipe's
dataset builder. Shared code should remain corpus-agnostic and expose any new
configuration behavior through a tested contract.

## Modeling and training

The Lightning module owns model steps and optimization behavior. Keep optimizer
and scheduler configuration consistent with the single- and multi-optimizer
paths, and validate incompatible combinations before training starts. Trainer
construction translates the `trainer:` config and combines user callbacks with
ESPnet defaults; do not assume a callback or stage is enabled unless the config
or implementation shows it.

Checkpoint selection, averaging, logging, and EMA are callback concerns. When
changing checkpoint or metric behavior, inspect both callback code and the
trainer that constructs it.

## Metrics and optimization

Metrics implement the shared metric contract and consume explicit input paths;
keep their names and input aliases aligned with metrics configs and inference
outputs. Prefer established external implementations for correctness-critical
metrics when available; otherwise follow the existing ESPnet implementation
and tests. For audio metrics that VERSA provides (SI-SNR/SDR, PESQ, STOI,
pseudo-MOS), configure the shared `espnet3.components.metrics.versa.VersaMetric`
in the recipe's `metrics.yaml` instead of adding a System-specific metric.

Every metric class must inherit the current `BaseMetric` and support both uses:

1. The inherited `__call__` reads the declared SCP inputs for the `measure`
   stage, updates metric state, and returns the computed values.
2. `update` and `compute` work independently on in-memory batches so a training
   callback can accumulate and calculate the same metric without SCP files.
   Register state through the base contract so `reset` clears it correctly.

A subclass does not need to override `__call__` to keep a row's utterance id
for `write_artifacts`, or to parse a declared `number` input's SCP string
before `update` sees it: `__call__` itself keeps `data` as `_scored_data`
while it runs, and coerces a `number`-kind SCP value with `float` before
it reaches `update`. The one narrow exception is a metric whose scoring
itself does file I/O under `output_dir` (an external-process scorer, such
as VERSA's), because that needs the output directory before `compute` runs,
not after it, the way `write_artifacts` assumes; such a metric may override
`__call__`, documenting why in its own docstring.

Test the SCP-based call and incremental updates against the same expected
results, including multiple batches and reset between independent runs.

Optimizers and schedulers are normally selected by Hydra targets. Add a shared
implementation only when existing framework or PyTorch options cannot express
the behavior. Avoid maintaining an inventory of every class or module here;
the package source and tests are the index.

Add focused tests under `test/espnet3/components/` for changed contracts, config
validation, and distributed behavior. Use the relevant integration checks from
the [CI guide](../../ci/AGENTS.md) when a component changes stage behavior.
