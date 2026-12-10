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

Inherit from `BaseMetric`. Implement `update()` to accumulate a batch and
`compute()` to return scores from the accumulated state. Register metric
state with `add_state()` so `reset()` clears it. Training callbacks can call
`update()` and `compute()` directly on in-memory batches.

For SCP-based scoring in `measure`, use the inherited `__call__()`. It reads
the SCP inputs and converts values declared as `number` to floats before
passing them to `update()`.

Use `write_artifacts()` for reports written after scoring. If a report needs
utterance IDs, read them from the original SCP files with
`self.iter_inputs(self._scored_data, "hyp")`, where `"hyp"` is an example
input alias.

Override `__call__()` only if scoring itself needs the output directory.
For example, `VersaMetric` sets the directory before `compute()` launches
the external scorer, which writes its results there. Explain the reason
for the override in the subclass docstring.

Test the SCP-based call and incremental updates against the same expected
results, including multiple batches and reset between independent runs.

Optimizers and schedulers are normally selected by Hydra targets. Add a shared
implementation only when existing framework or PyTorch options cannot express
the behavior. Avoid maintaining an inventory of every class or module here;
the package source and tests are the index.

Add focused tests under `test/espnet3/components/` for changed contracts, config
validation, and distributed behavior. Use the relevant integration checks from
the [CI guide](../../ci/AGENTS.md) when a component changes stage behavior.
