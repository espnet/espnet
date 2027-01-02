# Security Policy

## Reporting a vulnerability

Please report security issues privately through
[GitHub private vulnerability reporting](https://github.com/espnet/espnet/security/advisories/new).
Do not open a public issue or pull request for an unfixed vulnerability.

Include the affected file and function, the ESPnet version or commit, and a
minimal reproducer. We will acknowledge the report, and publish an advisory
once a fixed release is on PyPI.

## Supported versions

Fixes are made on `master` and shipped in the next PyPI release. Only the
latest release receives security fixes; please upgrade before reporting.

## Before you report: known and fixed issues

The following issues are already fixed and published. A report with the same
root cause, reproduced only on a version older than the "Fixed in" version, will
be closed as a duplicate. A report that reaches a different write sink or
deserialization path, or that bypasses the fix on a fixed version, is a new
issue even if it is in the same function; please say so in the report.

| Advisory | Issue | Fixed in |
|---|---|---|
| [GHSA-jcfw-5whq-98j4](https://github.com/espnet/espnet/security/advisories/GHSA-jcfw-5whq-98j4) | Tar-slip path traversal in `espnet2.main_funcs.pack_funcs.unpack` (arbitrary file write when unpacking a model archive) | 202609.post1 |
| [GHSA-64f6-3gqc-r926](https://github.com/espnet/espnet/security/advisories/GHSA-64f6-3gqc-r926) | Code execution via `torch.load(weights_only=False)` when loading pretrained models | 202609 |
| [GHSA-rvjf-ppg9-9rwg](https://github.com/espnet/espnet/security/advisories/GHSA-rvjf-ppg9-9rwg) | Code execution via unsafe `yaml.Loader` in the ParallelWaveGAN vocoder config loader | 202609.post2 |
| [GHSA-rhch-h54f-88x9](https://github.com/espnet/espnet/security/advisories/GHSA-rhch-h54f-88x9) | Code execution via Hydra `_target_` instantiation when loading an ESPnet3 model bundle without `trust_user_code=True` | 202612.post1 |
| [GHSA-q956-wxp9-mf6h](https://github.com/espnet/espnet/security/advisories/GHSA-q956-wxp9-mf6h) | Code execution via `eval` of `subtask_series` in the config of a joint enhancement model (`enh_s2t_task`), including an ESPnet3 model bundle loaded without `trust_user_code=True` | 202612.post2 |

## Loading untrusted models

Model loading (`build_model_from_file` and the pretrained-model loaders)
goes through `espnet2.torch_utils.safe_torch_load`, which uses
`torch.load(weights_only=True)`. It falls back to unpickling arbitrary objects
only when the user opts in, by setting `ESPNET_ALLOW_UNSAFE_TORCH_LOAD=1` or by
confirming on an interactive prompt. Opting in executes code from the
checkpoint; do it only for models you trust. Behaviour that requires this
opt-in is not considered a vulnerability.

Some components call `torch.load` directly without `weights_only` (for
example `espnet2/bin/enh_inference.py` and `espnet2/tasks/uasr.py`). With the
supported PyTorch versions (>= 2.11) this uses PyTorch's default
`weights_only=True`, so it does not unpickle arbitrary objects either, but it
does not read `ESPNET_ALLOW_UNSAFE_TORCH_LOAD`.

ESPnet3 model bundles (`InferenceModel.from_pretrained` and `from_packed`)
are loaded with `trust_user_code=False` by default. Such a bundle may build
only the classes in `espnet3.utils.untrusted_targets.UNTRUSTED_ALLOWED_TARGETS`:
the ESPnet2 inference backends, which load a model the same way as an ESPnet2
model-zoo model, and the shared provider and runners. The training configs
and model files those backends read must lie in the bundle and may not select
S3PRL (`espnet2.utils.untrusted_bundle`). A listed class that
unpickles a file, or imports a name, taken from a bundle argument is a
vulnerability. Behaviour that requires `trust_user_code=True`, including
loading any ESPnet3 system backend, is not.

Recipe scripts under `egs2/` and `egs3/` download and process public corpora
and are meant to be run by the user on their own data; they are not hardened
against hostile input.
