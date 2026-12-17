# Reinforcement learning for ESPnet models

`espnet2/rl` post-trains ESPnet models with GRPO. ESPnet owns the model,
scoring of sampled tokens, rewards, optimizer and checkpoints. SGLang samples
the rollouts, and the pinned [Miles](https://github.com/radixark/miles)
release supplies the GRPO / PPO loss functions and, for multi-GPU runs, the
Ray training loop.

## Layout

```text
espnet2/bin/rl_train.py   the training command
espnet2/rl/
  config.py               ESPnetRLConfig, the recipe schema
  types.py, batch.py      the policy contract (TokenScores) and rollout batches
  trainer/                the GRPO learner, losses, optimizer, checkpoints
  rollout/                the inference engine process and weight sync
  miles/                  Ray orchestration for disaggregated training
  rewards/                rewards, registered by name in REWARDS
  tasks/                  one manifest preparer per task, registered in TASKS
```

## Install

Use Python 3.12 with CUDA 13 (for example the `lmsysorg/sglang:v0.5.21` image)
and an ESPnet checkout installed with `pip install -e .`. Then:

```bash
bash tools/installers/install_rl.sh /path/to/rl_sources
```

It installs SGLang from [espnet/sglang](https://github.com/espnet/sglang)
and Ray, and checks out Miles at the pinned commit. Set `miles_source`,
`sglang_source` and `rollout_python` in the recipe config to these paths.

## Train

```bash
python -m espnet2.bin.rl_train --config conf/rl.yaml --validate-only
python -m espnet2.bin.rl_train --config conf/rl.yaml
```

`execution_mode` picks the layout:

- `sync` (default): learner and SGLang engine share one node, no Ray.
- `disagg_sync` / `disagg_async`: learner and engine run on separate GPUs
  through Ray. Start Ray first and pass `--ray-address`, `--train-node` and
  `--rollout-node`.

Both layouts run the same learner. Every rollout's log-probabilities are
checked against the learner's (`score_tolerance`), and every weight sync is
checked by a tensor digest.

## Extend

- **Reward**: a function `reward(source, generation)` returning a number, or
  a dict with `"reward"` and extra components to log. Use it as
  `reward_function: module:callable`, or add one line to `REWARDS`.
- **Task**: a module in `tasks/` with `add_arguments(parser)` and `run(args)`,
  plus one line in `TASKS`. It runs as `python -m espnet2.rl.tasks <task>`.
- **Model family**: set `adapter_factory` (builds a policy that returns
  `TokenScores`), `exporter` (writes the model SGLang loads) and
  `sglang_engine` (a subclass of `rollout.engine.SGLangRolloutEngine`) in the
  recipe config.
