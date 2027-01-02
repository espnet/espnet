---
name: atlas_hyperparameter_search_propose_trial
description: Propose a new hyperparameter search trial using the study context and constraints.
---

# Propose a trial

Read the objective (`program`), the knowledge pack (`knowledge_pack`), the trial history (`trial_history`) and the base configs (`training_config`, `inference_config`, `metrics_config`) at the paths in the supplied context; the in-flight patches are supplied inline.

- Propose only training configuration changes allowed by the request.
- Keep `trainer.max_epochs`, every `dataloader.*` setting, `dataset.train`, and
  `dataset.valid` fixed across trials.
- Use dotted config keys and do not include runtime paths such as `exp_dir`, `recipe_dir`, `data_dir`, or `exp_tag`.
- Do not repeat a prior or currently inflight patch, or propose settings that
  resolve to a training config already tried. Prefer a small, interpretable
  change that tests one hypothesis.
- Keep inference and metrics configurations unchanged.
- State the rationale, expected effect, risks, and any required extra stages.
- Return exactly the structured fields requested by the caller. Do not edit files.
