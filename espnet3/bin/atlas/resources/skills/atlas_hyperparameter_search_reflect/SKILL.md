---
name: atlas_hyperparameter_search_reflect
description: Reflect on a completed hyperparameter trial and suggest the next experiment.
---

# Reflect on a trial

Read the objective, the knowledge pack and the trial history at the paths in the supplied context; the latest metrics are supplied inline.

- Summarize what the result says about the tested hypothesis.
- Note useful lessons and a concrete next suggestion; avoid repeating failed or inflight configurations.
- Keep conclusions proportional to the available evidence.
- Do not edit configs, source files, or study state.
- Return `status` as `continue` or `done`, plus `message`, `reflection`, and `next_suggestion`. Set `status: done` when the supplied `stop_after_trial` context is true; otherwise use `continue`.
