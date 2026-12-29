import os
from pathlib import Path

import pytest

from espnet3.systems.transducer.benchmark import (
    VARIANTS,
    build_model,
    isolated,
    run_step,
)

CONFIG = (
    Path(__file__).parents[4]
    / "egs3/librispeech/transducer/conf/training_pruned_rnnt.yaml"
)


@pytest.mark.parametrize("variant", [v for v in VARIANTS if "kernels" not in v])
def test_every_loss_runs_one_step_of_the_recipe_model(variant):
    """The measured models can be built and trained for a step."""
    if "torchaudio" in variant:
        pytest.importorskip("torchaudio")

    model = build_model(str(CONFIG), variant, vocab_size=16)
    run_step(model, batch=1, seconds=1.0, labels=3, vocab_size=16)

    assert set(model.losses) == (
        {"ctc"} if "none" in variant else {"ctc", "transducer"}
    )


@pytest.mark.parametrize(
    "function,args,cells",
    [(divmod, (7, 2), "3.00 | 1.000"), (os._exit, (1,), "failed")],
)
def test_a_crashing_measurement_fails_only_its_row(function, args, cells):
    """A measurement that kills its process is reported, not raised."""
    assert isolated(function, *args).startswith(cells)
