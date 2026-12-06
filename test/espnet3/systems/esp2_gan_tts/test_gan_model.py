"""Tests for the GAN-TTS Lightning adapter used by the VITS recipe."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from espnet2.train.abs_gan_espnet_model import AbsGANESPnetModel
from espnet3.components.modeling.optimization_spec import OptimizationStep
from espnet3.systems.esp2_gan_tts.src import gan_model
from espnet3.systems.esp2_gan_tts.src.gan_model import (
    _wrap_collect_feats_with_inputs,
)
from test.espnet3.systems.esp2_gan_tts._gan_dummies import (
    DummyGANModel,
    DummyNonGANModel,
    make_batch,
    make_module,
    prepare_manual_optimization,
)

pytestmark = pytest.mark.usefixtures("patch_dataset_reference")

# ===============================================================
# Test Case Summary
# ===============================================================
#
# collect_feats wrapper
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_wrapper_adds_speech_and_text_inputs    | The wrapped collect_feats    |
# |                          | returns speech/text alongside the original keys. |
# | test_wrapper_passes_through_missing_inputs  | Absent speech/text keys are  |
# |                                             | left out instead of raising. |
# | test_collect_stats_wraps_instance_only      | collect_stats() wraps the    |
# |                          | model instance, delegates, and restores it.      |
# | test_collect_stats_restores_on_error        | The wrapper is removed even  |
# |                                             | when stats collection fails. |
# | test_collect_stats_leaves_non_gan_models    | Non-GAN models are not       |
# |                                             | wrapped at all.              |
#
# optim_idx normalization
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_normalize_optim_idx_accepts_int        | 0/1 ints pass through.       |
# | test_normalize_optim_idx_accepts_tensors    | 0-dim and uniform 1-dim      |
# |                                             | tensors are accepted.        |
# | test_normalize_optim_idx_rejects_bad_values | Empty, non-uniform, >=2-dim, |
# |                          | out-of-range and non-tensor inputs all raise.    |
#
# GAN options and turn order
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_gan_option_reads_trainer_gan_section   | Values come from             |
# |                                             | trainer.gan, else default.   |
# | test_gan_option_reads_plain_dict_section    | A plain dict gan section is  |
# |                                             | read through .get().         |
# | test_turns_in_order_defaults_to_disc_first  | generator_first flips order. |
# | test_should_skip_discriminator              | Only train mode with a       |
# |                                             | positive probability skips.  |
# | test_should_skip_discriminator_broadcasts_under_ddp | Rank 0 broadcasts    |
# |                                             | the skip decision under DDP. |
# | test_automatic_optimization_is_disabled     | Manual optimization is on.   |
#
# forward / step
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_forward_gan_turn_returns_step          | dict output becomes an       |
# |                                             | OptimizationStep + stats.    |
# | test_forward_gan_turn_rejects_non_dict_output | A tuple return is rejected |
# |                                             | like espnet2's GANTrainer.   |
# | test_step_runs_both_turns_and_updates       | Train step updates both      |
# |                                             | named optimizers.            |
# | test_step_valid_mode_logs_without_update    | Valid mode never steps.      |
# | test_step_no_forward_run                    | no_forward_run short-circuits|
# |                                             | before the model is called.  |
# | test_step_skips_batch_on_nan_loss           | A NaN loss aborts the batch. |
# | test_step_skips_discriminator_turn          | Skipped turn clears the      |
# |                                             | model cache and runs G only. |
# | test_forward_gan_turn_accepts_one_element_loss | espnet2's shape-(1,) loss |
# |                                             | is a valid scalar.           |
# | test_forward_gan_turn_rejects_bad_loss_or_stats | A non-tensor or          |
# |                          | multi-value loss and non-dict stats all raise.   |
#
# generator-output cache (VITS keeps it on ``model.tts``)
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_clear_model_cache_resets_nested_cache  | The cache of a submodule is  |
# |                                             | found and dropped.           |
# | test_clear_model_cache_leaves_non_caching_modules | A module that does not |
# |                          | cache generator outputs keeps its ``_cache``.    |
# | test_generator_runs_once_per_batch_and_the_cache_is_consumed | Without   |
# |                          | skipping, nothing stays cached after a batch.    |
# | test_skipped_discriminator_turn_leaves_no_cache_behind | Consecutive     |
# |                          | skipped batches each run a fresh generator pass. |
# | test_turns_after_a_skipped_discriminator_use_their_own_batch | The batch |
# |                          | after a skip never sees the skipped batch's G(x).|
# | test_aborted_batch_leaves_no_cache_behind   | A NaN loss between the turns |
# |                                             | does not strand the cache.   |
# | test_step_falls_back_for_non_gan_model      | Non-GAN models use the base  |
# |                                             | implementation.              |
#
# optimizer update bookkeeping
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_update_accumulates_before_stepping     | accum_grad_steps defers the  |
# |                                             | optimizer step.              |
# | test_generator_backward_reaches_the_discriminator_without_touching_its_gradient |
# |                          | D(G(x)) backpropagates into D, as DDP needs, and |
# |                          | D's own gradient is left as it was.              |
# | test_update_applies_gradient_clipping       | gradient_clip_val reaches    |
# |                                             | clip_gradients.              |
# | test_update_rejects_unknown_optimizer       | An unknown step name raises. |

# ---------------------------------------------------------------
# collect_feats patch
# ---------------------------------------------------------------


def _original_collect_feats(**kwargs):
    return {"feats": kwargs.get("speech")}


def test_wrapper_adds_speech_and_text_inputs():
    """The collect_feats wrapper adds the speech and text inputs to the feature dict."""
    wrapped = _wrap_collect_feats_with_inputs(_original_collect_feats)

    speech = torch.zeros(2, 4)
    speech_lengths = torch.tensor([4, 4])
    text = torch.zeros(2, 3, dtype=torch.long)
    text_lengths = torch.tensor([3, 3])
    out = wrapped(
        speech=speech,
        speech_lengths=speech_lengths,
        text=text,
        text_lengths=text_lengths,
    )

    assert set(out) == {"feats", "speech", "speech_lengths", "text", "text_lengths"}
    assert out["speech"] is speech
    assert out["text_lengths"] is text_lengths


def test_wrapper_passes_through_missing_inputs():
    """Inputs absent from the batch are not added by the wrapper."""
    wrapped = _wrap_collect_feats_with_inputs(_original_collect_feats)

    out = wrapped(speech=torch.zeros(2, 4))

    assert set(out) == {"feats"}


def test_collect_stats_wraps_instance_only(monkeypatch):
    """Only the module's own model instance is wrapped, and only for the call.

    The wrapper must never reach the model *class*: espnet2's own
    collect_stats iterates every returned key, so a class-level patch would
    leak raw speech/text into espnet2 stats.
    """
    model = DummyGANModel()
    module = make_module(model)
    model_cls = type(model)
    class_method = model_cls.collect_feats
    seen = {}

    def fake_base_collect_stats(self):
        # While the base implementation runs, the instance answers with the
        # augmented keys ...
        seen["during"] = set(
            self.model.collect_feats(
                speech=torch.zeros(1, 2), speech_lengths=torch.tensor([2])
            )
        )
        # ... but the class itself is untouched.
        seen["class_during"] = model_cls.collect_feats is class_method
        return "collected"

    monkeypatch.setattr(
        type(module).__mro__[1], "collect_stats", fake_base_collect_stats
    )

    assert module.collect_stats() == "collected"
    assert "speech" in seen["during"]
    assert seen["class_during"]
    # Afterwards the instance falls back to the class method again.
    assert "collect_feats" not in model.__dict__
    assert set(model.collect_feats(speech=torch.zeros(1, 2))) == {"feats"}


def test_collect_stats_restores_on_error(monkeypatch):
    """collect_stats restores the original collect_feats even when the base raises."""
    model = DummyGANModel()
    module = make_module(model)

    def failing_base_collect_stats(self):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        type(module).__mro__[1], "collect_stats", failing_base_collect_stats
    )

    with pytest.raises(RuntimeError, match="boom"):
        module.collect_stats()

    assert "collect_feats" not in model.__dict__


def test_collect_stats_leaves_non_gan_models(monkeypatch):
    """A non-GAN model goes straight to the base collect_stats, unwrapped."""
    model = DummyNonGANModel()
    module = make_module(model)
    calls = []
    monkeypatch.setattr(
        type(module).__mro__[1],
        "collect_stats",
        lambda self: calls.append("collect_feats" in self.model.__dict__)
        or "collected",
    )

    assert module.collect_stats() == "collected"
    assert calls == [False]


# ---------------------------------------------------------------
# optim_idx normalization
# ---------------------------------------------------------------


def test_normalize_optim_idx_accepts_int():
    """Plain integers 0 and 1 are valid optimizer indices."""
    module = make_module()

    assert module._normalize_optim_idx(0) == 0
    assert module._normalize_optim_idx(1) == 1


def test_normalize_optim_idx_accepts_tensors():
    """Scalar and constant tensors are reduced to their integer index."""
    module = make_module()

    assert module._normalize_optim_idx(torch.tensor(1)) == 1
    assert module._normalize_optim_idx(torch.tensor([0, 0, 0])) == 0


@pytest.mark.parametrize(
    "optim_idx, match",
    [
        (torch.zeros(2, 2), "0/1-dim tensor"),
        (torch.tensor([], dtype=torch.long), "must not be empty"),
        (torch.tensor([0, 1]), "identical values"),
        (2, "optim_idx to 0"),
        ("generator", "int or torch.Tensor"),
    ],
)
def test_normalize_optim_idx_rejects_bad_values(optim_idx, match):
    """Out-of-range or mixed optimizer indices are an AssertionError."""
    module = make_module()

    with pytest.raises(AssertionError, match=match):
        module._normalize_optim_idx(optim_idx)


# ---------------------------------------------------------------
# GAN options and turn order
# ---------------------------------------------------------------


def test_gan_option_reads_trainer_gan_section():
    """GAN options come from the trainer's ``gan`` section with the given fallback."""
    module = make_module(gan={"generator_first": True})
    assert module._gan_option("generator_first", False) is True
    assert module._gan_option("missing_key", "fallback") == "fallback"

    module = make_module()
    assert module._gan_option("generator_first", "fallback") == "fallback"


def test_gan_option_reads_plain_dict_section():
    """A plain-dict trainer.gan (not a DictConfig) is read via .get()."""
    module = make_module()
    module.config = SimpleNamespace(
        trainer=SimpleNamespace(gan={"generator_first": True})
    )

    assert module._gan_option("generator_first", False) is True
    assert module._gan_option("missing_key", "fallback") == "fallback"


def test_turns_in_order_defaults_to_disc_first():
    """Without ``generator_first`` the discriminator turn comes first."""
    module = make_module()
    assert module._turns_in_order() == [
        ("discriminator", False),
        ("generator", True),
    ]

    module = make_module(gan={"generator_first": True})
    assert module._turns_in_order() == [
        ("generator", True),
        ("discriminator", False),
    ]


def test_should_skip_discriminator():
    # rand() is drawn from [0, 1), so p=1.0 always skips and p=0.0 never does.
    """The skip probability applies in training only; p=1 always skips, p=0 never."""
    module = make_module(gan={"skip_discriminator_prob": 1.0})
    assert module._should_skip_discriminator("train") is True
    assert module._should_skip_discriminator("valid") is False

    module = make_module(gan={"skip_discriminator_prob": 0.0})
    assert module._should_skip_discriminator("train") is False

    module = make_module()
    assert module._should_skip_discriminator("train") is False


def test_should_skip_discriminator_broadcasts_under_ddp(monkeypatch):
    """Every rank must make the same skip decision, so rank 0 broadcasts it."""
    module = make_module(gan={"skip_discriminator_prob": 1.0})
    broadcasts = []
    monkeypatch.setattr(gan_model.dist, "is_available", lambda: True)
    monkeypatch.setattr(gan_model.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        gan_model.dist,
        "broadcast",
        lambda tensor, src: broadcasts.append(src),
    )

    assert module._should_skip_discriminator("train") is True
    assert broadcasts == [0]


def test_automatic_optimization_is_disabled():
    """GAN training drives the optimizers by hand, so Lightning must stand back."""
    assert make_module().automatic_optimization is False


# ---------------------------------------------------------------
# forward / step
# ---------------------------------------------------------------


def test_forward_gan_turn_returns_step():
    """One GAN turn yields an OptimizationStep with its stats and weight."""
    module = make_module()

    step, stats, weight = module._forward_gan_turn(make_batch(), forward_generator=True)

    assert isinstance(step, OptimizationStep)
    assert step.name == "generator"
    assert isinstance(step.loss, torch.Tensor)
    assert set(stats) == {"loss"}
    assert weight.item() == 2.0

    step, _, _ = module._forward_gan_turn(make_batch(), forward_generator=False)
    assert step.name == "discriminator"


def test_forward_gan_turn_rejects_non_dict_output():
    """Like espnet2's GANTrainer, only the dict contract is checked here."""
    module = make_module(DummyGANModel(output=("loss", {}, None)))

    with pytest.raises(AssertionError, match="must return a dict"):
        module._forward_gan_turn(make_batch(), forward_generator=True)


def test_forward_gan_turn_accepts_one_element_loss():
    """espnet2 GAN models return the loss with shape ``(1,)``; that is a scalar."""
    output = {"loss": torch.ones(1), "stats": {}, "weight": None, "optim_idx": 0}
    module = make_module(DummyGANModel(output=output))

    step, stats, weight = module._forward_gan_turn(make_batch(), forward_generator=True)

    assert step.loss.shape == (1,)
    assert stats == {}
    assert weight is None


@pytest.mark.parametrize(
    "output, match",
    [
        ({"loss": 1.0, "stats": {}, "optim_idx": 0}, "loss must be a tensor"),
        ({"stats": {}, "optim_idx": 0}, "loss must be a tensor"),
        (
            {"loss": torch.zeros(2), "stats": {}, "optim_idx": 1},
            "'discriminator' loss must be a scalar tensor",
        ),
        (
            {"loss": torch.zeros(()), "stats": None, "optim_idx": 0},
            "stats must be a dict",
        ),
        ({"loss": torch.zeros(()), "optim_idx": 0}, "stats must be a dict"),
    ],
)
def test_forward_gan_turn_rejects_bad_loss_or_stats(output, match):
    """A loss that is not one tensor value, or stats that are not a dict, raise."""
    module = make_module(DummyGANModel(output=output))

    with pytest.raises(AssertionError, match=match):
        module._forward_gan_turn(make_batch(), forward_generator=True)


def test_step_runs_both_turns_and_updates():
    """A training step runs both turns, logs them and steps both optimizers."""
    model = DummyGANModel()
    module = make_module(model)
    _, logged, _, stepped = prepare_manual_optimization(module)

    assert module._step(make_batch(), batch_idx=0, mode="train") is None

    # Default turn order is discriminator first, then generator.
    assert model.forward_calls == [False, True]
    assert sorted(stepped) == ["discriminator", "generator"]
    assert "train/generator/loss" in logged
    assert "train/discriminator/loss" in logged
    assert logged["train/generator/update_step"] == 1.0
    assert "train/optim0_lr0" in logged
    assert "train/generator_train_time" in logged


def test_step_valid_mode_logs_without_update():
    """A validation step logs the losses but steps no optimizer."""
    model = DummyGANModel()
    module = make_module(model)
    _, logged, _, stepped = prepare_manual_optimization(module)

    assert module._step(make_batch(), batch_idx=0, mode="valid") is None

    assert stepped == []
    assert "valid/generator/loss" in logged
    assert "valid/discriminator/loss" in logged
    assert "valid/generator/update_step" not in logged


def test_step_no_forward_run():
    """``no_forward_run`` skips the model forward entirely."""
    model = DummyGANModel()
    module = make_module(model, gan={"no_forward_run": True})

    assert module._step(make_batch(), batch_idx=0, mode="train") is None
    assert model.forward_calls == []


def test_step_skips_batch_on_nan_loss():
    """A NaN loss skips the batch without stepping an optimizer."""
    model = DummyGANModel(loss_value=float("nan"))
    module = make_module(model)
    _, _, _, stepped = prepare_manual_optimization(module)

    assert module._step(make_batch(), batch_idx=0, mode="train") is None

    # The first turn's NaN aborts the batch before the second turn runs.
    assert model.forward_calls == [False]
    assert stepped == []


def test_step_skips_discriminator_turn():
    """With skip probability 1 only the generator optimizer steps."""
    model = DummyGANModel()
    module = make_module(model, gan={"skip_discriminator_prob": 1.0})
    _, _, _, stepped = prepare_manual_optimization(module)

    module._step(make_batch(), batch_idx=0, mode="train")

    assert model.forward_calls == [True]  # generator only
    assert model.cache_cleared == 1
    assert stepped == ["generator"]


def test_step_falls_back_for_non_gan_model(monkeypatch):
    """A non-GAN model is stepped by the base class ``_step``."""
    module = make_module(DummyNonGANModel())
    calls = []
    monkeypatch.setattr(
        type(module).__mro__[1],
        "_step",
        lambda self, batch, batch_idx, mode: calls.append((batch_idx, mode)),
    )

    module._step(make_batch(), batch_idx=3, mode="train")

    assert calls == [(3, "train")]


# ---------------------------------------------------------------
# generator-output cache
# ---------------------------------------------------------------


class _CachingTTS(nn.Module):
    """The generator-output cache of espnet2's VITS, on two linear layers.

    Both turns need ``G(x)``. The turn that runs first computes and stores it,
    the other turn reuses it and resets the cache, exactly as
    ``espnet2.gan_tts.vits.vits.VITS`` does: a generator turn stores only in
    training, and a turn resets the cache when it reused it or outside
    training. ``turns`` records each turn with whether the ``G(x)`` it used
    was computed from the batch it was called with.
    """

    def __init__(self):
        """Create the two linear modules and the empty cache."""
        super().__init__()
        self.generator = nn.Linear(2, 2)
        self.discriminator = nn.Linear(2, 1)
        self.cache_generator_outputs = True
        self._cache = None
        self.generator_runs = 0
        self.turns = []

    def forward(self, x, forward_generator):
        """Run one turn and return its loss."""
        reuse_cache = self.cache_generator_outputs and self._cache is not None
        if reuse_cache:
            outs = self._cache
        else:
            outs = (self.generator(x), x)
            self.generator_runs += 1

        store = self.training if forward_generator else True
        if store and self.cache_generator_outputs and not reuse_cache:
            self._cache = outs

        fake, source = outs
        if forward_generator:
            self.turns.append(("generator", source is x))
            loss = self.discriminator(fake).sum()
        else:
            self.turns.append(("discriminator", source is x))
            loss = self.discriminator(x).sum() - self.discriminator(fake.detach()).sum()

        if reuse_cache or not self.training:
            self._cache = None
        return loss


class _NestedCacheGANModel(AbsGANESPnetModel):
    """A GAN-TTS model whose cache lives on ``model.tts``, as VITS's does.

    ``nan_turns`` lists the turns (``"generator"``/``"discriminator"``), one
    per forward call, whose loss comes back NaN.
    """

    def __init__(self, nan_turns=()):
        """Wrap the caching module the way ``ESPnetGANTTSModel`` wraps VITS."""
        super().__init__()
        self.tts = _CachingTTS()
        self.nan_turns = list(nan_turns)

    def forward(self, forward_generator: bool = True, **batch):
        """Run one turn and return the GAN output dict."""
        x = batch["x"]
        loss = self.tts(x, forward_generator)
        turn = "generator" if forward_generator else "discriminator"
        if self.nan_turns and self.nan_turns.pop(0) == turn:
            loss = loss * float("nan")
        return {
            "loss": loss,
            "stats": {"loss": loss.detach()},
            "weight": torch.tensor(float(x.shape[0])),
            "optim_idx": 0 if forward_generator else 1,
        }

    def collect_feats(self, **batch):
        """Return no features; ``collect_stats`` is not exercised here."""
        return {}


def test_clear_model_cache_resets_nested_cache():
    """Without a ``clear_cache`` method, the caching submodule is reset."""
    model = _NestedCacheGANModel()
    model.tts._cache = object()
    module = make_module(model)

    module._clear_model_cache()

    assert model.tts._cache is None


def test_clear_model_cache_leaves_non_caching_modules():
    """A ``_cache`` on a module that does not cache generator outputs is kept."""
    model = _NestedCacheGANModel()
    model.tts.cache_generator_outputs = False
    kept = object()
    model.tts._cache = kept
    module = make_module(model)

    module._clear_model_cache()

    assert model.tts._cache is kept


@pytest.mark.parametrize("generator_first", [True, False])
def test_generator_runs_once_per_batch_and_the_cache_is_consumed(generator_first):
    """Without skipping, the second turn reuses G(x) and nothing stays cached."""
    model = _NestedCacheGANModel()
    module = make_module(model, gan={"generator_first": generator_first})
    prepare_manual_optimization(module)

    for batch_idx in range(2):
        module._step(make_batch(), batch_idx, "train")
        assert model.tts._cache is None

    assert model.tts.generator_runs == 2
    assert all(own_batch for _, own_batch in model.tts.turns)


@pytest.mark.parametrize("generator_first", [True, False])
def test_skipped_discriminator_turn_leaves_no_cache_behind(generator_first):
    """Every batch whose discriminator turn is skipped runs a fresh generator pass.

    The generator turn stores G(x) for a discriminator turn that never comes.
    Left in place, the next generator turn would reuse it, and backpropagate
    through a graph the previous backward already freed.
    """
    model = _NestedCacheGANModel()
    module = make_module(
        model,
        gan={"generator_first": generator_first, "skip_discriminator_prob": 1.0},
    )
    _, _, _, stepped = prepare_manual_optimization(module)

    for batch_idx in range(3):
        module._step(make_batch(), batch_idx, "train")
        assert model.tts._cache is None

    assert model.tts.generator_runs == 3
    assert model.tts.turns == [("generator", True)] * 3
    assert stepped == ["generator"] * 3


@pytest.mark.parametrize("generator_first", [True, False])
def test_turns_after_a_skipped_discriminator_use_their_own_batch(
    generator_first, monkeypatch
):
    """The batch after a skipped discriminator turn never sees the old G(x).

    With the discriminator turn first, the skipped batch's generator turn is
    the last one to run, so its G(x) would otherwise wait for the next batch's
    discriminator turn and be scored against that batch's real input.
    """
    model = _NestedCacheGANModel()
    module = make_module(model, gan={"generator_first": generator_first})
    prepare_manual_optimization(module)
    skips = iter([True, False])
    monkeypatch.setattr(module, "_should_skip_discriminator", lambda mode: next(skips))

    module._step(make_batch(), 0, "train")
    assert model.tts._cache is None
    module._step(make_batch(), 1, "train")
    assert model.tts._cache is None

    second_batch = (
        ["generator", "discriminator"]
        if generator_first
        else ["discriminator", "generator"]
    )
    assert [turn for turn, _ in model.tts.turns] == ["generator"] + second_batch
    assert all(own_batch for _, own_batch in model.tts.turns)
    assert model.tts.generator_runs == 2


def test_aborted_batch_leaves_no_cache_behind():
    """A NaN loss on the first turn drops the G(x) that turn had stored."""
    model = _NestedCacheGANModel(nan_turns=["discriminator"])
    module = make_module(model)
    _, _, _, stepped = prepare_manual_optimization(module)

    module._step(make_batch(), 0, "train")
    assert stepped == []
    assert model.tts._cache is None

    module._step(make_batch(), 1, "train")
    assert sorted(stepped) == ["discriminator", "generator"]
    assert all(own_batch for _, own_batch in model.tts.turns)
    assert model.tts.generator_runs == 2


# ---------------------------------------------------------------
# optimizer update bookkeeping
# ---------------------------------------------------------------


def test_update_accumulates_before_stepping():
    """With accum_grad_steps=2 the optimizers step every second batch."""
    model = DummyGANModel()
    module = make_module(model, accum_grad_steps=2)
    _, logged, _, stepped = prepare_manual_optimization(module)

    module._step(make_batch(), batch_idx=0, mode="train")
    assert stepped == []
    assert module._optimizer_states["generator"].accum_counter == 1

    module._step(make_batch(), batch_idx=1, mode="train")
    assert sorted(stepped) == ["discriminator", "generator"]
    assert module._optimizer_states["generator"].accum_counter == 0
    assert module._optimizer_states["generator"].update_step == 1
    assert logged["train/generator/update_step"] == 1.0


class _CoupledGANModel(AbsGANESPnetModel):
    """A GAN whose generator loss runs through the discriminator.

    The generator turn backpropagates ``D(G(x))`` through both modules, as an
    adversarial loss does; the discriminator turn scores ``x`` alone, so the
    gradient it should step with does not depend on the generator.
    """

    def __init__(self):
        """Create the two linear modules."""
        super().__init__()
        self.generator = nn.Linear(2, 2)
        self.discriminator = nn.Linear(2, 1)

    def forward(self, forward_generator: bool = True, **batch):
        """Run one turn and return the GAN output dict."""
        x = batch["x"]
        if forward_generator:
            loss = self.discriminator(self.generator(x)).sum()
            optim_idx = 0
        else:
            loss = self.discriminator(x).sum()
            optim_idx = 1
        return {
            "loss": loss,
            "stats": {"loss": loss.detach()},
            "weight": torch.tensor(float(x.shape[0])),
            "optim_idx": optim_idx,
        }

    def collect_feats(self, **batch):
        """Return no features; ``collect_stats`` is not exercised here."""
        return {}


@pytest.mark.parametrize("generator_first", [True, False])
def test_accumulating_discriminator_holds_only_its_own_loss(generator_first):
    """The generator turns between two discriminator backwards leave no trace.

    Both optimizers accumulate over two batches. Every generator turn
    backpropagates ``D(G(x))`` through the discriminator, and none of that may
    reach the gradient the discriminator steps with, whichever turn runs first.
    """
    model = _CoupledGANModel()
    module = make_module(
        model, accum_grad_steps=2, gan={"generator_first": generator_first}
    )
    optimizer_map, _, _, _ = prepare_manual_optimization(module)
    batches = [
        (["u1", "u2"], {"x": torch.tensor([[0.1, 0.2], [0.5, 0.6]])}),
        (["u3", "u4"], {"x": torch.tensor([[0.3, -0.4], [0.7, 0.1]])}),
    ]
    captured = []
    original_step = optimizer_map["discriminator"].step

    def step(*args, **kwargs):
        """Snapshot the discriminator gradient, then step."""
        captured.append(model.discriminator.weight.grad.detach().clone())
        return original_step(*args, **kwargs)

    optimizer_map["discriminator"].step = step

    for batch_idx, batch in enumerate(batches):
        module._step(batch, batch_idx, "train")

    # d(sum(W x + b))/dW = sum of the rows of x, halved by the accumulation.
    expected = sum(batch[1]["x"].sum(dim=0) for batch in batches) / 2
    assert len(captured) == 1
    assert torch.allclose(captured[0], expected.unsqueeze(0))


def test_generator_backward_reaches_the_discriminator_without_touching_its_gradient():
    """D(G(x)) backpropagates into D, as DDP needs, and D's gradient stays as it was.

    DistributedDataParallel waits for a gradient on every parameter the loss
    reaches, so a backward restricted to the generator's parameters stops
    multi-GPU training at the next step. The gradient the generator loss
    leaves on the discriminator must still not reach the discriminator's own
    update.
    """
    model = _CoupledGANModel()
    module = make_module(
        model, gan={"generator_first": True, "skip_discriminator_prob": 1.0}
    )
    prepare_manual_optimization(module)
    reached = []
    for name, parameter in model.discriminator.named_parameters():
        parameter.register_hook(lambda grad, name=name: reached.append(name))
    held = torch.full_like(model.discriminator.weight, 7.0)
    model.discriminator.weight.grad = held

    batch = (["u1", "u2"], {"x": torch.tensor([[0.1, 0.2], [0.5, 0.6]])})
    module._step(batch, 0, "train")

    assert sorted(reached) == ["bias", "weight"]
    assert model.discriminator.weight.grad is held
    assert torch.equal(held, torch.full_like(held, 7.0))
    assert model.discriminator.bias.grad is None


def test_update_applies_gradient_clipping():
    """A configured gradient_clip_val is applied before each optimizer step."""
    module = make_module(gradient_clip_val=1.5)
    optimizer_map, _, clipped, _ = prepare_manual_optimization(module)

    module._step(make_batch(), batch_idx=0, mode="train")

    assert clipped == [(optimizer_map["generator"], 1.5, "norm")]


def test_update_rejects_unknown_optimizer():
    """A step naming an optimizer the module does not have is an AssertionError."""
    module = make_module()
    prepare_manual_optimization(module)
    step = OptimizationStep(loss=torch.tensor(1.0, requires_grad=True), name="unknown")

    with pytest.raises(AssertionError, match="Unknown optimizer 'unknown'"):
        module._run_gan_optimizer_update(
            step=step,
            stats={},
            weight=None,
            batch_idx=0,
            turn_name="generator",
            forward_time=0.0,
        )
