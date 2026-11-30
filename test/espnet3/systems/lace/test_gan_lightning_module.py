"""Unit tests for espnet3.systems.lace.src.training.gan_lightning_module."""

from test.espnet3.systems.lace._gan_dummies import (
    DummyGANModel,
    build_gan_training_config,
    build_train_batch,
    build_valid_batch,
    prepare_manual_optimization,
)

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from espnet2.train.abs_gan_espnet_model import AbsGANESPnetModel
from espnet3.systems.lace.src.training.gan_lightning_module import GANLightningModule


def _build_module(tmp_path, gan=None, model=None, optimizers=None):
    """Build a ``GANLightningModule`` over the dummy GAN model and config."""
    config = build_gan_training_config(tmp_path / "exp", gan=gan, optimizers=optimizers)
    return GANLightningModule(model or DummyGANModel(), config)


# ---------------- construction / option helpers ----------------


def test_init_disables_automatic_optimization(tmp_path):
    """GAN turns are stepped manually."""
    module = _build_module(tmp_path)
    assert module.automatic_optimization is False


def test_gan_option_returns_default_without_gan_config(tmp_path):
    """A missing ``trainer.gan`` block yields the default."""
    module = _build_module(tmp_path)
    assert module._get_gan_option("generator_first", "fallback") == "fallback"


def test_gan_option_reads_value_from_trainer_gan_config(tmp_path):
    """``trainer.gan.<name>`` is read when present."""
    module = _build_module(tmp_path, gan={"generator_first": True})
    assert module._get_gan_option("generator_first", False) is True


def test_turns_default_discriminator_first(tmp_path):
    """The discriminator turn runs first by default."""
    module = _build_module(tmp_path)
    assert module._get_turn_order() == [
        ("discriminator", False),
        ("generator", True),
    ]


def test_turns_generator_first_option(tmp_path):
    """``generator_first`` swaps the turn order."""
    module = _build_module(tmp_path, gan={"generator_first": True})
    assert module._get_turn_order() == [
        ("generator", True),
        ("discriminator", False),
    ]


# ---------------- _normalize_optim_idx ----------------


@pytest.mark.parametrize(
    "optim_idx, expected",
    [
        (0, 0),
        (1, 1),
        (torch.tensor(1), 1),
        (torch.tensor([0, 0]), 0),
    ],
)
def test_normalize_optim_idx_accepts_valid_inputs(tmp_path, optim_idx, expected):
    """Ints and 0/1-dim tensors normalize to 0 or 1."""
    module = _build_module(tmp_path)
    assert module._normalize_optim_idx(optim_idx) == expected


@pytest.mark.parametrize(
    "optim_idx, match",
    [
        (torch.zeros(2, 2), "0/1-dim"),
        (torch.tensor([], dtype=torch.long), "must not be empty"),
        (torch.tensor([0, 1]), "identical values"),
        ("bad", "int or torch.Tensor"),
        (2, "0 \\(generator\\) or 1"),
    ],
)
def test_normalize_optim_idx_rejects_invalid_inputs(tmp_path, optim_idx, match):
    """Other shapes, types and values raise with a clear message."""
    module = _build_module(tmp_path)
    with pytest.raises(AssertionError, match=match):
        module._normalize_optim_idx(optim_idx)


# ---------------- _clear_model_cache ----------------


def test_clear_model_cache_prefers_clear_cache_method(tmp_path):
    """A model's own ``clear_cache`` wins over the generic scan."""
    model = DummyGANModel()
    calls = []
    model.clear_cache = lambda: calls.append(True)
    module = _build_module(tmp_path, model=model)
    module._clear_model_cache()
    assert calls == [True]


def test_clear_model_cache_resets_caching_submodule(tmp_path):
    """The caching submodule's ``_cache`` is reset generically."""
    model = DummyGANModel()
    model.generator.cache_generator_outputs = True
    model.generator._cache = object()
    module = _build_module(tmp_path, model=model)
    module._clear_model_cache()
    assert model.generator._cache is None


# ---------------- _should_skip_discriminator ----------------


def test_skip_discriminator_never_outside_train(tmp_path):
    """Validation never skips the discriminator turn."""
    module = _build_module(tmp_path, gan={"skip_discriminator_prob": 1.0})
    assert module._should_skip_discriminator("valid") is False


def test_skip_discriminator_prob_zero_never_skips(tmp_path):
    """A zero probability never skips."""
    module = _build_module(tmp_path)
    assert module._should_skip_discriminator("train") is False


def test_skip_discriminator_prob_one_always_skips(tmp_path):
    # torch.rand returns values in [0, 1), so prob=1.0 is deterministic
    """A probability of one always skips."""
    module = _build_module(tmp_path, gan={"skip_discriminator_prob": 1.0})
    assert module._should_skip_discriminator("train") is True


# ---------------- _forward_gan_turn ----------------


def test_forward_gan_turn_builds_named_step(tmp_path):
    """A turn yields a named ``OptimizationStep`` with stats and weight."""
    module = _build_module(tmp_path)
    batch = build_train_batch(module)
    step, stats, weight = module._forward_gan_turn(batch, forward_generator=True)
    assert step.name == "generator"
    assert torch.is_tensor(step.loss)
    assert isinstance(stats, dict)
    assert torch.is_tensor(weight)


def test_forward_gan_turn_rejects_non_dict_output(tmp_path):
    """A non-dict model output violates the GAN contract."""
    model = DummyGANModel()
    model.forward = lambda **kwargs: torch.tensor(0.0)
    module = _build_module(tmp_path, model=model)
    batch = build_train_batch(module)
    with pytest.raises(AssertionError, match="must return a dict"):
        module._forward_gan_turn(batch, forward_generator=True)


def test_forward_gan_turn_rejects_non_tensor_loss(tmp_path):
    """A non-tensor loss violates the GAN contract."""
    model = DummyGANModel()
    model.forward = lambda **kwargs: {
        "loss": 1.0,
        "stats": {},
        "weight": None,
        "optim_idx": 0,
    }
    module = _build_module(tmp_path, model=model)
    batch = build_train_batch(module)
    with pytest.raises(AssertionError, match="loss must be a tensor"):
        module._forward_gan_turn(batch, forward_generator=True)


def test_forward_gan_turn_rejects_non_dict_stats(tmp_path):
    """Non-dict stats violate the GAN contract."""
    model = DummyGANModel()
    model.forward = lambda **kwargs: {
        "loss": torch.tensor(0.0),
        "stats": None,
        "weight": None,
        "optim_idx": 0,
    }
    module = _build_module(tmp_path, model=model)
    batch = build_train_batch(module)
    with pytest.raises(AssertionError, match="stats must be a dict"):
        module._forward_gan_turn(batch, forward_generator=True)


# ---------------- _step short-circuits ----------------


def test_step_no_forward_run_returns_none_without_forward(tmp_path):
    """``no_forward_run`` skips the model entirely."""
    model = DummyGANModel()
    module = _build_module(tmp_path, gan={"no_forward_run": True}, model=model)
    batch = build_train_batch(module)

    def boom(**kwargs):
        """Fail if the model is called."""
        raise AssertionError("model.forward must not be called")

    model.forward = boom
    assert module._step(batch, 0, "train") is None


def test_step_falls_back_to_base_for_non_gan_model(tmp_path):
    """A plain model takes the base module's single-loss path."""
    config = OmegaConf.create(
        {
            "exp_dir": str(tmp_path / "exp"),
            "dataset": build_gan_training_config(tmp_path / "exp").dataset,
            "dataloader": build_gan_training_config(tmp_path / "exp").dataloader,
            "num_device": 1,
            "optimizer": {"_target_": "torch.optim.Adam", "lr": 0.001},
        }
    )

    plain = nn.Linear(2, 1)
    plain.forward = lambda **kwargs: (
        torch.tensor(0.5),
        {"loss": torch.tensor(0.5)},
        torch.tensor(1.0),
    )
    module = GANLightningModule(plain, config)
    batch = build_valid_batch(module)
    # `build_valid_batch` sets a bare `_trainer` stub (only `current_epoch`) so
    # `_log_stats` doesn't short-circuit; mock `log_dict` the same way the
    # reference suite does (see `test_validation_logs_named_losses_for_multi_path`
    # in test_model_with_optim_scheduler.py) instead of hitting Lightning's real
    # `log_dict`, which requires a full `Trainer` with a `barebones` attribute.
    module.log_dict = lambda payload, **kwargs: None
    out = module.validation_step(batch, 0)
    assert torch.is_tensor(out)


# ---------------- _step train path (manual optimization) ----------------


def _run_train_step(module, batch_idx=0):
    """Configure the optimizers, run one training step and return the capture maps."""
    configured = module.configure_optimizers()
    maps = prepare_manual_optimization(module, configured)
    batch = build_train_batch(module)
    module._step(batch, batch_idx, "train")
    return maps


def test_train_step_updates_both_optimizers(tmp_path):
    """One training step updates the generator and the discriminator."""
    module = _build_module(tmp_path)
    optimizer_map, _, logged, _ = _run_train_step(module)
    assert "train/generator/loss" in logged
    assert "train/discriminator/loss" in logged
    assert module._optimizer_states["generator"].update_step == 1
    assert module._optimizer_states["discriminator"].update_step == 1


def test_train_step_skips_discriminator_and_clears_cache(tmp_path):
    """A skipped discriminator turn clears the generator cache."""
    model = DummyGANModel()
    model.generator.cache_generator_outputs = True
    model.generator._cache = object()
    module = _build_module(tmp_path, gan={"skip_discriminator_prob": 1.0}, model=model)
    _, _, logged, _ = _run_train_step(module)
    assert model.generator._cache is None
    assert module._optimizer_states["generator"].update_step == 1
    assert module._optimizer_states["discriminator"].update_step == 0
    assert "train/discriminator/loss" not in logged


def test_train_step_respects_accum_grad_steps(tmp_path):
    """The optimizer steps only once the accumulation count is reached."""
    optimizers = {
        "generator": {
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
            "params": "generator",
            "accum_grad_steps": 2,
        },
        "discriminator": {
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
            "params": "discriminator",
            "accum_grad_steps": 2,
        },
    }
    module = _build_module(tmp_path, optimizers=optimizers)
    configured = module.configure_optimizers()
    prepare_manual_optimization(module, configured)
    batch = build_train_batch(module)

    module._step(batch, 0, "train")
    assert module._optimizer_states["generator"].update_step == 0
    assert module._optimizer_states["generator"].accum_counter == 1

    module._step(batch, 1, "train")
    assert module._optimizer_states["generator"].update_step == 1
    assert module._optimizer_states["generator"].accum_counter == 0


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
def test_accumulating_discriminator_holds_only_its_own_loss(tmp_path, generator_first):
    """The generator turns between two discriminator backwards leave no trace.

    Both optimizers accumulate over two batches. Every generator turn
    backpropagates ``D(G(x))`` through the discriminator, and none of that may
    reach the gradient the discriminator steps with, whichever turn runs first.
    """
    optimizers = {
        name: {
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
            "params": name,
            "accum_grad_steps": 2,
        }
        for name in ("generator", "discriminator")
    }
    model = _CoupledGANModel()
    module = _build_module(
        tmp_path,
        gan={"generator_first": generator_first},
        model=model,
        optimizers=optimizers,
    )
    optimizer_map, _, _, _ = prepare_manual_optimization(
        module, module.configure_optimizers()
    )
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


def test_train_step_applies_gradient_clipping(tmp_path):
    """``gradient_clip_val`` reaches ``clip_gradients`` for that optimizer."""
    optimizers = {
        "generator": {
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
            "params": "generator",
            "gradient_clip_val": 0.5,
        },
        "discriminator": {
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
            "params": "discriminator",
        },
    }
    module = _build_module(tmp_path, optimizers=optimizers)
    configured = module.configure_optimizers()
    _, _, _, clipped = prepare_manual_optimization(module, configured)
    batch = build_train_batch(module)
    module._step(batch, 0, "train")
    assert len(clipped) == 1
    assert clipped[0][1] == 0.5


def test_train_step_unknown_optimizer_name_raises(tmp_path):
    """A turn whose optimizer is not configured raises."""
    optimizers = {
        "generator": {
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
            "params": "generator",
        },
        "d_opt": {
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
            "params": "discriminator",
        },
    }
    module = _build_module(tmp_path, optimizers=optimizers)
    configured = module.configure_optimizers()
    prepare_manual_optimization(module, configured)
    batch = build_train_batch(module)
    with pytest.raises(AssertionError, match="Unknown optimizer 'discriminator'"):
        module._step(batch, 0, "train")


def test_train_step_nan_loss_skips_batch(tmp_path):
    """A NaN loss skips the batch without any update."""
    model = DummyGANModel()
    real_forward = model.forward

    def nan_forward(**kwargs):
        """Return the real output with a NaN loss."""
        out = real_forward(**kwargs)
        out["loss"] = out["loss"] * float("nan")
        return out

    model.forward = nan_forward
    module = _build_module(tmp_path, model=model)
    configured = module.configure_optimizers()
    prepare_manual_optimization(module, configured)
    batch = build_train_batch(module)
    assert module._step(batch, 0, "train") is None
    assert module._optimizer_states["generator"].update_step == 0
    assert module._optimizer_states["discriminator"].update_step == 0


# ---------------- _step valid path ----------------


def test_valid_step_logs_without_updating(tmp_path):
    """Validation logs both turns' losses and never steps."""
    module = _build_module(tmp_path)
    configured = module.configure_optimizers()
    _, _, logged, _ = prepare_manual_optimization(module, configured)
    batch = build_valid_batch(module)
    module._step(batch, 0, "valid")
    assert "valid/generator/loss" in logged
    assert "valid/discriminator/loss" in logged
    assert module._optimizer_states["generator"].update_step == 0
