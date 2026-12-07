"""GAN adapter of the GAN SVS system for ESPnet3's Lightning integration.

Any ESPnet2 model implementing ``AbsGANESPnetModel`` (``forward_generator``
flag, dict return with ``optim_idx``) needs this adapter instead of the base
``ESPnetLightningModule``, since that base class expects a single
``model(**batch)`` call returning ``(loss, stats, weight)``. This module is a
copy of ``espnet3.systems.esp2_codec.src.models.gan_lightning_module``, kept
in this system so that it does not depend on another system. Unlike the
codec copy, each turn runs the backward over the whole graph, so that
multi-GPU (DDP) training finishes its gradient reduction.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist

from espnet2.train.abs_gan_espnet_model import AbsGANESPnetModel
from espnet3.components.modeling.lightning_module import ESPnetLightningModule
from espnet3.components.modeling.optimization_spec import OptimizationStep


class GANLightningModule(ESPnetLightningModule):
    """Adapt ``AbsGANESPnetModel`` outputs to ESPnet3's named optimizer path."""

    _GAN_STEP_NAMES = {
        0: "generator",
        1: "discriminator",
    }

    def __init__(self, model, config):
        """Initialize the module and disable Lightning's automatic optimization.

        GAN training alternates a generator turn and a discriminator turn
        within one batch, so Lightning's automatic optimization is turned off
        and the two turns are stepped manually.

        Args:
            model: The GAN model to wrap, an
                ``espnet2.train.abs_gan_espnet_model.AbsGANESPnetModel``.
            config: Resolved training config. ``optimizers``/``schedulers``
                drive the named optimizer path, and the optional
                ``trainer.gan`` block sets ``generator_first`` (default
                False) and ``skip_discriminator_prob`` (default 0.0).

        Examples:
            ``build_gan_trainer`` in
            ``espnet3/systems/esp2_gan_svs/src/gan_trainer.py`` is the one
            place that instantiates this module: ``ESP2GANSVSSystem`` calls it
            for every ``AbsGANESPnetModel`` from the resolved training config.
            ```python
            from espnet3.systems.esp2_gan_svs.src.gan_trainer import build_gan_trainer
            from espnet3.utils.task_utils import get_espnet_model

            model = get_espnet_model(config.task, config.model)
            trainer = build_gan_trainer(config, model)   # wraps the model here
            assert trainer.model.automatic_optimization is False
            trainer.fit()
            ```
            The module can also be built directly, for a test or a custom
            trainer:
            ```python
            module = GANLightningModule(model, config)
            ```
        """
        super().__init__(model, config)
        self.automatic_optimization = False

    def _gan_option(self, name: str, default):
        """Return ``trainer.gan.<name>`` from the config, or ``default`` if absent."""
        trainer_cfg = getattr(self.config, "trainer", None)
        if trainer_cfg is not None and hasattr(trainer_cfg, "gan"):
            gan_cfg = trainer_cfg.gan
            if hasattr(gan_cfg, name):
                return getattr(gan_cfg, name)
            if isinstance(gan_cfg, dict):
                return gan_cfg.get(name, default)
        return default

    def _turns_in_order(self) -> List[tuple[str, bool]]:
        """Return the ``(turn, forward_generator)`` pairs in order.

        The discriminator comes first unless ``generator_first`` is set.
        """
        generator_first = bool(self._gan_option("generator_first", False))
        if generator_first:
            return [("generator", True), ("discriminator", False)]
        return [("discriminator", False), ("generator", True)]

    def _normalize_optim_idx(self, optim_idx) -> int:
        """Return ``optim_idx`` as 0 or 1.

        Accepts an int, or a 0- or 1-dim tensor whose values are all equal.
        """
        if isinstance(optim_idx, int):
            normalized = optim_idx
        elif isinstance(optim_idx, torch.Tensor):
            if optim_idx.dim() >= 2:
                raise AssertionError(
                    "GAN optim_idx must be an int or a 0/1-dim tensor, "
                    f"but got {optim_idx.dim()} dims."
                )
            if optim_idx.dim() == 1:
                if optim_idx.numel() == 0:
                    raise AssertionError("GAN optim_idx tensor must not be empty.")
                first = optim_idx[0]
                if not torch.all(optim_idx == first):
                    raise AssertionError(
                        "GAN optim_idx 1-dim tensor must have identical values."
                    )
                normalized = int(first.item())
            else:
                normalized = int(optim_idx.item())
        else:
            raise AssertionError(
                "GAN optim_idx must be an int or torch.Tensor, "
                f"but got {type(optim_idx)!r}."
            )

        if normalized not in self._GAN_STEP_NAMES:
            raise AssertionError(
                "GAN models must set optim_idx to 0 (generator) or 1 "
                f"(discriminator), but got {normalized!r}."
            )
        return normalized

    def _clear_model_cache(self) -> None:
        """Drop generator outputs cached for a discriminator turn that was skipped."""
        if hasattr(self.model, "clear_cache"):
            self.model.clear_cache()
            return
        # espnet2 GAN models (gan_codec, gan_tts) keep generator outputs in
        # `_cache` on the module that defines `cache_generator_outputs`,
        # expecting the discriminator turn to consume and reset it. When
        # that turn is skipped, the stale cache must be dropped here.
        # Example of the failure otherwise (cache_generator_outputs: true +
        # skip_discriminator_prob > 0): batch N's generator turn stores its
        # outputs in `_cache` and calls backward(), freeing their autograd
        # graph; the discriminator turn is skipped, so `_cache` is never
        # reset; batch N+1's generator turn sees a non-None `_cache`,
        # reuses those outputs instead of running a fresh forward, and its
        # backward() fails with "Trying to backward through the graph a
        # second time". espnet2's own GANTrainer clears the cache the same
        # way on skip, but hardcodes `model.codec._cache = None`; this
        # version finds the caching module generically so it also works for
        # GAN-TTS (`model.tts`).
        for module in self.model.modules():
            if (
                getattr(module, "cache_generator_outputs", False)
                and getattr(module, "_cache", None) is not None
            ):
                module._cache = None

    def _should_skip_discriminator(self, mode: str) -> bool:
        """Draw whether this training batch skips the discriminator turn.

        Only in train mode; under DDP the draw is broadcast from rank 0 so every
        rank skips together.
        """
        if mode != "train":
            return False

        skip_prob = float(self._gan_option("skip_discriminator_prob", 0.0) or 0.0)
        if skip_prob <= 0.0:
            return False

        skip_disc = torch.rand(1, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(skip_disc, src=0)
        return bool(skip_disc.item() < skip_prob)

    def _forward_gan_turn(
        self, batch, forward_generator: bool
    ) -> Tuple[OptimizationStep, Dict[str, torch.Tensor], torch.Tensor | None]:
        """Run one GAN turn and return its named step, stats and weight."""
        output = self.model(**batch[1], forward_generator=forward_generator)
        if not isinstance(output, dict):
            raise AssertionError(
                "GAN models must return a dict with loss/stats/weight/optim_idx."
            )

        optim_idx = self._normalize_optim_idx(output.get("optim_idx"))
        name = self._GAN_STEP_NAMES[optim_idx]

        loss = output.get("loss")
        if not isinstance(loss, torch.Tensor):
            raise AssertionError(
                f"GAN '{name}' loss must be a tensor, but got {type(loss)!r}."
            )
        # espnet2 GAN models return the loss as a one-element tensor (shape
        # ``(1,)``), so "scalar" means one value, whatever the number of dims.
        if loss.numel() != 1:
            raise AssertionError(
                f"GAN '{name}' loss must be a scalar tensor, but got shape "
                f"{tuple(loss.shape)}."
            )

        stats = output.get("stats")
        if not isinstance(stats, dict):
            raise AssertionError(
                f"GAN '{name}' stats must be a dict, but got {type(stats)!r}."
            )

        weight = output.get("weight")
        return OptimizationStep(loss=loss, name=name), stats, weight

    @staticmethod
    def _trainable_parameters(optimizer) -> List[torch.nn.Parameter]:
        """Return the parameters ``optimizer`` updates that require gradients."""
        return [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.requires_grad
        ]

    def _hold_accumulating_gradients(
        self, name: str
    ) -> List[Tuple[torch.nn.Parameter, torch.Tensor]]:
        """Copy the gradients the optimizers other than ``name`` still accumulate.

        Only an optimizer whose accumulation counter is above 0 holds gradients
        it will step with; the others clear theirs at the start of their next
        turn.
        """
        named_optimizers = self._get_named_optimizers()
        own = {id(p) for p in self._trainable_parameters(named_optimizers[name])}
        held = []
        for other_name, optimizer in named_optimizers.items():
            if other_name == name:
                continue
            if self._optimizer_states[other_name].accum_counter == 0:
                continue
            for parameter in self._trainable_parameters(optimizer):
                if parameter.grad is not None and id(parameter) not in own:
                    held.append((parameter, parameter.grad.detach().clone()))
        return held

    def _run_gan_optimizer_update(
        self,
        step: OptimizationStep,
        stats: Dict[str, torch.Tensor],
        weight,
        batch_idx: int,
        turn_name: str,
        forward_time: float,
    ) -> None:
        """Backward, accumulate and step one turn's optimizer, then log its stats.

        A loss that also reaches the other network adds to that network's
        gradients; if the other optimizer is still accumulating, its gradients
        are put back after the backward, so it steps with its own losses only.
        """
        named_optimizers = self._get_named_optimizers()
        spec_by_name = {spec.name: spec for spec in self._optimizer_specs}
        name_to_idx = {
            name: idx for idx, name in enumerate(self._multi_optimizer_names)
        }

        if step.name not in spec_by_name:
            raise AssertionError(
                f"Unknown optimizer '{step.name}'. Available optimizers: "
                f"{', '.join(sorted(spec_by_name))}."
            )

        spec = spec_by_name[step.name]
        state = self._optimizer_states[step.name]
        optimizer = named_optimizers[step.name]
        optim_idx = name_to_idx[step.name]

        extra_stats: Dict[str, torch.Tensor | float] = {
            f"{step.name}/loss": step.loss.detach(),
            f"{turn_name}_forward_time": forward_time,
        }

        if state.accum_counter == 0:
            optimizer.zero_grad()

        backward_start = time.perf_counter()
        # The generator loss reaches the discriminator through D(G(x)), so the
        # backward also adds to the discriminator's gradients. With
        # ``accum_grad_steps`` or ``step_every_n_iters`` above 1 those may
        # still be accumulating, so they are copied before the backward and
        # put back after it. The backward itself covers the whole graph: DDP
        # expects a gradient for every parameter the loss reaches, and leaves
        # its reduction unfinished if a restricted backward (``inputs=``)
        # skips one.
        held = self._hold_accumulating_gradients(step.name)
        self.manual_backward(step.loss / spec.accum_grad_steps)
        for parameter, grad in held:
            parameter.grad.copy_(grad)
        extra_stats[f"{turn_name}_backward_time"] = time.perf_counter() - backward_start
        state.accum_counter += 1

        meets_accum = state.accum_counter >= spec.accum_grad_steps
        meets_iter = (batch_idx + 1) % spec.step_every_n_iters == 0

        optim_step_time = 0.0
        if meets_accum and meets_iter:
            if spec.gradient_clip_val is not None:
                self.clip_gradients(
                    optimizer,
                    gradient_clip_val=spec.gradient_clip_val,
                    gradient_clip_algorithm=spec.gradient_clip_algorithm,
                )

            optim_start = time.perf_counter()
            optimizer.step()
            optimizer.zero_grad()
            optim_step_time = time.perf_counter() - optim_start
            state.accum_counter = 0
            state.update_step += 1
            extra_stats[f"{step.name}/update_step"] = float(state.update_step)
            self._step_named_scheduler_on_update(step.name)

            for group_idx, group in enumerate(optimizer.param_groups):
                if "lr" in group:
                    extra_stats[f"optim{optim_idx}_lr{group_idx}"] = float(group["lr"])

        extra_stats[f"{turn_name}_optim_step_time"] = optim_step_time
        extra_stats[f"{turn_name}_train_time"] = (
            forward_time + extra_stats[f"{turn_name}_backward_time"] + optim_step_time
        )

        self._log_stats("train", stats, weight, extra_stats=extra_stats)

    def _step(self, batch, batch_idx, mode):
        """Run the GAN turns for one batch; a non-GAN model uses the base step."""
        if not isinstance(self.model, AbsGANESPnetModel):
            return super()._step(batch, batch_idx, mode)

        if bool(self._gan_option("no_forward_run", False)):
            return None

        for turn_name, forward_generator in self._turns_in_order():
            if turn_name == "discriminator" and self._should_skip_discriminator(mode):
                self._clear_model_cache()
                continue

            forward_start = time.perf_counter()
            step, stats, weight = self._forward_gan_turn(batch, forward_generator)
            forward_time = time.perf_counter() - forward_start

            any_invalid = self._check_nan_inf_loss([step.loss], batch_idx)
            if any_invalid:
                return None

            if mode == "train":
                self._run_gan_optimizer_update(
                    step=step,
                    stats=stats,
                    weight=weight,
                    batch_idx=batch_idx,
                    turn_name=turn_name,
                    forward_time=forward_time,
                )
            else:
                extra_stats = {
                    f"{step.name}/loss": step.loss.detach(),
                    f"{turn_name}_forward_time": forward_time,
                }
                self._log_stats(mode, stats, weight, extra_stats=extra_stats)
        return None
