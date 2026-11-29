"""GAN-TTS adapter for ESPnet3 Lightning integration."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.distributed as dist

from espnet2.train.abs_gan_espnet_model import AbsGANESPnetModel
from espnet3.components.modeling.lightning_module import ESPnetLightningModule
from espnet3.components.modeling.optimization_spec import OptimizationStep


def _wrap_collect_feats_with_inputs(collect_feats: Callable) -> Callable:
    """Wrap a bound ``collect_feats`` so it also returns the speech/text inputs.

    espnet3's collect_stats only computes shapes for keys returned by
    ``collect_feats``. GAN-TTS models return ``feats`` alone, so
    ``speech_shape`` / ``text_shape`` would be missing, and the ``numel``
    batch sampler needs both. The inputs are passed through untouched.
    """

    def collect_feats_with_inputs(**kwargs):
        """Call the original ``collect_feats`` and add the input tensors."""
        out = collect_feats(**kwargs)
        if "speech" in kwargs and "speech_lengths" in kwargs:
            out["speech"] = kwargs["speech"]
            out["speech_lengths"] = kwargs["speech_lengths"]
        if "text" in kwargs and "text_lengths" in kwargs:
            out["text"] = kwargs["text"]
            out["text_lengths"] = kwargs["text_lengths"]
        return out

    return collect_feats_with_inputs


class GANTTSLightningModule(ESPnetLightningModule):
    """Adapt ESPnet2 GAN-TTS model outputs to ESPnet3's named optimizer path.

    A GAN-TTS model (VITS, JETS, ...) returns one ``dict`` per turn carrying
    ``loss``/``stats``/``weight``/``optim_idx`` instead of the
    ``(loss, stats, weight)`` tuple the base module expects. This subclass
    runs both turns per batch, maps ``optim_idx`` 0/1 onto the named
    ``generator``/``discriminator`` optimizers, and drives the updates by
    hand, so ``config.optimizers`` must define exactly those two names.

    Turn order and two GAN-only knobs are read from ``config.trainer.gan``:

    | Key                       | Default | Meaning                        |
    |---------------------------|---------|--------------------------------|
    | ``generator_first``       | False   | Run G before D within a batch. |
    | ``skip_discriminator_prob`` | 0.0   | Chance of skipping the D turn. |
    | ``no_forward_run``        | False   | Skip the batch entirely.       |

    Examples:
        Built for you by
        :func:`espnet3.systems.esp2_gan_tts.src.gan_trainer.build_gan_trainer`;
        the config side looks like:
        ```yaml
        optimizers:
          generator:
            optimizer: {_target_: torch.optim.AdamW, lr: 2.0e-4}
            params: generator
          discriminator:
            optimizer: {_target_: torch.optim.AdamW, lr: 2.0e-4}
            params: discriminator
        trainer:
          gan:
            generator_first: false
            skip_discriminator_prob: 0.0
        ```
    """

    _GAN_STEP_NAMES = {
        0: "generator",
        1: "discriminator",
    }

    def __init__(self, model, config):
        """Initialize the module and disable Lightning's automatic optimization.

        Args:
            model: The GAN-TTS model. A model that is not an
                ``AbsGANESPnetModel`` is still accepted and simply falls back
                to the base single-loss step.
            config: Training config. ``config.optimizers`` names the two
                optimizers; ``config.trainer.gan`` holds the GAN-only knobs.

        Returns:
            None

        Notes:
            ``automatic_optimization`` is forced off unconditionally: this
            module calls ``manual_backward``/``optimizer.step()`` itself, and
            leaving Lightning in charge would step the optimizers twice.

        Examples:
            ```python
            module = GANTTSLightningModule(model, training_config)
            module.automatic_optimization  # -> False
            ```
        """
        super().__init__(model, config)
        self.automatic_optimization = False

    def collect_stats(self):
        """Collect stats with speech/text shapes exposed for GAN-TTS models.

        Returns:
            Whatever :meth:`ESPnetLightningModule.collect_stats` returns.

        Notes:
            espnet3 only computes shapes for the keys ``collect_feats``
            returns, and GAN-TTS returns ``feats`` alone. For the duration of
            this call the *instance's* ``collect_feats`` is wrapped so the
            input ``speech``/``text`` are returned too, and ``speech_shape``
            / ``text_shape`` exist for the ``numel`` batch sampler to read.
            The wrapper is removed afterwards, so neither the model class nor
            espnet2's own stats collection ever sees it. Non-GAN models are
            left untouched.

        Examples:
            ```python
            module.collect_stats()
            # -> writes <stats_dir>/{train,valid}/{speech,text}_shape
            ```
        """
        if not isinstance(self.model, AbsGANESPnetModel):
            return super().collect_stats()

        self.model.collect_feats = _wrap_collect_feats_with_inputs(
            self.model.collect_feats
        )
        try:
            return super().collect_stats()
        finally:
            # Drop the instance attribute so the class method is visible again.
            del self.model.collect_feats

    def _gan_option(self, name: str, default):
        """Read one knob from ``config.trainer.gan`` (DictConfig or dict)."""
        trainer_config = getattr(self.config, "trainer", None)
        if trainer_config is not None and hasattr(trainer_config, "gan"):
            gan_config = trainer_config.gan
            if hasattr(gan_config, name):
                return getattr(gan_config, name)
            if isinstance(gan_config, dict):
                return gan_config.get(name, default)
        return default

    def _turns_in_order(self) -> List[tuple[str, bool]]:
        """Return ``(turn_name, forward_generator)`` pairs in execution order."""
        generator_first = bool(self._gan_option("generator_first", False))
        if generator_first:
            return [("generator", True), ("discriminator", False)]
        return [("discriminator", False), ("generator", True)]

    def _normalize_optim_idx(self, optim_idx) -> int:
        """Turn the model's ``optim_idx`` (int or 0/1-dim tensor) into 0 or 1.

        Mirrors the validation espnet2's ``GANTrainer`` performs.
        """
        if isinstance(optim_idx, int):
            normalized = optim_idx
        elif isinstance(optim_idx, torch.Tensor):
            if optim_idx.dim() >= 2:
                raise AssertionError(
                    "GAN-TTS optim_idx must be an int or a 0/1-dim tensor, "
                    f"but got {optim_idx.dim()} dims."
                )
            if optim_idx.dim() == 1:
                if optim_idx.numel() == 0:
                    raise AssertionError("GAN-TTS optim_idx tensor must not be empty.")
                first = optim_idx[0]
                if not torch.all(optim_idx == first):
                    raise AssertionError(
                        "GAN-TTS optim_idx 1-dim tensor must have identical values."
                    )
                normalized = int(first.item())
            else:
                normalized = int(optim_idx.item())
        else:
            raise AssertionError(
                "GAN-TTS optim_idx must be an int or torch.Tensor, "
                f"but got {type(optim_idx)!r}."
            )

        if normalized not in self._GAN_STEP_NAMES:
            raise AssertionError(
                "GAN-TTS models must set optim_idx to 0 (generator) or 1 "
                f"(discriminator), but got {normalized!r}."
            )
        return normalized

    def _clear_model_cache(self) -> None:
        """Drop the generator outputs a batch left cached for a turn that never ran."""
        if hasattr(self.model, "clear_cache"):
            self.model.clear_cache()
            return
        # espnet2 GAN models (gan_codec, gan_tts) keep generator outputs in
        # `_cache` on the module that defines `cache_generator_outputs`: the
        # turn that runs first stores them, the other turn reuses them and
        # resets the cache. When that other turn does not run, they stay.
        # Examples of the failure otherwise (cache_generator_outputs: true +
        # skip_discriminator_prob > 0):
        # - generator first: batch N's generator turn stores its outputs and
        #   calls backward(), freeing their autograd graph; batch N+1's
        #   generator turn reuses them instead of running a fresh forward, and
        #   its backward() fails with "Trying to backward through the graph a
        #   second time". After the last training batch it is the first
        #   validation batch that reuses them, for other utterances.
        # - discriminator first: batch N's generator turn is the last to run,
        #   so its outputs wait for batch N+1's discriminator turn, which
        #   scores them against batch N+1's real audio.
        # espnet2's own GANTrainer resets the cache on skip, but hardcodes
        # `model.codec._cache = None`; this version finds the caching module
        # generically, so it also works for GAN-TTS (`model.tts`).
        for module in self.model.modules():
            if (
                getattr(module, "cache_generator_outputs", False)
                and getattr(module, "_cache", None) is not None
            ):
                module._cache = None

    def _should_skip_discriminator(self, mode: str) -> bool:
        """Decide (and broadcast under DDP) whether to skip this batch's D turn."""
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
        """Run one G or D turn and map its dict output onto an OptimizationStep.

        The output is checked against the ``AbsGANESPnetModel`` contract
        before anything is backpropagated: a dict, a valid ``optim_idx``, a
        ``loss`` tensor holding one value and a ``stats`` dict.
        """
        output = self.model(**batch[1], forward_generator=forward_generator)
        if not isinstance(output, dict):
            raise AssertionError(
                "GAN-TTS models must return a dict with loss/stats/weight/optim_idx."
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
    def _parameters_of_other_optimizers(
        optimizer, named_optimizers: Dict[str, Any]
    ) -> List[torch.nn.Parameter]:
        """Return the parameters only the other optimizers update."""
        own = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        seen = set()
        others = []
        for other in named_optimizers.values():
            if other is optimizer:
                continue
            for group in other.param_groups:
                for parameter in group["params"]:
                    if id(parameter) not in own and id(parameter) not in seen:
                        seen.add(id(parameter))
                        others.append(parameter)
        return others

    def _run_gan_optimizer_update(
        self,
        step: OptimizationStep,
        stats: Dict[str, torch.Tensor],
        weight,
        batch_idx: int,
        turn_name: str,
        forward_time: float,
    ) -> None:
        """Backward, clip, step and log one turn against its named optimizer.

        A loss that also reaches the other network leaves that network's
        accumulated gradients as they were: they are set aside for the
        backward and put back after it.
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
        # The generator loss reaches the discriminator through D(G(x)), so
        # its backward also writes gradients on the discriminator. With
        # ``accum_grad_steps`` or ``step_every_n_iters`` above 1 the
        # discriminator is still accumulating its own, and those must not be
        # stepped with the other turn's loss mixed in. The gradients of the
        # other optimizers are therefore set aside here and put back after
        # the backward. The backward itself stays unrestricted. Under
        # DistributedDataParallel every parameter the loss reaches has to
        # receive a gradient, and ``backward(inputs=...)`` leaves the reducer
        # waiting for the excluded ones, which fails at the next backward.
        other_parameters = self._parameters_of_other_optimizers(
            optimizer, named_optimizers
        )
        held_gradients = [parameter.grad for parameter in other_parameters]
        for parameter in other_parameters:
            parameter.grad = None
        try:
            self.manual_backward(step.loss / spec.accum_grad_steps)
        finally:
            for parameter, gradient in zip(other_parameters, held_gradients):
                parameter.grad = gradient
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
        """Run both GAN turns for one batch; non-GAN models use the base step.

        A batch that ends without both turns leaves no generator outputs cached.
        """
        if not isinstance(self.model, AbsGANESPnetModel):
            return super()._step(batch, batch_idx, mode)

        if bool(self._gan_option("no_forward_run", False)):
            return None

        turns = self._turns_in_order()
        turns_run = 0
        try:
            for turn_name, forward_generator in turns:
                if not forward_generator and self._should_skip_discriminator(mode):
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
                turns_run += 1
            return None
        finally:
            # Generator outputs are cached to be shared by the two turns of one
            # batch. Whenever a batch ends without both turns (a skipped
            # discriminator turn, a NaN loss, an error), drop what is left, so
            # the next batch never starts from this batch's outputs. This runs
            # after the generator turn too: with the discriminator turn first,
            # it is the generator turn that leaves its outputs behind.
            if turns_run < len(turns):
                self._clear_model_cache()
