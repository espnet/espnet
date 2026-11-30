"""LACE system: the staged pipeline of a LACE recipe.

On top of :class:`~espnet3.systems.base.system.BaseSystem` this adds what a
LACE (Layer-Adaptive Codec Encoding) run needs in ``collect_stats`` and
``train``:

- The model is an espnet2 GAN codec with a wrapped quantizer
  (``AbsGANESPnetModel``), so both stages build the generator/discriminator
  trainer from :mod:`espnet3.systems.lace.src.training.gan_trainer` instead of the plain
  single-optimizer trainer.
- The model is built through a Hydra ``_target_``
  (``espnet3.systems.lace.src.models.lace.LACE``) with ``task:`` unset, so
  there is no espnet2-style ``config.yaml`` for inference to rebuild from.
  ``train`` writes the equivalent, ``${exp_dir}/lace_model.yaml``: the
  ``model`` block as ``LACE`` keyword arguments, which
  ``LACEAudioCoding`` passes back to ``LACE`` before loading
  the fine-tuned checkpoint. A codec named by a local directory
  (``pretrained_model_dir``) is written as the architecture that bundle
  holds, so the spec and the fine-tuned checkpoint load without it.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Union

import lightning as L
import torch
import yaml
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from espnet2.train.abs_gan_espnet_model import AbsGANESPnetModel
from espnet3.components.modeling.lightning_module import ESPnetLightningModule
from espnet3.components.trainers.trainer import ESPnet3LightningTrainer
from espnet3.parallel.parallel import set_parallel
from espnet3.systems.base.system import BaseSystem
from espnet3.systems.lace.src.models.lace import (
    DEFAULT_CODEC_TASK,
    read_bundle_artifacts,
    read_bundle_model_config,
)
from espnet3.systems.lace.src.training.gan_trainer import build_gan_trainer

logger = logging.getLogger(__name__)

MODEL_CONFIG_NAME = "lace_model.yaml"

# Keys of the ``model`` block that ESPnet3's Lightning wrapper reads after the
# model is built (``model.freeze_param``). They are not ``LACE`` arguments.
_LIGHTNING_MODULE_KEYS = ("freeze_param",)


def build_lace_model_config(
    model_config: Union[DictConfig, Dict[str, Any]],
) -> Dict[str, Any]:
    """Turn a training config's ``model`` block into ``LACE`` constructor kwargs.

    Args:
        model_config: The ``model`` block of a LACE training config, i.e. a
            Hydra node whose ``_target_`` is ``LACE``.

    Returns:
        Plain dict of ``LACE`` keyword arguments: ``_target_``
        and the other Hydra instantiate keys (``_convert_``, ``_partial_``,
        ...) are removed, as is ``freeze_param``, which the Lightning
        wrapper applies after the model is built, and interpolations are
        resolved.

    Raises:
        ValueError: If ``model_config`` has no ``_target_``; a task-built
            model block (``codec``/``codec_conf`` under ``task:``) is not a
            LACE model and has no spec to write.

    Example:
        .. code-block:: python

            >>> from omegaconf import OmegaConf

            >>> model_config = OmegaConf.create({
            ...     "_target_": "espnet3.systems.lace.src.models.lace.LACE",
            ...     "_convert_": "all",
            ...     "pretrained_model_tag": "espnet/libritts_encodec_24k",
            ...     "compression_model": {"name": "cosine_similarity"},
            ... })
            >>> build_lace_model_config(model_config)
            {'pretrained_model_tag': 'espnet/libritts_encodec_24k',
             'compression_model': {'name': 'cosine_similarity'}}
    """
    if OmegaConf.is_config(model_config):
        spec = OmegaConf.to_container(model_config, resolve=True)
    else:
        spec = dict(model_config)
    if spec.get("_target_") is None:
        raise ValueError(
            "LACE training configs build the model through `model._target_` "
            "(espnet3.systems.lace.src.models.lace.LACE) with `task:` unset; "
            f"got model keys {sorted(spec)}."
        )
    # Hydra's own keys (`_target_`, plus `_convert_: all`, which the recipe
    # config loader adds to every target node) are not builder arguments, and
    # neither are the keys the Lightning wrapper owns.
    return {
        key: value
        for key, value in spec.items()
        if not _is_hydra_key(key) and key not in _LIGHTNING_MODULE_KEYS
    }


def _is_hydra_key(key: str) -> bool:
    """Return whether ``key`` is a Hydra instantiate key such as ``_target_``."""
    return key.startswith("_") and key.endswith("_")


def _describe_local_codec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Replace a local bundle directory in ``spec`` by the codec it holds.

    The fine-tuned checkpoint overwrites every weight of the base codec, so
    inference needs the bundle for its architecture only. Writing that
    architecture (``codec``, ``codec_conf`` and the ``task`` it is built
    with) in place of ``pretrained_model_dir`` lets the spec load where the
    directory does not exist. Any other spec is returned as it is.
    """
    bundle_dir = spec.get("pretrained_model_dir")
    if bundle_dir is None:
        return spec
    task, codec_config = read_bundle_model_config(
        read_bundle_artifacts(bundle_dir), spec.get("task", DEFAULT_CODEC_TASK)
    )
    if codec_config.get("codec") is None or codec_config.get("codec_conf") is None:
        logger.warning(
            "The bundle in %s leaves its `codec` or `codec_conf` to espnet2's "
            "defaults, so the spec keeps the directory and loads only where "
            "that directory exists.",
            bundle_dir,
        )
        return spec
    described = {}
    for key, value in spec.items():
        if key == "pretrained_model_dir":
            described["codec"] = codec_config["codec"]
            described["codec_conf"] = codec_config["codec_conf"]
            described["task"] = task
        elif key != "task":
            described[key] = value
    return described


def write_lace_model_config(
    model_config: Union[DictConfig, Dict[str, Any]], output_path: Union[str, Path]
) -> Path:
    """Write the spec inference rebuilds a ``LACE`` model from to YAML.

    The spec is the ``LACE`` constructor arguments of the training config. A
    codec named by ``pretrained_model_tag``, or built from ``codec`` and
    ``codec_conf``, is written as it stands. A codec named by
    ``pretrained_model_dir`` is written as the ``codec``, ``codec_conf`` and
    ``task`` its bundle holds, because the fine-tuned checkpoint carries
    every weight and the directory may not exist where the spec is loaded.

    Args:
        model_config: The ``model`` block of a LACE training config.
        output_path: Destination file; parent directories are created.

    Returns:
        The written path.

    Raises:
        ValueError: Propagated from :func:`build_lace_model_config`, or if
            the bundle in ``pretrained_model_dir`` has an unknown layout.
        FileNotFoundError: If ``pretrained_model_dir`` has no ``meta.yaml``.

    Example:
        .. code-block:: python

            >>> model_config = {
            ...     "_target_": "espnet3.systems.lace.src.models.lace.LACE",
            ...     "pretrained_model_dir": "exp/train_encodec/model_pack",
            ...     "compression_model": {"name": "dp_segmentation"},
            ... }
            >>> path = write_lace_model_config(model_config, "exp/lace_model.yaml")
            >>> sorted(yaml.safe_load(path.read_text()))
            ['codec', 'codec_conf', 'compression_model', 'task']

    Note:
        Only the bundle's config file is read here, never its weights.
    """
    spec = _describe_local_codec(build_lace_model_config(model_config))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(spec, f, sort_keys=False)
    return output_path


class LACESystem(BaseSystem):
    """System for recipes that fine-tune a codec with the LACE wrapper.

    The stage order of a LACE recipe is the default one: ``create_dataset ->
    collect_stats -> train -> infer -> measure -> pack_model -> upload_model
    -> pack_demo -> upload_demo``. ``create_dataset``, ``infer``, ``measure``
    and the publication stages are inherited from ``BaseSystem`` unchanged.
    ``collect_stats`` and ``train`` are overridden only to build the GAN
    trainer, and ``train`` additionally writes ``${exp_dir}/lace_model.yaml``
    before fitting. The model is instantiated directly from
    ``training_config.model._target_``; ``task`` must be left unset.

    Example:
        A recipe's ``run.py`` (``egs3/libritts/lace/run.py``):

        .. code-block:: python

            >>> from espnet3.systems.lace.system import LACESystem
            >>> from espnet3.systems.launch import launch

            >>> if __name__ == "__main__":
            ...     launch(LACESystem)
    """

    def _reject_task_config(self) -> None:
        """Raise if the training config sets ``task``, which LACE leaves unset."""
        task = self.training_config.get("task")
        if task:
            raise ValueError(
                "LACE training configs must leave `task:` unset so the model is "
                f"built from `model._target_`; got task={task!r}."
            )

    def _build_trainer(self) -> ESPnet3LightningTrainer:
        """Instantiate the model and wrap it in the GAN or the plain trainer."""
        config = self.training_config
        # `freeze_param` stays in `config.model`, where the Lightning module
        # reads it, and is kept out of the `LACE` constructor arguments.
        model_config = OmegaConf.to_container(config.model, resolve=True)
        for key in _LIGHTNING_MODULE_KEYS:
            model_config.pop(key, None)
        model = instantiate(model_config)
        if isinstance(model, AbsGANESPnetModel):
            return build_gan_trainer(config, model)

        lit_model = ESPnetLightningModule(model, config)
        return ESPnet3LightningTrainer(
            model=lit_model,
            exp_dir=config.exp_dir,
            config=config.trainer,
            best_model_criterion=config.best_model_criterion,
        )

    def _prepare_training_runtime(self) -> None:
        """Create the output directories and apply the parallel/seed settings."""
        config = self.training_config
        Path(config.exp_dir).mkdir(parents=True, exist_ok=True)
        # `stats_dir` may be declared but left null (the recipe skips
        # collect_stats), so check the value rather than key presence.
        stats_dir = config.get("stats_dir")
        if stats_dir is not None:
            Path(stats_dir).mkdir(parents=True, exist_ok=True)

        if config.get("parallel"):
            set_parallel(config.parallel)

        if config.get("seed") is not None:
            L.seed_everything(int(config.seed), workers=True)

        torch.set_float32_matmul_precision("high")

    def collect_stats(self, *args, **kwargs) -> None:
        """Run the collect_stats stage with the GAN trainer.

        Args:
            *args: Not accepted. Stage settings belong in the YAML config.
            **kwargs: Not accepted, for the same reason.

        Returns:
            None. Statistics are written under ``training_config.stats_dir``.

        Raises:
            TypeError: If any positional or keyword argument is passed.
            ValueError: If ``training_config.task`` is set.

        Example:
            Invoked by ``run.py`` for the ``collect_stats`` stage:

            .. code-block:: python

                >>> system = LACESystem(training_config=config)
                >>> system.collect_stats()
        """
        self._reject_stage_args("collect_stats", args, kwargs)
        self._reject_task_config()
        start = time.perf_counter()
        self._prepare_training_runtime()

        trainer = self._build_trainer()
        trainer.collect_stats()
        logger.info(
            "Collect stats finished in %.2fs | exp_dir=%s stats_dir=%s",
            time.perf_counter() - start,
            self.training_config.exp_dir,
            self.training_config.get("stats_dir"),
        )

    def train(self, *args, **kwargs) -> None:
        """Write ``lace_model.yaml`` into ``exp_dir``, then fit with the GAN trainer.

        Args:
            *args: Not accepted. Stage settings belong in the YAML config.
            **kwargs: Not accepted, for the same reason.

        Returns:
            None. ``${exp_dir}/lace_model.yaml``, checkpoints and logs are
            written under ``training_config.exp_dir``.

        Raises:
            TypeError: If any positional or keyword argument is passed.
            ValueError: If ``training_config.task`` is set or
                ``training_config.model`` has no ``_target_``, i.e. the
                config does not build a LACE model.
            FileNotFoundError: If ``model.pretrained_model_dir`` is not a
                model bundle.

        Example:
            Invoked by ``run.py`` for the ``train`` stage:

            .. code-block:: python

                >>> system = LACESystem(training_config=config)
                >>> system.train()

            Extra keyword arguments for ``trainer.fit`` come from the
            config's ``fit`` block, not from this call:

            .. code-block:: yaml

                fit:
                  ckpt_path: exp/dac/last.ckpt
        """
        self._reject_stage_args("train", args, kwargs)
        self._reject_task_config()
        start = time.perf_counter()
        config = self.training_config
        self._prepare_training_runtime()

        output_path = write_lace_model_config(
            config.model, Path(config.exp_dir) / MODEL_CONFIG_NAME
        )
        logger.info("Wrote LACE model spec to %s", output_path)

        trainer = self._build_trainer()

        fit_kwargs: Dict[str, Any] = {}
        if config.get("fit"):
            fit_kwargs = OmegaConf.to_container(config.fit, resolve=True)

        trainer.fit(**fit_kwargs)
        logger.info(
            "Training finished in %.2fs | exp_dir=%s",
            time.perf_counter() - start,
            config.exp_dir,
        )
