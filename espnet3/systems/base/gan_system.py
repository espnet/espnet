"""Base system for recipes that train GAN models.

A GAN model (an ``AbsGANESPnetModel``) is trained with two optimizers and a
generator/discriminator step schedule, which the plain
``ESPnetLightningModule`` / ``ESPnet3LightningTrainer`` pair cannot express.
:class:`BaseGANSystem` holds what every GAN system repeats around that fact:
the training runtime setup, the choice between the GAN trainer and the plain
one, and the ``collect_stats`` and ``train`` stages built on that choice.

A concrete system supplies the GAN trainer itself through
:meth:`BaseGANSystem._build_gan_trainer` and declares its own stage list.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict

import lightning as L
import torch
from omegaconf import DictConfig, OmegaConf

from espnet2.train.abs_gan_espnet_model import AbsGANESPnetModel
from espnet3.components.modeling.lightning_module import ESPnetLightningModule
from espnet3.components.trainers.trainer import ESPnet3LightningTrainer
from espnet3.parallel.parallel import set_parallel
from espnet3.systems.base.system import BaseSystem
from espnet3.systems.base.training import _instantiate_model, _resolve_trainer_config
from espnet3.utils.task_utils import save_espnet_config

logger = logging.getLogger(__name__)


class BaseGANSystem(BaseSystem):
    """Shared training stages for systems whose models are GANs.

    The stage list is left to the concrete system: this class only replaces
    how ``collect_stats`` and ``train`` build their trainer. A model that is
    an ``AbsGANESPnetModel`` gets the trainer returned by
    :meth:`_build_gan_trainer`; any other model gets the plain
    ``ESPnet3LightningTrainer``, as in
    :mod:`espnet3.systems.base.training`.

    Example:
        .. code-block:: python

            from espnet3.systems.base.gan_system import BaseGANSystem


            class MyGANSystem(BaseGANSystem):
                def _build_gan_trainer(self, model):
                    return ("gan-trainer", model)


            [spec.name for spec in MyGANSystem.stages[:3]]
            # ['create_dataset', 'collect_stats', 'train']

    Note:
        The model is instantiated exactly once per stage. Building a model
        and discarding it would advance the global random number generator
        and make training depend on which trainer was chosen.
    """

    def _build_gan_trainer(self, model: Any) -> ESPnet3LightningTrainer:
        """Return the GAN Lightning trainer that wraps ``model``.

        Called by :meth:`_build_trainer` with the instantiated
        ``AbsGANESPnetModel``. A concrete system implements it with the GAN
        Lightning module and trainer of its task family.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _build_gan_trainer(model)"
        )

    def _build_trainer(self) -> ESPnet3LightningTrainer:
        """Build the GAN trainer for a GAN model, else the plain trainer.

        The plain branch repeats the body of
        ``espnet3.systems.base.training._build_trainer`` instead of calling
        it, so that the model is instantiated only once.
        """
        config = self.training_config
        model = _instantiate_model(config)
        if isinstance(model, AbsGANESPnetModel):
            return self._build_gan_trainer(model)

        lit_model = ESPnetLightningModule(model, config)
        return ESPnet3LightningTrainer(
            model=lit_model,
            exp_dir=config.exp_dir,
            config=_resolve_trainer_config(config),
            best_model_criterion=config.best_model_criterion,
        )

    def _prepare_training_runtime(self) -> None:
        """Make the directories, apply ``parallel`` and ``seed``, set the precision.

        The base training module runs this same sequence inside its
        ``collect_stats`` and ``train`` functions; the stages below build
        their own trainer, so they run it here.
        """
        config = self.training_config
        Path(config.exp_dir).mkdir(parents=True, exist_ok=True)
        # `stats_dir` may be declared but left null (a recipe that skips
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
        """Run the collect_stats stage with the trainer of :meth:`_build_trainer`.

        Args:
            *args: Not accepted. Stage settings belong in the YAML config.
            **kwargs: Not accepted, for the same reason.

        Returns:
            None. Statistics are written under ``training_config.stats_dir``.

        Raises:
            TypeError: If any positional or keyword argument is passed.

        Example:
            .. code-block:: bash

                python run.py --stages collect_stats \
                    --training_config conf/training.yaml

        Note:
            Unlike ``espnet3.systems.base.training.collect_stats``, this
            stage does not remove ``normalize`` and ``normalize_conf`` from
            ``training_config.model``. An ESPnet2 task whose
            ``normalize`` choice has a default (``GANTTSTask`` defaults to
            ``global_mvn``) would otherwise build that default normalizer,
            which needs the statistics file this stage is about to write. A
            recipe's ``normalize: null`` has to reach the task as written.
        """
        self._reject_stage_args("collect_stats", args, kwargs)
        start = time.perf_counter()
        self._prepare_training_runtime()

        trainer = self._build_trainer()
        trainer.collect_stats()
        logger.info(
            "Collect stats finished in %.2fs | exp_dir=%s stats_dir=%s",
            time.perf_counter() - start,
            self.training_config.exp_dir,
            getattr(self.training_config, "stats_dir", None),
        )

    def train(self, *args, **kwargs) -> None:
        """Run the train stage with the trainer of :meth:`_build_trainer`.

        Args:
            *args: Not accepted. Stage settings belong in the YAML config.
            **kwargs: Not accepted, for the same reason.

        Returns:
            None. Checkpoints and logs are written under
            ``training_config.exp_dir``.

        Raises:
            TypeError: If any positional or keyword argument is passed.

        Example:
            Keyword arguments for ``trainer.fit`` come from the ``fit`` block
            of the training config, not from this call:

            .. code-block:: yaml

                fit:
                  ckpt_path: exp/train/last.ckpt

        Note:
            When ``training_config.task`` is set, the ESPnet2-style
            ``config.yaml`` is written to ``exp_dir`` before fitting, so that
            an ESPnet2 inference class can rebuild the model from it.
        """
        self._reject_stage_args("train", args, kwargs)
        start = time.perf_counter()
        self._prepare_training_runtime()

        task = self.training_config.get("task")
        if task:
            save_espnet_config(task, self.training_config, self.training_config.exp_dir)

        trainer = self._build_trainer()
        fit_kwargs: Dict[str, Any] = {}
        if hasattr(self.training_config, "fit") and self.training_config.fit:
            fit_kwargs = OmegaConf.to_container(self.training_config.fit, resolve=True)
        trainer.fit(**fit_kwargs)
        logger.info(
            "Training finished in %.2fs | exp_dir=%s model=%s",
            time.perf_counter() - start,
            self.training_config.exp_dir,
            (
                self.training_config.model.get("_target_", None)
                if isinstance(self.training_config.model, DictConfig)
                else None
            ),
        )
