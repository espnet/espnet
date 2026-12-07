"""Singing voice synthesis system implementation.

On top of the default ESPnet3 stages this adds the two data-preparation
stages an SVS recipe runs between ``create_dataset`` and ``collect_stats``,
``remove_long_short`` and ``create_token_list``. They are the F5-TTS
stages, which read the same manifest columns (``utt_id``, ``wav_path`` and
the phoneme text). The GAN SVS models of ESPnet2 (VISinger, VISinger 2, ...,
all ``AbsGANESPnetModel`` subclasses) are trained with the shared GAN
trainer of ``espnet3.systems.esp2_codec``, which runs a generator turn and a
discriminator turn on every batch, as ESPnet2's ``GANTrainer`` does.
"""

import logging
import time
from pathlib import Path
from typing import Any, ClassVar, Dict

import lightning as L
import torch
from omegaconf import OmegaConf

from espnet3.contract.stages import StageSpec
from espnet3.parallel.parallel import set_parallel
from espnet3.systems.base.system import BaseSystem
from espnet3.systems.esp2_codec.src.gan_trainer import (
    GANLightningTrainer,
    build_gan_trainer,
)
from espnet3.systems.f5tts.src.create_token_list import create_token_list
from espnet3.systems.f5tts.src.remove_long_short import remove_long_short
from espnet3.utils.task_utils import get_espnet_model, save_espnet_config

logger = logging.getLogger(__name__)


class ESP2SVSSystem(BaseSystem):
    """SVS system on ESPnet2's ``GANSVSTask``.

    The stage order of an SVS recipe is ``create_dataset ->
    remove_long_short -> create_token_list -> collect_stats -> train ->
    infer -> measure -> pack_model -> upload_model``. There is no demo yet,
    so ``pack_demo``/``upload_demo`` are left out. ``collect_stats`` and
    ``train`` build the model from ``training_config.task`` and wrap it in
    the GAN trainer; ``infer``, ``measure`` and the publication stages are
    inherited from ``BaseSystem`` unchanged.

    Examples:
        >>> [s.name for s in ESP2SVSSystem.stages[:4]]
        ['create_dataset', 'remove_long_short', 'create_token_list', 'collect_stats']
    """

    stages: ClassVar[tuple[StageSpec, ...]] = (
        StageSpec(name="create_dataset", config="training", log_dir="data_dir"),
        StageSpec(
            name="remove_long_short",
            config="training",
            log_dir="remove_long_short.save_path",
        ),
        StageSpec(
            name="create_token_list",
            config="training",
            log_dir="create_token_list.save_path",
        ),
        StageSpec(name="collect_stats", config="training", log_dir="stats_dir"),
        StageSpec(name="train", config="training", log_dir="exp_dir"),
        StageSpec(name="infer", config="inference", log_dir="inference_dir"),
        StageSpec(name="measure", config="metrics", log_dir="inference_dir"),
        StageSpec(name="pack_model", config=("training", "publication")),
        StageSpec(name="upload_model", config="publication"),
    )

    def remove_long_short(self, *args, **kwargs):
        """Filter the recipe's manifests by audio duration.

        See :func:`espnet3.systems.f5tts.src.remove_long_short.remove_long_short`
        for the ``training_config.remove_long_short`` fields.

        Raises:
            TypeError: If any positional or keyword argument is passed.

        Examples:
            >>> system = ESP2SVSSystem(training_config=training_config)
            >>> system.remove_long_short()
        """
        self._reject_stage_args("remove_long_short", args, kwargs)
        return remove_long_short(self.training_config)

    def create_token_list(self, *args, **kwargs):
        """Build the phoneme token list from the training manifest.

        See :func:`espnet3.systems.f5tts.src.create_token_list.create_token_list`
        for the ``training_config.create_token_list`` fields.

        Raises:
            TypeError: If any positional or keyword argument is passed.

        Examples:
            >>> system = ESP2SVSSystem(training_config=training_config)
            >>> system.create_token_list()
        """
        self._reject_stage_args("create_token_list", args, kwargs)
        return create_token_list(self.training_config)

    def _prepare_training_runtime(self) -> None:
        """Make the directories, apply ``parallel`` and ``seed``, set the precision."""
        config = self.training_config
        Path(config.exp_dir).mkdir(parents=True, exist_ok=True)
        if config.get("stats_dir") is not None:
            Path(config.stats_dir).mkdir(parents=True, exist_ok=True)
        if config.get("parallel"):
            set_parallel(config.parallel)
        if config.get("seed") is not None:
            L.seed_everything(int(config.seed), workers=True)
        torch.set_float32_matmul_precision("high")

    def _build_trainer(self) -> GANLightningTrainer:
        """Build the model from ``training_config.task`` and its GAN trainer."""
        config = self.training_config
        task = self._get_required_config(
            config,
            "task",
            "training_config.task must name the ESPnet2 SVS task, such as "
            "espnet3.systems.esp2_svs.task.GANSVSTask.",
        )
        model = get_espnet_model(
            task, OmegaConf.to_container(config.model, resolve=True)
        )
        return build_gan_trainer(config, model)

    def collect_stats(self, *args, **kwargs):
        """Collect the feature statistics and shapes of the training data.

        ``model.normalize`` is dropped while collecting, as
        ``BaseSystem.collect_stats`` does: ``global_mvn`` reads the
        statistics file this stage writes. With ``write_collected_feats:
        true`` the extracted features (fbank and pitch) are also written under
        ``<stats_dir>/<split>/collect_feats/``, for the dataset to read back
        during training.

        Raises:
            TypeError: If any positional or keyword argument is passed.

        Examples:
            >>> system = ESP2SVSSystem(training_config=training_config)
            >>> system.collect_stats()
        """
        self._reject_stage_args("collect_stats", args, kwargs)
        start = time.perf_counter()
        self._prepare_training_runtime()
        self.training_config.model.pop("normalize", None)
        self.training_config.model.pop("normalize_conf", None)
        self._build_trainer().collect_stats()
        logger.info(
            "Collect stats finished in %.2fs | stats_dir=%s",
            time.perf_counter() - start,
            self.training_config.stats_dir,
        )

    def train(self, *args, **kwargs):
        """Train the GAN model, a generator and a discriminator turn per batch.

        The resolved ESPnet2 config is saved as ``${exp_dir}/config.yaml``,
        which ``SingingGenerate`` rebuilds the model from at inference.
        ``trainer.gan.generator_first`` and
        ``trainer.gan.skip_discriminator_prob`` set the turns, and extra
        ``trainer.fit`` arguments come from the config's ``fit`` block.

        Raises:
            TypeError: If any positional or keyword argument is passed.

        Examples:
            >>> system = ESP2SVSSystem(training_config=training_config)
            >>> system.train()
        """
        self._reject_stage_args("train", args, kwargs)
        start = time.perf_counter()
        self._prepare_training_runtime()
        config = self.training_config
        trainer = self._build_trainer()
        save_espnet_config(config.task, config, config.exp_dir)

        fit_kwargs: Dict[str, Any] = {}
        if config.get("fit"):
            fit_kwargs = OmegaConf.to_container(config.fit, resolve=True)
        trainer.fit(**fit_kwargs)
        logger.info(
            "Training finished in %.2fs | exp_dir=%s",
            time.perf_counter() - start,
            config.exp_dir,
        )
