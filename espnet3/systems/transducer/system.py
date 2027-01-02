"""Transducer system implementation."""

from pathlib import Path
from typing import ClassVar

from omegaconf import OmegaConf

from espnet3.contract.stages import StageSpec
from espnet3.systems.esp2_asr.system import ASRSystem
from espnet3.systems.transducer.src.model import read_token_list


class TransducerSystem(ASRSystem):
    """ASR with a transducer model built from ``training_config.model``.

    The stages are those of :class:`ASRSystem` up to ``measure``; packing and
    demos are not supported yet. There is no ESPnet2 task, so
    ``train`` also writes ``${exp_dir}/model.yaml``, from which inference
    rebuilds the model. A recipe whose token list is written beforehand, such
    as a character-based one, leaves ``training_config.tokenizer`` empty.

    Examples:
        >>> [s.name for s in TransducerSystem.stages[:2]]
        ['create_dataset', 'train_tokenizer']
    """

    stages: ClassVar[tuple[StageSpec, ...]] = tuple(
        stage
        for stage in ASRSystem.stages
        if not stage.name.startswith(("pack_", "upload_"))
    )

    def train(self, *args, **kwargs):
        """Save the model config, then train.

        Args:
            args: Must be empty.
            kwargs: Must be empty.

        Returns:
            The result of :meth:`ASRSystem.train`.

        Raises:
            TypeError: If an argument is given.

        """
        self._reject_stage_args("train", args, kwargs)
        if not self._has_tokenizer():
            self.train_tokenizer()
        self._save_model_config()
        return super().train()

    def _has_tokenizer(self) -> bool:
        """Report a tokenizer as present when the recipe configures none."""
        if self.training_config.get("tokenizer") is None:
            return True
        return super()._has_tokenizer()

    def _save_model_config(self) -> Path:
        """Write the resolved model config, with the tokens inlined.

        Returns:
            Path of the written ``model.yaml``.

        """
        config = OmegaConf.to_container(self.training_config.model, resolve=True)
        config.pop("freeze_param", None)
        config["token_list"] = read_token_list(config["token_list"])
        path = Path(self.training_config.exp_dir) / "model.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(config), path)
        return path
