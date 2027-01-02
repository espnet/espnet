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
    rebuilds the model.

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
        # The model config inlines the token list, so the tokenizer must exist
        # before it is saved; train_tokenizer() skips an existing one.
        if not self._has_tokenizer():
            self.train_tokenizer()
        self._save_model_config()
        return super().train()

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
