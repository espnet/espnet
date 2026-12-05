"""ESPnet-3 Task class."""

import logging
import sys
from argparse import Namespace
from pathlib import Path
from typing import Dict, Union

from hydra.utils import get_class, instantiate
from omegaconf import DictConfig, OmegaConf
from typeguard import typechecked

from espnet2.train.abs_espnet_model import AbsESPnetModel
from espnet2.train.preprocessor import AbsPreprocessor
from espnet2.utils.yaml_no_alias_safe_dump import yaml_no_alias_safe_dump

logger = logging.getLogger(__name__)


def _is_abs_preprocessor_config(preprocess_config) -> bool:
    """Return True when the config targets an ESPnet AbsPreprocessor."""
    if not isinstance(preprocess_config, dict) or "_target_" not in preprocess_config:
        return False
    partial_preprocessor = instantiate(preprocess_config, _partial_=True)
    return (
        hasattr(partial_preprocessor, "func")
        and isinstance(partial_preprocessor.func, type)
        and issubclass(partial_preprocessor.func, AbsPreprocessor)
    )


def get_task_class(task_path: str):
    """Get the ESPnet-2 Task class from the given task path."""
    try:
        ez_task = get_class(task_path)
    except Exception as e:
        raise RuntimeError(f"Failed to get task class from {task_path}: {e}")
    return ez_task


@typechecked
def get_espnet_model(
    task: str, config: Union[Dict, DictConfig, None]
) -> AbsESPnetModel:
    """Build and return an ESPnet model from the given task and config.

    Args:
        task: ESPnet-2 task path (e.g. `"espnet2.tasks.asr.ASRTask"`).
        config: Model config overrides. Must be a non-empty mapping; a task
            cannot build a model from no configuration at all.

    Returns:
        The constructed ESPnet-2 model.

    Raises:
        ValueError: `config` is `None` or empty.

    Examples:
        >>> get_espnet_model("espnet2.tasks.asr.ASRTask", None)
        Traceback (most recent call last):
        ValueError: task='espnet2.tasks.asr.ASRTask' requires a non-empty ...
    """
    if config is None or len(config) == 0:
        raise ValueError(
            f"task={task!r} requires a non-empty model config; got {config!r}"
        )

    ez_task = get_task_class(task)

    # workaround for calling get_default_config
    original_argv = sys.argv
    sys.argv = ["dummy.py"]
    try:
        default_config = ez_task.get_default_config()
    finally:
        sys.argv = original_argv

    if OmegaConf.is_config(config):
        default_config.update(OmegaConf.to_container(config, resolve=True))
    else:
        default_config.update(config)

    espnet_model = ez_task.build_model(Namespace(**default_config))
    return espnet_model


def save_espnet_config(
    task: str, config: Union[Dict, DictConfig], output_dir: str
) -> None:
    """Save the ESPnet config used for training to the output directory."""
    ez_task = get_task_class(task)

    # workaround for calling get_default_config
    original_argv = sys.argv
    sys.argv = ["dummy.py"]
    default_config = ez_task.get_default_config()
    sys.argv = original_argv

    resolved_config = OmegaConf.to_container(
        OmegaConf.create(config) if not OmegaConf.is_config(config) else config,
        resolve=True,
    )

    # set model config at the root level
    model_config = resolved_config.pop("model")
    if "_target_" in model_config:
        model_config.pop("_target_")
    default_config.update(model_config)

    # set the preprocessor config at the root level
    dataset_config = resolved_config.get("dataset")
    if dataset_config is not None and "preprocessor" in dataset_config:
        preprocess_config = dataset_config["preprocessor"]
        has_split_configs = isinstance(preprocess_config, dict) and any(
            key in preprocess_config and isinstance(preprocess_config[key], dict)
            for key in ("train", "valid", "test")
        )
        if not has_split_configs and _is_abs_preprocessor_config(preprocess_config):
            dataset_config.pop("preprocessor")
            preprocess_config = dict(preprocess_config)
            if "_target_" in preprocess_config:
                preprocess_config.pop("_target_")
            # The model's value wins for keys it also defines. Both blocks are
            # flattened to the root and overlap on token_list/token_type/bpemodel,
            # which are scalars in the model but LISTS in a multi-tokenizer
            # preprocessor; a blind update leaves vocab_size = len(list).
            for key, value in preprocess_config.items():
                if key in model_config:
                    continue
                default_config[key] = value

    default_config.update(resolved_config)

    # Check if there is None in the config with the name "*_conf"
    for k, v in default_config.items():
        if k.endswith("_conf") and v is None:
            default_config[k] = {}

    # Convert tuple into list
    for k, v in default_config.items():
        if isinstance(v, tuple):
            default_config[k] = list(v)

    # Inline the token list: a packed model is loaded from this config on
    # another machine, where a path written here would not resolve.
    token_list = default_config.get("token_list")
    if isinstance(token_list, str):
        token_list_path = Path(token_list)
        if token_list_path.is_file():
            default_config["token_list"] = [
                line.rstrip()
                for line in token_list_path.read_text(encoding="utf-8").splitlines()
            ]
        else:
            logger.warning(
                "token_list path does not exist, leaving it unresolved in the "
                "saved config: %s",
                token_list,
            )

    # Save the config to the output directory
    output_path = Path(output_dir)
    if output_path.suffix:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / "config.yaml"
    # Use the no-alias dumper so the generated training config stays fully
    # readable.
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(yaml_no_alias_safe_dump(default_config, indent=4, sort_keys=False))
