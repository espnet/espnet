"""Calculate metrics entrypoint for hypothesis/reference outputs."""

import json
import logging
from pathlib import Path

from hydra.utils import get_class, instantiate
from omegaconf import DictConfig, OmegaConf, open_dict

from espnet3.components.metrics.base_metric import BaseMetric
from espnet3.contract.metrics import (
    check_metric_contract,
    check_metric_inputs,
    check_metric_output,
)
from espnet3.systems.base.inference_provider import InferenceProvider
from espnet3.systems.base.inference_runner import _materialize_output_value
from espnet3.utils.logging_utils import log_component
from espnet3.utils.scp_utils import check_utt_id, get_class_path, load_scp_paths

logger = logging.getLogger(__name__)


def _resolve_test_sets(metrics_config: DictConfig) -> list[str]:
    """Return the test-set names to score for the measurement stage."""
    dataset = getattr(metrics_config, "dataset", None)
    test_config = getattr(dataset, "test", None) if dataset is not None else None
    if test_config:
        return [t.name for t in test_config]

    inference_dir = Path(metrics_config.inference_dir)
    metrics_dir = (
        Path(metrics_config.metrics_dir) if metrics_config.get("metrics_dir") else None
    )

    def is_test_set_directory(entry: Path) -> bool:
        """Return whether one directory under inference_dir holds a test set.

        A metrics run writes its own directory beside them, so a second
        scoring run would otherwise read the first one's results back as a
        test set. Only what `infer` emitted qualifies: a directory with at
        least one .scp in it.
        """
        if not entry.is_dir() or entry.name.startswith("."):
            return False
        if metrics_dir is not None and entry.resolve() == metrics_dir.resolve():
            return False
        if (entry / "measure_resolved.yaml").exists() or (
            entry / "metrics.json"
        ).exists():
            return False
        return any(entry.glob("*.scp"))

    test_sets = sorted(
        entry.name for entry in inference_dir.iterdir() if is_test_set_directory(entry)
    )
    if not test_sets:
        raise ValueError(
            "No test sets found. Specify `metrics_config.dataset.test` or place "
            f"test-set directories containing .scp outputs under {inference_dir}"
        )
    logger.info(
        "Resolved test sets from inference_dir: %s",
        test_sets,
    )
    return test_sets


DATASET_PREFIX = "dataset:"


def _dataset_column_scp(
    inference_config: DictConfig | None,
    inference_dir: Path,
    test_name: str,
    column: str,
    idx_key: str,
    artifact_config: dict | None = None,
) -> Path:
    """Write a test set's column as ``<inference_dir>/<test>/dataset/<column>.scp``.

    The reference a metric compares against is the dataset's own column, so
    it is read from the test set here, at scoring time, rather than copied
    by the ``infer`` stage: the inference directory holds what the model
    produced, and ``dataset/`` beside it what the data said. The file is
    kept, so a second ``measure`` run does not read the set again; delete
    it after changing the dataset.

    Args:
        inference_config: The inference config, for the test set definition
            (``dataset``, ``provider``) - the same the ``infer`` stage used.
        inference_dir: The inference directory.
        test_name: The test set.
        column: The dataset field to write, such as ``text``.
        idx_key: The item field holding the utterance id; the item's index
            when absent, as the ``infer`` stage does.
        artifact_config: How a value that is not a scalar is written (the
            ``infer`` stage's ``output_artifacts`` form: ``type: wav`` with
            ``sample_rate``, ``npy``, ``pickle``, or a custom ``writer``);
            by default an array becomes ``.npy`` and a dict JSON.

    Returns:
        The written ``.scp``, one ``<id> <value>`` line per item in dataset
        order. A scalar is the value itself; anything else - a reference
        waveform, say - is written as an artifact under
        ``<inference_dir>/<test>/dataset/<column>/<id>.<ext>`` and the line
        holds its path, exactly as the ``infer`` stage records its own
        artifacts.

    Raises:
        ValueError: If no inference config was given, or an id is not a plain
            token.
        KeyError: If an item of the test set has no ``column``.
    """
    path = inference_dir / test_name / "dataset" / f"{column}.scp"
    if path.exists():
        logger.info("Reusing %s", path)
        return path
    if inference_config is None:
        raise ValueError(
            f"reading `{DATASET_PREFIX}{column}` needs the inference config for "
            "the test set definition; run measure through the system, or pass "
            "inference_config"
        )
    config = OmegaConf.create(OmegaConf.to_container(inference_config, resolve=True))
    with open_dict(config):
        config.test_set = test_name
    provider_target = getattr(getattr(config, "provider", None), "_target_", None)
    provider_cls = get_class(provider_target) if provider_target else InferenceProvider
    dataset = provider_cls.build_dataset(config)
    logger.info(
        "Writing %s from the %s test set (%d items)", path, test_name, len(dataset)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    # written aside and renamed once complete: a run that fails part way
    # leaves no file for the next run to take as finished
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as handle:
        for idx in range(len(dataset)):
            item = dataset[idx]
            if column not in item:
                raise KeyError(
                    f"test set {test_name!r} item {idx} has no {column!r}; "
                    f"it has {sorted(item)}"
                )
            utt_id = check_utt_id(item.get(idx_key, str(idx)))
            value = _materialize_output_value(
                idx_value=utt_id,
                field_key=column,
                value=item[column],
                output_dir=path.parent,
                artifact_config=artifact_config,
            )
            handle.write(f"{utt_id} {value}\n")
    partial.replace(path)
    return path


def _resolve_inputs(
    inputs,
    metrics_config: DictConfig,
    test_name: str,
    inference_config: DictConfig | None,
) -> dict[str, Path]:
    """Map metric input aliases to files.

    An input is an ``.scp`` file the ``infer`` stage wrote, or a
    ``dataset:<column>`` column of the test set, written on demand.
    """
    input_map = {k: k for k in inputs} if isinstance(inputs, list) else dict(inputs)
    inference_dir = Path(metrics_config.inference_dir)
    from_scp = {
        a: f for a, f in input_map.items() if not str(f).startswith(DATASET_PREFIX)
    }
    data = (
        load_scp_paths(inference_dir, test_name, inputs=from_scp, file_suffix=".scp")
        if from_scp
        else {}
    )
    idx_key = (
        inference_config.get("idx_key", "utt_id")
        if inference_config is not None
        else "utt_id"
    )
    artifacts = metrics_config.get("dataset_artifacts") or {}
    for alias, source in input_map.items():
        if str(source).startswith(DATASET_PREFIX):
            column = str(source)[len(DATASET_PREFIX) :]
            artifact_config = artifacts.get(column)
            data[alias] = _dataset_column_scp(
                inference_config,
                inference_dir,
                test_name,
                column,
                idx_key,
                (
                    OmegaConf.to_container(artifact_config, resolve=True)
                    if OmegaConf.is_config(artifact_config)
                    else artifact_config
                ),
            )
    return data


def measure(metrics_config: DictConfig, inference_config: DictConfig | None = None):
    """Compute metrics for each test set and write a metrics JSON file.

    Test sets are resolved in the following order:

        1. If ``metrics_config.dataset.test`` is defined, use the configured
           ``name`` fields as-is.
        2. Otherwise, scan ``metrics_config.inference_dir`` and treat each
           non-hidden subdirectory as a test set.

    Example:
        If ``inference_dir`` contains:

        .. code-block:: text

            exp/my_run/inference/
              test-clean/
              test-other/

        then ``measure()`` scores both ``test-clean`` and ``test-other``
        when ``metrics_config.dataset.test`` is omitted.

    A metric's inputs are bound by its config's ``inputs:`` (declared name
    -> source; see ``espnet3.contract.metrics.check_metric_inputs``),
    required for every metric that declares one. A source is either a
    ``.scp`` file the ``infer`` stage wrote (binding ``hyp`` to ``text``
    reads ``<test_name>/text.scp``), or a column of the test set itself,
    named ``dataset:<column>`` (binding ``ref`` to ``dataset:text`` reads
    the transcript from the data and writes it to
    ``<test_name>/dataset/text.scp`` on first use). The reference is the
    data's, so it comes from the data, not from what inference wrote. A
    column that is not a scalar - a reference waveform for an audio metric -
    is written as an artifact beside it, as a ``dataset_artifacts`` entry
    for that column (``type: wav``, ``sample_rate: ...``) says, ``.npy``
    by default.

    Args:
        metrics_config: Omegaconf configuration with inference and metric settings.
        inference_config: The inference config, needed for ``dataset:<column>``
            inputs; the system passes its own.

    Returns:
        Nested dict keyed by metric class path and test set name.

    Raises:
        ValueError: If no test sets can be resolved from either
            ``metrics_config.dataset.test`` or ``metrics_config.inference_dir``,
            or if ``metrics_config.metrics_dir`` is missing or empty.

    Examples:
        >>> results = measure(metrics_config, inference_config)  # doctest: +SKIP
        >>> wer = results["espnet3.systems.esp2_asr.metrics.wer.WER"]  # doctest: +SKIP
        >>> wer["test-clean"]  # doctest: +SKIP
        {'WER': 4.3}
    """
    test_sets = _resolve_test_sets(metrics_config)
    results = {}
    assert getattr(metrics_config, "metrics", None), "Please specify `metrics`!"
    metrics_dir = metrics_config.get("metrics_dir")
    if not metrics_dir:
        raise ValueError("Please specify `metrics_dir` in metrics_config.")

    for idx, metric_config in enumerate(metrics_config.metrics):
        metric = instantiate(metric_config.metric)
        if not isinstance(metric, BaseMetric):
            raise TypeError(f"{type(metric)} is not a valid BaseMetric instance")
        check_metric_contract(metric)

        log_component(
            logger,
            kind="Metric",
            label=str(idx),
            obj=metric,
            max_depth=2,
        )
        configured_inputs = metric_config.get("inputs")
        inputs = check_metric_inputs(metric, configured_inputs) or {}
        results[get_class_path(metric)] = {}
        for test_name in test_sets:
            data = _resolve_inputs(inputs, metrics_config, test_name, inference_config)
            metric_result = metric(data, test_name, metrics_dir)
            check_metric_output(metric, metric_result)
            results[get_class_path(metric)].update({test_name: metric_result})

    out_path = Path(metrics_dir) / "metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return results
