"""Publication-side inference API for packed ESPnet models.

This module is the runtime entry point used after ``pack_model()`` has created
an unpacked publication bundle. The public API is :class:`InferenceModel`,
which loads ``conf/inference.yaml`` from that bundle, rebuilds the configured
backend through :class:`espnet3.systems.base.inference_provider.InferenceProvider`,
and exposes a small direct-inference interface for single samples and batches.

Typical call flow:

- ``espnet3.publication.InferenceModel.from_packed(...)``
- read ``meta.yaml``
- locate and resolve ``conf/inference.yaml``
- optionally allow bundled recipe code when ``trust_user_code=True``
- instantiate the backend model and inference contract
- run ``forward()`` or ``forward_batch()``
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml
from espnet_model_zoo.downloader import ModelDownloader
from hydra.errors import InstantiationException
from hydra.utils import get_class
from omegaconf import DictConfig, ListConfig, OmegaConf

from espnet2.utils.untrusted_bundle import (
    UntrustedBundleError,
    check_bundle_file,
    refused_components,
    untrusted_bundle,
)
from espnet3.contract.inference import load_inference_contract
from espnet3.systems.base.inference_provider import InferenceProvider
from espnet3.systems.base.inference_runner import InferenceRunner, _load_output_fn
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.logging_utils import configure_logging
from espnet3.utils.untrusted_targets import UNUSED_BY_INFERENCE_MODEL, check_targets

logger = configure_logging()


def _load_inference_config(
    config_path: Path,
    bundle_root: Path,
) -> DictConfig:
    """Load a packed inference config and bind it to the bundle root.

    Called by :meth:`InferenceModel.from_packed` after the packed bundle has
    been located. Packed configs are written with ``recipe_dir: .``,
    so this helper rewrites ``recipe_dir`` to the unpacked bundle root before
    resolving OmegaConf interpolations.
    """
    config = load_config_with_defaults(str(config_path), resolve=False)
    config.recipe_dir = str(bundle_root)
    OmegaConf.resolve(config)
    return config


def _get_bundled_module_names(bundle_root: Path) -> set[str]:
    """Return importable top-level module names shipped in the bundle.

    Called by :meth:`InferenceModel.from_packed` before deciding whether the
    packed config references recipe-local Python code. Only top-level package
    directories and ``.py`` files are considered because those are the names
    that can appear in import paths inside the packed config.
    """
    bundled_modules = set()
    for child in bundle_root.iterdir():
        if child.is_dir() and (child / "__init__.py").exists():
            bundled_modules.add(child.name)
        elif child.is_file() and child.suffix == ".py":
            bundled_modules.add(child.stem)
    return bundled_modules


def _check_bundled_module_conflicts(
    bundled_modules: set[str], bundle_root: Path
) -> None:
    """Reject bundled module names already imported from somewhere else.

    Called by :meth:`InferenceModel.from_packed` before the bundle root is put on
    ``sys.path``. Python reuses an entry in ``sys.modules`` without looking at
    ``sys.path``, so a bundle's ``src`` would silently resolve to a ``src``
    imported earlier (another recipe or bundle) and run that code instead.
    """
    root = bundle_root.resolve()
    conflicts = []
    for name in sorted(bundled_modules):
        module = sys.modules.get(name)
        if module is None:
            continue
        locations = [getattr(module, "__file__", None)]
        locations.extend(getattr(module, "__path__", None) or [])
        locations = [Path(location).resolve() for location in locations if location]
        if not any(root in (loc, *loc.parents) for loc in locations):
            where = locations[0] if locations else "an unknown location"
            conflicts.append(f"{name} (already imported from {where})")
    if conflicts:
        raise ValueError(
            "The bundle ships modules whose names were already imported from "
            "elsewhere, so its code would not be the code that runs: "
            + ", ".join(conflicts)
            + ". Load the bundle in a fresh process or rename the bundled modules."
        )


def _uses_bundled_code(
    config: DictConfig,
    bundled_modules: set[str],
) -> bool:
    """Return whether a config references importable modules in the bundle.

    Called by :meth:`InferenceModel.from_packed` to decide whether loading the
    packed model would execute bundled recipe code. The check walks the config
    tree and looks for string values that either equal a bundled module name or
    start with ``<module>.``.
    """
    if not bundled_modules:
        return False

    stack = [OmegaConf.to_container(config, resolve=False)]
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            if any(
                value == module or value.startswith(f"{module}.")
                for module in bundled_modules
            ):
                return True
            continue
        if isinstance(value, Mapping):
            stack.extend(value.values())
            continue
        if isinstance(value, (list, tuple)):
            stack.extend(value)
    return False


def _validate_untrusted_config(config: DictConfig, bundled_modules: set[str]) -> None:
    """Reject inference configurations that require trusting executable code.

    Keys in ``UNUSED_BY_INFERENCE_MODEL`` (the ``dataset`` block) are not
    checked: :meth:`InferenceModel.from_packed` removes them from an
    untrusted config before building it.
    """
    config = OmegaConf.masked_copy(
        config, [key for key in config if key not in UNUSED_BY_INFERENCE_MODEL]
    )
    contract = getattr(config, "contract", None)
    if contract and contract.get("imports", []):
        raise ValueError("contract.imports requires trust_user_code=True")
    if _uses_bundled_code(config, bundled_modules):
        raise ValueError(
            "This inference config references bundled user code. "
            "Set trust_user_code=True to allow imports from the published bundle."
        )
    check_targets(config, "This inference config")
    output_fn = getattr(config, "output_fn", None)
    if output_fn:
        raise ValueError(
            f"This inference config sets output_fn={output_fn!r}, which "
            "is imported and run as user code. Set trust_user_code=True "
            "only if you trust the publisher of this bundle."
        )


def _apply_model_overrides(config, overrides):
    """Merge constructor overrides before checking all Hydra targets for trust."""
    if overrides:
        if config.get("model") is None:
            raise ValueError("inference config has no model to override")
        config.model = OmegaConf.merge(config.model, overrides)


def bundle_needs_trust(bundle_root: Path, inference_config: str | None = None) -> bool:
    """Return whether loading the bundle needs ``trust_user_code=True``.

    True when the inference config fails the checks that
    :meth:`InferenceModel.from_packed` applies before building anything, when
    a training config the backend reads selects a component that an untrusted
    bundle may not load (S3PRL), or when it reads a file the untrusted-bundle
    check places outside the bundle. Other YAML files in the bundle, such as
    ``conf/metrics.yaml``, are not read when the model loads and do not count;
    see :func:`_files_read_by_backend`. Only configs and Python files are
    read, so a bundle downloaded without its weights is enough.

    ``pack_model`` uses it to write the README example, and
    ``ci/check_hf_trust_flags.py`` to check the examples published on the Hub.

    Args:
        bundle_root: Directory of the bundle.
        inference_config: Path of the inference config relative to
            ``bundle_root``. When omitted it is read from ``meta.yaml``;
            ``pack_model`` passes it because it writes ``meta.yaml`` last.
    """
    # resolved, as InferenceModel.from_packed resolves it: the config's paths are
    # resolved against recipe_dir, which is set to this root
    bundle_root = Path(bundle_root).resolve()
    inference_rel = inference_config
    if inference_rel is None:
        with (bundle_root / "meta.yaml").open("r", encoding="utf-8") as f:
            meta = yaml.safe_load(f) or {}
        inference_rel = (meta.get("yaml_files") or {}).get("inference_config")
    if not inference_rel:
        raise FileNotFoundError(
            f"{bundle_root / 'meta.yaml'} has no yaml_files.inference_config"
        )
    config = _load_inference_config(bundle_root / inference_rel, bundle_root)
    try:
        _validate_untrusted_config(config, _get_bundled_module_names(bundle_root))
    except ValueError:
        return True
    try:
        with untrusted_bundle(bundle_root):
            # the check build_model_from_file applies to every file it opens,
            # so a file in the Hugging Face cache (a symlink into its blob
            # store) is accepted exactly when the loader accepts it
            configs = []
            for path, is_config in _files_read_by_backend(config, bundle_root):
                checked = Path(check_bundle_file(path))
                if is_config:
                    configs.append(checked)
    except UntrustedBundleError:
        return True  # refused without trust, read with it
    for path in configs:
        if not path.is_file():
            continue  # the backend cannot read it either
        try:
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except (yaml.YAMLError, UnicodeDecodeError):
            continue  # the backend cannot read it either
        if refused_components(data):
            return True
    return False


#: A language model's file argument is ``<prefix>file`` (``lm_file``,
#: ``src_lm_file``) instead of ``<prefix>model_file``.
_LM_FILE_SUFFIX = "lm_file"


def _files_read_by_backend(
    config: DictConfig, bundle_root: Path
) -> list[tuple[Path, bool]]:
    """Return the files building ``config.model`` reads, and which are configs.

    Only ``config.model`` is built (``InferenceProvider.build_model``). The
    ESPnet2 backends allowed without trust pass ``<prefix>train_config`` and
    ``<prefix>model_file`` to ``AbsTask.build_model_from_file``, which checks
    both files are in the bundle, reads the training config (or, when it is
    not given, ``config.yaml`` next to the model file) and checks that config
    for S3PRL. A language model (``lm_train_config`` with ``lm_file``) is
    built only when ``lm_train_config`` is given.

    Each entry is ``(path, is_config)``. Paths are as written (symlinks are
    not resolved; :func:`check_bundle_file` decides whether each is in the
    bundle). The model file itself need not exist, so a bundle downloaded
    without its weights gives the same answer.
    """
    root = Path(bundle_root)
    model = OmegaConf.to_container(config, resolve=True).get("model")
    if not isinstance(model, dict):
        return []

    def as_path(value):
        if not isinstance(value, str) or not value:
            return None
        return Path(value) if Path(value).is_absolute() else root / value

    prefixes = set()
    for key in model:
        if not isinstance(key, str):
            continue
        if key.endswith("train_config"):
            prefixes.add(key[: -len("train_config")])
        elif key.endswith("model_file"):
            prefixes.add(key[: -len("model_file")])
        elif key.endswith(_LM_FILE_SUFFIX):
            prefixes.add(key[: -len("file")])
    files = []
    for prefix in sorted(prefixes):
        is_lm = prefix.endswith("lm_")
        train_config = as_path(model.get(f"{prefix}train_config"))
        model_file = as_path(
            model.get(f"{prefix}file" if is_lm else f"{prefix}model_file")
        )
        if is_lm and train_config is None:
            continue  # the backend skips the language model
        if train_config is not None:
            files.append((train_config, True))
        elif model_file is not None:
            files.append((model_file.parent / "config.yaml", True))
        if model_file is not None:
            files.append((model_file, False))
    return files


class InferenceModel:
    """User-facing inference wrapper for packaged ESPnet models.

    This class is the public runtime API for a bundle produced by
    ``espnet3.utils.publication_utils.pack_model()``. It sits on the publication side of
    the pipeline: stage runners produce the packed directory, then external
    callers use :class:`InferenceModel` to reopen that directory and execute
    the bundled inference configuration without going back through
    ``run.py``.

    Internally the wrapper rebuilds the backend declared in
    ``conf/inference.yaml`` through :class:`InferenceProvider` and sends
    samples through the same runner and inference contract as recipe inference.
    Older bundles may still use a recipe ``output_fn``.

    The inference model can be built from:

    - a packaged model tag via :meth:`from_pretrained`
    - a packed model directory via :meth:`from_packed`

    When bundled user code is enabled, the packed bundle root is added to
    ``sys.path`` before backend construction. This is meant for explicitly
    trusted recipe code bundled with the published model.

    Args:
        The constructor is usually reached through :meth:`from_packed` or
        :meth:`from_pretrained`, not called directly. Those classmethods handle
        bundle lookup, config loading, and bundled-code trust checks before
        passing the resolved inference config here.

    Notes:
        This wrapper does not require dataset objects. Single-sample inference
        accepts either a raw value for single-input models or a mapping that
        contains the configured ``input_key`` fields.

    Examples:
        >>> model = InferenceModel.from_pretrained(
        ...     "espnet/some_model",
        ...     trust_user_code=True,
        ... )
        >>> result = model(audio_array)
        >>> batch = model.forward_batch([audio_a, audio_b])
    """

    def __init__(self, inference_config: DictConfig) -> None:
        """Initialize the inference model from a resolved inference config.

        Called by :meth:`from_packed` and :meth:`from_pretrained` after bundle
        discovery and trust checks are complete. This constructor instantiates
        the backend model, loads its inference contract, and normalizes
        ``input_key`` into either a string or a list of strings.

        Args:
            inference_config: Resolved inference config loaded from the packed
                bundle.
        """
        provider_target = getattr(
            getattr(inference_config, "provider", None), "_target_", None
        )
        provider_cls = (
            get_class(provider_target) if provider_target else InferenceProvider
        )
        runner_target = getattr(
            getattr(inference_config, "runner", None), "_target_", None
        )
        self.runner_cls = get_class(runner_target) if runner_target else InferenceRunner

        self.contract = load_inference_contract(
            getattr(inference_config, "contract", None)
        )
        self.idx_key = getattr(inference_config, "idx_key", "utt_id")
        input_key = getattr(inference_config, "input_key", "speech")
        self.input_key = (
            list(input_key)
            if isinstance(input_key, (list, tuple, ListConfig))
            else input_key
        )
        if self.contract is not None:
            self.contract.validate_input_keys(self.input_key)
        output_fn_path = getattr(inference_config, "output_fn", None)
        if self.contract is not None and output_fn_path:
            raise ValueError("output_fn cannot be combined with an inference contract")
        self.model = provider_cls.build_model(inference_config)
        self.output_fn = _load_output_fn(output_fn_path) if output_fn_path else None

    @classmethod
    def from_packed(
        cls,
        pack_dir: str | Path,
        trust_user_code: bool = False,
        device: str | None = None,
        **model_overrides: Any,
    ) -> "InferenceModel":
        """Build an inference model from a packed model directory.

        This is the main entry point for local publication bundles. It is
        called by external users, CI checks, and any runtime that already has
        an unpacked ``pack_model()`` output directory. The method validates the
        bundle layout, loads ``meta.yaml``, finds ``yaml_files.inference_config``,
        resolves the inference config against the bundle root, and then
        instantiates :class:`InferenceModel`.

        If the config references modules bundled alongside the model, the load
        is blocked unless ``trust_user_code=True``. In that case the bundle root
        is inserted into ``sys.path`` and the config is reloaded so import-based
        objects resolve against the newly trusted code.

        With ``trust_user_code=False`` the bundle may build only the classes in
        :data:`espnet3.utils.untrusted_targets.UNTRUSTED_ALLOWED_TARGETS`: the
        ESPnet2 inference backends and the shared provider and runners. Bundles
        of ESPnet3 system backends need ``trust_user_code=True``. The
        ``dataset`` block is removed, since this class never builds it. While
        the model is built, the training configs and model files the backend
        reads must lie in the bundle and may not select S3PRL (see
        :mod:`espnet2.utils.untrusted_bundle`).

        Args:
            pack_dir: Path to the output directory created by
                ``espnet3.utils.publication_utils.pack_model()``. This directory must
                contain ``conf/inference.yaml`` and any files referenced by
                that config.
            trust_user_code: Set to ``True`` to allow importing bundled recipe
                code from the pack directory and building targets outside
                the allowlist. Required when the inference config references
                modules shipped inside the bundle. Set it only for bundles
                whose publisher you trust.
            device: Optional runtime device override. Set it to ``"auto"`` to
                let the provider select a device automatically.
            **model_overrides: Constructor arguments merged into ``model``
                before trust validation, e.g. ``beam_size=5``. Hydra control
                keys such as ``_target_`` cannot be overridden.

        Returns:
            InferenceModel: Inference model loaded from ``pack_model`` output.

        Raises:
            FileNotFoundError: If the bundle directory, ``meta.yaml``, or the
                referenced inference config is missing.
            ValueError: If the config requires bundled user code, names a
                target outside the allowlist, passes positional arguments,
                or makes the backend read a file outside the bundle or a
                training config that selects S3PRL, but ``trust_user_code``
                is ``False``.

        Notes:
            ``meta.yaml`` is treated as the source of truth for locating the
            packed inference config. The method does not assume that the config
            lives at a fixed path other than the metadata contract written by
            ``pack_model()``.

        Examples:
            >>> model = InferenceModel.from_packed("/path/to/packed_model")
            >>> result = model(audio_array)

            >>> model = InferenceModel.from_packed(
            ...     "/path/to/packed_model",
            ...     trust_user_code=True,
            ... )
        """
        if any(name.startswith("_") for name in model_overrides):
            raise ValueError("Model overrides cannot change Hydra control keys")
        bundle_root = Path(pack_dir).resolve()
        if not bundle_root.is_dir():
            raise FileNotFoundError(
                "pack_dir must point to the output directory created by "
                f"pack_model(), but got: {bundle_root}"
            )

        meta_path = bundle_root / "meta.yaml"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"pack_dir must contain meta.yaml from pack_model(), "
                f"but none was found under: {bundle_root}"
            )
        with meta_path.open("r", encoding="utf-8") as f:
            meta = yaml.safe_load(f) or {}

        schema = int(meta.get("schema_version", 0))
        if schema == 0:
            logger.warning(
                "Bundle at %s has no schema_version (legacy format). "
                "Some features may not be available.",
                bundle_root,
            )
        elif schema == 1:
            pass
        else:
            raise ValueError(
                f"Bundle was produced by a newer pack_model "
                f"(schema_version={schema}) than this installation supports. "
                f"Upgrade espnet3."
            )

        inference_config_rel = (meta.get("yaml_files") or {}).get("inference_config")
        if not inference_config_rel:
            raise FileNotFoundError(
                "meta.yaml must contain yaml_files.inference_config, "
                f"but it was missing in: {meta_path}"
            )
        inference_config_path = bundle_root / inference_config_rel
        if not inference_config_path.is_file():
            raise FileNotFoundError(
                "inference config listed in meta.yaml not found: "
                f"{inference_config_path}"
            )
        inference_config = _load_inference_config(
            inference_config_path,
            bundle_root=bundle_root,
        )
        _apply_model_overrides(inference_config, model_overrides)
        bundled_modules = _get_bundled_module_names(bundle_root)

        contract_config = getattr(inference_config, "contract", None)
        contract_imports = (
            list(contract_config.get("imports", [])) if contract_config else []
        )
        if not trust_user_code:
            for key in UNUSED_BY_INFERENCE_MODEL:
                inference_config.pop(key, None)
            _validate_untrusted_config(inference_config, bundled_modules)

        if _uses_bundled_code(inference_config, bundled_modules) or contract_imports:
            _check_bundled_module_conflicts(bundled_modules, bundle_root)
            bundle_root_str = str(bundle_root)
            if bundle_root_str not in sys.path:
                sys.path.insert(0, bundle_root_str)
            inference_config = _load_inference_config(
                inference_config_path,
                bundle_root=bundle_root,
            )
            _apply_model_overrides(inference_config, model_overrides)

        if device is not None:
            # Work on a copy: callers may reuse the config, and ``auto`` means
            # defer device selection to InferenceProvider's normal policy.
            inference_config = OmegaConf.create(
                OmegaConf.to_container(inference_config, resolve=False)
            )
            if device == "auto":
                inference_config.pop("device", None)
            else:
                OmegaConf.update(inference_config, "device", device, force_add=True)

        if trust_user_code:
            return cls(inference_config)
        try:
            with untrusted_bundle(bundle_root):
                return cls(inference_config)
        except InstantiationException as e:
            cause = e.__cause__
            while cause is not None and not isinstance(cause, UntrustedBundleError):
                cause = cause.__cause__
            if cause is None:
                raise
            raise cause from e

    @classmethod
    def from_pretrained(
        cls,
        model_tag: str,
        trust_user_code: bool = False,
        device: str | None = None,
        **model_overrides: Any,
    ) -> "InferenceModel":
        """Download a packaged model and build an inference model from it.

        This is the remote-loading companion to :meth:`from_packed`. It is
        called when the caller has an ``espnet_model_zoo`` tag rather than a
        local packed directory. The downloader fetches and unpacks the model
        assets first, then this method locates the unpacked bundle root and
        delegates to :meth:`from_packed` for the actual config loading and
        backend construction.

        ``device`` is forwarded to :meth:`from_packed` as a runtime override.

        Args:
            model_tag: Pretrained model identifier understood by
                ``espnet_model_zoo``.
            trust_user_code: Forwarded to :meth:`from_packed`.
            device: Forwarded to :meth:`from_packed`.
            **model_overrides: Model constructor arguments forwarded to from_packed.

        Returns:
            InferenceModel: Downloaded inference model.

        Raises:
            RuntimeError: If the downloaded artifacts do not include an
                ``inference_config`` entry.

        Notes:
            The downloader returns individual artifact paths. This method uses
            the downloaded ``inference_config`` path to recover the enclosing
            pack directory expected by :meth:`from_packed`.

        Examples:
            >>> model = InferenceModel.from_pretrained("espnet/some_model")
            >>> text = model(audio_array)

            >>> model = InferenceModel.from_pretrained(
            ...     "espnet/some_model",
            ...     trust_user_code=True,
            ... )
        """
        artifacts = ModelDownloader().download_and_unpack(model_tag)
        if "inference_config" not in artifacts:
            raise RuntimeError(
                "downloaded model artifacts must include inference_config so "
                "InferenceModel can locate the pack_model() output directory."
            )
        inference_config_path = Path(artifacts["inference_config"])
        pack_dir = inference_config_path.parent.parent
        return cls.from_packed(
            pack_dir, trust_user_code=trust_user_code, device=device, **model_overrides
        )

    @property
    def primary_input_key(self) -> str:
        """Return the single configured input key.

        Returns:
            The only entry of ``input_key``, or ``input_key`` itself when it is
            a string.

        Raises:
            RuntimeError: If ``input_key`` lists more than one key.

        Examples:
            >>> model = InferenceModel.from_packed("pack_dir")  # doctest: +SKIP
            >>> model.primary_input_key  # doctest: +SKIP
            'speech'
        """
        if isinstance(self.input_key, list):
            if len(self.input_key) != 1:
                raise RuntimeError(
                    "A scalar sample requires exactly one configured input_key."
                )
            return self.input_key[0]
        return self.input_key

    def _build_single_inputs(self, sample: Any) -> tuple[dict[str, Any], Any]:
        """Normalize one sample into backend keyword arguments.

        Called by :meth:`forward` before invoking the backend model. Mapping
        inputs are filtered down to the configured ``input_key`` fields, while
        scalar inputs are wrapped under :attr:`primary_input_key`.
        """
        if isinstance(sample, Mapping):
            keys = (
                self.input_key if isinstance(self.input_key, list) else [self.input_key]
            )
            unknown = set(sample) - set(keys) - {self.idx_key}
            inputs = {}
            optional_keys = (
                {spec.name for spec in self.contract.inputs if spec.optional}
                if self.contract is not None
                else set()
            )
            for key in keys:
                if key not in sample:
                    if key in optional_keys:
                        continue
                    raise KeyError(f"Input key '{key}' not found in sample.")
                inputs[key] = sample[key]
            if unknown:
                raise TypeError(f"Unknown inference input(s): {sorted(unknown)}")
            return inputs, sample

        key = self.primary_input_key
        return {key: sample}, {key: sample}

    def _normalize_sample_for_runner(self, sample: Any) -> dict[str, Any]:
        """Normalize a publication sample to the mapping form expected by the runner."""
        _, data = self._build_single_inputs(sample)
        return data

    def forward(self, sample: Any, idx: Any = 0, **extra_kwargs: Any) -> Any:
        """Run inference for a single sample.

        This is the main execution method used by :meth:`__call__` and by
        :meth:`forward_batch`. It normalizes the sample to match the configured
        model input signature, calls the instantiated backend, and then applies
        the configured output contract.

        Args:
            sample: Either a raw input value for single-input models or a
                mapping containing the configured input key(s).
            idx: Optional sample identifier attached to contracted output.
            **extra_kwargs: Additional keyword arguments forwarded to the
                underlying model callable (e.g. ``beam_size`` for demo
                overrides).

        Returns:
            Any: Validated backend output when a contract is configured.

        Raises:
            KeyError: If a required input field is missing.
            RuntimeError: If a scalar sample is used with multiple input keys.

        Examples:
            >>> model = InferenceModel.from_packed("/path/to/packed_model")
            >>> result = model.forward(audio_array)

            >>> result = model.forward(
            ...     {"speech": audio_array, "text": "prompt"},
            ...     idx="utt-0001",
            ... )
        """
        data = self._normalize_sample_for_runner(sample)
        env = {
            "input_key": self.input_key,
            "output_fn": self.output_fn,
            "inference_contract": self.contract,
            "idx_key": self.idx_key,
            "model_kwargs": extra_kwargs,
        }
        dataset = {idx: data}
        return self.runner_cls.forward(idx, dataset=dataset, model=self.model, **env)

    def __call__(self, sample: Any, idx: Any = 0, **extra_kwargs: Any) -> Any:
        """Alias for :meth:`forward`.

        This keeps the publication API convenient for interactive use, so
        callers can write ``model(sample)`` instead of ``model.forward(sample)``.
        """
        return self.forward(sample, idx=idx, **extra_kwargs)

    def forward_batch(
        self,
        samples: Sequence[Any],
        indices: Sequence[Any] | None = None,
    ) -> list[Any]:
        """Run inference for a batch of samples.

        This helper uses the runner's batched execution path. The configured
        runner must support batches; errors are propagated to the caller.

        Args:
            samples: Sequence of raw inputs or sample mappings.
            indices: Optional per-sample identifiers forwarded to
                the output records. Defaults to ``range(len(samples))``.

        Returns:
            list[Any]: One output per sample.

        Raises:
            ValueError: If ``indices`` length does not match ``samples``.

        Notes:
            The output list preserves input order. An empty ``samples``
            sequence returns an empty list.

        Examples:
            >>> model = InferenceModel.from_packed("/path/to/packed_model")
            >>> results = model.forward_batch([audio_a, audio_b])
        """
        sample_list = list(samples)
        if indices is None:
            index_list = list(range(len(sample_list)))
        else:
            index_list = list(indices)
            if len(index_list) != len(sample_list):
                raise ValueError("indices must have the same length as samples.")
        if not sample_list:
            return []

        normalized_samples = [
            self._normalize_sample_for_runner(sample) for sample in sample_list
        ]

        if len(set(index_list)) != len(index_list):
            raise ValueError("indices must be unique for batched inference.")
        dataset = {idx: sample for idx, sample in zip(index_list, normalized_samples)}
        env = {
            "input_key": self.input_key,
            "output_fn": self.output_fn,
            "inference_contract": self.contract,
            "idx_key": self.idx_key,
        }
        batch_result = self.runner_cls.forward(
            index_list, dataset=dataset, model=self.model, **env
        )
        if isinstance(batch_result, (list, tuple)) and len(batch_result) == len(
            sample_list
        ):
            return list(batch_result)
        raise ValueError(
            "Batched inference must return a sequence with one result per "
            "input sample; "
            f"got {type(batch_result).__name__}."
        )
