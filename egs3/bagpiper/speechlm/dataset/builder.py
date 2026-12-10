"""Bagpiper SpeechLM dataset builder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Sequence

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.scp_utils import check_utt_id


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()


def _extract_request(
    key: str, messages: object, mode: str, directory: Path
) -> dict[str, str]:
    """Validate and extract the pre-assistant prompt from one dialogue."""
    if not isinstance(messages, list):
        raise ValueError(f"Expected a messages list for {key!r}")
    prefix: list[list[str]] = []
    for turn in messages:
        if isinstance(turn, list) and turn[:1] == ["assistant"]:
            break
        if (
            not isinstance(turn, list)
            or len(turn) != 3
            or not all(isinstance(value, str) for value in turn)
        ):
            raise ValueError(f"Invalid request turn for {key!r}: {turn!r}")
        prefix.append(turn)

    request: dict[str, str] = {"utt_id": key}
    if prefix and prefix[0][:2] == ["system", "text"]:
        request["system"] = prefix.pop(0)[2]
    expected = [["user", "text"]]
    if mode == "understand":
        expected.insert(0, ["user", "audio"])
    if [turn[:2] for turn in prefix] != expected:
        raise ValueError(
            f"Unexpected {mode} request turns for {key!r}: expected {expected}"
        )
    if mode == "understand":
        if not prefix[0][2]:
            raise ValueError(f"Missing input audio path for {key!r}")
        request["speech"] = str((directory / prefix[0][2]).resolve())
    request["prompt"] = prefix[-1][2]
    return request


def build_request_manifest(
    source_manifest: str | Path,
    mode: str,
    output_manifest: str | Path,
) -> Path:
    """Validate a prepared SpeechLM dialogue split and write a request JSONL.

    All manifest structure, ID uniqueness, and dialogue turn sanity checks run
    here once so :class:`BagpiperDataset` can load the built JSONL directly
    into CPU memory.

    Args:
        source_manifest: Prepared SpeechLM JSON with one ``dialogue`` reader
            and a ``samples`` list of utterance IDs.
        mode: ``understand`` (audio + prompt) or ``generate`` (text prompt).
        output_manifest: Destination JSONL path for validated request records.

    Returns:
        Resolved path to the written request JSONL manifest.

    Raises:
        ValueError: If ``mode`` is invalid or the manifest / dialogue records
            fail validation.
    """
    if mode not in ("understand", "generate"):
        raise ValueError("mode must be 'understand' or 'generate'")
    manifest = Path(source_manifest).resolve()
    with manifest.open(encoding="utf-8") as stream:
        split = json.load(stream)
    entries = split.get("data_entry") if isinstance(split, dict) else None
    if not (
        isinstance(entries, list)
        and len(entries) == 1
        and isinstance(entries[0], dict)
        and entries[0].get("name") == entries[0].get("reader") == "dialogue"
        and isinstance(entries[0].get("path"), str)
        and entries[0]["path"]
    ):
        raise ValueError(f"{manifest} must declare one 'dialogue' JSONL reader")
    source = (manifest.parent / entries[0]["path"]).resolve()

    requested = split.get("samples")
    if not isinstance(requested, list) or not all(
        isinstance(key, str) for key in requested
    ):
        raise ValueError(f"{manifest} must contain a 'samples' list of string IDs")
    selected = {check_utt_id(key) for key in requested}
    if len(requested) != len(selected):
        raise ValueError(f"Duplicate sample IDs in {manifest}")

    indexed: dict[str, dict[str, str]] = {}
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                key = row["example_id"]
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Invalid dialogue at {source}:{line_number}") from exc
            if not isinstance(key, str):
                raise ValueError(f"Invalid example_id at {source}:{line_number}")
            if key in selected:
                if key in indexed:
                    raise ValueError(f"Duplicate dialogue {key!r} in {source}")
                indexed[key] = _extract_request(
                    key, row.get("messages"), mode, source.parent
                )
    missing = selected.difference(indexed)
    if missing:
        raise ValueError(f"Missing {len(missing)} dialogue(s) in {source}")

    out_path = Path(output_manifest).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        for key in requested:
            stream.write(json.dumps(indexed[key], ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)
    return out_path


class BagpiperDatasetBuilder(DatasetBuilder):
    """Download Bagpiper SFT dialogue data and build inference request manifests.

    ``prepare_source()`` fetches the pinned ``prepare_espnet.py`` script from
    Hugging Face and runs it to materialize the raw SpeechLM dialogue splits
    (``{generation,understanding}/{train,valid}.json``). ``build()`` validates
    the evaluation dialogue splits once and writes flat JSONL request manifests
    consumed by :class:`BagpiperDataset`.

    Examples:
        ```python
        builder = BagpiperDatasetBuilder()
        if not builder.is_source_prepared(recipe_dir="."):
            builder.prepare_source(recipe_dir=".")
        if not builder.is_built(recipe_dir="."):
            builder.build(recipe_dir=".")
        ```
    """

    @staticmethod
    def _resolve_paths(
        recipe_dir: str | Path = ".",
        data_root: str | Path | None = None,
        prepared_dir: str | Path | None = None,
        tools_dir: str | Path | None = None,
        partitions: Sequence[str] | None = None,
    ) -> tuple[Path, Path, Path, tuple[str, ...]]:
        recipe_root = Path(recipe_dir).resolve()

        def _resolve(value: str | Path | None, default_rel: str) -> Path:
            path = Path(default_rel) if value is None else Path(value)
            if not path.is_absolute():
                path = recipe_root / path
            return path.resolve()

        prepared_path = _resolve(prepared_dir, _CFG["prepared_dir"])
        if data_root is not None:
            data_root_path = _resolve(data_root, _CFG["data_root"])
        elif prepared_dir is not None and prepared_path.name == "prepared":
            data_root_path = prepared_path.parent
        else:
            data_root_path = _resolve(None, _CFG["data_root"])
        tools_path = _resolve(tools_dir, _CFG["tools_dir"])
        part_tuple = (
            tuple(partitions) if partitions is not None else tuple(_CFG["partitions"])
        )
        return data_root_path, prepared_path, tools_path, part_tuple

    def is_source_prepared(
        self,
        recipe_dir: str | Path = ".",
        data_root: str | Path | None = None,
        prepared_dir: str | Path | None = None,
        partitions: Sequence[str] | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether prepared SpeechLM dialogue splits exist."""
        _, prepared_path, _, part_tuple = self._resolve_paths(
            recipe_dir=recipe_dir,
            data_root=data_root,
            prepared_dir=prepared_dir,
            partitions=partitions,
        )
        return all(
            (prepared_path / partition / f"{split}.json").is_file()
            for partition in part_tuple
            for split in ("train", "valid")
        )

    def prepare_source(
        self,
        recipe_dir: str | Path = ".",
        data_root: str | Path | None = None,
        prepared_dir: str | Path | None = None,
        tools_dir: str | Path | None = None,
        partitions: Sequence[str] | None = None,
        max_shards: int | None = None,
        **_kwargs,
    ) -> None:
        """Download and prepare Bagpiper SFT dialogue splits via ``prepare_espnet.py``.

        Args:
            recipe_dir: Recipe root directory.
            data_root: Root directory passed as ``--data-root`` to
                ``prepare_espnet.py``.
            prepared_dir: Directory containing prepared partition JSONs.
            tools_dir: Local directory where ``prepare_espnet.py`` is downloaded.
            partitions: Dataset partitions to prepare (defaults to
                ``("generation", "understanding")``).
            max_shards: Optional shard cap forwarded as ``--max-shards``.
            **_kwargs: Unused extra options for API compatibility.
        """
        data_root_path, prepared_path, tools_path, part_tuple = self._resolve_paths(
            recipe_dir=recipe_dir,
            data_root=data_root,
            prepared_dir=prepared_dir,
            tools_dir=tools_dir,
            partitions=partitions,
        )
        if self.is_source_prepared(
            recipe_dir=recipe_dir,
            data_root=data_root_path,
            prepared_dir=prepared_path,
            partitions=part_tuple,
        ):
            return

        from huggingface_hub import hf_hub_download

        tools_path.mkdir(parents=True, exist_ok=True)
        script_path = Path(
            hf_hub_download(
                repo_id=_CFG["repo_id"],
                filename=_CFG["script_name"],
                repo_type="dataset",
                revision=_CFG["revision"],
                local_dir=str(tools_path),
            )
        )
        cmd = [
            sys.executable,
            str(script_path),
            "--repo-id",
            str(_CFG["repo_id"]),
            "--revision",
            str(_CFG["revision"]),
            "--data-root",
            str(data_root_path),
        ]
        for partition in part_tuple:
            cmd.extend(["--partition", str(partition)])
        if max_shards is not None:
            cmd.extend(["--max-shards", str(max_shards)])
        subprocess.run(cmd, check=True)

    def is_built(
        self,
        recipe_dir: str | Path = ".",
        data_root: str | Path | None = None,
        prepared_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether validated inference request JSONL manifests exist."""
        _, prepared_path, _, _ = self._resolve_paths(
            recipe_dir=recipe_dir,
            data_root=data_root,
            prepared_dir=prepared_dir,
        )
        return all(
            (prepared_path / spec["output"]).is_file()
            for spec in _CFG["request_manifests"].values()
        )

    def build(
        self,
        recipe_dir: str | Path = ".",
        data_root: str | Path | None = None,
        prepared_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Validate dialogue splits and write prepared request JSONL manifests.

        Args:
            recipe_dir: Recipe root directory.
            data_root: Unused except for path resolution consistency.
            prepared_dir: Directory containing prepared partition JSONs and
                where validated request JSONL manifests are written.
            **_kwargs: Unused extra options for API compatibility.

        Raises:
            RuntimeError: If the required source dialogue splits are missing.
            ValueError: If any dialogue split fails validation.
        """
        _, prepared_path, _, _ = self._resolve_paths(
            recipe_dir=recipe_dir,
            data_root=data_root,
            prepared_dir=prepared_dir,
        )
        for mode, spec in _CFG["request_manifests"].items():
            source_path = prepared_path / spec["source"]
            if not source_path.is_file():
                raise RuntimeError(
                    f"Source manifest not prepared: {source_path}. "
                    "Run prepare_source() or set BAGPIPER_PREPARED."
                )
            output_path = prepared_path / spec["output"]
            build_request_manifest(source_path, mode, output_path)
