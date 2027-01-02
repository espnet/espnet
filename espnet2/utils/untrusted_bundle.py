"""Checks applied while a model bundle loaded without trust is being built.

ESPnet3's ``InferenceModel`` loads a published bundle with
``trust_user_code=False`` by default. While it builds such a bundle, it
enters :func:`untrusted_bundle`, and :meth:`AbsTask.build_model_from_file`
calls :func:`check_bundle_file` on the training config and model file it is
about to read, and :func:`check_bundle_config` on the training config it
read. The checks therefore apply to the files that are actually loaded,
however their paths were given (keyword or positional arguments, or the
``config.yaml`` next to the model file).

Outside :func:`untrusted_bundle` every check does nothing.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Union

#: Components that an untrusted bundle may not select. S3PRL upstreams
#: evaluate strings taken from the checkpoint they load.
REFUSED_COMPONENTS = frozenset({"s3prl"})

_BUNDLE_ROOT: ContextVar[Optional[Path]] = ContextVar(
    "espnet_untrusted_bundle_root", default=None
)


class UntrustedBundleError(ValueError):
    """A bundle loaded without trust reads or selects something it may not."""


@contextmanager
def untrusted_bundle(root: Union[str, Path]) -> Iterator[None]:
    """Apply the untrusted-bundle checks to models built inside the block.

    Args:
        root: The bundle directory. Every training config and model file
            read inside the block must lie in it.
    """
    token = _BUNDLE_ROOT.set(Path(os.path.realpath(root)))
    try:
        yield
    finally:
        _BUNDLE_ROOT.reset(token)


def _hf_blob_stores(root: Path) -> tuple[Path, ...]:
    """Return the Hugging Face blob stores a snapshot file in ``root`` may use.

    ``snapshot_download`` writes ``models--<org>--<name>/snapshots/<rev>/``
    whose files are symlinks into ``models--<org>--<name>/blobs/``. From
    huggingface_hub 2.0, a large (LFS or Xet) blob there is itself a link to
    ``hub/blobs/<xx>/<sha256>``, a store shared by every repository in the
    cache. An empty tuple means ``root`` is not in a snapshot.
    """
    for parent in (root, *root.parents):
        repo = parent.parent.parent
        if parent.parent.name == "snapshots" and repo.name.startswith("models--"):
            return repo / "blobs", repo.parent / "blobs"
    return ()


def _is_under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def check_bundle_file(path: Union[str, Path]) -> Union[str, Path]:
    """Return the file ``path`` reads, refusing it if it is outside the bundle.

    ``path`` is resolved as the operating system opens it (symlinks first,
    then ``..``), and the caller must read the returned path, so the file
    checked is the file read. It must lie in the bundle. The one exception is
    a bundle in the Hugging Face cache: a file in the bundle that is itself a
    symlink may resolve into the blob store of the same cached repository, or
    into the store huggingface_hub 2 shares across the cache.

    Outside :func:`untrusted_bundle`, ``path`` is returned unchanged.

    Raises:
        UntrustedBundleError: If the file lies outside the bundle.
    """
    root = _BUNDLE_ROOT.get()
    if root is None:
        return path
    path = Path(path)
    real = Path(os.path.realpath(path))
    if _is_under(real, root):
        return real
    if (
        path.is_symlink()
        and _is_under(Path(os.path.realpath(path.parent)), root)
        and any(_is_under(real, blobs) for blobs in _hf_blob_stores(root))
    ):
        return real
    raise UntrustedBundleError(
        f"A bundle loaded with trust_user_code=False reads {path}"
        + (f" (resolving to {real})" if str(real) != str(path) else "")
        + f", which is outside the bundle {root}."
    )


def iter_nodes(config: Any) -> Iterator[Any]:
    """Yield every mapping, sequence and scalar in ``config`` once.

    Containers are tracked by identity, so a config with YAML aliases,
    including one that refers to itself, is walked in finite time.
    """
    seen = set()
    stack = [config]
    while stack:
        value = stack.pop()
        if isinstance(value, (Mapping, list, tuple)):
            if id(value) in seen:
                continue
            seen.add(id(value))
            stack.extend(value.values() if isinstance(value, Mapping) else value)
        yield value


def refused_components(config: Any) -> list[str]:
    """Return the values in ``config`` that name a refused component."""
    return sorted(
        {
            value
            for value in iter_nodes(config)
            if isinstance(value, str) and value.lower() in REFUSED_COMPONENTS
        }
    )


def check_bundle_config(config: Any, path: Union[str, Path]) -> None:
    """Refuse a training config of the untrusted bundle that selects S3PRL.

    Raises:
        UntrustedBundleError: If ``config`` selects a component in
            :data:`REFUSED_COMPONENTS`.
    """
    if _BUNDLE_ROOT.get() is None:
        return
    found = refused_components(config)
    if found:
        raise UntrustedBundleError(
            f"{path} selects {', '.join(found)}, which a bundle loaded with "
            "trust_user_code=False may not use: S3PRL upstreams evaluate "
            "strings from the checkpoint they load. Set trust_user_code=True "
            "only if you trust the publisher of this bundle."
        )
