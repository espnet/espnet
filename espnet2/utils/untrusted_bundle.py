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
    token = _BUNDLE_ROOT.set(Path(os.path.abspath(root)))
    try:
        yield
    finally:
        _BUNDLE_ROOT.reset(token)


def _hf_blob_store(root: Path) -> Optional[Path]:
    """Return the Hugging Face blob store of the snapshot that holds ``root``.

    ``snapshot_download`` writes ``models--<org>--<name>/snapshots/<rev>/``
    whose files are symlinks into ``models--<org>--<name>/blobs/``.
    """
    for parent in (root, *root.parents):
        if parent.parent.name == "snapshots" and parent.parent.parent.name.startswith(
            "models--"
        ):
            return parent.parent.parent / "blobs"
    return None


def _is_under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def check_bundle_file(path: Union[str, Path]) -> None:
    """Refuse ``path`` unless the file it reads lies in the untrusted bundle.

    ``path`` must lie in the bundle as written, and the file it resolves to,
    after following every symlink, must lie in the bundle too. The one
    exception is a bundle in the Hugging Face cache: a file may resolve into
    the blob store of the same cached repository.

    Raises:
        UntrustedBundleError: If the file lies outside the bundle.
    """
    root = _BUNDLE_ROOT.get()
    if root is None:
        return
    path = Path(os.path.abspath(path))
    real_root = Path(os.path.realpath(root))
    real_path = Path(os.path.realpath(path))
    allowed = [real_root]
    blobs = _hf_blob_store(real_root)
    if blobs is not None:
        allowed.append(blobs)
    if not _is_under(path, root) or not any(_is_under(real_path, a) for a in allowed):
        raise UntrustedBundleError(
            f"A bundle loaded with trust_user_code=False reads {path}"
            + (f" (resolving to {real_path})" if real_path != path else "")
            + f", which is outside the bundle {root}."
        )


def refused_components(config: Any) -> list[str]:
    """Return the values in ``config`` that name a refused component."""
    found = set()
    stack = [config]
    while stack:
        value = stack.pop()
        if isinstance(value, Mapping):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
        elif isinstance(value, str) and value.lower() in REFUSED_COMPONENTS:
            found.add(value)
    return sorted(found)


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
