"""Small helpers for downloading and extracting archives with progress logging."""

from __future__ import annotations

import logging
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str,
    log_dir: Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Set up a logger with console and optional file handlers.

    This helper configures a named logger with a standard formatter and:
      - A stream handler for console output (added once per logger).
      - A file handler that writes to `download.log` in `log_dir`, if provided.

    Args:
        name (str): Logger name (e.g., "espnet3.download").
        log_dir (Path | None): Directory for the optional log file.
            When provided, `download.log` is created under this directory.
        level (int): Logging level (e.g., logging.INFO).

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(sh)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        target = (log_dir / "download.log").resolve()
        existing_files = [
            Path(h.baseFilename).resolve()
            for h in logger.handlers
            if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None)
        ]
        if target not in existing_files:
            fh = logging.FileHandler(target)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger


def _log(logger: Optional[logging.Logger], message: str) -> None:
    """Log a message using the logger if provided; otherwise use module logging."""
    if logger is None:
        logging.getLogger(__name__).info(message)
    else:
        logger.info(message)


@dataclass
class DownloadProgress:
    """Callable progress hook for urllib to log download percentage."""

    logger: Optional[logging.Logger]
    name: str
    step_percent: int = 5

    def __post_init__(self) -> None:
        """Initialize the internal progress bucket."""
        self._last_bucket: int | None = None

    def __call__(self, block_num: int, block_size: int, total_size: int) -> None:
        """Log progress for the current urllib download callback."""
        if total_size <= 0:
            return

        downloaded = block_num * block_size
        percent = int(downloaded * 100 / total_size)

        bucket = percent // self.step_percent
        if self._last_bucket is None or bucket != self._last_bucket:
            self._last_bucket = bucket
            _log(
                self.logger,
                (
                    f"Downloading {self.name}: {percent}% "
                    f"({downloaded / 1024 / 1024:.1f}MB / "
                    f"{total_size / 1024 / 1024:.1f}MB)"
                ),
            )


def download_url(
    url: str,
    dst_path: Path,
    logger: logging.Logger | None = None,
    step_percent: int = 5,
    resume: bool = False,
    timeout: float = 600,
) -> None:
    """Download a URL to a local path with progress logging.

    By default this uses `urllib.request.urlretrieve` and logs progress at
    fixed percentage intervals (default: every 5%). The destination directory
    is created if needed.

    With ``resume=True`` the download can be interrupted and run again: a
    file that already has the server's size is kept, and a shorter one is
    continued with an HTTP Range request. A server that ignores the Range
    header gets the file from the start, so a partial file is never appended
    to the wrong offset. Use it for archives large enough that a job may hit
    its walltime partway through.

    Args:
        url (str): The URL to download.
        dst_path (Path): Destination file path.
        logger (logging.Logger | None): Logger to emit progress messages.
            If None, messages go to this module's logger.
        step_percent (int): Percentage step for progress logging.
        resume (bool): Keep a complete ``dst_path`` and continue a partial
            one instead of downloading from the start.
        timeout (float): Seconds to wait on the connection when ``resume``
            is set. A stalled transfer then fails instead of hanging.

    Raises:
        URLError: If the download fails.
        HTTPError: If the server returns an error response.
        OSError: If, with ``resume``, the downloaded file does not have the
            size the server reported.

    Examples:
        >>> download_url(  # doctest: +SKIP
        ...     "https://openslr.trmal.net/resources/12/dev-clean.tar.gz",
        ...     Path("download/dev-clean.tar.gz"),
        ...     resume=True,
        ... )
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    progress = DownloadProgress(
        logger=logger,
        name=dst_path.name,
        step_percent=step_percent,
    )

    _log(logger, f"Start download: {dst_path.name}")
    _log(logger, f"Target directory: {dst_path.parent.resolve()}")
    if resume:
        _download_resumably(url, dst_path, progress, logger, timeout)
    else:
        urllib.request.urlretrieve(url, dst_path, reporthook=progress)
    _log(logger, f"Download completed: {dst_path.name}")


def _fetch_remote_size(url: str, timeout: float) -> int | None:
    """Return the server's Content-Length for ``url``, or None if it is unknown."""
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
    except OSError as error:
        logging.getLogger(__name__).warning("HEAD %s failed: %s", url, error)
        return None
    return int(length) if length else None


def _download_resumably(
    url: str,
    dst_path: Path,
    progress: DownloadProgress,
    logger: logging.Logger | None,
    timeout: float,
) -> None:
    """Download ``url`` to ``dst_path``, keeping or continuing what is there."""
    expected = _fetch_remote_size(url, timeout)
    have = dst_path.stat().st_size if dst_path.is_file() else 0
    if expected is not None and have == expected:
        _log(logger, f"Already complete: {dst_path.name} ({have} bytes)")
        return

    headers = {}
    mode = "wb"
    if have and expected is not None and have < expected:
        headers["Range"] = f"bytes={have}-"
        mode = "ab"
        _log(logger, f"Resuming {dst_path.name} at {have} of {expected} bytes")
    else:
        have = 0

    chunk_size = 1 << 20
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if mode == "ab" and response.status != 206:
            _log(logger, f"{url} ignored the Range header; restarting")
            mode, have = "wb", 0
        with dst_path.open(mode) as handle:
            written = have
            while True:
                block = response.read(chunk_size)
                if not block:
                    break
                handle.write(block)
                written += len(block)
                if expected:
                    progress(written // chunk_size, chunk_size, expected)

    size = dst_path.stat().st_size
    if expected is not None and size != expected:
        raise OSError(f"{dst_path} is {size} bytes, expected {expected}")


def extract_targz(
    archive_path: Path,
    dst_dir: Path,
    logger: logging.Logger | None = None,
) -> None:
    """Extract a `.tar.gz` archive into a destination directory.

    Args:
        archive_path (Path): Path to the `.tar.gz` archive.
        dst_dir (Path): Directory to extract files into.
        logger (logging.Logger | None): Logger to emit progress messages.

    Raises:
        tarfile.TarError: If the archive is invalid or extraction fails.
    """
    _log(logger, f"Extracting: {archive_path.name}")
    with tarfile.open(archive_path, "r:gz") as tar:
        # filter="data" refuses members whose name escapes dst_dir (absolute
        # paths, "..", links pointing outside). Without it tarfile defaults to
        # "fully_trusted" on Python < 3.14, so a downloaded archive could write
        # anywhere the process can reach.
        tar.extractall(path=dst_dir, filter="data")


def extract_zip(
    archive_path: Path,
    dst_dir: Path,
    logger: logging.Logger | None = None,
) -> None:
    """Extract a `.zip` archive into a destination directory.

    Args:
        archive_path (Path): Path to the `.zip` archive.
        dst_dir (Path): Directory to extract files into.
        logger (logging.Logger | None): Logger to emit progress messages.

    Raises:
        zipfile.BadZipFile: If the archive is invalid or extraction fails.

    Examples:
        >>> from espnet3.utils.download_utils import extract_zip, setup_logger
        >>> logger = setup_logger(name="xxxx")
        >>> extract_zip(Path("downloads/data.zip"), Path("data"), logger=logger)
    """
    _log(logger, f"Extracting: {archive_path.name}")
    with zipfile.ZipFile(archive_path, "r") as zip_ref:
        zip_ref.extractall(dst_dir)
