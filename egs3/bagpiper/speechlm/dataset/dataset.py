"""Load prepared Bagpiper inference request manifests into CPU memory."""

from __future__ import annotations

import json
from pathlib import Path

from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field


class BagpiperDataset(BaseDataset):
    """In-memory dataset of validated Bagpiper inference requests.

    Reads the JSONL request manifest produced by
    :class:`egs3.bagpiper.speechlm.dataset.builder.BagpiperDatasetBuilder`
    into CPU memory without re-scanning or re-validating raw dialogue splits.

    Args:
        manifest: Path to a prepared request JSONL file (one JSON object per
            line with ``utt_id``, ``prompt``, optional ``system``, and
            ``speech`` when ``mode == "understand"``).
        mode: ``understand`` for audio and a text question, or ``generate``
            for text-only prompts.

    Raises:
        ValueError: If ``mode`` is unsupported or a JSONL row is malformed.
        FileNotFoundError: If ``manifest`` does not exist.
    """

    def __init__(self, manifest: str | Path, mode: str) -> None:
        """Load and validate requests from a prepared JSONL manifest."""
        if mode not in ("understand", "generate"):
            raise ValueError("mode must be 'understand' or 'generate'")
        self.fields = (
            Field("utt_id", "text"),
            Field("prompt", "text"),
            Field("system", "text", optional=True),
        )
        if mode == "understand":
            self.fields += (Field("speech", "audio"),)

        manifest_path = Path(manifest).resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Prepared request manifest not found: {manifest_path}. "
                "Run the create_dataset stage first."
            )

        required_keys = (
            ("utt_id", "prompt", "speech")
            if mode == "understand"
            else ("utt_id", "prompt")
        )
        self.requests: list[dict[str, str]] = []
        with manifest_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not all(
                    key in row for key in required_keys
                ):
                    raise ValueError(
                        f"Invalid request record at {manifest_path}:{line_number}"
                    )
                if mode == "understand":
                    speech = Path(row["speech"])
                    if not speech.is_absolute():
                        row["speech"] = str((manifest_path.parent / speech).resolve())
                self.requests.append(row)

    def __len__(self) -> int:
        """Return the number of prepared inference requests."""
        return len(self.requests)

    def __getitem__(self, index: int) -> dict[str, str]:
        """Return one validated request record from CPU memory."""
        return self.requests[index]
