#!/usr/bin/env python3
# Copyright 2025 Jinchuan Tian (Carnegie Mellon University)
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Text data loading utilities supporting plain and JSONL formats."""

import json
import logging
from pathlib import Path
from typing import Iterator, Tuple

import pyarrow as pa

try:
    from omniio.text.read import text_read_local
except ImportError:
    text_read_local = None

try:
    import duckdb
except ImportError:
    raise ImportError(
        "duckdb is not installed. Please install it with: "
        'pip install "espnet[speechlm]"'
    )


class OmniIOTextReader:
    """Dict-like lazy text reader using omniio parquets.

    Reads compressed text data from omniio parquet files. Text is stored in
    binary format with compression and accessed via byte offsets.

    Args:
        parquet_path: Path to the parquet file containing text metadata.
        valid_ids: List of valid IDs to keep (optional, keeps all if None).
    """

    def __init__(
        self,
        parquet_path: str,
        valid_ids: list = None,
    ):
        """Load text manifest metadata from an omniio parquet file."""
        if text_read_local is None:
            raise ImportError(
                'omniio is not installed. Please install it with: pip install "omniio"'
            )
        # Use a dedicated connection to avoid polluting global state
        conn = duckdb.connect()

        # Register valid_ids as a table for memory-efficient filtering
        # Avoids building a huge SQL string with millions of IDs
        if valid_ids is not None:
            # Create PyArrow table and register - more memory efficient
            valid_ids_table = pa.table({"utt_id": pa.array(valid_ids)})
            conn.register("valid_ids_tbl", valid_ids_table)

            # Use semi-join for efficient filtering
            result = conn.execute(f"""
                SELECT p.* FROM read_parquet('{parquet_path}') p
                SEMI JOIN valid_ids_tbl v ON p.utt_id = v.utt_id
                """)
        else:
            result = conn.execute(f"SELECT * FROM read_parquet('{parquet_path}')")

        self.data = result.pl()

        # Build index without calling to_list() to avoid extra memory copy
        self.index = {
            utt_id: idx for idx, utt_id in enumerate(self.data["utt_id"].to_physical())
        }

        # Clean up connection
        conn.close()

    def __getitem__(self, key: str) -> str:
        """Get text by ID."""
        idx = self.index[key]
        row = self.data.row(idx, named=True)

        return text_read_local(
            row["path"],
            row["start_byte_offset"],
            row["file_size_bytes"],
        ).text

    def __contains__(self, key: str) -> bool:
        """Check if ID exists in manifest."""
        return key in self.index

    def __len__(self) -> int:
        """Return number of items in manifest."""
        return len(self.data)

    def keys(self) -> Iterator[str]:
        """Return iterator over IDs."""
        return iter(self.index.keys())

    def values(self) -> Iterator[str]:
        """Return iterator over text values."""
        for key in self.index:
            yield self[key]

    def items(self) -> Iterator[Tuple[str, str]]:
        """Return iterator over (id, text) pairs."""
        for key in self.index:
            yield key, self[key]


class TextReader:
    """Dict-like text reader supporting plain and JSONL formats.

    Plain format: <id> <text content>
    JSONL format: {"id": "<id>", "text": "<text content>"}

    Format is determined by file suffix (.jsonl for JSONL, otherwise plain).

    Args:
        text_file: Path to text file (plain or JSONL format)
        valid_ids: List of valid IDs to keep (optional, keeps all if None)
    """

    def __init__(self, text_file: str, valid_ids: list = None):
        """Load text entries from a plain or JSONL file."""
        self.data = {}
        text_path = Path(text_file)

        # Determine format by file suffix
        is_jsonl = text_path.suffix == ".jsonl"

        # Convert valid_ids to set for faster lookup
        valid_ids_set = set(valid_ids) if valid_ids is not None else None

        # Load and filter lines
        with open(text_file, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                if is_jsonl:
                    item = json.loads(line)
                    if "id" not in item or "text" not in item:
                        logging.warning(
                            f"Skipping line {line_idx}: missing 'id' or " f"'text' key"
                        )
                        continue
                    example_id = item["id"]
                    content = item["text"]
                else:
                    parts = line.split(maxsplit=1)
                    if len(parts) == 2:
                        example_id, content = parts
                    else:
                        continue

                # Only keep if in valid_ids (or if valid_ids is None)
                if valid_ids_set is None or example_id in valid_ids_set:
                    self.data[example_id] = content

    def __getitem__(self, key: str) -> str:
        """Get text by ID."""
        return self.data[key]

    def __contains__(self, key: str) -> bool:
        """Check if ID exists."""
        return key in self.data

    def __len__(self) -> int:
        """Return number of items."""
        return len(self.data)

    def keys(self):
        """Return iterator over IDs."""
        return self.data.keys()

    def values(self):
        """Return iterator over texts."""
        return self.data.values()

    def items(self):
        """Return iterator over (id, text) pairs."""
        return self.data.items()
