#!/usr/bin/env python3
"""Run create_librimix_from_metadata.py of LibriMix with fast metadata tables.

The original script adds one row at a time to pandas DataFrames, and each
addition copies the whole table. With recent pandas versions the 50,800 rows of
train-360 take hours. This wrapper collects the rows in lists instead. The audio
and the csv files are the same.
"""

import sys

import pandas as pd

sys.path.insert(0, "scripts")  # local/data.sh runs this in data/LibriMix

import create_librimix_from_metadata as librimix  # noqa: E402


class RowList:
    """The part of the DataFrame interface that the original script uses."""

    def __init__(self, columns):
        self.columns = columns
        self.rows = []
        self.loc = self

    def __len__(self):
        return len(self.rows)

    def __setitem__(self, index, row):
        if index != len(self.rows):
            raise IndexError(f"Expected row {len(self.rows)}, but got {index}")
        self.rows.append(row)

    def to_csv(self, path, index):
        pd.DataFrame(self.rows, columns=self.columns).to_csv(path, index=index)


def use_row_list(create_table):
    return lambda *args: RowList(list(create_table(*args).columns))


librimix.create_empty_metrics_md = use_row_list(librimix.create_empty_metrics_md)
librimix.create_empty_mixture_md = use_row_list(librimix.create_empty_mixture_md)

if __name__ == "__main__":
    librimix.main(librimix.parser.parse_args())
