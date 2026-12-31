import os
from typing import List


def get_basename(path: str) -> str:
    """Return the file name without its directory and extension."""
    return os.path.splitext(os.path.basename(path))[0]


def find_reference_file(gen_path: str, gt_files: List[str]) -> str:
    """Find the reference file of a generated file by its name.

    The name of the reference must occur in the name of the generated file, so
    "utt1_gen.wav" finds "utt1.wav". The longest matching name is used, so
    "utt10.wav" finds "utt10.wav" and not "utt1.wav". Directory names are not
    compared.

    Args:
        gen_path (str): Path of the generated file.
        gt_files (List[str]): Paths of the reference files.

    Returns:
        str: Path of the reference file.

    Raises:
        ValueError: If no reference matches, or if several references with the
            longest name match.

    """
    gen_basename = get_basename(gen_path)
    matches = [p for p in gt_files if get_basename(p) in gen_basename]
    longest = max((len(get_basename(p)) for p in matches), default=0)
    matches = [p for p in matches if len(get_basename(p)) == longest]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one reference file for {gen_path}, but found {matches}"
        )
    return matches[0]
