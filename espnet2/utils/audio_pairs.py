import os
from typing import Dict, List, Tuple

from espnet2.fileio.read_text import read_2columns_text


def read_audio_paths(wavdir_or_wavscp: str) -> Dict[str, str]:
    """Read the path of each utterance from a wav.scp or a directory.

    Args:
        wavdir_or_wavscp (str): A wav.scp, or a directory that is searched
            recursively for *.wav and *.flac. In a directory, the file name
            without its extension is the utterance ID.

    Returns:
        Dict[str, str]: Paths by utterance ID.

    Raises:
        ValueError: If a wav.scp has a pipe, or if a directory has two files
            with the same utterance ID.

    """
    if not os.path.isdir(wavdir_or_wavscp):
        paths = read_2columns_text(wavdir_or_wavscp)
        if any(path.endswith("|") for path in paths.values()):
            raise ValueError(f"A pipe in wav.scp is not supported: {wavdir_or_wavscp}")
        return paths

    paths = {}
    for root, _, filenames in os.walk(wavdir_or_wavscp, followlinks=True):
        for filename in filenames:
            utt_id, ext = os.path.splitext(filename)
            if ext not in (".wav", ".flac"):
                continue
            path = os.path.join(root, filename)
            if utt_id in paths:
                raise ValueError(f"{utt_id} has two files: {paths[utt_id]} and {path}")
            paths[utt_id] = path
    return paths


def pair_audio_files(
    gen_wavdir_or_wavscp: str, gt_wavdir_or_wavscp: str
) -> List[Tuple[str, str, str]]:
    """Pair generated and ground truth files that have the same utterance ID.

    The ground truth can have more utterances than the generated files.

    Args:
        gen_wavdir_or_wavscp (str): wav.scp or directory of generated files.
        gt_wavdir_or_wavscp (str): wav.scp or directory of ground truth files.

    Returns:
        List[Tuple[str, str, str]]: Utterance ID, path of the generated file
            and path of the ground truth file, sorted by utterance ID.

    Raises:
        FileNotFoundError: If there are no generated files.
        ValueError: If a generated utterance has no ground truth.

    """
    gen_paths = read_audio_paths(gen_wavdir_or_wavscp)
    gt_paths = read_audio_paths(gt_wavdir_or_wavscp)
    if len(gen_paths) == 0:
        raise FileNotFoundError(f"No generated files in {gen_wavdir_or_wavscp}")
    missing = sorted(gen_paths.keys() - gt_paths.keys())
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} generated utterances have no ground truth in "
            f"{gt_wavdir_or_wavscp}. The first one is {missing[0]}."
        )
    return [
        (utt_id, gen_paths[utt_id], gt_paths[utt_id]) for utt_id in sorted(gen_paths)
    ]
