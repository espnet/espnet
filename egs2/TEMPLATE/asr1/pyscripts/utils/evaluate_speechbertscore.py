#!/usr/bin/env python3

# Copyright 2024 Takaaki Saeki
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""
Evaluate SpeechBERTScore between generated and groundtruth audios.
https://arxiv.org/abs/2401.16812
This can be used to evaluate the performance of text-to-speech,
voice conversion, speech enhancement, etc.

Using discrete-speech-metrics package:
https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics
"""

import argparse
import logging
import os

import librosa
import numpy as np
import soundfile as sf
from discrete_speech_metrics import SpeechBERTScore

from espnet2.utils.audio_pairs import pair_audio_files


def get_parser() -> argparse.Namespace:
    """Get argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate SpeechBERTScore (https://arxiv.org/abs/2401.16812)."
    )
    parser.add_argument(
        "gen_wavdir_or_wavscp",
        type=str,
        help="Path of directory or wav.scp for generated waveforms.",
    )
    parser.add_argument(
        "gt_wavdir_or_wavscp",
        type=str,
        help="Path of directory or wav.scp for ground truth waveforms.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        help="Path of directory to write the results.",
    )
    parser.add_argument(
        "--verbose",
        default=1,
        type=int,
        help="Verbosity level. Higher is more logging.",
    )
    return parser


def main():
    """Run SpeechBERTScore calculation."""
    args = get_parser().parse_args()

    # logging info
    if args.verbose > 1:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s",
        )
    elif args.verbose > 0:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s",
        )
    else:
        logging.basicConfig(
            level=logging.WARN,
            format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s",
        )
        logging.warning("Skip DEBUG/INFO messages")

    # find files
    pairs = pair_audio_files(args.gen_wavdir_or_wavscp, args.gt_wavdir_or_wavscp)
    logging.info("The number of utterances = %d" % len(pairs))

    # Using the best configuration of SpeechBERTScore.
    SR = 16000
    metrics = SpeechBERTScore(sr=SR, model_type="wavlm-large", layer=14, use_gpu=True)

    # calculate SpeechBERTScore.
    spbs_dict = dict()
    for utt_id, gen_path, gt_path in pairs:
        # load wav file as int16
        gen_x, gen_fs = sf.read(gen_path, dtype="int16")
        gt_x, gt_fs = sf.read(gt_path, dtype="int16")

        if gt_fs != SR:
            gt_x = librosa.resample(gt_x.astype(float), orig_sr=gt_fs, target_sr=SR)
        if gen_fs != SR:
            gen_x = librosa.resample(gen_x.astype(float), orig_sr=gen_fs, target_sr=SR)

        # Amp Normalization -1 ~ 1
        gen_amax = np.amax(np.absolute(gen_x))
        gen_x = gen_x.astype(np.float32) / gen_amax
        gt_amax = np.amax(np.absolute(gt_x))
        gt_x = gt_x.astype(np.float32) / gt_amax
        # Calculate SpeechBERTScore.
        spbs, _, _ = metrics.score(gt_x, gen_x)
        logging.info(f"{utt_id} {spbs:.4f}")
        spbs_dict[utt_id] = spbs

    # calculate statistics
    mean_spbs = np.mean(np.array([v for v in spbs_dict.values()]))
    std_spbs = np.std(np.array([v for v in spbs_dict.values()]))
    logging.info(f"Average: {mean_spbs:.4f} ± {std_spbs:.4f}")

    # write results
    if args.outdir is None:
        if os.path.isdir(args.gen_wavdir_or_wavscp):
            args.outdir = args.gen_wavdir_or_wavscp
        else:
            args.outdir = os.path.dirname(args.gen_wavdir_or_wavscp)
    os.makedirs(args.outdir, exist_ok=True)
    with open(f"{args.outdir}/utt2spbs", "w") as f:
        for utt_id in sorted(spbs_dict.keys()):
            spbs = spbs_dict[utt_id]
            f.write(f"{utt_id} {spbs:.4f}\n")
    with open(f"{args.outdir}/spbs_avg_result.txt", "w") as f:
        f.write(f"#utterances: {len(pairs)}\n")
        f.write(f"Average: {mean_spbs:.4f} ± {std_spbs:.4f}")

    logging.info("Successfully finished SpeechBERTScore evaluation.")


if __name__ == "__main__":
    main()
