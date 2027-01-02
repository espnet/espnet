#!/usr/bin/env python3

# Copyright 2020 Wen-Chin Huang and Tomoki Hayashi
# Copyright 2023 Dan Lim
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Evaluate Speaker Embedding Cosine Similarity
between generated and groundtruth audios using X-vector
of the speechbrain pretrained models"""

import argparse
import logging
import os

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy import spatial
from speechbrain.dataio.preprocess import AudioNormalizer
from speechbrain.pretrained import EncoderClassifier

from espnet2.utils.audio_pairs import pair_audio_files


class XVExtractor:
    """Extract X-vector from speechbrain pretrained models"""

    def __init__(self, args, device):
        self.device = device
        self.audio_norm = AudioNormalizer()
        self.model = EncoderClassifier.from_hparams(
            source=args.pretrained_model, run_opts={"device": device}
        )

    def __call__(self, wav, in_sr):
        wav = self.audio_norm(torch.from_numpy(wav), in_sr).to(self.device)
        embeds = self.model.encode_batch(wav).detach().cpu().numpy()[0]
        return embeds


def get_parser() -> argparse.Namespace:
    """Get argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate Speaker Embedding Cosine Similarity."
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

    # analysis related
    parser.add_argument(
        "--pretrained_model",
        default="speechbrain/spkrec-ecapa-voxceleb",
        type=str,
        help="Speechbrain pretrained model.",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Inference device")
    parser.add_argument(
        "--verbose",
        default=1,
        type=int,
        help="Verbosity level. Higher is more logging.",
    )
    return parser


def main():
    """Run SECS calculation."""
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

    if torch.cuda.is_available() and ("cuda" in args.device):
        device = args.device
    else:
        device = "cpu"

    xv_extractor = XVExtractor(args, device)

    # calculate SECS
    secs_dict = dict()
    for utt_id, gen_path, gt_path in pairs:
        # load wav file as int16
        gen_x, gen_fs = sf.read(gen_path, dtype="int16")
        gt_x, gt_fs = sf.read(gt_path, dtype="int16")

        fs = gen_fs
        if gen_fs != gt_fs:
            gt_x = librosa.resample(gt_x.astype(float), orig_sr=gt_fs, target_sr=gen_fs)

        # Amp Normalization -1 ~ 1
        gen_amax = np.amax(np.absolute(gen_x))
        gen_x = gen_x.astype(np.float32) / gen_amax
        gt_amax = np.amax(np.absolute(gt_x))
        gt_x = gt_x.astype(np.float32) / gt_amax
        # X-vector embedding
        gen_embeds = xv_extractor(gen_x, fs)
        gt_embeds = xv_extractor(gt_x, fs)
        # Cosine Similarity
        secs = 1 - spatial.distance.cosine(gen_embeds[0], gt_embeds[0])
        logging.info(f"{utt_id} {secs:.4f}")
        secs_dict[utt_id] = secs

    # calculate statistics
    mean_secs = np.mean(np.array([v for v in secs_dict.values()]))
    std_secs = np.std(np.array([v for v in secs_dict.values()]))
    logging.info(f"Average: {mean_secs:.4f} ± {std_secs:.4f}")

    # write results
    if args.outdir is None:
        if os.path.isdir(args.gen_wavdir_or_wavscp):
            args.outdir = args.gen_wavdir_or_wavscp
        else:
            args.outdir = os.path.dirname(args.gen_wavdir_or_wavscp)
    os.makedirs(args.outdir, exist_ok=True)
    with open(f"{args.outdir}/utt2secs", "w") as f:
        for utt_id in sorted(secs_dict.keys()):
            secs = secs_dict[utt_id]
            f.write(f"{utt_id} {secs:.4f}\n")
    with open(f"{args.outdir}/secs_avg_result.txt", "w") as f:
        f.write(f"#utterances: {len(pairs)}\n")
        f.write(f"Average: {mean_secs:.4f} ± {std_secs:.4f}")

    logging.info("Successfully finished SECS evaluation.")


if __name__ == "__main__":
    main()
