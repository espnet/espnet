#!/usr/bin/env python3
# encoding: utf-8

# Copyright 2021 Kyoto University (Hirofumi Inaguma)
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Calculate real time factor (RTF) and latency from decoding logs.

An utterance interval runs from the start marker of the utterance, logged just
before the encoder, to its end marker, logged after the beam search.

Total decoding time: union of the utterance intervals within each log file,
    without idle gaps, summed over the log files.
RTF: total decoding time / total audio duration.
Latency: mean length of the utterance intervals. This is a non-streaming
    latency. It excludes data loading and the time spent waiting for a batch to
    be formed. In batched decoding, each utterance gets roughly the processing
    time of the whole batch.
"""

import argparse
import codecs
import glob
import os

from dateutil import parser


def get_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="path to logging directory",
    )
    parser.add_argument(
        "--log-name",
        type=str,
        default="decode",
        choices=["decode", "asr_inference"],
        help="name of logfile, e.g., 'decode' (espnet1) and "
        "'asr_inference' (espnet2)",
    )
    parser.add_argument(
        "--input-shift",
        type=float,
        default=10.0,
        help="shift of inputs in milliseconds",
    )
    parser.add_argument(
        "--start-times-marker",
        type=str,
        default="input lengths",
        choices=["input lengths", "speech length"],
        help="String marking start of decoding in logfile, e.g., "
        "'input lengths' (espnet1) and 'speech length' (espnet2)",
    )
    parser.add_argument(
        "--end-times-marker",
        type=str,
        default="prediction",
        choices=["prediction", "best hypo"],
        help="String marking end of decoding in logfile, e.g., "
        "'prediction' (espnet1) and 'best hypo' (espnet2)",
    )
    parser.add_argument(
        "--inf-num",
        type=int,
        default=1,
        help="number of inference hypothesis for each utterance, e.g. "
        ">1 in multi-speaker asr.",
    )
    return parser


def main():
    args = get_parser().parse_args()

    audio_sec = 0
    decode_sec = 0
    latency_sec = 0
    n_utt = 0

    log_files = args.log_name + ".*.log"
    start_times_marker = "INFO: " + args.start_times_marker
    end_times_marker = "INFO: " + args.end_times_marker
    for x in glob.glob(os.path.join(args.log_dir, log_files)):
        audio_durations = []
        start_times = []
        end_times = []
        with codecs.open(x, "r", "utf-8") as f:
            for line in f:
                x = line.strip()
                if start_times_marker in x:
                    audio_durations += [int(x.split(args.start_times_marker + ": ")[1])]
                    start_times += [parser.parse(x.split("(")[0])]
                elif end_times_marker in x:
                    end_times += [parser.parse(x.split("(")[0])]

        if args.inf_num > 1:
            # When inf_num > 1, select the last speaker's end as end time
            end_times = end_times[args.inf_num - 1 :: args.inf_num]

        assert len(audio_durations) == len(end_times), (
            len(audio_durations),
            len(end_times),
        )
        assert len(start_times) == len(end_times), (len(start_times), len(end_times))
        audio_sec += sum(audio_durations) * args.input_shift / 1000  # [sec]
        intervals = list(zip(start_times, end_times))
        latency_sec += sum((end - start).total_seconds() for start, end in intervals)
        # Merge overlapping intervals within this job, but leave idle gaps out.
        merged_end = None
        for start, end in sorted(intervals):
            if merged_end is None or start > merged_end:
                decode_sec += (end - start).total_seconds()
                merged_end = end
            elif end > merged_end:
                decode_sec += (end - merged_end).total_seconds()
                merged_end = end
        n_utt += len(audio_durations)

    print("Total audio duration: %.3f [sec]" % audio_sec)
    print("Total decoding time: %.3f [sec]" % decode_sec)
    rtf = decode_sec / audio_sec if audio_sec > 0 else 0
    print("RTF: %.3f" % rtf)
    latency = latency_sec * 1000 / n_utt if n_utt > 0 else 0
    print("Latency: %.3f [ms/sentence]" % latency)


if __name__ == "__main__":
    main()
