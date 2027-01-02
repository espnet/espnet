#!/usr/bin/env python3

# Copyright 2025 Yifan Peng (CMU)
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Average checkpoints.

Example:
    python3 average_checkpoints.py \
        --inputs model1.pth model2.pth model3.pth \
        --output averaged.pth
"""

from argparse import ArgumentParser

import torch

from espnet2.main_funcs.average_nbest_models import (
    accumulate_state_dict,
    divide_state_dict,
)


def get_parser():
    parser = ArgumentParser(description="Average checkpoints.")
    parser.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        help="Input checkpoint files to be averaged.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output averaged checkpoint file.",
    )
    return parser


def main(args):
    avg_state_dict = None
    for ckpt_path in args.inputs:
        state_dict = torch.load(ckpt_path, map_location="cpu")

        if avg_state_dict is None:
            avg_state_dict = state_dict
        else:
            accumulate_state_dict(avg_state_dict, state_dict)

    divide_state_dict(avg_state_dict, len(args.inputs))

    torch.save(avg_state_dict, args.output)


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    main(args)
