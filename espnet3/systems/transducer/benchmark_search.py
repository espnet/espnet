"""Speed and error rate of the search algorithms on a trained model.

``python -m espnet3.systems.transducer.benchmark_search --model_config
<exp>/model.yaml --model_file <exp>/valid.loss.ave_5best.pth --bpemodel
<bpe.model> --data_src <dataset module> --split dev-clean``

The encoder outputs are computed once and only the search is timed. The
utterances are spread evenly over the split.
"""

import argparse
import importlib
import time

import editdistance
import torch

from espnet3.systems.transducer.inference import TransducerSpeech2Text
from espnet3.systems.transducer.src.search.beam import BeamSearch
from espnet3.systems.transducer.src.search.greedy import GreedySearch, TDTGreedySearch
from espnet3.systems.transducer.src.search.label_looping import LabelLoopingSearch


def searches(duration_head: bool, windows, beam_size: int):
    """Return ``(name, search, batch sizes)`` for the model's type."""
    looping = [
        (f"label looping, window {w}", LabelLoopingSearch(window=w), (1, 32))
        for w in windows
    ]
    if duration_head:
        return [("greedy, frame by frame", TDTGreedySearch(), (1,))] + looping
    beams = [
        (f"beam {kind}, size {beam_size}", BeamSearch(kind, beam_size), (1,))
        for kind in ("default", "tsd", "alsd", "maes")
    ]
    return [("greedy, frame by frame", GreedySearch(), (1,))] + looping + beams


@torch.no_grad()
def encode(model, waves, device):
    """Return the encoder output of each waveform."""
    outputs = []
    for start in range(0, len(waves), 16):
        part = waves[start : start + 16]
        lengths = torch.tensor([len(w) for w in part], device=device)
        padded = torch.nn.utils.rnn.pad_sequence(part, batch_first=True)
        out, out_lens = model.encode(padded.to(device), lengths)
        outputs += [o[:n].clone() for o, n in zip(out, out_lens.tolist())]
    return outputs


@torch.no_grad()
def decode(search, model, frames, batch: int):
    """Return the best hypothesis of each utterance and the search seconds."""
    best, seconds = [], 0.0
    for start in range(0, len(frames), batch):
        part = frames[start : start + batch]
        lengths = torch.tensor([len(f) for f in part], device=part[0].device)
        padded = torch.nn.utils.rnn.pad_sequence(part, batch_first=True)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        hyps = search.batch(padded, lengths, model)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - begin
        best += [h[0] for h in hyps]
    return best, seconds


def main(argv=None) -> None:
    """Print a table of the searches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--model_file", required=True)
    parser.add_argument("--bpemodel", required=True)
    parser.add_argument("--data_src", required=True, help="Module with a Dataset")
    parser.add_argument("--split", required=True)
    parser.add_argument("--num_utts", type=int, default=200)
    parser.add_argument("--windows", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--beam_size", type=int, default=5)
    args = parser.parse_args(argv)

    asr = TransducerSpeech2Text(
        args.model_config,
        args.model_file,
        GreedySearch(),
        bpemodel=args.bpemodel,
        device="cuda",
    )
    dataset = importlib.import_module(args.data_src).Dataset(split=args.split)
    step = max(1, len(dataset) // args.num_utts)
    items = [dataset[i] for i in range(0, len(dataset), step)][: args.num_utts]
    waves = [torch.as_tensor(item["speech"]).float() for item in items]
    refs = [item["text"].split() for item in items]
    audio = sum(len(w) for w in waves) / 16000
    frames = encode(asr.model, waves, "cuda")

    print(
        f"{torch.cuda.get_device_properties(0).name}, {len(items)} utterances of"
        f" {args.split}, {audio:.0f} s of audio"
    )
    print("| search | batch | search s | RTF | WER (%) |")
    print("| --- | --- | --- | --- | --- |")
    duration_head = asr.model.joint_loss_name is not None
    for name, search, batches in searches(duration_head, args.windows, args.beam_size):
        for batch in batches:
            decode(search, asr.model, frames[:batch], batch)  # warm-up
            best, seconds = decode(search, asr.model, frames, batch)
            errors = sum(
                editdistance.eval((asr._format(h)[0] or "").split(), ref)
                for h, ref in zip(best, refs)
            )
            wer = 100 * errors / sum(map(len, refs))
            print(
                f"| {name} | {batch} | {seconds:.2f} | {seconds / audio:.4f} |"
                f" {wer:.2f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
