#!/usr/bin/env python3
"""Evaluate an OWSM checkpoint on one Open ASR Leaderboard dataset, as it does.

Data loading, the transcripts written to the results manifest, the text normalizer,
the WER and the RTFx all come from the leaderboard repository
(huggingface/open_asr_leaderboard, its `normalizer` package on PYTHONPATH), as in its
`espnet/run_eval.py`; only the decoding is ESPnet's `Speech2Text`:

- an encoder-decoder checkpoint decodes a minibatch of utterances of at most the
  model's window (30 s) with `batch_decode`, and each longer utterance with
  `decode_long`;
- a CTC-only checkpoint decodes every utterance with `decode_long` (best path).

The audio is read with soundfile and resampled to 16 kHz with librosa instead of by
`datasets` (`prepare_data` casts the column to a decoded 16 kHz `Audio`), which needs
a torchcodec build that matches the installed torch. Everything else of `prepare_data`
is kept: the transcripts are normalized and the empty ones dropped.

Writes ./results/MODEL_*_DATASET_*.jsonl under --output_dir and prints the WER and the
RTFx, as the leaderboard's scripts do.
"""

import argparse
import io
import os
import time

import librosa
import numpy as np
import soundfile
import torch

from espnet2.bin.s2t_inference import Speech2Text


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_id", required=True, help="e.g. espnet/owsm_v4_medium_1B"
    )
    parser.add_argument("--dataset_path", default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--dataset", default="", help="config name, '' for none")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", type=int, default=0, help="-1 for CPU")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--beam_size", type=int, default=5)
    parser.add_argument("--ctc_weight", type=float, default=0.0)
    parser.add_argument("--lang_sym", default="<eng>")
    parser.add_argument("--task_sym", default="<asr>")
    parser.add_argument("--warmup_steps", type=int, default=2)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    return parser


def main(args: argparse.Namespace) -> None:
    import evaluate
    from datasets import Audio, IterableDataset
    from normalizer import data_utils

    is_chunked = data_utils.is_chunked_dataset(args.dataset_path)
    if is_chunked and args.max_eval_samples:
        raise ValueError(
            "--max_eval_samples is not supported for chunked datasets because it may"
            " split a parent session"
        )

    device = "cpu" if args.device < 0 else f"cuda:{args.device}"
    model = Speech2Text.from_pretrained(
        model_tag=args.model_id,
        device=device,
        dtype=args.dtype,
        beam_size=args.beam_size,
        ctc_weight=args.ctc_weight,
        maxlenratio=0.0,
        lang_sym=args.lang_sym,
        task_sym=args.task_sym,
        predict_time=False,
        nbest=1,
    )
    n_params = sum(p.numel() for p in model.s2t_model.parameters()) / 1e9
    print(f"Model size: {n_params:.2f}B parameters")
    window = int(
        model.preprocessor_conf["fs"] * model.preprocessor_conf["speech_length"]
    )

    def long_text(audio: np.ndarray) -> str:
        return " ".join(t for _, _, t in model.decode_long(audio))

    def transcribe(audios: list) -> list:
        if model.ctc_only:
            return [long_text(a) for a in audios]
        texts = [None] * len(audios)
        short = [i for i, a in enumerate(audios) if len(a) <= window]
        if short:
            results = model.batch_decode([audios[i] for i in short])
            for i, nbest in zip(short, results):
                texts[i] = nbest[0][3]  # text_nospecial of the best hypothesis
        for i, a in enumerate(audios):
            if texts[i] is None:
                texts[i] = long_text(a)
        return texts

    # warm up on noise, not on the test set
    rng = np.random.default_rng(0)
    for _ in range(args.warmup_steps):
        transcribe(
            [rng.standard_normal(window).astype(np.float32) * 0.01] * args.batch_size
        )
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    def read_audio(audio: dict) -> np.ndarray:
        """The undecoded `Audio` entry as a 16 kHz mono float32 array."""
        src = io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"]
        wav, sr = soundfile.read(src, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != 16000:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        return wav.astype(np.float32)

    def benchmark(batch):
        audios = [read_audio(a) for a in batch["audio"]]
        n = len(audios)
        batch["audio_length_s"] = [len(a) / 16000 for a in audios]
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(
            batch, n
        )
        start = time.time()
        with torch.inference_mode():
            texts = transcribe(audios)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        runtime = time.time() - start
        batch["transcription_time_s"] = n * [runtime / n]
        batch["predictions"] = texts  # raw; the normalizer is applied when scoring
        batch["references"] = batch["original_text"]
        return batch

    dataset = data_utils.load_data(args)
    # data_utils.prepare_data, with the audio left undecoded (read_audio decodes it)
    dataset = dataset.cast_column("audio", Audio(decode=False))
    # Decode again on every run: the cache key does not cover the espnet code, so a
    # cached map would return the hypotheses and times of an earlier espnet
    map_kwargs = (
        {} if isinstance(dataset, IterableDataset) else {"load_from_cache_file": False}
    )
    dataset = dataset.map(data_utils.normalize, **map_kwargs)
    dataset = dataset.filter(
        data_utils.is_target_text_in_range, input_columns=["norm_text"]
    )
    if args.max_eval_samples:
        if args.streaming:
            dataset = dataset.take(args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))
    dataset = dataset.map(
        benchmark,
        batch_size=args.batch_size,
        batched=True,
        remove_columns=["audio"],
        **map_kwargs,
    )

    keys = [
        "audio_length_s",
        "transcription_time_s",
        "predictions",
        "references",
        "audio_filepath",
    ]
    meta_keys = data_utils.CHUNK_METADATA_KEYS if is_chunked else []
    results = {k: [] for k in keys + meta_keys}
    for row in dataset:
        for k in results:
            results[k].append(row[k])

    manifest = data_utils.write_manifest(
        results["references"],
        results["predictions"],
        args.model_id,
        args.dataset_path,
        args.dataset,
        args.split,
        audio_length=results["audio_length_s"],
        transcription_time=results["transcription_time_s"],
        audio_filepaths=results["audio_filepath"],
        extra_fields={k: results[k] for k in meta_keys},
    )
    print("Results saved at path:", os.path.abspath(manifest))

    if is_chunked:
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest))
        references = [s["text"] for s in sessions]
        predictions = [s["pred_text"] for s in sessions]
    else:
        references, predictions = results["references"], results["predictions"]
    wer = evaluate.load("wer").compute(
        references=[data_utils.normalizer(r) for r in references],
        predictions=[data_utils.normalizer(p) for p in predictions],
    )
    rtfx = sum(results["audio_length_s"]) / sum(results["transcription_time_s"])
    print("WER:", round(100 * wer, 2), "%", "RTFx:", round(rtfx, 2))


if __name__ == "__main__":
    args = get_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.chdir(args.output_dir)  # the leaderboard writes ./results/
    main(args)
