#!/usr/bin/env python3
"""Run a published ESPnet model from the command line.

    espnet transcribe audio.wav
    espnet transcribe audio.wav --language jpn
    espnet phonemize audio.wav
    espnet align audio.wav --text "the words that were said"
    espnet translate audio.wav --to eng
    espnet synthesize "Hello from ESPnet" -o hello.wav
    espnet enhance noisy.wav -o clean.wav
    espnet detect meeting.wav
    espnet detect --live
    espnet describe recording.wav
    espnet render "A bell rings twice in an empty stairwell." -o bell.wav
    espnet describe recording.wav --brief | espnet render - -o again.wav
    espnet demo
    espnet models

Every espnet2.bin.*_inference module already has a command line, but it is
the one a recipe needs: an scp file, a data type triple and an output
directory. Trying a published model on one audio file therefore meant
writing Python. These subcommands take a file and print, or write, the
result.

Each downloads its model on first use and keeps it in the espnet_model_zoo
cache. `--model` takes any tag from https://huggingface.co/espnet that suits
the command: a command loads one task's inference class, so a TTS tag given
to `espnet transcribe` is reported rather than half-loaded.

`espnet demo` is the same OWSM model in a browser instead: it serves the app
the Hugging Face Space runs, locally, and prints the URL to open.

`describe` and `render` are the two directions of one model, Bagpiper, which
maps audio to a description of it and a description back to audio. That is
why they pipe into each other: the third example above asks what a recording
is, and renders the answer back as sound. They are 8B models, so both take
`--server` to address one that is already running instead.
"""

import argparse
import importlib.metadata
import os
import re
import sys
from pathlib import Path
from typing import List, Optional

# stdlib-only at import time, so the constant costs nothing here
from espnet2.bin.speechlm_inference import UNDERSTAND_PROMPT
from espnet2.diar.vad_models import VAD_MODELS, VAD_RULES
from espnet2.utils.pretrained import ModelTagError, build_pretrained

# One flagship per task, so that `espnet transcribe x.wav` works with no
# arguments.
# Each is checked by test_cli.py against the espnet2 class that loads it.
DEFAULT_MODELS = {
    "transcribe": "espnet/owsm_ctc_v4_1B",
    # POWSM, a phonetic model built on OWSM: the CTC one, which is the
    # faster of the two and the one that can read a recording of any length
    "phonemize": "espnet/powsm_ctc",
    # alignment reads the CTC head, so the model that transcribes is the
    # model that aligns
    "align": "espnet/owsm_ctc_v4_1B",
    "translate": "espnet/owsm_ctc_v4_1B",
    "synthesize": "espnet/kan-bayashi_ljspeech_vits",
    "enhance": "espnet/Wangyou_Zhang_universal_train_enh_uses_refch0_2mem_raw",
    # the offline VAD model; --online, --stream and --live load the online
    # one, --online-model. Both come from espnet2.diar.vad_models, and either
    # takes a packed .zip from stage 8.
    "detect": VAD_MODELS["offline"],
    # Bagpiper, which answers about audio and renders it. The general SFT
    # checkpoint does both directions; --model espnet/bagpiper-tts-sft is the
    # speech-focused one. Either is an 8B model: --server is the other way.
    "describe": "espnet/bagpiper-sft",
    "render": "espnet/bagpiper-sft",
    # the browser demo runs the model `espnet transcribe` runs, so the two agree
    "demo": "espnet/owsm_ctc_v4_1B",
}


class CLIError(RuntimeError):
    """Something the user can fix, reported without a traceback."""


def _version() -> str:
    """The installed version, so that a bug report can name one."""
    try:
        return importlib.metadata.version("espnet")
    except importlib.metadata.PackageNotFoundError:
        # a source tree that was never installed: the command still runs
        return "unknown (running from a source tree)"


# Device names the parser takes. The accelerators are the ones
# ``resolve_device`` knows how to check; repeating them here keeps this module
# free of a torch import, which the argument parser must not need.
_DEVICE_NAMES = ("auto", "cpu", "mps", "cuda", "xpu", "npu", "mlu", "musa", "hcu")


def _device(value: str) -> str:
    """Accept a device name now, so a typo fails before a download.

    Whether this machine has the device, and what ``auto`` is on it, is
    settled once the arguments are parsed (:func:`_resolve_device`).
    """
    name, _, index = value.partition(":")
    if name in _DEVICE_NAMES and (not index or index.isdigit()):
        return value
    raise argparse.ArgumentTypeError(
        f"unknown device {value!r}: use auto, cpu, mps or <backend>:<n>"
    )


def _resolve_device(value: str) -> str:
    """Resolve and validate the requested device for the native backend."""
    from espnet2.torch_utils.resolve_device import resolve_device

    try:
        return resolve_device(value)
    except ValueError as e:
        raise CLIError(str(e)) from e


def _require_file(path: str) -> str:
    """Fail before a model is downloaded, not after."""
    if not os.path.isfile(path):
        raise CLIError(f"no such file: {path}")
    return path


def _load_audio(path: str):
    """Read an audio file as float32, at whatever rate it holds."""
    try:
        import soundfile as sf
    except ImportError as e:  # pragma: no cover - soundfile is a core dependency
        raise CLIError("soundfile is not installed: pip install espnet") from e
    _require_file(path)
    try:
        speech, rate = sf.read(path, dtype="float32", always_2d=False)
    except (OSError, RuntimeError, TypeError) as e:
        raise CLIError(f"cannot read {path}: {e}") from e
    # channels are kept: SeparateSpeech takes (Batch, Nsamples [, Channels])
    # and a beamformer is worthless without them
    return speech, rate


def _write_audio(path: str, wave, rate: int) -> None:
    import soundfile as sf

    try:
        sf.write(path, wave, rate)
    except (OSError, RuntimeError) as e:
        # a missing directory or a read-only one is the user's to fix, so it
        # reads like the other errors rather than as a traceback
        raise CLIError(f"cannot write {path}: {e}") from e
    print(f"wrote {path}", file=sys.stderr)


def _build(loader, args, task: str):
    """Load an ESPnet2 inference class, or say why this tag cannot serve this command.

    Loading and wrong-task errors are shared with espnet.load. Only the
    wording of the remedy belongs to this command line.
    """
    return build_pretrained(
        loader,
        args.model,
        args.device,
        f"`espnet {task}`",
        f"Pass --model with a {task} model; `espnet models` names the default.",
    )


def _load_s2t(args, task: str):
    """Build the native speech-to-text backend for a task command."""
    from espnet2.bin.s2t_inference import Speech2Text

    return _build(Speech2Text, args, task)


def _say(model, audio: str, **prompt) -> str:
    """Decode a recording directly with the native backend."""
    language = prompt.get("language")
    task = prompt.get("task", "asr")
    try:
        lang_sym = _language(
            model, argparse.Namespace(language=language, model="this model")
        )
        task_sym = f"<{task}>"
        if not _in_vocabulary(model, task_sym):
            raise CLIError(f"this model has no {task_sym}")
        return " ".join(
            text
            for _, _, text in model.decode_long(
                audio, lang_sym=lang_sym, task_sym=task_sym
            )
        )
    except ValueError as e:
        raise CLIError(str(e)) from e


def _prompt(args) -> dict:
    """The language, when one was given; the model works it out otherwise."""
    return {"language": args.language} if args.language else {}


def _in_vocabulary(s2t, symbol: str) -> bool:
    """Whether the checkpoint has this token.

    A model that does not list its tokens is given the benefit of the doubt,
    as no_language() gives it.
    """
    tokens = getattr(s2t.s2t_model, "token_list", None)
    return not tokens or symbol in tokens


def _language(s2t, args) -> str:
    """The symbol for --language, or a sentence saying why there is none.

    OWSM writes languages as ISO 639-3 in its own token symbols, and with no
    --language the model is asked to work the language out in the spelling
    the checkpoint has for that: <nolang> for OWSM, <unk> for POWSM, whose
    vocabulary has no <nolang> at all.

    Speech2Text looks the symbol up only once decoding has started, and there
    a code the checkpoint does not have - `en` for `eng` is the usual one - is
    a KeyError, after the model has been downloaded and loaded. The MCP
    server checks the same thing before decoding and tells the agent; this is
    the terminal's version of that.
    """
    if args.language is None:
        return _no_language(s2t)
    symbol = f"<{args.language}>"
    if not _in_vocabulary(s2t, symbol):
        raise CLIError(
            f"{args.model} has no language {args.language!r}; pass --language "
            "as ISO 639-3, three letters: eng, deu, jpn, zho, fra, spa …"
        )
    return symbol


def cmd_transcribe(args) -> int:
    # every check the user can fail comes before the import: loading the s2t
    # stack takes seconds, and "no such file" should not wait for it
    if args.live or args.stream:
        return _transcribe_as_it_arrives(args)

    if not args.audio:
        # the argument is optional only because --live has nothing to name
        raise CLIError("give an audio file, or --live to record one")
    _require_file(args.audio)

    model = _load_s2t(args, "transcribe")
    # by name: a checkpoint built with another default task still transcribes
    print(_say(model, args.audio, task="asr", **_prompt(args)))
    return 0


def _transcribe_as_it_arrives(args) -> int:
    """`--live` from the microphone, `--stream` from a file, same decoding.

    The one path in this command line still on ESPnet2's own class: a
    window has to be decoded before the next one arrives, which is
    ``best_path`` on the CTC head, and the espnet3 ``Inference`` streams
    its output but reads its input whole. It moves with input streaming.
    """
    if args.live and args.audio:
        raise CLIError("--live records from the microphone; do not also name a file")
    if args.stream and not args.audio:
        raise CLIError("--stream needs an audio file; --live reads the microphone")
    if args.stream:
        _require_file(args.audio)

    from espnet2.bin import live
    from espnet2.bin.s2t_inference import Speech2Text

    s2t = _build(Speech2Text, args, "transcribe")
    # before the microphone opens: a code the model does not have would
    # otherwise end the session on its first window
    lang_sym = _language(s2t, args)
    sample_rate = getattr(s2t, "sample_rate", None) or live.SAMPLE_RATE
    try:
        source = (
            live.from_microphone(sample_rate=sample_rate)
            if args.live
            else live.from_file(args.audio, sample_rate=sample_rate)
        )

        def decode(chunk):
            # best_path, not the object itself: a window has to be decoded
            # before the next one arrives, and a search on the CTC head is
            # nowhere near that fast. This is the one place in the command
            # line where the difference is the difference between working
            # and not.
            results = s2t.best_path(chunk, lang_sym=lang_sym, task_sym="<asr>")
            return results[0][3] if results else ""

        return live.transcribe(decode, source, sample_rate=sample_rate)
    except live.LiveError as e:
        raise CLIError(str(e)) from e


# POWSM writes each phone between slashes, so that a phone spelled like a BPE
# token is still one token: /pʰ//ɔ//s//ə//m/ is five phones, not a string to
# be read character by character.
PHONE = re.compile(r"/([^/]+)/")


def phones(decoded: str, spaced: bool = False) -> str:
    """The phones of a decoded line, without the slashes that delimit them.

    Returned as IPA - `pʰɔsəm` - or one phone at a time when asked, which is
    what anything counting or aligning them wants. Text with no slashes in it
    is passed through: a checkpoint that does not write phones this way has
    still said something, and swallowing it would be worse than printing it.
    """
    found = PHONE.findall(decoded)
    if not found:
        return decoded
    return " ".join(found) if spaced else "".join(found)


def _no_language(s2t) -> str:
    """The checkpoint's own symbol for an unknown language, or a fixable error.

    The lookup is the model's own - both POWSM checkpoints use `<unk>` and
    OWSM uses `<nolang>`, and one of the three does not record which - and
    only the wording of the fix belongs to this command line.
    """
    try:
        return s2t.no_language()
    except ValueError as e:
        raise CLIError(f"{e}; pass --language, as ISO 639-3") from e


def cmd_phonemize(args) -> int:
    _require_file(args.audio)
    model = _load_s2t(args, "phonemize")
    # how a recording is cut up for phones - an encoder-decoder checkpoint
    # one window at a time, a CTC-only one whole - is the model's own
    # knowledge is handled by the native backend
    decoded = _say(model, args.audio, task="pr", **_prompt(args))
    print(phones(decoded, spaced=args.spaced))
    return 0


def cmd_align(args) -> int:
    _require_file(args.audio)
    if not args.text and not args.text_file:
        raise CLIError("give --text once per utterance, or --text-file")
    if args.text and args.text_file:
        raise CLIError("give --text or --text-file, not both")
    if args.text_file:
        _require_file(args.text_file)
        utterances = [
            line.strip()
            for line in Path(args.text_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        utterances = list(args.text)
    if not utterances:
        raise CLIError(f"{args.text_file} has no lines to align")

    from espnet2.bin.align import ForcedAligner

    aligner = _build(ForcedAligner, args, "align")
    try:
        segments = aligner(args.audio, utterances)
    except ValueError as e:
        # "this text cannot fit in this recording", and the like: things the
        # user can correct, rather than a traceback
        raise CLIError(str(e)) from e

    # start, end, how sure it is, and the words: a line a person can read and
    # a line `cut` can take apart
    def line(piece, indent=""):
        return (
            f"{indent}{piece.start:.2f}\t{piece.end:.2f}\t"
            f"{piece.score:.4f}\t{piece.text}"
        )

    for segment in segments:
        print(line(segment))
        if args.tokens:
            for token in segment.tokens:
                print(line(token, indent="  "))
    return 0


def cmd_translate(args) -> int:
    _require_file(args.audio)
    model = _load_s2t(args, "translate")
    # a target the checkpoint lacks is named by the model, with the ones it has
    print(_say(model, args.audio, task=f"st_{args.to}", **_prompt(args)))
    return 0


def _output_path(value: str) -> Path:
    """The file to write, with an extension soundfile can turn into a format.

    Checked here rather than at the write: a model is downloaded and run in
    between, and `-o notes.txt` ended in a traceback out of soundfile after
    all of that work.
    """
    path = Path(value)
    if not path.suffix:
        raise CLIError(f"output needs a file extension, e.g. {value}.wav")

    import soundfile as sf

    if path.suffix.lstrip(".").upper() not in sf.available_formats():
        known = ", ".join(sorted(f".{fmt.lower()}" for fmt in sf.available_formats()))
        raise CLIError(f"cannot write {path.suffix} audio; soundfile writes {known}")
    return path


def cmd_synthesize(args) -> int:
    path = _output_path(args.output)
    from espnet2.bin.tts_inference import Text2Speech

    tts = _build(Text2Speech, args, "synthesize")
    output = tts(args.text)
    _write_audio(str(path), output["wav"].view(-1).cpu().numpy(), tts.fs)
    return 0


def cmd_enhance(args) -> int:
    _require_file(args.audio)
    output = _output_path(args.output)
    from espnet2.bin.enh_inference import SeparateSpeech

    speech, rate = _load_audio(args.audio)
    enh = _build(SeparateSpeech, args, "enhance")
    waves = enh(speech[None, ...], fs=rate)
    if len(waves) == 1:
        _write_audio(str(output), waves[0][0], rate)
    else:  # a separation model returns one wave per speaker
        for i, wave in enumerate(waves, start=1):
            speaker = output.with_name(f"{output.stem}.spk{i}{output.suffix}")
            _write_audio(str(speaker), wave[0], rate)
    return 0


def _load_vad(args, mode: str):
    """The VAD of a mode: --model offline, --online-model online.

    The threshold and the median filter are the mode's tuned rule unless
    --threshold or --median names its own.
    """
    from espnet2.bin.diar_inference import (
        VAD_MODELS,
        VAD_RULES,
        DiarizeSpeech,
        VoiceActivityDetector,
    )

    threshold, median = VAD_RULES[mode]
    threshold = threshold if args.threshold is None else args.threshold
    median = median if args.median is None else args.median
    if median < 1 or median % 2 == 0:
        raise CLIError(f"--median must be a positive odd number, not {median}")
    tag = (
        (args.online_model or VAD_MODELS["online"]) if mode == "online" else args.model
    )
    diarize = build_pretrained(
        DiarizeSpeech,
        tag,
        args.device,
        "`espnet detect`",
        "Pass --model (offline) or --online-model with a one-speaker "
        "diarization (VAD) model.",
        num_spk=1,
    )
    return VoiceActivityDetector(diarize, threshold=threshold, median=median)


def cmd_detect(args) -> int:
    if args.live or args.stream:
        return _detect_as_it_arrives(args)
    if not args.audio:
        raise CLIError("give one or more audio files, or --live to record")
    for path in args.audio:
        _require_file(path)
    if args.batch_size < 1:
        raise CLIError(f"--batch-size must be positive, not {args.batch_size}")

    from espnet2.bin.diar_inference import format_segments

    offline = not args.online
    vad = _load_vad(args, "offline" if offline else "online")
    try:
        results = vad.detect_files(
            args.audio, offline=offline, batch_size=args.batch_size
        )
    except (OSError, RuntimeError) as e:
        raise CLIError(str(e)) from e
    if len(args.audio) == 1:
        text = format_segments(results[0])
        if text:
            print(text)
        return 0
    # one line a segment, the file first, so that `grep` and `cut` take it apart
    for path, segments in zip(args.audio, results):
        for seg in segments:
            print(f"{path}\t{seg.start:.2f}\t{seg.end:.2f}")
    return 0


def _detect_as_it_arrives(args) -> int:
    """`--live` from the microphone, `--stream` from a file: online detection.

    Each block runs the model on the frames it completes, with no look-ahead,
    and a segment is printed once it has ended: once the frames after its
    end are past the median filter's reach. Only the frames since the last
    printed segment, and the median filter's reach before them, are
    thresholded and filtered again per block, so the work per block does not
    grow with the length of the session.
    """
    if args.live and args.audio:
        raise CLIError("--live records from the microphone; do not also name a file")
    if args.stream and len(args.audio) != 1:
        raise CLIError("--stream reads one audio file; --live reads the microphone")
    if args.stream:
        _require_file(args.audio[0])

    import numpy as np

    from espnet2.bin import live
    from espnet2.bin.diar_inference import frames_to_segments

    vad = _load_vad(args, "online")
    stream = vad.stream()
    window = np.zeros(0, dtype=np.float32)  # the probabilities from frame start
    start = 0  # frame index of window[0]
    done = 0  # frame index where the last printed segment ended

    def segments_in_window():
        """(start frame, end frame) of each segment from frame `done` on."""
        found = frames_to_segments(window, 1.0, vad.threshold, vad.median)
        return [
            (start + int(seg.start), start + int(seg.end))
            for seg in found
            if start + int(seg.start) >= done
        ]

    def show(first, last):
        shift = vad.frame_shift
        print(f"{first * shift:.2f}\t{last * shift:.2f}", flush=True)

    try:
        source = (
            live.from_microphone(sample_rate=vad.fs)
            if args.live
            else live.from_file(args.audio[0], sample_rate=vad.fs)
        )
        for block in source:
            window = np.concatenate([window, stream.accept(block, vad.fs)])
            # the last segment may still grow, and the median filter can still
            # change the frames within median // 2 of the end
            settled = stream.emitted - vad.median // 2
            for first, last in segments_in_window():
                if last >= settled:
                    break
                show(first, last)
                done = last
            # keep the median filter's reach before the first open frame
            keep = max(start, done - vad.median)
            window, start = window[keep - start :], keep
        window = np.concatenate([window, stream.finish()])
    except live.LiveError as e:
        raise CLIError(str(e)) from e
    except KeyboardInterrupt:  # pragma: no cover - interactive
        pass
    # what is still open when the audio stops ends where the audio does
    for first, last in segments_in_window():
        show(first, last)
    return 0


def _speechlm(args):
    """A SpeechLM, from the server the user named or from a checkpoint.

    A served model is a name the server chose rather than a Hub tag, so
    `--server` does not read `--model`: it uses the name the server in
    `egs2/bagpiper/speechlm1/README.md` serves, which `ESPNET_BAGPIPER_MODEL`
    overrides.
    """
    from espnet2.bin import speechlm_inference

    if args.server:
        return speechlm_inference.from_server(args.server)
    return speechlm_inference.from_pretrained(args.model, device=args.device)


def cmd_describe(args) -> int:
    _require_file(args.audio)
    from espnet2.bin.speechlm_inference import split_thinking

    answer = _speechlm(args).describe(args.audio, prompt=args.prompt)
    if args.brief:
        # the model reasons before it answers, and a pipe into `render`
        # wants the answer; where nothing is marked, this changes nothing
        _, answer = split_thinking(answer)
    print(answer)
    return 0


def cmd_render(args) -> int:
    path = _output_path(args.output)
    from espnet2.bin.speechlm_inference import Decoding

    scene = _text_argument(args.scene)
    model = _speechlm(args)
    audio, text = model.render(scene, decoding=Decoding(cfg=args.cfg))
    print(text)
    if audio is None:
        # not a crash: the model picks its own output mode, and stopping
        # after the text is a legal answer. It is still no file, though.
        raise CLIError(
            "the model answered with text and no audio. It renders a "
            "described scene rather than reading a line out: describe the "
            "sound, and quote any speech inside the description."
        )
    try:
        path.write_bytes(audio)
    except OSError as e:
        raise CLIError(f"cannot write {path}: {e}") from e
    print(f"wrote {path}", file=sys.stderr)
    return 0


def _text_argument(value: str) -> str:
    """The argument, or standard input where it is `-`.

    `espnet describe x.wav --brief | espnet render -` is the round trip this
    model is built around: what it heard, rendered back.
    """
    if value != "-":
        return value
    text = sys.stdin.read().strip()
    if not text:
        raise CLIError("nothing on standard input to render")
    return text


def _require_s2t(model_tag: str) -> None:
    """Stop before the download when the tag is not a speech-to-text model.

    `espnet demo` is the generic name of the command; what it serves today is
    one app, the OWSM one in `espnet2/bin/demo.py`, whose menus are the
    language and translation symbols of an OWSM token list. A tag for another
    task will not grow those menus - it will fail somewhere inside the
    constructor, after four gigabytes have been fetched - so the task is
    settled here, from the model's own Hugging Face metadata.

    A model whose metadata says nothing is let through rather than refused:
    the check exists to turn a knowable mistake into a sentence, not to
    become a second gate a valid checkpoint has to pass.
    """
    import espnet

    try:
        task = espnet._infer_task(model_tag)
    except Exception:  # unreachable Hub, no metadata, an unknown label
        return
    if task != "s2t":
        raise CLIError(
            f"`espnet demo` serves speech-to-text models, and {model_tag} is "
            f"a {task} model. Pass --model with an OWSM tag; `espnet models` "
            "names the default."
        )


def cmd_demo(args) -> int:
    """Serve the model in a browser, the way its Hugging Face Space does."""
    from espnet2.bin import demo

    # gradio is not part of `pip install espnet`, and a web framework is a
    # large thing to install by accident, so this reads like a missing file
    # rather than like a bug in the command.
    if demo.load_gradio() is None:
        raise CLIError(demo.GRADIO_MISSING)

    # Before the download, not after it: the checkpoint is 4 GB and the
    # answer to "can this demo serve it" is one metadata request away.
    _require_s2t(args.model)

    # only now: importing the inference stack costs seconds, and a missing
    # package or an unusable --device should be reported instantly
    from espnet2.bin.s2t_inference import Speech2Text

    s2t = _build(Speech2Text, args, "demo")
    app = demo.build_app(s2t, device=args.device, model_tag=args.model)
    url = f"http://127.0.0.1:{args.port}"
    # printed before launching: gradio's own banner goes to stdout only after
    # the server is up, and launch() then blocks until Ctrl-C
    print(f"{args.model} on {args.device}: open {url}")
    app.launch(server_port=args.port, share=args.share)
    return 0


def cmd_models(args) -> int:
    print("Defaults, each overridable with --model <tag>:\n")
    for task, tag in DEFAULT_MODELS.items():
        print(f"  {task:10} {tag}")
    print(
        "\nAny tag from https://huggingface.co/espnet that suits the command"
        "\nworks with --model. The first run downloads it; it is cached after."
    )
    return 0


def _add_server(parser) -> None:
    """`--server`, for the commands whose model can be served instead.

    An 8B checkpoint is a slow thing to load per invocation, so the same
    model is often left running behind the vLLM fork; pointing at it skips
    the download and the load entirely.
    """
    parser.add_argument(
        "--server",
        default=None,
        help="address a running Bagpiper server (e.g. "
        "http://127.0.0.1:9811/v1) instead of loading the checkpoint",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="espnet",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.split("\n\n")[1].split("\n")),
    )
    parser.add_argument("--version", action="version", version=f"espnet {_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, help_text, func, was=None):
        # `was` is the name this command had in a release. argparse aliases
        # share one parser, so the old name keeps working exactly, and the
        # help listing says "transcribe (asr)" - which is where someone
        # looking for the name they remember will look.
        # description is what `espnet <name> --help` and the generated docs
        # print; argparse does not copy it from help.
        p = sub.add_parser(
            name,
            aliases=[was] if was else [],
            help=help_text,
            description=help_text,
        )
        p.add_argument(
            "--model",
            default=DEFAULT_MODELS.get(name),
            help=f"tag of a model for this task (default: {DEFAULT_MODELS.get(name)})",
        )
        p.add_argument(
            "--device",
            default="auto",
            type=_device,  # the name now; what this machine has, in main()
            help="auto (cuda when torch sees one, else cpu), cpu, mps, cuda or "
            "cuda:<n> (default: auto)",
        )
        p.set_defaults(func=func)
        return p

    p = add("transcribe", "transcribe an audio file", cmd_transcribe, was="asr")
    p.add_argument("audio", nargs="?", help="audio file, any format soundfile reads")
    p.add_argument(
        "--stream",
        action="store_true",
        help="print each window of the file as it is decoded",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="transcribe from the microphone until Ctrl-C (needs sounddevice)",
    )
    p.add_argument(
        "--language",
        default=None,
        help="OWSM language token, ISO 639-3: eng, jpn … (default: OWSM detects it)",
    )

    p = add("phonemize", "recognise the phones in an audio file", cmd_phonemize)
    p.add_argument("audio", help="audio file, any format soundfile reads")
    p.add_argument(
        "--language",
        default=None,
        # Worth naming: on test_utils/ctc_align_test.wav, POWSM-CTC answers
        # `dəseɪlʌvðəhotɛlsɪz` without it and `ðəseɪlʌvðəhoʊtɛlzɪz` with
        # --language eng - English r and diphthongs rather than a tap and
        # plain vowels.
        help="POWSM language token, ISO 639-3: eng, jpn, deu … Name it if you "
        "know it; without it the model is told the language is unknown, which "
        "it handles but reads less like the language",
    )
    p.add_argument(
        "--spaced",
        action="store_true",
        help="one phone at a time, separated by spaces, rather than as IPA",
    )

    p = add("align", "line text up with the audio it was said in", cmd_align)
    p.add_argument("audio", help="audio file, any format soundfile reads")
    p.add_argument(
        "--text",
        action="append",
        default=[],
        help="one utterance; give it once per utterance, in the order spoken",
    )
    p.add_argument(
        "--text-file", help="a file with one utterance a line, instead of --text"
    )
    p.add_argument(
        "--tokens",
        action="store_true",
        help="also print each token's own start, end and probability",
    )

    p = add("translate", "translate speech into another language", cmd_translate)
    p.add_argument("audio", help="audio file, any format soundfile reads")
    p.add_argument("--to", required=True, help="OWSM target language token, ISO 639-3")
    p.add_argument(
        "--language",
        default=None,
        help="OWSM language token of the speech, ISO 639-3 (default: detected)",
    )

    p = add("synthesize", "synthesise speech from text", cmd_synthesize, was="tts")
    p.add_argument("text", help="what to say")
    p.add_argument("-o", "--output", default="out.wav", help="output wav")

    p = add("enhance", "remove noise from an audio file", cmd_enhance)
    p.add_argument("audio", help="audio file, any format soundfile reads")
    p.add_argument("-o", "--output", default="enhanced.wav", help="output wav")

    p = add("detect", "find where speech is in audio files", cmd_detect)
    p.add_argument(
        "audio",
        nargs="*",
        help="audio files, any format soundfile reads; several are run in "
        "batches and printed as <file> <start> <end>",
    )
    p.add_argument(
        "--online",
        action="store_true",
        help="detect with the online model, which reads no future audio, as "
        "the live stream does (default: the offline model)",
    )
    p.add_argument(
        "--online-model",
        default=None,
        help="tag or packed .zip of the online model, for --online, --stream "
        f"and --live (default: {VAD_MODELS['online']})",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="speech probability above which a frame is speech (default: the "
        "model's, tuned on AMI MH dev)",
    )
    p.add_argument(
        "--median",
        type=int,
        default=None,
        help="centred median filter over this many frames, odd; 1 for none "
        f"(default: {VAD_RULES['offline'][1]} offline, "
        f"{VAD_RULES['online'][1]} online). A median of M frames delays every "
        "decision by (M - 1) / 2 frames of 8 ms, 96 ms at 25, so a default "
        "above 1 makes --online, --stream and --live detection not strictly "
        "causal; --median 1 makes it so",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="recordings run through the model at once (default: 8)",
    )
    p.add_argument(
        "--stream",
        action="store_true",
        help="read one file block by block and print each segment as it ends",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="detect speech from the microphone until Ctrl-C (needs sounddevice)",
    )

    p = add("describe", "say what is in an audio file", cmd_describe)
    p.add_argument("audio", help="audio file, any format soundfile reads")
    p.add_argument(
        "--prompt",
        default=UNDERSTAND_PROMPT,
        help=f"what to ask about it (default: {UNDERSTAND_PROMPT!r})",
    )
    p.add_argument(
        "--brief",
        action="store_true",
        help="drop the model's reasoning and print what it concluded",
    )
    _add_server(p)

    p = add("render", "render audio from a described scene", cmd_render)
    p.add_argument(
        "scene",
        help="what the audio should be, as a description, with any speech "
        "quoted inside it; `-` reads it from standard input",
    )
    p.add_argument("-o", "--output", default="rendered.wav", help="output wav")
    p.add_argument(
        "--cfg",
        type=float,
        default=None,
        help="classifier-free guidance for the audio (default: the 3 the "
        "model was published with; 1 turns it off)",
    )
    _add_server(p)

    p = add("demo", "serve a model in the browser", cmd_demo)
    p.add_argument(
        "--port", type=int, default=7860, help="port to serve on (default: 7860)"
    )
    p.add_argument(
        "--share",
        action="store_true",
        help="also publish a temporary public gradio.live link",
    )

    models_help = "show the default model of each command"
    sub.add_parser("models", help=models_help, description=models_help).set_defaults(
        func=cmd_models
    )
    return parser


# What each command was called in a release. Both names work; this is only
# so that the old one says where it went, once, on stderr.
RENAMED = {"asr": "transcribe", "tts": "synthesize"}


def main(argv: Optional[List[str]] = None) -> int:
    typed = next(
        (
            a
            for a in (argv if argv is not None else sys.argv[1:])
            if not a.startswith("-")
        ),
        None,
    )
    if typed in RENAMED:
        print(
            f"espnet: `{typed}` is now `{RENAMED[typed]}`, for one name a task "
            f"rather than two. The old name still works.",
            file=sys.stderr,
        )
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        if hasattr(args, "device"):  # every command that loads a model
            args.device = _resolve_device(args.device)
        return args.func(args)
    except (CLIError, ModelTagError) as e:
        print(f"espnet: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive
        return 130


if __name__ == "__main__":
    sys.exit(main())
