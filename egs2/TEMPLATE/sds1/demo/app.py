"""A spoken dialogue system, live: VAD, ASR, an LLM and TTS in a cascade.

The source of a Hugging Face Space, kept in espnet at egs2/TEMPLATE/sds1/demo.
It is the live counterpart of the notebook Demos/sds_latency_demo.ipynb in
espnet/notebook, with the same model choices, and runs on espnet2.sds:

- the microphone streams to a voice activity detector (FrontiaVADModel or
  WebrtcVADModel, both espnet2.sds.vad.turn_detector.TurnDetector), which
  runs on the CPU for each session and returns the user's turn once it ends;
- the turn goes through ASR (OWSM-CTC or OWSM), the LLM
  (HuggingFaceLLM, streamed) and TTS (ESPnetTTSModel) in one @spaces.GPU
  call, and the reply plays back;
- each turn shows how long every stage took.

The VAD runs outside the GPU calls because ZeroGPU attaches a GPU only while a
decorated function runs, and the microphone's chunks arrive between them; the
VAD models are a few hundred kilobytes and keep up on a CPU.
"""

import logging

# The ZeroGPU package patches torch as it is imported, so it has to come
# first - before torch, and before anything that imports torch.
try:  # only Hugging Face's runners have it
    import spaces  # isort: skip
except ImportError:  # running elsewhere: the decorator does nothing

    class spaces:  # noqa: N801 - stands in for the module
        @staticmethod
        def GPU(func=None, **kwargs):
            return func if func is not None else (lambda f: f)


import os  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from espnet2.bin.diar_inference import (  # noqa: E402
    VAD_MODELS,
    VAD_RULES,
    VoiceActivityDetector,
)
from espnet2.sds.vad.frontia_vad import FrontiaVADModel  # noqa: E402

# A turn is cut at MAX_SECS (within the 30 s ASR window, including VAD start
# and end padding), and each turn is one GPU call: ASR of at most MAX_SECS of
# audio, a reply of at most REPLY_TOKENS tokens, and its synthesis fit in
# GPU_SECONDS.
MAX_SECS = 30
GPU_SECONDS = 60
REPLY_TOKENS = 64
# Default TurnDetector start + end padding (300 ms each), reserved inside
# MAX_SECS so a forced turn fits within OWSM's 30 s window without truncation.
VAD_PAD_MS = 600
# Silence after speech that ends a turn (TurnDetector defaults to 500 ms;
# 300 ms cuts endpoint delay from 624 ms to 424 ms for snappier dialogue).
HANGOVER_MS = 300.0
# The conversation the LLM sees: the system prompt and the last turns.
HISTORY_TURNS = 6
# How long the microphone stays ignored after a reply's own length: the reply
# reaches the browser and starts playing a while after it is returned.
ECHO_SECS = 1.0
# A turn whose loudest sample is below this (about -30 dBFS) is room noise the
# VAD took for speech, and ASR makes words of it (a 0.01 peak became
# "people."), so it is not sent to ASR. Speech on the Space peaked at 0.38-1.0.
QUIET_PEAK = 0.03
# The rate the VAD returns a turn at, and the ASR models read.
TARGET_SR = 16000
# The default model of each stage. The Space's variables can name others.
ASR_MODEL_TAG = os.environ.get("ASR_MODEL_TAG", "espnet/owsm_ctc_v4_1B")
LLM_MODEL_TAG = os.environ.get("LLM_MODEL_TAG", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
TTS_MODEL_TAG = os.environ.get(
    "TTS_MODEL_TAG",
    "espnet/kan-bayashi_ljspeech_joint_finetune_conformer_fastspeech2_hifigan",
)
# ZeroGPU attaches the GPU only while a @spaces.GPU function runs, so
# torch.cuda.is_available() is False here and asking it would pin the models to
# the CPU on the very hardware bought to run them. SPACES_ZERO_GPU is the
# runtime's own marker; `spaces` being importable is not, since anyone can
# install it.
ZERO_GPU = bool(os.environ.get("SPACES_ZERO_GPU"))
if os.environ.get("DEVICE"):
    DEVICE = os.environ["DEVICE"]
elif ZERO_GPU or torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
SYSTEM = (
    "You are a helpful assistant in a spoken conversation. Reply to what the "
    "user just said in one short, natural sentence."
)

# The choices of the lecture notebook, label -> how to build the model. The
# default of each stage comes first.
VAD_CHOICES = {
    # frontia-vad as ESPnet runs it: online (no look-ahead) and offline (its
    # largest look-ahead, 0.99 s), with VAD_RULES' threshold and median
    "frontia v2.3 (online)": ("frontia", VAD_MODELS["online"], 0, VAD_RULES["online"]),
    "frontia v2.3 (offline, +0.99 s)": (
        "frontia",
        VAD_MODELS["offline"],
        "max",
        VAD_RULES["offline"],
    ),
    "WebRTC": ("webrtc", None, 0, None),
}
ASR_CHOICES = {
    "OWSM-CTC v4 1B": ("owsm_ctc", ASR_MODEL_TAG),
    "OWSM-CTC v3.1 1B": ("owsm_ctc", "pyf98/owsm_ctc_v3.1_1B"),
    "OWSM v4 base 102M": ("owsm", "espnet/owsm_v4_base_102M"),
}
LLM_CHOICES = {
    "SmolLM2 1.7B": LLM_MODEL_TAG,
    "SmolLM3 3B": "HuggingFaceTB/SmolLM3-3B",
    "Granite 3.3 2B": "ibm-granite/granite-3.3-2b-instruct",
    "Phi-4 mini 3.8B": "microsoft/Phi-4-mini-instruct",
    "OLMo 2 1B": "allenai/OLMo-2-0425-1B-Instruct",
}
TTS_CHOICES = {
    "Conformer-FS2+HiFiGAN (LJSpeech)": TTS_MODEL_TAG,
    "Full-band VITS (VCTK 44.1 kHz)": (
        "espnet/kan-bayashi_vctk_full_band_multi_spk_vits"
    ),
    "VITS (LJSpeech)": "espnet/kan-bayashi_ljspeech_vits",
    "Tacotron 2 (LJSpeech)": "espnet/kan-bayashi_ljspeech_tacotron2",
}


def _banner(color, bg, text):
    """A large, color-coded status banner readable in both light and dark modes."""
    return (
        f'<div style="font-size:1.25rem;font-weight:700;padding:14px 18px;'
        f"border-radius:10px;border:2px solid {color};background:{bg};"
        f'text-align:center;">{text}</div>'
    )


TITLE = "Spoken dialogue"
STATUS_IDLE = _banner("#94a3b8", "rgba(148,163,184,0.14)", "⚪ Press Record to start")
STATUS_LISTENING = _banner(
    "#22c55e",
    "rgba(34,197,94,0.16)",
    "🟢 Listening — speak now",
)
STATUS_THINKING = _banner("#f59e0b", "rgba(245,158,11,0.16)", "⏳ Thinking...")
STATUS_THINKING_FIRST = _banner(
    "#f59e0b",
    "rgba(245,158,11,0.16)",
    "⏳ Thinking... (warming up the GPU)",
)
STATUS_PLAYING = _banner(
    "#3b82f6",
    "rgba(59,130,246,0.16)",
    "🔊 Playing reply (mic muted)...",
)
DESCRIPTION = f"""# Spoken dialogue

Talk to a cascaded spoken dialogue system built with
[ESPnet](https://github.com/espnet/espnet): a voice activity detector decides
when your turn has ended, speech recognition transcribes it, a language model
replies, and speech synthesis speaks the reply. Choose the model of each stage
below; each turn shows how long every stage took.

Press record and speak; pause after you finish, and the reply follows. A turn
is cut at {MAX_SECS} s. The microphone is ignored while the reply plays, so
that the system does not answer itself. Headphones help.
"""
ARTICLE = """Source of this Space:
[`egs2/TEMPLATE/sds1/demo`](https://github.com/espnet/espnet/tree/master/egs2/TEMPLATE/sds1/demo).
The same cascade, one stage at a time, is the notebook
[`sds_latency_demo`](https://github.com/espnet/notebook/blob/master/Demos/sds_latency_demo.ipynb),
and the full system with its evaluation is
[`egs2/TEMPLATE/sds1`](https://github.com/espnet/espnet/tree/master/egs2/TEMPLATE/sds1).
"""


# --------------------------------------------------------------------- models
# Loaded when first chosen, on DEVICE, and kept: a choice made once is quick
# the next time, by anyone. The lock keeps two sessions from loading the same
# model twice.
_models = {}
_load_lock = threading.Lock()


def _build(kind, choice):
    if kind == "asr":
        family, tag = ASR_CHOICES[choice]
        if family == "owsm_ctc":
            from espnet2.sds.asr.owsm_ctc_asr import OWSMCTCModel

            model = OWSMCTCModel(
                tag=tag,
                device=DEVICE,
                dtype="bfloat16" if DEVICE == "cuda" else "float32",
            )
        else:  # OWSM encoder-decoder
            from espnet2.sds.asr.owsm_asr import OWSMModel

            model = OWSMModel(
                tag=tag,
                device=DEVICE,
                dtype="bfloat16" if DEVICE == "cuda" else "float32",
            )
    elif kind == "llm":
        from espnet2.sds.llm.hugging_face_llm import HuggingFaceLLM

        model = HuggingFaceLLM(
            tag=LLM_CHOICES[choice],
            device=DEVICE,
            dtype="float16" if DEVICE == "cuda" else "float32",
            max_new_tokens=REPLY_TOKENS,
        )
    elif kind == "tts":
        from espnet2.sds.tts.espnet_tts import ESPnetTTSModel

        model = ESPnetTTSModel(tag=TTS_CHOICES[choice], device=DEVICE)
    else:  # "vad": the frame model, shared; each session has its own detector
        _, tag, _, (threshold, median) = VAD_CHOICES[choice]
        model = VoiceActivityDetector.load(
            tag, device="cpu", threshold=threshold, median=median
        )
    return model


def model(kind, choice):
    """The model of a stage for a choice, loading it the first time."""
    key = (kind, choice)
    if key not in _models:
        with _load_lock:
            if key not in _models:
                _models[key] = _build(kind, choice)
    return _models[key]


def turn_detector(choice):
    """A new VAD for one session: it keeps the session's stream state."""
    family, _, look_ahead, _ = VAD_CHOICES[choice]
    max_turn_ms = MAX_SECS * 1000 - VAD_PAD_MS
    if family == "webrtc":
        from espnet2.sds.vad.webrtc_vad import WebrtcVADModel

        return WebrtcVADModel(
            hangover_ms=HANGOVER_MS,
            max_turn_ms=max_turn_ms,
            target_sr=TARGET_SR,
        )
    detector = model("vad", choice)
    if look_ahead == "max":
        look_ahead = detector.max_look_ahead
    return FrontiaVADModel.from_detector(
        detector,
        look_ahead=look_ahead,
        hangover_ms=HANGOVER_MS,
        max_turn_ms=max_turn_ms,
        target_sr=TARGET_SR,
    )


# The defaults are loaded when the Space starts, so the first turn is quick.
for _kind, _choices in (
    ("asr", ASR_CHOICES),
    ("llm", LLM_CHOICES),
    ("tts", TTS_CHOICES),
    ("vad", VAD_CHOICES),
):
    model(_kind, next(iter(_choices)))
# Warm CPU-side lazy caches (g2p_en / NLTK tagger) at startup rather than on
# the first user turn.
try:
    model("tts", next(iter(TTS_CHOICES))).text2speech.preprocess_fn(
        "<warmup>", {"text": "Hello."}
    )
except Exception:
    pass


# ------------------------------------------------------------------- one turn
@spaces.GPU(duration=GPU_SECONDS)
def respond(turn, history, asr_choice, llm_choice, tts_choice):
    """Stream ASR, LLM and TTS of one turn (float32 at TARGET_SR).

    Yields (stage, heard, reply, audio, seconds) as each stage produces
    output: "asr" once transcribed, "llm" as reply text arrives, "text"
    once the reply is complete, and "done" with the synthesized audio
    (rate, int16 samples).
    """
    seconds = {}
    t0 = time.perf_counter()
    heard = model("asr", asr_choice).forward(turn).strip()
    seconds["ASR"] = time.perf_counter() - t0
    if not re.search(r"\w", heard):
        # silence, noise or the reply's echo: ASR returns nothing or only
        # punctuation (e.g. "."), and the LLM would answer that
        yield "done", "", "", None, dict(seconds)
        return
    yield "asr", heard, "", None, dict(seconds)
    messages = [{"role": "system", "content": SYSTEM}]
    messages += history[-2 * HISTORY_TURNS :]
    messages.append({"role": "user", "content": heard})
    t0 = time.perf_counter()
    reply = ""
    for piece in model("llm", llm_choice).stream(messages):
        if "LLM first text" not in seconds and piece.strip():
            seconds["LLM first text"] = time.perf_counter() - t0
        reply += piece
        if reply.strip():
            yield "llm", heard, reply.strip(), None, dict(seconds)
    reply = _whole_sentences(reply.strip())
    seconds["LLM"] = time.perf_counter() - t0
    if not reply:
        yield "done", heard, "", None, dict(seconds)
        return
    yield "text", heard, reply, None, dict(seconds)
    t0 = time.perf_counter()
    rate, wav = model("tts", tts_choice).forward(reply)
    seconds["TTS"] = time.perf_counter() - t0
    wav = _int16(wav.cpu() if torch.is_tensor(wav) else wav)
    yield "done", heard, reply, (int(rate), wav), dict(seconds)


def _whole_sentences(reply):
    """The reply up to its last full stop, when REPLY_TOKENS cut it mid-sentence.

    The system prompt asks for one sentence, but the models often write more,
    and the token limit then stops them in the middle of one; that half
    sentence is dropped. A reply with no sentence end at all is kept whole.
    """
    if re.search(r"[.!?\u2026][\"')\]]*$", reply):
        return reply
    ends = list(re.finditer(r"[.!?\u2026][\"')\]]*(?=\s)", reply))
    return reply[: ends[-1].end()] if ends else reply


# --------------------------------------------------------------- the session
class Session:
    """One microphone conversation: its VAD, its history, and the mute."""

    def __init__(self, vad_choice):
        self.vad_choice = vad_choice
        self.vad = turn_detector(vad_choice)
        self.history = []  # {"role", "content"} of the turns so far
        self.mute_until = 0.0  # time.time() until which the reply plays
        self.logged_input = False
        self.status = None
        self.busy = False
        self.turns_done = 0


def _status(session, target):
    """Return a status update only when the state changes (avoids UI flicker)."""
    if session.status == target:
        return gr.skip()
    session.status = target
    return target


def _int16(samples):
    """One channel of audio as int16 PCM (for AbsVAD input and gr.Audio output)."""
    samples = np.asarray(samples)
    if samples.ndim > 1:
        samples = samples[:, 0]
    if samples.dtype == np.int16:
        return samples
    if samples.dtype.kind == "f":
        return (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    # other integer widths, scaled to 16 bits
    shift = 8 * samples.dtype.itemsize - 16
    return (samples.astype(np.int64) >> max(shift, 0)).astype(np.int16)


def _timings(seconds, endpoint_delay_s, turn, heard):
    """The turn, then its stages and their milliseconds, VAD's wait first."""
    rows = [
        ["turn (s of audio)", round(len(turn) / TARGET_SR, 2)],
        ["ASR heard", heard or "(no words: not answered)"],
        ["VAD (end of turn)", round(endpoint_delay_s * 1000)],
    ]
    rows += [[stage, round(s * 1000)] for stage, s in seconds.items()]
    return rows


def listen(session, chunk, vad_choice, gen=None):
    """Feed one microphone chunk to the VAD; hand off a finished turn to answer."""
    if chunk is None:
        return session, gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if session is None:
        session = Session(vad_choice)
    elif session.vad_choice != vad_choice:
        # Keep the same Session object so answer()'s finally clears busy on it
        session.vad_choice = vad_choice
        session.vad = turn_detector(vad_choice)
    rate, samples = chunk
    if not session.logged_input:
        # the Space's log shows what the browser sends, once per session
        session.logged_input = True
        print(
            f"[sds] session input: rate {rate}, dtype "
            f"{np.asarray(samples).dtype}, shape {np.asarray(samples).shape}",
            flush=True,
        )
    if session.busy:
        return session, gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if time.time() < session.mute_until:
        # the reply is playing: what the microphone hears now is the reply
        return (
            session,
            gr.skip(),
            gr.skip(),
            _status(session, STATUS_PLAYING),
            gr.skip(),
        )
    status_out = _status(session, STATUS_LISTENING)
    if session.vad.sample_rate not in (None, int(rate)):
        session.vad.reset()
    turn = session.vad.forward(_int16(samples), int(rate))
    if turn is None:
        return session, gr.skip(), gr.skip(), status_out, gr.skip()
    sent = (TARGET_SR, _int16(turn))
    peak = float(np.abs(turn).max()) if len(turn) else 0.0
    if peak < QUIET_PEAK:
        # room noise the VAD took for speech: shown, not sent to ASR
        print(
            f"[sds] turn {len(turn) / TARGET_SR:.2f} s, peak {peak:.3f}: "
            "too quiet, skipped",
            flush=True,
        )
        rows = [
            ["turn (s of audio)", round(len(turn) / TARGET_SR, 2)],
            ["ASR heard", f"(too quiet: peak {peak:.3f} < {QUIET_PEAK}, not sent)"],
        ]
        return session, sent, rows, status_out, gr.skip()
    forced = bool((session.vad.last_turn or {}).get("forced"))
    if forced or len(turn) / TARGET_SR >= MAX_SECS:
        gr.Warning(
            f"A turn is cut at {MAX_SECS} s; wait for the reply before continuing."
        )
    session.busy = True
    thinking = STATUS_THINKING_FIRST if session.turns_done == 0 else STATUS_THINKING
    turn_gen = gen[0] if gen is not None else 0
    payload = (turn_gen, turn, peak, session.vad.endpoint_delay_s)
    return session, sent, gr.skip(), _status(session, thinking), payload


def answer(payload, session, asr_choice, llm_choice, tts_choice, gen=None):
    """Stream ASR, LLM and TTS for a turn handed off by listen()."""
    if payload is None or session is None:
        return
    turn_gen, turn, peak, endpoint_delay_s = payload
    final_text_rows = None
    try:
        if gen is not None and gen[0] != turn_gen:
            return
        base_history = list(session.history)
        for stage, heard, reply, audio, seconds in respond(
            turn, base_history, asr_choice, llm_choice, tts_choice
        ):
            if gen is not None and gen[0] != turn_gen:
                # New conversation was clicked while respond() was running
                return
            if stage == "asr":
                chat_now = base_history + [{"role": "user", "content": heard}]
                rows = _timings(seconds, endpoint_delay_s, turn, heard)
                yield session, chat_now, gr.skip(), rows, gr.skip()
            elif stage == "llm":
                chat_now = base_history + [
                    {"role": "user", "content": heard},
                    {"role": "assistant", "content": reply},
                ]
                yield session, chat_now, gr.skip(), gr.skip(), gr.skip()
            elif stage == "text":
                # Keep the completed reply even if synthesis fails.
                session.history = base_history + [
                    {"role": "user", "content": heard},
                    {"role": "assistant", "content": reply},
                ]
                final_text_rows = _timings(seconds, endpoint_delay_s, turn, heard)
                yield session, session.history, gr.skip(), final_text_rows, gr.skip()
            else:
                final_text_rows = None
                session.turns_done += 1
                rows = _timings(seconds, endpoint_delay_s, turn, heard)
                # one line per turn in the Space's log
                print(
                    f"[sds] turn {len(turn) / TARGET_SR:.2f} s, peak {peak:.3f}, "
                    f"{asr_choice} / {llm_choice}: heard {heard!r} -> "
                    f"reply {reply!r}; "
                    + ", ".join(f"{k} {v * 1000:.0f} ms" for k, v in seconds.items()),
                    flush=True,
                )
                if not heard or audio is None:
                    yield (
                        session,
                        base_history if heard else gr.skip(),
                        gr.skip(),
                        rows,
                        _status(session, STATUS_LISTENING),
                    )
                    return
                # ignore the microphone while the reply plays, and start the
                # next turn afresh after it
                session.mute_until = time.time() + len(audio[1]) / audio[0] + ECHO_SECS
                session.vad.reset()
                yield (
                    session,
                    session.history,
                    audio,
                    rows,
                    _status(session, STATUS_PLAYING),
                )
    except Exception:
        if final_text_rows is None:
            raise
        logging.getLogger(__name__).exception("Spoken dialogue reply audio failed")
        if gen is not None and gen[0] != turn_gen:
            return
        session.turns_done += 1
        session.vad.reset()
        gr.Warning("Could not generate audio. The reply is available as text.")
        yield (
            session,
            session.history,
            None,
            final_text_rows,
            _status(session, STATUS_LISTENING),
        )
    finally:
        session.busy = False


def finish(session):
    """When the microphone stops: forget the stream, keep the conversation."""
    if session is not None:
        session.vad.reset()
        session.status = STATUS_IDLE
    return session, STATUS_IDLE


def clear(gen=None):
    """A new conversation."""
    if gen is not None:
        gen[0] += 1
    return None, [], None, None, [], STATUS_IDLE, None


def _prefetch(kind, choice):
    """Download a GPU stage's checkpoint to local disk without touching CUDA."""
    if kind == "llm":
        from huggingface_hub import snapshot_download

        snapshot_download(LLM_CHOICES[choice])
    elif kind == "tts":
        from espnet_model_zoo.downloader import ModelDownloader

        ModelDownloader().download_and_unpack(TTS_CHOICES[choice])
    elif kind == "asr":
        from espnet_model_zoo.downloader import ModelDownloader

        _, tag = ASR_CHOICES[choice]
        ModelDownloader().download_and_unpack(tag)


def preload(kind):
    """Load a stage's model when it is chosen, not at the next turn.

    On ZeroGPU, GPU stages run in forked @spaces.GPU workers whose memory comes
    from startup, so loading CUDA models here would run outside @spaces.GPU and
    never reach those workers; instead, prefetch checkpoints to local disk on
    CPU so the timed @spaces.GPU call only reads from local cache.
    """

    def load(choice):
        if ZERO_GPU and kind != "vad":
            _prefetch(kind, choice)
            return
        if kind == "vad" and VAD_CHOICES[choice][0] == "webrtc":
            return  # nothing to load: WebrtcVADModel is built per session
        model(kind, choice)

    return load


# ----------------------------------------------------------------------- page
with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        vad_choice = gr.Dropdown(
            list(VAD_CHOICES), value=next(iter(VAD_CHOICES)), label="VAD"
        )
        asr_choice = gr.Dropdown(
            list(ASR_CHOICES), value=next(iter(ASR_CHOICES)), label="ASR"
        )
        llm_choice = gr.Dropdown(
            list(LLM_CHOICES), value=next(iter(LLM_CHOICES)), label="LLM"
        )
        tts_choice = gr.Dropdown(
            list(TTS_CHOICES), value=next(iter(TTS_CHOICES)), label="TTS"
        )
    session_state = gr.State()
    gen_state = gr.State(lambda: [0])
    pending_turn = gr.State()
    status = gr.HTML(STATUS_IDLE)
    with gr.Row():
        with gr.Column():
            chat = gr.Chatbot(label="Conversation")
            new_conversation = gr.Button("New conversation")
        with gr.Column():
            mic = gr.Audio(sources=["microphone"], streaming=True, label="Microphone")
            reply_audio = gr.Audio(label="Reply", autoplay=True, interactive=False)
            turn_audio = gr.Audio(
                label="Your last turn, as the VAD sent it to ASR", interactive=False
            )
            latency = gr.Dataframe(
                headers=["", "value"],
                label="The last turn: what was heard and how long each stage took (ms)",
            )
    gr.Markdown(ARTICLE)

    mic.stream(
        listen,
        [session_state, mic, vad_choice, gen_state],
        [session_state, turn_audio, latency, status, pending_turn],
        # a chunk every 0.2 s (5 POSTs/s) balances responsiveness and HF Space
        # proxy load; one live session at a time, capped so an idle tab cannot
        # hold the slot; hide per-chunk progress to avoid output flicker
        stream_every=0.2,
        concurrency_limit=1,
        time_limit=300,
        show_progress="hidden",
    )
    pending_turn.change(
        answer,
        [pending_turn, session_state, asr_choice, llm_choice, tts_choice, gen_state],
        [session_state, chat, reply_audio, latency, status],
        show_progress="minimal",
    )
    mic.stop_recording(finish, session_state, [session_state, status])
    new_conversation.click(
        clear,
        gen_state,
        [session_state, chat, reply_audio, turn_audio, latency, status, pending_turn],
    )
    for kind, dropdown in (
        ("vad", vad_choice),
        ("asr", asr_choice),
        ("llm", llm_choice),
        ("tts", tts_choice),
    ):
        dropdown.change(preload(kind), dropdown, None)


if __name__ == "__main__":
    demo.launch()
