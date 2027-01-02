"""DummyAgent.policy() in egs2/TEMPLATE/asr1/pyscripts/utils/simuleval_agent.py.

The streaming model is a stub that raises TooShortUttError below MIN_SAMPLES
and otherwise returns one word per sample it has decoded, so the tests can
tell which samples reached the model. simuleval and mosestokenizer are
replaced by stubs when they are not installed.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from espnet2.asr.encoder.contextual_block_conformer_encoder import (
    ContextualBlockConformerEncoder,
)
from espnet2.legacy.nets.pytorch_backend.transformer.subsampling import TooShortUttError

AGENT = (
    Path(__file__).resolve().parents[3]
    / "egs2/TEMPLATE/asr1/pyscripts/utils/simuleval_agent.py"
)
MIN_SAMPLES = 5


class ReadAction:
    pass


class WriteAction:
    def __init__(self, content, finished=False):
        self.content = content
        self.finished = finished


@pytest.fixture
def agent_module(monkeypatch):
    """Import the agent with simuleval and mosestokenizer stubbed out."""
    actions = types.ModuleType("simuleval.agents.actions")
    actions.ReadAction = ReadAction
    actions.WriteAction = WriteAction
    agents = types.ModuleType("simuleval.agents")
    agents.SpeechToTextAgent = object
    utils = types.ModuleType("simuleval.utils")
    utils.entrypoint = lambda cls: cls
    moses = types.ModuleType("mosestokenizer")
    moses.MosesDetokenizer = lambda lang: (lambda tokens: " ".join(tokens))
    for name, module in [
        ("simuleval", types.ModuleType("simuleval")),
        ("simuleval.agents", agents),
        ("simuleval.agents.actions", actions),
        ("simuleval.utils", utils),
        ("mosestokenizer", moses),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("simuleval_agent", AGENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StubStreaming:
    """Decodes one word per sample; raises below MIN_SAMPLES samples."""

    def __init__(self, encoder):
        self.st_model = types.SimpleNamespace(encoder=encoder)
        self.decoded = 0
        self.resets = 0

    def __call__(self, speech, is_final):
        if len(speech) < MIN_SAMPLES:
            raise TooShortUttError("too short", len(speech), MIN_SAMPLES)
        self.decoded += len(speech)
        return [[" ".join(f"w{i}" for i in range(self.decoded))]]

    def reset(self):
        self.resets += 1


def make_agent(agent_module, encoder=None):
    agent = agent_module.DummyAgent.__new__(agent_module.DummyAgent)
    agent.speech2text = StubStreaming(encoder if encoder is not None else object())
    agent.backend = "streaming"
    agent.sim_chunk_length = 1
    agent.chunk_decay = 1.0
    agent.token_delay = True
    agent.lang = "en"
    agent.recompute = False
    agent.n_chunks = 0
    agent.clean()
    agent.states = types.SimpleNamespace(source=[], target=[], source_finished=False)
    return agent


def feed(agent, chunks):
    """Feed chunks of the given sizes; the last one finishes the source."""
    actions = []
    for i, size in enumerate(chunks):
        agent.states.source += [0.0] * size
        agent.states.source_finished = i == len(chunks) - 1
        action = agent.policy()
        if isinstance(action, WriteAction):
            agent.states.target.append(action.content)
        actions.append(action)
    return actions


def test_short_chunk_is_kept_for_a_non_contextual_encoder(agent_module):
    agent = make_agent(agent_module)
    agent.states.source = [0.0] * 6
    agent.policy()  # decodes the first 6 samples
    agent.states.source += [0.0] * 2
    action = agent.policy()
    assert isinstance(action, ReadAction)
    assert agent.processed_index == 5  # the 2 short samples stay unread


def test_short_chunks_are_decoded_with_the_next_chunk(agent_module):
    agent = make_agent(agent_module)
    feed(agent, [6, 2, 2, 6])
    assert agent.speech2text.decoded == 16
    assert "".join(agent.states.target).split()[-1] == "w15"


def test_short_chunk_is_marked_read_for_a_contextual_encoder(agent_module):
    encoder = ContextualBlockConformerEncoder.__new__(ContextualBlockConformerEncoder)
    agent = make_agent(agent_module, encoder)
    agent.states.source = [0.0] * 2
    action = agent.policy()
    assert isinstance(action, ReadAction)
    assert agent.processed_index == 1  # the frontend holds these samples


def test_short_final_chunk_keeps_the_previous_hypothesis(agent_module):
    agent = make_agent(agent_module)
    actions = feed(agent, [6, 6, 2])
    assert actions[-1].finished
    # w11 was held back by token delay and is written at the end.
    assert "".join(agent.states.target).split() == [f"w{i}" for i in range(12)]
    assert agent.speech2text.resets == 1


@pytest.mark.parametrize("token_delay", [True, False])
def test_token_delay_keeps_words_whole(agent_module, token_delay):
    """SimulEval splits every write into words and joins all words with spaces."""
    agent = make_agent(agent_module)
    agent.token_delay = token_delay
    hyps = iter(
        ["ein Wis", "ein Wissen", "ein Wissenschaft ler", "ein Wissenschaft ler"]
    )
    agent.speech2text = lambda speech, is_final: [[next(hyps)]]
    agent.speech2text_buffers_audio = lambda: False
    actions = feed(agent, [1, 1, 1, 1])
    words = [
        w for a in actions if isinstance(a, WriteAction) for w in a.content.split()
    ]
    assert (words == ["ein", "Wissenschaft", "ler"]) == token_delay
