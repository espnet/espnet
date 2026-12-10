"""Offline tests: tiny random OPT, no pretrained model downloads."""

import importlib.util

import pytest
import torch

from espnet2.bin.lm_inference import CachedOPTBatchBeamSearch, get_parser
from espnet2.legacy.nets.beam_search import Hypothesis
from espnet2.lm.huggingface_pretrained_opt_lm import HuggingfaceOPTModel


@pytest.fixture
def model(monkeypatch):
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers is not installed")
    # An installed but broken/incompatible dependency must fail, not skip.
    import transformers

    config = transformers.OPTConfig(
        vocab_size=32,
        hidden_size=16,
        word_embed_proj_dim=16,
        ffn_dim=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=128,
        dropout=0.0,
        attention_dropout=0.0,
    )
    monkeypatch.setattr(
        transformers.OPTModel,
        "from_pretrained",
        lambda *args, **kwargs: transformers.OPTModel(config),
    )
    torch.manual_seed(3)
    return HuggingfaceOPTModel(32, "offline-test").eval()


@torch.no_grad()
def test_cache_reorders_and_duplicates_parents(model):
    ys = torch.tensor([[31, 4, 5], [31, 7, 8]])
    model.use_kv_cache = True
    scores, states = model.batch_score(ys, [None, None], None)
    for step in range(12):
        expected = model.lm_head(
            model.decoder(ys, use_cache=False, return_dict=True).last_hidden_state[
                :, -1
            ]
        ).log_softmax(-1)
        torch.testing.assert_close(scores, expected, atol=1e-5, rtol=1e-5)
        parents = [1, 0, 1]
        ys = torch.cat([ys[parents], torch.tensor([[9 + step % 4], [12], [13]])], dim=1)
        scores, states = model.batch_score(ys, [states[i] for i in parents], None)
        assert states[0][0][0].shape[-2] == ys.shape[1]


@torch.no_grad()
def test_single_score_and_prefix_validation(model):
    model.use_kv_cache = True
    y = torch.tensor([31, 4, 5])
    _, state = model.score(y, None, None)
    with pytest.raises(ValueError, match="prefix"):
        model.score(y, state, None)
    with pytest.raises(ValueError, match="Mixed"):
        model.batch_score(torch.stack([y, y]), [state, None], None)
    with pytest.raises(ValueError, match="one cache"):
        model.batch_score(torch.stack([y, y]), [state], None)


@torch.no_grad()
def test_cache_does_not_change_training_forward(model):
    y = torch.tensor([[31, 4, 5]])
    before = model(y, None)[0]
    assert not model.use_kv_cache
    model.use_kv_cache = True
    torch.testing.assert_close(before, model(y, None)[0])
    args = [
        "--output_dir",
        "unused",
        "--data_path_and_name_and_type",
        "unused,text,text",
    ]
    assert get_parser().parse_args(args).use_kv_cache is False
    assert (
        get_parser().parse_args(args + ["--use_kv_cache", "true"]).use_kv_cache is True
    )


def test_finished_hypothesis_drops_only_lm_cache():
    hyp = Hypothesis(
        yseq=torch.tensor([31, 4, 31]),
        score=-3.0,
        scores={"lm": -3.0},
        states={"lm": torch.ones(4), "other": None},
    )
    finished = CachedOPTBatchBeamSearch._release(hyp)
    assert finished.states == {"lm": None, "other": None}
    assert finished.score == hyp.score
    assert finished.scores == hyp.scores
    torch.testing.assert_close(finished.yseq, hyp.yseq)
    assert hyp.states["lm"] is not None


@torch.no_grad()
def test_beam_search_matches_uncached(model):
    from espnet2.legacy.nets.batch_beam_search import BatchBeamSearch

    def decode(cls):
        search = cls(
            scorers={"lm": model},
            weights={"lm": 1.0},
            beam_size=5,
            vocab_size=32,
            sos=31,
            eos=31,
            pre_beam_score_key="full",
        ).eval()
        return search(torch.zeros(20, 1), maxlenratio=-20, minlenratio=0)

    reference = decode(BatchBeamSearch)
    model.use_kv_cache = True
    cached = decode(CachedOPTBatchBeamSearch)
    assert len(reference) == len(cached)
    for old, new in zip(reference, cached):
        torch.testing.assert_close(old.yseq, new.yseq)
        assert float(old.score) == pytest.approx(float(new.score), abs=1e-4)
        assert new.states["lm"] is None


@torch.no_grad()
def test_cached_child_does_not_mutate_parent(model):
    model.use_kv_cache = True
    y = torch.tensor([31, 4, 5])
    _, parent = model.score(y, None, None)
    snapshot = tuple(tuple(t.clone() for t in layer) for layer in parent)
    for token in [6, 7]:
        child = torch.cat([y, torch.tensor([token])])
        actual, _ = model.score(child, parent, None)
        expected = model.lm_head(
            model.decoder(child[None], use_cache=False).last_hidden_state[:, -1]
        ).log_softmax(-1)[0]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    for old, saved in zip(parent, snapshot):
        for tensor, original in zip(old, saved):
            torch.testing.assert_close(tensor, original, atol=0, rtol=0)
