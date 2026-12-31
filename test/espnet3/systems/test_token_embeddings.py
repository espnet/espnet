"""Check special-token expansion across ESPnet3 SentencePiece systems."""

from importlib import import_module

import pytest
import torch

from espnet2.text.sentencepiece_tokenizer import SentencepiecesTokenizer
from espnet2.text.token_id_converter import TokenIDConverter


@pytest.mark.parametrize("system", ["esp2_asr", "esp2_st", "esp2_s2t"])
@pytest.mark.parametrize("padding_idx, frozen", [(0, True), (2, False)])
def test_expand_token_embeddings(tmp_path, system, padding_idx, frozen):
    spm = pytest.importorskip("sentencepiece")
    module = import_module(f"espnet3.systems.{system}.src.tokenizers.sentencepiece")
    prefix = tmp_path / "char"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["ab"]),
        model_prefix=str(prefix),
        model_type="char",
        vocab_size=6,
    )
    tokenizer = SentencepiecesTokenizer(str(prefix.with_suffix(".model")))
    tokens = ["<blank>", "<unk>", "a", "b", "▁", "<sos/eos>"]
    converter = TokenIDConverter(tokens, "<unk>")
    embedding = torch.nn.Embedding(
        len(tokens),
        4,
        padding_idx=padding_idx,
        dtype=torch.float64,
        max_norm=2.0,
        norm_type=1.0,
        scale_grad_by_freq=not frozen,
        sparse=frozen,
    ).requires_grad_(not frozen)

    embedding.eval()
    _, updated, expanded = module.add_special_tokens(
        tokenizer, converter, embedding, ["<intent>", "<speaker>"], insert_after="<unk>"
    )

    assert expanded.weight.dtype == embedding.weight.dtype
    assert expanded.weight.device == embedding.weight.device
    assert expanded.weight.requires_grad == embedding.weight.requires_grad
    assert expanded.padding_idx == updated.token_list.index(tokens[padding_idx])
    assert expanded.max_norm == embedding.max_norm
    assert expanded.norm_type == embedding.norm_type
    assert expanded.scale_grad_by_freq == embedding.scale_grad_by_freq
    assert expanded.sparse == embedding.sparse
    assert expanded.training == embedding.training
    for i, token in enumerate(tokens):
        assert torch.equal(
            expanded.weight[updated.token_list.index(token)], embedding.weight[i]
        )
    if not frozen:
        expanded(torch.tensor([expanded.padding_idx, 2, 2])).sum().backward()
        assert expanded.weight.grad[expanded.padding_idx].count_nonzero() == 0
        assert torch.all(expanded.weight.grad[2] == 1)
