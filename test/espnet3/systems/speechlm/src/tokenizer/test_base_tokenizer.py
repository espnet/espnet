"""Unit tests for `espnet3.systems.speechlm.src.tokenizer.base_tokenizer`."""

import pytest
import torch

from espnet3.systems.speechlm.src.tokenizer.base_tokenizer import BaseTokenizer


def test_base_tokenizer_is_abstract_and_subclassable():
    with pytest.raises(TypeError):
        BaseTokenizer()

    class _IdentityTokenizer(BaseTokenizer):
        def forward(self, tokens: torch.Tensor):
            return tokens.tolist()

    tok = _IdentityTokenizer()
    assert tok(torch.tensor([1, 2, 3])) == [1, 2, 3]
