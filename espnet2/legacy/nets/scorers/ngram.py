"""Ngram lm implement."""

import logging
from abc import ABC
from typing import List

import kenlm
import torch

from espnet2.legacy.nets.scorer_interface import (
    BatchScorerInterface,
    PartialScorerInterface,
)

logger = logging.getLogger(__name__)


class Ngrambase(ABC):
    """Ngram base implemented through ScorerInterface.

    A token that is not in the n-gram model is scored as "<unk>". When this
    happens for most tokens, the model was trained on other units than the
    tokens, e.g. words for a BPE model, and does not help the search.
    `log_unk_rate` reports how often it happens in the decoding results.
    """

    # Warn when more than this ratio of at least this many tokens is unknown
    unk_rate_threshold = 0.5
    unk_rate_min_tokens = 100

    def __init__(self, ngram_model, token_list):
        """Initialize Ngrambase.

        Args:
            ngram_model: ngram model path
            token_list: token list from dict or model.json

        """
        # KenLM names the end of a sentence "</s>". Most recipes call that token
        # "<sos/eos>", some "<eos>".
        self.chardict = [
            "</s>" if x in ("<eos>", "<sos/eos>") else x for x in token_list
        ]
        self.charlen = len(self.chardict)
        self.lm = kenlm.LanguageModel(ngram_model)
        self.tmpkenlmstate = kenlm.State()

        self.is_unk = [x not in self.lm for x in self.chardict]
        self.n_unk = 0
        self.n_tokens = 0
        self.unk_rate_warned = False
        logger.info(
            f"{self.charlen - sum(self.is_unk)} of {self.charlen} entries of the "
            f"token list are in the n-gram model {ngram_model}"
        )

    def log_unk_rate(self, token_ids: List[int], tag: str = "") -> None:
        """Log how many tokens of a decoding result the n-gram model does not know.

        The counts are accumulated over the calls. A warning is given once if
        most tokens are unknown.

        Args:
            token_ids: token ids of the best hypothesis without <sos> and <eos>
            tag: prefix of the log message

        """
        if len(token_ids) == 0:
            return
        n_unk = sum(self.is_unk[i] for i in token_ids)
        self.n_unk += n_unk
        self.n_tokens += len(token_ids)
        total = self.n_unk / self.n_tokens
        logger.info(
            f"{tag}n-gram unk rate: {n_unk / len(token_ids):.1%} "
            f"({n_unk} of {len(token_ids)} tokens), {total:.1%} in total"
        )
        if (
            not self.unk_rate_warned
            and self.n_tokens >= self.unk_rate_min_tokens
            and total > self.unk_rate_threshold
        ):
            self.unk_rate_warned = True
            logger.warning(
                f"{total:.1%} of the decoded tokens are not in the n-gram model and "
                "are scored as <unk>. Check that the model was trained on text "
                "split into the same tokens (e.g. BPE) as the token list."
            )

    def init_state(self, x):
        """Initialize tmp state."""
        state = kenlm.State()
        self.lm.NullContextWrite(state)
        return state

    def score_partial_(self, y, next_token, state, x):
        """Score interface for both full and partial scorer.

        Args:
            y: previous char
            next_token: next token need to be score
            state: previous state
            x: encoded feature

        Returns:
            tuple[torch.Tensor, List[Any]]: Tuple of
                batchfied scores for next token with shape of `(n_batch, n_vocab)`
                and next state list for ys.

        """
        out_state = kenlm.State()
        ys = self.chardict[y[-1]] if y.shape[0] > 1 else "<s>"
        self.lm.BaseScore(state, ys, out_state)
        scores = torch.empty_like(next_token, dtype=x.dtype, device=y.device)
        for i, j in enumerate(next_token):
            scores[i] = self.lm.BaseScore(
                out_state, self.chardict[j], self.tmpkenlmstate
            )
        return scores, out_state


class NgramFullScorer(Ngrambase, BatchScorerInterface):
    """Fullscorer for ngram."""

    def score(self, y, state, x):
        """Score interface for both full and partial scorer.

        Args:
            y: previous char
            state: previous state
            x: encoded feature

        Returns:
            tuple[torch.Tensor, List[Any]]: Tuple of
                batchfied scores for next token with shape of `(n_batch, n_vocab)`
                and next state list for ys.

        """
        return self.score_partial_(y, torch.tensor(range(self.charlen)), state, x)


class NgramPartScorer(Ngrambase, PartialScorerInterface):
    """Partialscorer for ngram."""

    def score_partial(self, y, next_token, state, x):
        """Score interface for both full and partial scorer.

        Args:
            y: previous char
            next_token: next token need to be score
            state: previous state
            x: encoded feature

        Returns:
            tuple[torch.Tensor, List[Any]]: Tuple of
                batchfied scores for next token with shape of `(n_batch, n_vocab)`
                and next state list for ys.

        """
        return self.score_partial_(y, next_token, state, x)

    def select_state(self, state, i):
        """Empty select state for scorer interface."""
        return state
