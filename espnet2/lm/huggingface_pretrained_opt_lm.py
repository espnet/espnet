import copy
import logging
from typing import Any, List, Tuple

import torch
import torch.nn as nn
from typeguard import typechecked

from espnet2.legacy.nets.pytorch_backend.transformer.mask import subsequent_mask
from espnet2.lm.abs_model import AbsLM


class HuggingfaceOPTModel(AbsLM):
    @typechecked
    def __init__(
        self,
        vocab_size: int,
        opt_name: str,
    ):
        super().__init__()
        # Inference-only opt-in; not persisted in the checkpoint.
        self.use_kv_cache = False
        try:
            from transformers import OPTModel
        except Exception as e:
            print("Error: transformers is not properly installed.")
            print("Please install transformers")
            raise e

        # opt_model_name_pattern = re.compile(r"facebook/opt-\d+m")
        # assert opt_model_name_pattern.match(opt_name) is not None

        pretrained_opt_model = OPTModel.from_pretrained(opt_name)
        pretrained_opt_model_dict = pretrained_opt_model.state_dict()
        pretrained_opt_model_dict.pop("decoder.embed_tokens.weight")
        self.pretrained_params = copy.deepcopy(pretrained_opt_model_dict)

        config = pretrained_opt_model.config
        config.vocab_size = vocab_size
        config.bos_token_id = vocab_size - 1
        config.eos_token_id = vocab_size - 1
        config.pad_token_id = 0

        self.decoder = OPTModel(config)

        self.lm_head = nn.Linear(
            config.word_embed_proj_dim, config.vocab_size, bias=False
        )

    def _target_mask(self, ys_in_pad):
        ys_mask = ys_in_pad != 0
        m = subsequent_mask(ys_mask.size(-1), device=ys_mask.device).unsqueeze(0)
        return ys_mask.unsqueeze(-2) & m

    def forward(self, input: torch.Tensor, hidden: None) -> Tuple[torch.Tensor, None]:
        """Compute LM loss value from buffer sequences.

        Args:
            input (torch.Tensor): Input ids. (batch, len)
            hidden (torch.Tensor): Target ids. (batch, len)

        """
        pad_mask = input != 0
        y = self.decoder(
            input,
            attention_mask=pad_mask,
            return_dict=True,
        )
        y = y.last_hidden_state

        logits = self.lm_head(y)

        return logits, None

    def score(
        self, y: torch.Tensor, state: Any, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Any]:
        """Score new token.

        Args:
            y (torch.Tensor): 1D torch.int64 prefix tokens.
            state: Scorer state for prefix tokens
            x (torch.Tensor): encoder feature that generates ys.

        Returns:
            tuple[torch.Tensor, Any]: Tuple of
                torch.float32 scores for next token (vocab_size)
                and next state for ys

        """
        if self.use_kv_cache:
            logp, states = self._cached_batch_score(y.unsqueeze(0), [state])
            return logp[0], states[0]

        if state is None:
            _use_cache = True
        else:
            _use_cache = False

        y = y.unsqueeze(0)

        output = self.decoder(
            y,
            past_key_values=state,
            use_cache=_use_cache,
            output_hidden_states=True,
            return_dict=True,
        )

        h = output.last_hidden_state[:, -1]
        h = self.lm_head(h)
        cache = output.past_key_values
        logp = h.log_softmax(dim=-1).squeeze(0)
        return logp, cache

    def batch_score(
        self, ys: torch.Tensor, states: List[Any], xs: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Any]]:
        """Score new token batch.

        Args:
            ys (torch.Tensor): torch.int64 prefix tokens (n_batch, ylen).
            states (List[Any]): Scorer states for prefix tokens.
            xs (torch.Tensor):
                The encoder feature that generates ys (n_batch, xlen, n_feat).

        Returns:
            tuple[torch.Tensor, List[Any]]: Tuple of
                batchfied scores for next token with shape of `(n_batch, vocab_size)`
                and next state list for ys.

        """
        if self.use_kv_cache:
            return self._cached_batch_score(ys, states)

        # merge states
        n_batch = len(ys)
        n_layers = len(self.decoder.decoder.layers)
        if states[0] is None:
            _use_cache = True
        else:
            _use_cache = False

        # batch decoding
        output = self.decoder(
            ys,
            use_cache=_use_cache,
            output_hidden_states=True,
            return_dict=True,
        )
        h = output.last_hidden_state
        h = self.lm_head(h[:, -1])

        logp = h.log_softmax(dim=-1)

        state_list = [[[] for i in range(n_layers)] for b in range(n_batch)]
        return logp, state_list

    def _cached_batch_score(self, ys, states):
        """Score the new token, retaining one KV state per parent beam.

        The first call prefills the complete prompt. ESPnet reorders/duplicates
        these per-parent states when it selects beams; subsequent calls consume
        only the new final token. This does not change training forward().
        """
        if len(states) != len(ys):
            raise ValueError("Expected one cache state per beam")
        empty = [state is None for state in states]
        if any(empty) and not all(empty):
            raise ValueError("Mixed initialized and uninitialized OPT caches")
        past = None
        tokens = ys
        if not all(empty):
            past = tuple(
                tuple(
                    torch.cat([state[layer][item] for state in states], dim=0)
                    for item in range(len(states[0][layer]))
                )
                for layer in range(len(states[0]))
            )
            if past[0][0].shape[-2] != ys.shape[1] - 1:
                raise ValueError("OPT cache does not match the supplied prefix")
            tokens = ys[:, -1:]
            if self._kv_cache_is_dynamic:
                from transformers.cache_utils import DynamicCache

                # Rebuild a fresh cache: HF mutates it during decoding. Never
                # mutate the parent states shared by multiple candidate beams.
                dynamic_cache = DynamicCache()
                for layer_idx, (key, value) in enumerate(past):
                    dynamic_cache.update(key, value, layer_idx)
                past = dynamic_cache
        output = self.decoder(
            tokens,
            past_key_values=past,
            use_cache=True,
            output_hidden_states=False,
            return_dict=True,
        )
        cache = output.past_key_values
        self._kv_cache_is_dynamic = not isinstance(cache, (tuple, list))
        if self._kv_cache_is_dynamic:
            from transformers.cache_utils import DynamicCache

            if not isinstance(cache, DynamicCache):
                raise TypeError(f"Unsupported OPT cache format: {type(cache).__name__}")
            # New DynamicCache iteration may also yield sliding-window metadata.
            # OPT uses full attention; only keys and values belong to beam state.
            cache = tuple((layer[0], layer[1]) for layer in cache)
        logp = self.lm_head(output.last_hidden_state[:, -1]).log_softmax(-1)
        states = [
            tuple(tuple(t[b : b + 1] for t in layer) for layer in cache)
            for b in range(len(ys))
        ]
        return logp, states

    def reload_pretrained_parameters(self):
        self.decoder.load_state_dict(self.pretrained_params, strict=False)
        logging.info("Pretrained OPT model parameters reloaded!")
