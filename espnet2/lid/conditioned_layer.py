# Copyright 2025 Qingzheng Wang
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""Residual lang2vec conditioning around an unchanged SSL encoder layer."""

import torch
from torch import nn


class Lang2VecConditionedLayer(nn.Module):
    """Predict lang2vec after an upstream layer and add its projected residual.

    The original layer owns attention and checkpointing. The LID model consumes
    ``intermediate_out`` for the auxiliary loss and clears it after each call.
    ``use_conditioned_hidden_states`` consumes ``conditioned_out``.
    As with self-conditioned interCTC, the model creates the projection, which
    may be shared across several wrappers.
    """

    def __init__(
        self,
        layer,
        encoder,
        pooling,
        projector,
        prediction,
        conditioning_layer=None,
        detach_prediction=False,
        detach_condition=False,
    ):
        super().__init__()
        self.layer = layer
        self.encoder = encoder
        self.pooling = pooling
        self.projector = projector
        self.prediction = prediction
        self.conditioning_layer = conditioning_layer
        self.detach_prediction = detach_prediction
        self.detach_condition = detach_condition
        self.intermediate_out = None
        self.conditioned_out = None

    def forward(
        self, hidden_states, attention_mask=None, output_attentions=False, **kwargs
    ):
        """Keep the upstream output type and pass attention arguments through.

        Encoder layers return a tuple up to transformers 5.15 and the hidden
        states alone from 5.16.
        """
        outputs = self.layer(
            hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            **kwargs,
        )
        returns_tuple = isinstance(outputs, tuple)
        hidden_states = outputs[0] if returns_tuple else outputs
        lengths = None
        if attention_mask is not None:
            # Consume the stock upstream's mask; never build or alter it.
            mask = attention_mask
            if mask.ndim == 4:
                mask = mask[:, 0, 0, :]
            if mask.ndim != 2:
                raise ValueError("Expected a 2-D or 4-D SSL attention mask.")
            valid = mask if mask.dtype == torch.bool else mask == 0
            lengths = valid.long().sum(-1)
        if lengths is None:
            frames = self.encoder(hidden_states)
        else:
            # the encoder may subsample time, so pool over its output lengths
            frames, lengths = self.encoder(hidden_states, lengths)
        embedding = self.projector(self.pooling(frames, feat_lengths=lengths))
        prediction = self.prediction(embedding)
        self.intermediate_out = prediction
        if self.conditioning_layer is not None:
            value = prediction.detach() if self.detach_prediction else prediction
            condition = self.conditioning_layer(value).unsqueeze(1)
            if self.detach_condition:
                condition = condition.detach()
            hidden_states = hidden_states + condition
        self.conditioned_out = hidden_states
        return (hidden_states,) + outputs[1:] if returns_tuple else hidden_states


def use_conditioned_hidden_states(model, args, output):
    """Put the conditioned layer outputs into ``output.hidden_states``.

    A forward hook for the SSL model. From transformers 5.16, the model records
    the output of its own layer classes, which is the value inside
    ``Lang2VecConditionedLayer`` before the residual is added. The last state
    includes the final layer norm of stable-layer-norm encoders.
    """
    layers = model.encoder.layers
    hidden_states = output.hidden_states
    if hidden_states is not None:
        hidden_states = list(hidden_states)
        for index, layer in enumerate(layers):
            if isinstance(layer, Lang2VecConditionedLayer):
                hidden_states[index + 1] = layer.conditioned_out
        if model.config.do_stable_layer_norm and isinstance(
            layers[-1], Lang2VecConditionedLayer
        ):
            hidden_states[-1] = model.encoder.layer_norm(hidden_states[-1])
        output.hidden_states = tuple(hidden_states)
    for layer in layers:
        if isinstance(layer, Lang2VecConditionedLayer):
            layer.conditioned_out = None
