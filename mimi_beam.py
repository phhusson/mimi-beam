#!/usr/bin/env python

from moshi.modules.resample import ConvDownsample1d
from moshi.modules.seanet import SEANetEncoder
from moshi.modules.transformer import ProjectedTransformer
from torch import nn
import torch

# Copy pasted from moshi/models/loaders.py
# Except seant channels changed from 1 to 2
_seanet_kwargs = {
    "channels": 2, # Orig mimi has it at one
    "dimension": 512,
    "causal": True,
    "n_filters": 64,
    "n_residual_layers": 1,
    "activation": "ELU",
    "compress": 2,
    "dilation_base": 2,
    "disable_norm_outer_blocks": 0,
    "kernel_size": 7,
    "residual_kernel_size": 3,
    "last_kernel_size": 3,
    # We train using weight_norm but then the weights are pre-processed for inference so
    # that we can use a normal convolution.
    "norm": "none",
    "pad_mode": "constant",
    "ratios": [8, 6, 5, 4],
    "true_skip": True,
}
_transformer_kwargs = {
    "d_model": _seanet_kwargs["dimension"],
    "num_heads": 8,
    "num_layers": 8,
    "causal": True,
    "layer_scale": 0.01,
    "context": 250,
    "conv_layout": True,
    "max_period": 10000,
    "gating": "none",
    "norm": "layer_norm",
    "positional_embedding": "rope",
    "dim_feedforward": 2048,
    "input_dimension": _seanet_kwargs["dimension"],
    "output_dimensions": [_seanet_kwargs["dimension"]],
}

class BeamMimi(nn.Module):
    def __init__(self):
        super(BeamMimi, self).__init__()
        self.encoder = SEANetEncoder(**_seanet_kwargs)
        self.encoder_transformer = ProjectedTransformer(**_transformer_kwargs)
        self.downsample = ConvDownsample1d(
            int(2),
            dimension=_seanet_kwargs['dimension'],
            learnt=True,
            causal=True,
        )

    # Take a trained mimi, and init weights based on it
    def initialize(self, mimi):
        self.downsample = mimi.downsample
        self.encoder_transformer = mimi.encoder_transformer
        # Copy the seanet layers except the first one
        for (i,l) in list(enumerate(self.encoder.model.children()))[1:]:
            self.encoder.model[i] = l
        # First layer is initially StreamingConv1d(1, x) that we change into StreamingConv1d(2,x)
        # Initialize with both channls being identical and half the weights
        a = mimi.encoder.model[0].conv.conv.weight
        new_weight = torch.cat((a, a), dim = 1)
        new_weight /= 2
        self.encoder.model[0].conv.conv.weight = nn.Parameter(new_weight)

    # Takes batched stereo input, returns mimi encoder
    # Input: [B; 2; L]
    # This is the standard Mimi codepath excepted when noted
    def forward(self, x):
        x = self.encoder(x)
        (x,) = self.encoder_transformer(x)
        x = self.downsample(x)
        return x

class BeamMimi_full(nn.Module):
    def __init__(self, mimi, beam_mimi):
        super(BeamMimi_full, self).__init__()
        self.beam_mimi = beam_mimi
        self.mimi = mimi

    def forward(self, x):
        x = self.beam_mimi(x)
        x = self.mimi.quantizer.encode(x)
        return x
