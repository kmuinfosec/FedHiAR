"""MLP of the Edge-IIoTset paper (Ferrag et al. 2022, Table 9): 2 hidden layers x 90, ReLU,
softmax output (folded into the cross-entropy loss)."""

from __future__ import annotations

import torch.nn as nn


def build_mlp(n_features: int, n_classes: int, hidden: tuple[int, ...] = (90, 90)) -> nn.Sequential:
    layers, d = [], n_features
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, n_classes))
    return nn.Sequential(*layers)


def hidden_kernels(model: nn.Sequential) -> list:
    """Weight matrices of the hidden layers (what Keras' kernel_regularizer acts on)."""
    lin = [m for m in model if isinstance(m, nn.Linear)]
    return [m.weight for m in lin[:-1]]
