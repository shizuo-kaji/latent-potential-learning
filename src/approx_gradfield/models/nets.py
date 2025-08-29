from __future__ import annotations

from typing import Iterable, List

import torch
import torch.nn as nn


def make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "gelu":
        return nn.GELU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"Unknown activation: {name}")


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: Iterable[int], activation: str = "relu"):
        super().__init__()
        hidden = list(hidden)
        layers: List[nn.Module] = []
        last = in_dim
        act = make_activation(activation)
        for h in hidden:
            layers += [nn.Linear(last, h), act]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Encoder(nn.Module):
    def __init__(self, n: int, m: int, hidden: Iterable[int], activation: str = "relu"):
        super().__init__()
        self.net = MLP(n, m, hidden, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, m: int, n: int, hidden: Iterable[int], activation: str = "relu"):
        super().__init__()
        self.net = MLP(m, n, hidden, activation)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class PotentialNet(nn.Module):
    def __init__(self, m: int, hidden: Iterable[int], activation: str = "relu"):
        super().__init__()
        self.net = MLP(m, 1, hidden, activation)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # returns scalar output per sample, shape [B, 1] or [1]
        return self.net(z)

