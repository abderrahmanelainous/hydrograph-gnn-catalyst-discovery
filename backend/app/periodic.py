"""Experimental energy-conserving models. V1 remains unchanged."""

import numpy as np
import torch
from ase.neighborlist import neighbor_list
from torch import nn

from .model_def import RadialBasis


def graph(atoms, cutoff, device="cpu"):
    i, j, s = neighbor_list("ijS", atoms, cutoff)
    return (
        torch.as_tensor(atoms.numbers, device=device),
        torch.tensor(atoms.positions, dtype=torch.float32, device=device),
        torch.tensor(i, dtype=torch.long, device=device),
        torch.tensor(j, dtype=torch.long, device=device),
        torch.tensor(
            np.asarray(s) @ atoms.cell.array, dtype=torch.float32, device=device
        ),
    )


class Interaction(nn.Module):
    def __init__(self, width, basis, style):
        super().__init__()
        self.style = style
        self.filt = nn.Sequential(
            nn.Linear(basis if style == "schnet" else basis + width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.source = nn.Linear(width, width, bias=False)
        self.update = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, h, i, j, features, envelope):
        x = self.source(h)[j]
        msg = (
            x * self.filt(features)
            if self.style == "schnet"
            else self.filt(torch.cat([x, features], -1))
        )
        return h + self.update(torch.zeros_like(h).index_add(0, i, msg * envelope))


class PeriodicGNN(nn.Module):
    def __init__(self, style="v2", width=32, basis=24, depth=2, cutoff=4.5):
        super().__init__()
        self.cutoff = cutoff
        self.emb = nn.Embedding(119, width)
        self.rbf = RadialBasis(basis, cutoff)
        self.blocks = nn.ModuleList(
            Interaction(width, basis, style) for _ in range(depth)
        )
        self.readout = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)
        )

    def forward(self, g):
        z, pos, i, j, shift = g
        pos = pos.detach().requires_grad_(True)
        dist = (pos[j] + shift - pos[i]).norm(dim=1)
        features = self.rbf(dist)
        envelope = 0.5 * (torch.cos(torch.pi * dist / self.cutoff) + 1)[:, None]
        h = self.emb(z)
        for block in self.blocks:
            h = block(h, i, j, features, envelope)
        energy = self.readout(h).sum() + pos.sum() * 0
        forces = -torch.autograd.grad(energy, pos, create_graph=self.training)[0]
        return energy, forces
