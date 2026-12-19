import math

import torch
from torch import nn


def radius_graph_batch(pos, batch, cutoff):
    edge_src_all, edge_dst_all = [], []
    num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0

    for graph_idx in range(num_graphs):
        idx = torch.nonzero(batch == graph_idx, as_tuple=False).reshape(-1)
        if idx.numel() <= 1:
            continue

        p = pos[idx]
        dist = torch.cdist(p, p)
        mask = (dist < cutoff) & (dist > 1.0e-6)
        dst_local, src_local = torch.nonzero(mask, as_tuple=True)

        edge_src_all.append(idx[src_local])
        edge_dst_all.append(idx[dst_local])

    if len(edge_src_all) == 0:
        empty = torch.empty(0, dtype=torch.long, device=pos.device)
        return empty, empty

    return torch.cat(edge_src_all), torch.cat(edge_dst_all)


class RadialBasis(nn.Module):
    def __init__(self, num_basis=48, cutoff=7.0):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, cutoff, num_basis))
        self.gamma = 10.0 / cutoff
        self.cutoff = cutoff

    def forward(self, distances):
        diff = distances[:, None] - self.centers[None, :]
        rbf = torch.exp(-self.gamma * diff.pow(2))
        cutoff_value = 0.5 * (torch.cos(math.pi * distances / self.cutoff) + 1.0)
        cutoff_value = cutoff_value.clamp(min=0.0)
        return rbf * cutoff_value[:, None]


class MessageLayer(nn.Module):
    def __init__(self, hidden_dim, num_rbf):
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim + num_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, edge_src, edge_dst, rbf):
        if edge_src.numel() == 0:
            return h

        messages = self.message_mlp(torch.cat([h[edge_src], rbf], dim=-1))
        messages = messages.to(h.dtype)

        agg = torch.zeros_like(h)
        agg.index_add_(0, edge_dst, messages)

        update = self.update_mlp(torch.cat([h, agg], dim=-1))
        return self.norm(h + update)


class SimpleOC20GNN(nn.Module):
    def __init__(
        self,
        max_z=100,
        hidden_dim=192,
        num_layers=5,
        num_rbf=48,
        cutoff=7.0,
        predict_forces=True,
    ):
        super().__init__()
        self.max_z = max_z
        self.cutoff = cutoff
        self.num_rbf = num_rbf
        self.predict_forces = predict_forces

        self.embedding = nn.Embedding(max_z + 1, hidden_dim)
        self.rbf = RadialBasis(num_basis=num_rbf, cutoff=cutoff)
        self.layers = nn.ModuleList(
            [MessageLayer(hidden_dim, num_rbf) for _ in range(num_layers)]
        )

        self.energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        if predict_forces:
            self.force_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 2 + num_rbf, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, batch):
        z = batch["z"].clamp(min=0, max=self.max_z)
        pos = batch["pos"]
        graph_batch = batch["batch"]

        edge_src, edge_dst = radius_graph_batch(pos, graph_batch, self.cutoff)

        if edge_src.numel() > 0:
            rel = pos[edge_dst] - pos[edge_src]
            dist = torch.linalg.norm(rel, dim=-1).clamp(min=1.0e-8)
            unit = rel / dist[:, None]
            rbf = self.rbf(dist)
        else:
            unit = pos.new_empty((0, 3))
            rbf = pos.new_empty((0, self.num_rbf))

        h = self.embedding(z)

        for layer in self.layers:
            h = layer(h, edge_src, edge_dst, rbf)

        atom_energy_norm = self.energy_head(h).reshape(-1)
        num_graphs = int(graph_batch.max().item()) + 1

        energy_norm = torch.zeros(
            num_graphs, device=pos.device, dtype=atom_energy_norm.dtype
        )
        energy_norm.index_add_(0, graph_batch, atom_energy_norm)

        out = {"energy_norm": energy_norm, "energy": energy_norm}

        if self.predict_forces:
            forces = torch.zeros(pos.shape[0], 3, device=pos.device, dtype=pos.dtype)
            if edge_src.numel() > 0:
                force_in = torch.cat([h[edge_src], h[edge_dst], rbf], dim=-1)
                force_scalar = self.force_mlp(force_in).to(pos.dtype)
                force_messages = force_scalar * unit
                forces.index_add_(0, edge_dst, force_messages)
            out["forces"] = forces

        return out
