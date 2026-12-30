import math

import torch
from torch import nn
from torch_geometric.nn import ChebConv


class Transport(nn.Module):
    def __init__(self, edge_index, edge_attr, n, mean, std, tau=3, interval_hours=3):
        super().__init__()
        e = torch.as_tensor(edge_index, dtype=torch.long)
        a = torch.as_tensor(edge_attr, dtype=torch.float32)
        src, dst = e
        if (
            tau < 1
            or interval_hours <= 0
            or (src == dst).any()
            or (a[:, 1] <= 0).any()
            or e.min() < 0
            or e.max() >= n
            or not torch.isfinite(a).all()
            or e.unique(dim=1).size(1) != e.size(1)
        ):
            raise ValueError("Invalid lag, time interval or candidate edges")
        self.n, self.tau, self.hours = n, tau, tau * interval_hours
        for key, val in [
            ("edges", e),
            ("distance", a[:, 1]),
            ("bearing", a[:, 2]),
            ("mean", torch.as_tensor(mean[-2:], dtype=torch.float32)),
            ("std", torch.as_tensor(std[-2:], dtype=torch.float32)),
        ]:
            self.register_buffer(key, val, persistent=False)
        count = torch.bincount(dst, minlength=n)
        slots = torch.full((n, int(count.max()) + 1), e.size(1), dtype=torch.long)
        nodes = torch.zeros_like(slots)
        nodes[:, 0] = torch.arange(n)
        order = dst.argsort()
        col = torch.arange(dst.numel()) - (count.cumsum(0) - count)[dst[order]] + 1
        slots[dst[order], col] = order
        nodes[dst[order], col] = src[order]
        self.register_buffer("slots", slots, persistent=False)
        self.register_buffer("nodes", nodes, persistent=False)

    def reachable(self, wind):
        physical = wind * self.std + self.mean
        speed, wind_from = physical.index_select(-2, self.edges[0]).unbind(-1)
        wind_to = (wind_from + 180).remainder(360)
        along_kmh = speed.clamp_min(0) * torch.cos(torch.deg2rad(wind_to - self.bearing))
        return along_kmh * self.hours >= self.distance

    def forward(self, history, weather):
        if history.size(0) <= self.tau:
            raise ValueError("History must include T - tau")
        wind = torch.cat((history[-self.tau - 1 :, ..., -2:], weather[..., -2:]), 0)
        return self.reachable(wind[: weather.size(0) + 1])

    def neighbors(self, active):
        valid = torch.nn.functional.pad(active, (0, 1), value=False)[:, self.slots]
        valid[:, :, 0] = True
        return self.nodes, valid

    def operator(self, active):
        src, dst = self.edges
        mat = self.distance.new_zeros((*active.shape[:-1], self.n, self.n))
        mat[..., dst, src] = active.to(mat.dtype)
        mat.div_(mat.sum(-2, keepdim=True).clamp_min_(1)).neg_()
        return mat


class LocalMemoryModule(nn.Module):
    def __init__(self, d_model, tau):
        super().__init__()
        self.tau = tau
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )

    def forward(self, h_e, neighbors, valid):
        hist = h_e[:, -self.tau :].transpose(1, 2)
        q = self.q_proj(h_e[:, -1])[:, :, None, None, :]
        k = self.k_proj(hist)[:, neighbors]
        v = self.v_proj(hist)[:, neighbors]
        score = (q * k).sum(-1) / math.sqrt(h_e.size(-1))
        score = score.masked_fill(~valid[..., None], -torch.inf)
        weights = score.flatten(2).softmax(-1).view_as(score)
        return self.mlp((weights[..., None] * v).sum((2, 3)))


class CachedChebConv(ChebConv):
    def forward(self, x, operator):
        out = self.lins[0](x)
        if len(self.lins) > 1:
            prev, cur = x, operator @ x
            out = out + self.lins[1](cur)
            for linear in self.lins[2:]:
                prev, cur = cur, 2 * (operator @ cur) - prev
                out = out + linear(cur)
        return out if self.bias is None else out + self.bias
