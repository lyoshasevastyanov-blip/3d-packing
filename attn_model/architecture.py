import math
import torch
from torch import nn


def embed(size):
    return nn.Sequential(nn.Linear(size, 256), nn.ReLU(), nn.Linear(256, 128))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = nn.LayerNorm(128)
        self.n2 = nn.LayerNorm(128)
        self.att = nn.MultiheadAttention(128, 4, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128))

    def forward(self, h, pad):
        x = self.n1(h)
        attention, _ = self.att(x, x, x, key_padding_mask=pad, need_weights=False)
        h = h + attention
        return h + self.ff(self.n2(h))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.internal, self.candidate, self.box = embed(9), embed(19), embed(7)
        self.layers = nn.ModuleList([Layer() for _ in range(3)])
        self.norm = nn.LayerNorm(128)
        self.query, self.key = nn.Linear(128, 128), nn.Linear(128, 128)

    def forward(self, b):
        ni, nc = b['internal'].shape[1], b['candidates'].shape[1]
        h = torch.cat([self.internal(b['internal']), self.candidate(b['candidates']),
                       self.box(b['current']).unsqueeze(1), self.box(b['lookahead'])], 1)
        box_mask = torch.cat([torch.ones_like(b['lookahead_mask'][:, :1]), b['lookahead_mask']], 1)
        mask = torch.cat([b['internal_mask'], b['candidate_mask'], box_mask], 1)

        for layer in self.layers:
            h = layer(h, ~mask)
        h = self.norm(h)

        context = h[:, ni + nc:]
        context = (context * box_mask.unsqueeze(-1)).sum(1) / box_mask.sum(1, keepdim=True)
        query, keys = self.query(context), self.key(h[:, ni:ni + nc])
        logits = 10 * torch.tanh((keys @ query.unsqueeze(-1)).squeeze(-1) / math.sqrt(128))
        return logits.masked_fill(~b['candidate_mask'], float('-inf'))
