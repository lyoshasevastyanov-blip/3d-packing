"""PCT actor–critic: геометрические узлы, residual graph attention и pointer-выбор листа."""
import math

import torch
from torch import nn


EMBEDDING = 64
LAYERS = 1
HIDDEN = 128
TANH_CLIP = 10


def embed(size):
    """Кодирует тип узла двумя ортогонально инициализированными Linear, как в PCT."""
    layers = nn.Sequential(nn.Linear(size, 32), nn.LeakyReLU(), nn.Linear(32, EMBEDDING))
    for layer in (layers[0], layers[2]):
        nn.init.orthogonal_(layer.weight, nn.init.calculate_gain('leaky_relu'))
        nn.init.zeros_(layer.bias)
    return layers


class Layer(nn.Module):
    def __init__(self):
        """Создаёт одноголовый attention и residual FF без LayerNorm и dropout."""
        super().__init__()
        self.attention = nn.MultiheadAttention(EMBEDDING, 1, dropout=0, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(EMBEDDING, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, EMBEDDING))

    def forward(self, nodes, mask):
        """Обновляет узлы, исключая дополненные позиции из ключей attention."""
        attention, _ = self.attention(nodes, nodes, nodes, key_padding_mask=~mask, need_weights=False)
        nodes = nodes + attention
        return nodes + self.ff(nodes)


class PCT(nn.Module):
    def __init__(self):
        """Создаёт сеть с размерами входов 6/8/6 и настройками исходного PCT."""
        super().__init__()
        self.internal = embed(6)
        self.leaf = embed(8)
        self.current = embed(6)
        self.layers = nn.ModuleList([Layer() for _ in range(LAYERS)])
        self.context = nn.Linear(EMBEDDING, EMBEDDING, bias=False)
        self.node_keys = nn.Linear(EMBEDDING, EMBEDDING, bias=False)
        self.critic = nn.Linear(EMBEDDING, 1)
        nn.init.orthogonal_(self.critic.weight, math.sqrt(2))
        nn.init.zeros_(self.critic.bias)

    def forward(self, batch):
        """Возвращает скоры листьев и value; декодер использует прямую совместимость query/key."""
        ni, nc = batch['internal'].shape[1], batch['leaves'].shape[1]
        current_mask = torch.ones_like(batch['leaf_mask'][:, :1])
        mask = torch.cat([batch['internal_mask'], batch['leaf_mask'], current_mask], 1)
        nodes = torch.cat([self.internal(batch['internal']), self.leaf(batch['leaves']),
                           self.current(batch['current']).unsqueeze(1)], 1)
        for layer in self.layers:
            nodes = layer(nodes, mask)
        pooled = (nodes * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        context = self.context(pooled)
        keys = self.node_keys(nodes[:, ni:ni + nc])
        scores = (keys * context.unsqueeze(1)).sum(-1) / math.sqrt(EMBEDDING)
        logits = TANH_CLIP * torch.tanh(scores)
        return logits.masked_fill(~batch['leaf_mask'], -torch.inf), self.critic(context).squeeze(-1)
