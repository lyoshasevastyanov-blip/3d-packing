"""Packing Transformer: две ориентации коробки, подпространства и actor–critic PPO."""
import torch
from torch import nn


EMBEDDING = 128
LAYERS = 3
HEADS = 1
HIDDEN = 256
DROPOUT = 0.


def mlp(*sizes):
    """Создаёт ортогонально инициализированные Linear с LeakyReLU между слоями."""
    layers = []
    for index, (source, target) in enumerate(zip(sizes, sizes[1:])):
        linear = nn.Linear(source, target)
        nn.init.orthogonal_(linear.weight, nn.init.calculate_gain('leaky_relu'))
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if index < len(sizes) - 2:
            layers.append(nn.LeakyReLU())
    return nn.Sequential(*layers)


class AttentionBlock(nn.Module):
    def __init__(self):
        """Создаёт полный attention → residual/norm → FF → residual/norm блок GOPT."""
        super().__init__()
        self.attention = nn.MultiheadAttention(EMBEDDING, HEADS, dropout=DROPOUT, batch_first=True)
        self.norm1 = nn.LayerNorm(EMBEDDING)
        self.norm2 = nn.LayerNorm(EMBEDDING)
        self.ff = nn.Sequential(nn.Linear(EMBEDDING, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, EMBEDDING))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, query, context, mask=None):
        """Применяет self- или cross-attention, исключая дополненные ключи."""
        padding = None if mask is None else ~mask
        attention, _ = self.attention(query, context, context, key_padding_mask=padding, need_weights=False)
        nodes = self.dropout(self.norm1(query + attention))
        return self.dropout(self.norm2(nodes + self.ff(nodes)))


class Block(nn.Module):
    def __init__(self):
        """Создаёт два self-attention и два cross-attention блока, как в оригинале."""
        super().__init__()
        self.item_self = AttentionBlock()
        self.space_self = AttentionBlock()
        self.item_cross = AttentionBlock()
        self.space_cross = AttentionBlock()

    def forward(self, items, spaces, mask):
        """Сначала обновляет каждый поток, затем одновременно обменивается их контекстом."""
        items = self.item_self(items, items)
        spaces = self.space_self(spaces, spaces, mask)
        return self.item_cross(items, spaces, mask), self.space_cross(spaces, items)


class GOPT(nn.Module):
    def __init__(self):
        """Создаёт геометрические входы 3/6, общий encoder и отдельные actor/critic головы."""
        super().__init__()
        self.item = mlp(3, 32, EMBEDDING)
        self.space = mlp(6, 32, EMBEDDING)
        self.layers = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.actor_item = nn.Sequential(mlp(EMBEDDING, EMBEDDING), nn.LeakyReLU())
        self.actor_space = nn.Sequential(mlp(EMBEDDING, EMBEDDING), nn.LeakyReLU())
        self.critic_item = nn.Sequential(mlp(EMBEDDING, EMBEDDING), nn.LeakyReLU())
        self.critic_space = nn.Sequential(mlp(EMBEDDING, EMBEDDING), nn.LeakyReLU())
        self.critic = mlp(2 * EMBEDDING, EMBEDDING, EMBEDDING, 1)

    def forward(self, batch):
        """Возвращает скоры действий движка и value с суммированием контекста, как в GOPT."""
        items, spaces = self.item(batch['items']), self.space(batch['spaces'])
        for layer in self.layers:
            items, spaces = layer(items, spaces, batch['space_mask'])

        compatibility = self.actor_item(items) @ self.actor_space(spaces).transpose(1, 2)
        selected = compatibility.gather(2, batch['space_index'][:, None, :].expand(-1, 2, -1))
        logits = selected.gather(1, batch['rotations'][:, None, :]).squeeze(1)
        logits = logits.masked_fill(~batch['candidate_mask'], -torch.inf)

        item_context = self.critic_item(items).sum(1)
        space_context = (self.critic_space(spaces) * batch['usable_mask'][:, :, None]).sum(1)
        context = torch.cat([item_context, space_context], -1)
        return logits, self.critic(context).squeeze(-1)
