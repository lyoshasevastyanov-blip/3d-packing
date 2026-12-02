import torch


CONTEXT_KEYS = ('internal', 'internal_mask', 'current', 'lookahead', 'lookahead_mask')


def load(path, device):
    """Один раз загружает готовые тензоры на CPU или GPU."""
    return torch.load(path, map_location=device, weights_only=True)


def batches(data, batch_size, device, shuffle=False):
    """Собирает батчи из общего массива кандидатов и дополняет пулы нулями."""
    count = len(data['winners'])
    storage = data['offsets'].device
    order = torch.randperm(count, device=storage) if shuffle else torch.arange(count, device=storage)
    for indices in order.split(batch_size):
        starts = data['offsets'][indices]
        lengths = data['offsets'][indices + 1] - starts
        columns = torch.arange(int(lengths.max()), device=storage)
        mask = columns[None, :] < lengths[:, None]
        positions = (starts[:, None] + columns[None, :]).clamp_max(len(data['candidates']) - 1)
        candidates = data['candidates'][positions].masked_fill(~mask[:, :, None], 0)
        features = {key: data[key][indices] for key in CONTEXT_KEYS}
        features.update(candidates=candidates, candidate_mask=mask)
        yield {key: value.to(device) for key, value in features.items()}, data['winners'][indices].to(device)
