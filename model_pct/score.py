from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from engine.native import HEIGHT, LENGTH, WIDTH
from .architecture import PCT


INTERNAL_NODES = 80
LEAF_NODES = 50
SCALE = max(LENGTH, WIDTH, HEIGHT)


def prepare(features):
    """Переводит геометрию движка в исходные PCT-признаки 6/8/6 без эвристических добавок."""
    context = features['context']
    state, candidates = context['state'], context['candidates']
    bodies = state.bodies()
    internal = np.zeros((max(INTERNAL_NODES, len(bodies)), 6), np.float32)
    internal[:len(bodies), :3] = bodies[:, :3]
    internal[:len(bodies), 3:] = bodies[:, :3] + bodies[:, 3:]
    internal_mask = np.arange(len(internal)) < max(1, len(bodies))
    leaves = np.zeros((max(LEAF_NODES, len(candidates)), 8), np.float32)
    leaves[:len(candidates), :3] = candidates[:, :3]
    leaves[:len(candidates), 3:5] = candidates[:, :2] + candidates[:, 3:5]
    leaves[:len(candidates), 5] = context['ceiling']
    current = np.array([1, 0, 0, *sorted(state.queue[state.index, :3])], np.float32)
    return dict(internal=internal / SCALE, internal_mask=internal_mask,
                leaves=leaves / SCALE, leaf_mask=np.arange(len(leaves)) < len(candidates),
                current=current / SCALE)


def collate(samples, device='cpu'):
    """Дополняет переменное число узлов до максимума батча и переносит тензоры на устройство."""
    ni = max(len(sample['internal']) for sample in samples)
    nc = max(len(sample['leaves']) for sample in samples)
    arrays = dict(internal=np.zeros((len(samples), ni, 6), np.float32),
                  internal_mask=np.zeros((len(samples), ni), bool),
                  leaves=np.zeros((len(samples), nc, 8), np.float32),
                  leaf_mask=np.zeros((len(samples), nc), bool),
                  current=np.stack([sample['current'] for sample in samples]))
    for index, sample in enumerate(samples):
        for key in ('internal', 'internal_mask', 'leaves', 'leaf_mask'):
            arrays[key][index, :len(sample[key])] = sample[key]
    return {key: torch.from_numpy(value).to(device) for key, value in arrays.items()}


@lru_cache(maxsize=1)
def model():
    """Загружает обученные веса PCT на CPU."""
    path = Path(__file__).with_name('weights.pt')
    if not path.is_file():
        raise FileNotFoundError('У PCT пока нет weights.pt: сначала нужно обучение.')
    torch.set_num_threads(1)
    net = PCT()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net.eval()


@torch.inference_mode()
def score(features):
    """Возвращает один скор на каждого кандидата в исходном порядке движка."""
    count = len(features['context']['candidates'])
    if not count:
        return np.empty(0)
    logits, _ = model()(collate([prepare(features)]))
    return logits[0, :count].numpy()
