from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from engine.native import HEIGHT, LENGTH, WIDTH
from .architecture import GOPT


SPACE_NODES = 80
SCALE = max(LENGTH, WIDTH, HEIGHT)


def prepare(features):
    """Связывает постановки движка с геометрическими подпространствами GOPT, без 19 признаков."""
    context = features['context']
    state, candidates, ceiling = context['state'], context['candidates'], context['ceiling']
    size = state.queue[state.index, :3]
    items = np.array([size, size[[1, 0, 2]]], np.float32)
    spaces = state.ems()
    spaces = spaces[spaces[:, 2] < ceiling].copy()
    spaces[:, 5] = np.minimum(spaces[:, 5], ceiling)

    placements = []
    areas = (spaces[:, 3] - spaces[:, 0]) * (spaces[:, 4] - spaces[:, 1])
    for box in candidates:
        overflow = (np.maximum(spaces[:, :3] - box[:3], 0).sum(1)
                    + np.maximum(box[:3] + box[3:] - spaces[:, 3:], 0).sum(1))
        owner = spaces[np.lexsort((areas, overflow))[0]]
        end = np.maximum(owner[3:5], box[:2] + box[3:5])
        placements.append([*box[:3], *end, ceiling])
    placements = np.asarray(placements).reshape(-1, 6)
    spaces, inverse = np.unique(np.vstack([spaces, placements]), axis=0, return_inverse=True)
    space_index = inverse[-len(candidates):]
    usable = np.zeros(len(spaces), bool)
    usable[space_index] = True
    rotations = (~np.isclose(candidates[:, 3], size[0], rtol=0, atol=1e-7)).astype(np.int64)
    return dict(items=items / SCALE, spaces=spaces.astype(np.float32) / SCALE,
                usable_mask=usable, space_index=space_index, rotations=rotations)


def collate(samples, device='cpu'):
    """Дополняет подпространства и действия до общих размеров, сохраняя все реальные кандидаты."""
    ns = max(SPACE_NODES, max(len(sample['spaces']) for sample in samples))
    nc = max(len(sample['rotations']) for sample in samples)
    arrays = dict(items=np.stack([sample['items'] for sample in samples]),
                  spaces=np.zeros((len(samples), ns, 6), np.float32),
                  space_mask=np.zeros((len(samples), ns), bool),
                  usable_mask=np.zeros((len(samples), ns), bool),
                  space_index=np.zeros((len(samples), nc), np.int64),
                  rotations=np.zeros((len(samples), nc), np.int64),
                  candidate_mask=np.zeros((len(samples), nc), bool))
    for index, sample in enumerate(samples):
        arrays['space_mask'][index, :len(sample['spaces'])] = True
        arrays['candidate_mask'][index, :len(sample['rotations'])] = True
        for key in ('spaces', 'usable_mask', 'space_index', 'rotations'):
            arrays[key][index, :len(sample[key])] = sample[key]
    return {key: torch.from_numpy(value).to(device) for key, value in arrays.items()}


@lru_cache(maxsize=1)
def model():
    """Загружает обученные веса GOPT на CPU."""
    path = Path(__file__).with_name('weights.pt')
    torch.set_num_threads(1)
    net = GOPT()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net.eval()


@torch.inference_mode()
def score(features):
    """Возвращает один скор на постановку в исходном порядке генератора движка."""
    if not len(features['context']['candidates']):
        return np.empty(0)
    logits, _ = model()(collate([prepare(features)]))
    return logits[0].numpy()
