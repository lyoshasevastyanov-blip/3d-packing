import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model_attn.train_val.data import CONTEXT_KEYS


DATA = Path(__file__).resolve().parent / 'data'


def prepare(files):
    """Переводит JSON в общие массивы кандидатов, контекста и целевых индексов."""
    candidates, lengths, winners = [], [], []
    context = {key: [] for key in CONTEXT_KEYS}
    for path in files:
        data = json.loads(path.read_text())
        steps = [step for level in data['levels'] for step in level['steps']]
        if not steps:
            continue
        values = [np.asarray(step['features']['candidates'], dtype=np.float32) for step in steps]
        candidates.append(torch.from_numpy(np.concatenate(values)))
        lengths.extend(len(value) for value in values)
        winners.extend(step['winner'] for step in steps)
        for key in CONTEXT_KEYS:
            dtype = np.bool_ if key.endswith('mask') else np.float32
            context[key].append(torch.from_numpy(np.asarray([step['features'][key] for step in steps], dtype=dtype)))

    offsets = torch.cat([torch.zeros(1, dtype=torch.long), torch.tensor(lengths).cumsum(0)])
    return dict(candidates=torch.cat(candidates), offsets=offsets,
                winners=torch.tensor(winners, dtype=torch.long),
                **{key: torch.cat(values) for key, values in context.items()})


def main():
    """Сохраняет один общий тензорный датасет для MLP и attention на каждый split."""
    torch.set_num_threads(1)
    for split in ('train', 'val'):
        started = perf_counter()
        data = prepare(sorted((DATA / split).rglob('*.json')))
        path = DATA / f'{split}.pt'
        torch.save(data, path)
        print(f'{split}: steps={len(data["winners"])}, GB={path.stat().st_size / 1e9:.2f}, '
              f'seconds={perf_counter() - started:.1f}', flush=True)


if __name__ == '__main__':
    main()
