"""Обучение MLP на CE; все настройки меняются ниже."""
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model_mlp.architecture import Baseline
from model_attn.train_val.data import batches, load


DATA = Path(__file__).resolve().parents[2] / 'model_attn/train_val/data'
OUT = Path(__file__).resolve().parent / 'outputs'
DEVICE = 'cuda'
DATA_DEVICE = DEVICE
INIT = None
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
SEED = 7


@torch.inference_mode()
def validate(model, data):
    """Считает val CE и долю попаданий выбора учителя в top-1 и top-5."""
    model.eval()
    loss = hits1 = hits5 = count = 0
    for features, winners in batches(data, BATCH_SIZE, DEVICE):
        scores = model(features['candidates']).masked_fill(~features['candidate_mask'], -torch.inf)
        loss += F.cross_entropy(scores, winners).item() * len(winners)
        hits1 += (scores.argmax(-1) == winners).sum().item()
        top5 = scores.topk(min(5, scores.shape[-1]), dim=-1).indices
        hits5 += (top5 == winners[:, None]).any(-1).sum().item()
        count += len(winners)
    return dict(loss=loss / count, recall1=hits1 / count, recall5=hits5 / count)


def main():
    """Обучает по эпохам, проверяет val и сохраняет best/last и лог."""
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train_data = load(DATA / 'train.pt', DATA_DEVICE)
    val_data = load(DATA / 'val.pt', DATA_DEVICE)

    model = Baseline().to(DEVICE)
    if INIT:
        model.load_state_dict(torch.load(INIT, map_location=DEVICE, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    OUT.mkdir(parents=True, exist_ok=True)
    settings = dict(data=str(DATA), device=DEVICE, data_device=DATA_DEVICE, init=str(INIT) if INIT else None,
                    epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE,
                    weight_decay=WEIGHT_DECAY, seed=SEED)
    (OUT / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')

    best_loss = float('inf')
    history = []
    with (OUT / 'train.log').open('w') as log:
        for epoch in range(1, EPOCHS + 1):
            started = perf_counter()

            model.train()
            total_loss = count = 0
            for features, winners in batches(train_data, BATCH_SIZE, DEVICE, shuffle=True):
                optimizer.zero_grad()
                scores = model(features['candidates']).masked_fill(~features['candidate_mask'], -torch.inf)
                loss = F.cross_entropy(scores, winners)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                total_loss += loss.item() * len(winners)
                count += len(winners)

            val = validate(model, val_data)
            torch.save(model.state_dict(), OUT / 'last.pt')
            if val['loss'] < best_loss:
                best_loss = val['loss']
                torch.save(model.state_dict(), OUT / 'best.pt')

            record = dict(epoch=epoch, train_loss=total_loss / count, val_loss=val['loss'],
                          recall1=val['recall1'], recall5=val['recall5'], seconds=perf_counter() - started)
            history.append(record)
            (OUT / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
            line = (f"ep={epoch}/{EPOCHS} loss={record['train_loss']:.4f}/{record['val_loss']:.4f} "
                    f"val_R1={val['recall1']:.3f} val_R5={val['recall5']:.3f} "
                    f"seconds={record['seconds']:.1f}")

            print(line, flush=True)
            log.write(line + '\n')
            log.flush()


if __name__ == '__main__':
    main()
