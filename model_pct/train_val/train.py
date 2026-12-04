"""On-policy A2C: пять шагов, bootstrap critic и исходная объёмная награда PCT."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine.parallel import Environments
from model_pct.architecture import PCT
from model_pct.score import collate
from model_pct.train_val.dataset import Episode, split


DATA = Path(__file__).resolve().parents[2] / 'dataset'
OUT = Path(__file__).resolve().parent / 'outputs'
DEVICE = 'cuda'
INIT = None
UPDATES = 90_000
ENVIRONMENTS = 64
WORKERS = 16
ROLLOUT_STEPS = 5
LEARNING_RATE = 1e-6
GAMMA = 1.
ACTOR_WEIGHT = 1.
VALUE_WEIGHT = 1.
MAX_GRAD_NORM = .5
SEED = 4
VAL_EVERY = 200
VAL_PALLETS = 100


def returns(rewards, dones, bootstrap):
    """Считает n-step returns с нулевым продолжением на границе эпизода."""
    value = bootstrap
    result = []
    for reward, done in zip(reversed(rewards), reversed(dones)):
        value = reward + GAMMA * value * (~done)
        result.append(value)
    return torch.stack(result[::-1]).flatten()


@torch.inference_mode()
def validate(model, paths):
    """Жадно проигрывает фиксированные val CSV без обучения и доигровок."""
    model.eval()
    results = []
    for path in paths:
        episode = Episode(path)
        while not episode.done:
            logits, _ = model(collate([episode.features], DEVICE))
            episode.step(logits[0].argmax().item())
        results.append(episode.metrics())
    return {key: float(np.mean([result[key] for result in results])) for key in results[0]}


def main():
    """Собирает свежие траектории нескольких сред и сохраняет best/last по val reward."""
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    train_files, val_files = split(DATA)
    val_files = val_files[:VAL_PALLETS]

    model = PCT().to(DEVICE)
    if INIT:
        model.load_state_dict(torch.load(INIT, map_location=DEVICE, weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    OUT.mkdir(parents=True, exist_ok=True)
    settings = dict(data=str(DATA), device=DEVICE, init=str(INIT) if INIT else None,
                    updates=UPDATES, environments=ENVIRONMENTS, workers=WORKERS, rollout_steps=ROLLOUT_STEPS,
                    lr=LEARNING_RATE, gamma=GAMMA, actor_weight=ACTOR_WEIGHT, value_weight=VALUE_WEIGHT,
                    max_grad_norm=MAX_GRAD_NORM, seed=SEED, val_every=VAL_EVERY, val_pallets=len(val_files))
    (OUT / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')

    best_reward = -float('inf')
    with (
        Environments(Episode.__module__, train_files, ENVIRONMENTS, WORKERS, SEED) as environments,
        (OUT / 'train.log').open('w') as log,
        (OUT / 'history.jsonl').open('w') as history,
    ):
        for update in range(1, UPDATES + 1):
            started = perf_counter()

            samples, actions, rewards, dones = [], [], [], []
            model.eval()
            for _ in range(ROLLOUT_STEPS):
                observations = environments.features
                with torch.no_grad():
                    logits, _ = model(collate(observations, DEVICE))
                    chosen = Categorical(logits=logits).sample()
                samples.extend(observations)
                actions.append(chosen)

                step_rewards, step_dones = environments.step(chosen.cpu().tolist())
                rewards.append(torch.tensor(step_rewards, dtype=torch.float32, device=DEVICE))
                dones.append(torch.tensor(step_dones, device=DEVICE))

            with torch.no_grad():
                _, bootstrap = model(collate(environments.features, DEVICE))
            targets = returns(rewards, dones, bootstrap)

            model.train()
            logits, values = model(collate(samples, DEVICE))
            policy = Categorical(logits=logits)
            advantage = targets - values
            actor = -(policy.log_prob(torch.cat(actions)) * advantage.detach()).mean()
            critic = F.mse_loss(values, targets)
            loss = ACTOR_WEIGHT * actor + VALUE_WEIGHT * critic

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            metrics = dict(loss=loss.item(), actor=actor.item(), critic=critic.item())
            record = dict(update=update, **metrics)
            line = f"update={update} loss={metrics['loss']:.5f}"

            if update % VAL_EVERY == 0 or update == UPDATES:
                validation = validate(model, val_files)
                record['val'] = validation
                weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                torch.save(weights, OUT / 'last.pt')
                if validation['reward'] > best_reward:
                    best_reward = validation['reward']
                    torch.save(weights, OUT / 'best.pt')
                line += f" val_reward={validation['reward']:.4f} val_fill={validation['fill']:.4f}"

            record['seconds'] = perf_counter() - started
            history.write(json.dumps(record) + '\n')
            history.flush()

            if update % 10 == 0 or 'val' in record:
                line += f" seconds={record['seconds']:.2f}"
                print(line, flush=True)
                log.write(line + '\n')
                log.flush()


if __name__ == '__main__':
    main()
