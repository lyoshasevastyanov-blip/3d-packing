"""PPO GOPT на CSV: свежие траектории, GAE и обновления по мини-батчам."""
import json
import random
import sys
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine.parallel import Environments
from model_gopt.architecture import GOPT
from model_gopt.score import collate
from model_gopt.train_val.dataset import Episode, split


DATA = Path(__file__).resolve().parents[2] / 'dataset'
OUT = Path(__file__).resolve().parent / 'outputs'
DEVICE = 'cuda'
INIT = None
EPOCHS = 1000
STEPS_PER_EPOCH = 40000
ENVIRONMENTS = 128
WORKERS = 16
ROLLOUT_STEPS = 5
BATCH_SIZE = 128
PPO_EPOCHS = 1
LEARNING_RATE = 7e-5
ADAM_EPS = 1e-5
LR_DECAY = True
GAMMA = 1.
GAE_LAMBDA = .96
CLIP = .3
VALUE_WEIGHT = .5
ENTROPY_WEIGHT = .001
SEED = 5
VAL_PALLETS = 10


def gae(rewards, dones, values, bootstrap):
    """Считает GAE и returns, не перенося награды через границы эпизодов."""
    advantage = torch.zeros_like(bootstrap)
    next_value = bootstrap
    advantages = []
    for reward, done, value in zip(reversed(rewards), reversed(dones), reversed(values)):
        continuation = ~done
        delta = reward + GAMMA * next_value * continuation - value
        advantage = delta + GAMMA * GAE_LAMBDA * continuation * advantage
        advantages.append(advantage)
        next_value = value
    advantages = torch.stack(advantages[::-1])
    targets = advantages + torch.stack(values)
    return advantages.flatten(), targets.flatten()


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
    """Собирает траектории PPO, обучает сеть и сохраняет best/last по val reward."""
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    train_files, val_files = split(DATA)
    val_files = val_files[:VAL_PALLETS]
    steps_per_collect = ENVIRONMENTS * ROLLOUT_STEPS
    updates_per_epoch = ceil(STEPS_PER_EPOCH / steps_per_collect)
    updates = EPOCHS * updates_per_epoch

    model = GOPT().to(DEVICE)
    if INIT:
        model.load_state_dict(torch.load(INIT, map_location=DEVICE, weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=ADAM_EPS)

    OUT.mkdir(parents=True, exist_ok=True)
    settings = dict(data=str(DATA), device=DEVICE, init=str(INIT) if INIT else None,
                    epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH, environments=ENVIRONMENTS, workers=WORKERS,
                    rollout_steps=ROLLOUT_STEPS, batch_size=BATCH_SIZE, ppo_epochs=PPO_EPOCHS,
                    lr=LEARNING_RATE, adam_eps=ADAM_EPS, lr_decay=LR_DECAY,
                    gamma=GAMMA, gae_lambda=GAE_LAMBDA, clip=CLIP,
                    value_weight=VALUE_WEIGHT, entropy_weight=ENTROPY_WEIGHT,
                    seed=SEED, val_pallets=len(val_files))
    (OUT / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')

    best_reward = -float('inf')
    with (
        Environments(Episode.__module__, train_files, ENVIRONMENTS, WORKERS, SEED) as environments,
        (OUT / 'train.log').open('w') as log,
        (OUT / 'history.jsonl').open('w') as history,
    ):
        for update in range(1, updates + 1):
            started = perf_counter()
            epoch = (update - 1) // updates_per_epoch + 1

            samples, actions, old_log_prob = [], [], []
            rewards, dones, values = [], [], []
            model.eval()
            for _ in range(ROLLOUT_STEPS):
                observations = environments.features
                with torch.no_grad():
                    logits, value = model(collate(observations, DEVICE))
                    policy = Categorical(logits=logits)
                    chosen = policy.sample()
                samples.extend(observations)
                actions.append(chosen)
                old_log_prob.append(policy.log_prob(chosen))
                values.append(value)

                step_rewards, step_dones = environments.step(chosen.cpu().tolist())
                rewards.append(torch.tensor(step_rewards, dtype=torch.float32, device=DEVICE))
                dones.append(torch.tensor(step_dones, device=DEVICE))

            with torch.no_grad():
                _, bootstrap = model(collate(environments.features, DEVICE))
            advantages, targets = gae(rewards, dones, values, bootstrap)
            actions, old_log_prob = torch.cat(actions), torch.cat(old_log_prob)
            learning_rate = LEARNING_RATE * (1 - (update - 1) / updates) if LR_DECAY else LEARNING_RATE
            optimizer.param_groups[0]['lr'] = learning_rate

            model.train()
            totals = dict(loss=0., actor=0., critic=0., entropy=0.)
            for _ in range(PPO_EPOCHS):
                order = rng.sample(range(len(samples)), len(samples))
                for start in range(0, len(order), BATCH_SIZE):
                    indices = order[start:start + BATCH_SIZE]
                    features = collate([samples[index] for index in indices], DEVICE)
                    logits, value = model(features)
                    policy = Categorical(logits=logits)
                    ratio = (policy.log_prob(actions[indices]) - old_log_prob[indices]).exp()
                    advantage = advantages[indices]
                    actor = -torch.minimum(ratio * advantage,
                                           ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()
                    critic = F.mse_loss(value, targets[indices])
                    entropy = policy.entropy().mean()
                    loss = actor + VALUE_WEIGHT * critic - ENTROPY_WEIGHT * entropy

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    for key, metric in dict(loss=loss, actor=actor, critic=critic, entropy=entropy).items():
                        totals[key] += metric.item() * len(indices)

            count = len(samples) * PPO_EPOCHS
            record = dict(epoch=epoch, update=update, lr=learning_rate,
                          **{key: value / count for key, value in totals.items()})
            line = f"ep={epoch}/{EPOCHS} update={update} loss={record['loss']:.5f}"

            if update % updates_per_epoch == 0:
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
