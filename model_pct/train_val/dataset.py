"""CSV задают очереди коробок; on-policy траектории собираются заново во время A2C."""
import random
from pathlib import Path

import numpy as np

from engine.native import HEIGHT, LENGTH, WIDTH, State
from run import load_sequence
from ..score import prepare


ROOT = Path(__file__).resolve().parents[2] / 'dataset'
SEED = 7
VAL_FRACTION = .2
HOLDOUT_FROM = '20260915'
CEILING = HEIGHT
REWARD_SCALE = 10


def split(root=ROOT):
    """Разделяет целые паллеты train/val, исключая отложенные даты."""
    files = sorted(path for path in Path(root).glob('chunk_*/*.csv')
                   if path.parent.name < 'chunk_' + HOLDOUT_FROM)
    random.Random(SEED).shuffle(files)
    count = int(len(files) * VAL_FRACTION)
    return files[count:], files[:count]


class Episode:
    def __init__(self, path):
        """Создаёт эпизод одной паллеты с фильтром больших коробок из run.py."""
        queue, _, _ = load_sequence(Path(path))
        self.state = State(queue)
        self.reward = 0.
        self.observe()

    def observe(self):
        """Формирует полный пул; конец очереди или отсутствие постановок завершают эпизод."""
        self.done = self.state.index == len(self.state.queue)
        if not self.done:
            self.candidates, features = self.state.candidates(CEILING)
            self.done = not len(self.candidates)
            if not self.done:
                features['context'] = dict(state=self.state, candidates=self.candidates, ceiling=CEILING)
                self.features = prepare(features)

    def step(self, action):
        """Ставит коробку и начисляет исходный reward: 10 × объём коробки / объём контейнера."""
        volume = self.state.queue[self.state.index, :3].prod()
        self.state.place(self.candidates[action])
        reward = REWARD_SCALE * volume / (LENGTH * WIDTH * CEILING)
        self.reward += reward
        self.observe()
        return reward

    def metrics(self):
        """Возвращает награду, заполнение фиксированного контейнера и фактическую плотность."""
        measured = self.state.measure(np.zeros(13))
        return dict(reward=self.reward, fill=self.reward / REWARD_SCALE, placed=self.state.index,
                    density=measured['density'], top=measured['top'])
