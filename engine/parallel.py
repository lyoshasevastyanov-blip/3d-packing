"""Постоянные CPU-процессы для RL; сеть и CUDA остаются в основном процессе."""
from importlib import import_module
from multiprocessing import get_context
import os
import random


def worker(connection, module, paths, indices, seed):
    """Хранит свою группу состояний и выполняет поступающие действия."""
    import torch
    torch.set_num_threads(1)
    Episode = import_module(module).Episode
    generators = [random.Random(seed + index) for index in indices]

    def new_episode(rng):
        """Выбирает train-паллету с допустимой первой постановкой."""
        for path in rng.sample(paths, len(paths)):
            episode = Episode(path)
            if not episode.done:
                return episode
        raise ValueError('В train нет паллет с допустимой первой коробкой.')

    try:
        episodes = [new_episode(rng) for rng in generators]
        connection.send(([episode.features for episode in episodes], [0.] * len(episodes), [False] * len(episodes)))

        while True:
            actions = connection.recv()
            if actions is None:
                break
            rewards, dones = [], []
            for index, (episode, action) in enumerate(zip(episodes, actions)):
                rewards.append(episode.step(action))
                dones.append(episode.done)
                if episode.done:
                    episodes[index] = new_episode(generators[index])
            connection.send(([episode.features for episode in episodes], rewards, dones))
    except Exception as error:
        connection.send(error)
    finally:
        connection.close()


class Environments:
    def __init__(self, module, paths, count, workers, seed):
        """Распределяет train-среды по постоянным spawn-процессам."""
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        context = get_context('spawn')
        self.connections, self.processes, self.sizes = [], [], []
        workers = min(workers, count)
        for index in range(workers):
            indices = list(range(index * count // workers, (index + 1) * count // workers))
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(child, module, paths, indices, seed))
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)
            self.sizes.append(len(indices))
        try:
            self.receive()
        except Exception:
            self.close()
            raise

    def receive(self):
        """Собирает ответы в исходном порядке сред, включая маски завершения до reset."""
        self.features = []
        rewards, dones = [], []
        for connection in self.connections:
            result = connection.recv()
            if isinstance(result, Exception):
                raise result
            observations, reward, done = result
            self.features.extend(observations)
            rewards.extend(reward)
            dones.extend(done)
        return rewards, dones

    def step(self, actions):
        """Отправляет действия всем процессам до ожидания ответов."""
        offset = 0
        for connection, size in zip(self.connections, self.sizes):
            connection.send(actions[offset:offset + size])
            offset += size
        return self.receive()

    def close(self):
        """Закрывает каналы и завершает рабочие процессы, включая случай ошибки обучения."""
        for connection in self.connections:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
            connection.close()
        for process in self.processes:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join()

    def __enter__(self):
        """Возвращает группу сред для блока with."""
        return self

    def __exit__(self, *args):
        """Освобождает процессы при выходе из блока with."""
        self.close()
