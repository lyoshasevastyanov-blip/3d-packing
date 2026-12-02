"""JSON-разметка укладки победителя ансамбля."""
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import run
from engine.native import State
from heuristics.random.architecture import RNG


ROOT = Path(__file__).resolve().parents[2] / 'dataset'
OUT = Path(__file__).resolve().parent / 'data'
SEED = 7
VAL_FRACTION = .2
HOLDOUT_FROM = '20260915'
LIMIT = 0
WORKERS = 16
FEATURE_KEYS = ('candidates', 'internal', 'internal_mask', 'current', 'lookahead', 'lookahead_mask')

ALGORITHM = dict(
    MAX_LEVELS=3,
    SEARCH='beam', CANDIDATES=10, DEPTH=1, BEAM_WIDTH=1,
    MAX_LENGTH=600, MAX_WIDTH=500, MAX_HEIGHT=600,
    IOU_THRESHOLD=.8, HEIGHT_INCREMENTS=(0, 200, 300, 350, 400, 450),
    MAKE_ADDITIVES=True,
)
ENSEMBLE = [
    dict(SCORER='custom', ROLLOUT_SCORER='custom'),
    dict(SCORER='dbl', ROLLOUT_SCORER='dbl'),
    dict(SCORER='corner', ROLLOUT_SCORER='corner'),
    dict(SCORER='lash', ROLLOUT_SCORER='lash'),
    dict(SCORER='macs', ROLLOUT_SCORER='custom'),
]


def ensemble_metric(result):
    """Выбирает победителя ансамбля по числу коробок, плотности и меньшей высоте."""
    return result['placed'], round(result['density'], 2), -result['top_mm']


def collect(path, algorithm=ALGORITHM, ensemble=ENSEMBLE):
    """Собирает варианты ансамбля и записывает метрики уровней и полные пулы победителя."""
    previous = {key: getattr(run, key) for key in algorithm if key != 'MAX_LEVELS'}
    previous.update(SCORER=run.SCORER, ROLLOUT_SCORER=run.ROLLOUT_SCORER)
    random_state = RNG.bit_generator.state

    best = None
    try:
        for member in ensemble:
            settings = {**algorithm, **member}
            for key, value in settings.items():
                if key != 'MAX_LEVELS':
                    setattr(run, key, value)
            RNG.bit_generator.state = np.random.default_rng(SEED).bit_generator.state

            queue, _, _ = run.load_sequence(path)
            result = run.pack(queue, max_levels=settings['MAX_LEVELS'], verbose=False)

            if best is None or ensemble_metric(result) > ensemble_metric(best):
                best, winner = result, settings

        for key, value in winner.items():
            if key != 'MAX_LEVELS':
                setattr(run, key, value)
        queue, _, _ = run.load_sequence(path)
        state = State(queue)
        for level in best['levels']:
            level['steps'] = []
            for _ in range(level['placed']):
                box = best['boxes'][state.index]
                candidates, features = state.candidates(level['ceiling'])
                selected = np.flatnonzero(np.isclose(candidates, box['box'], rtol=0, atol=1e-6).all(axis=1))[0]
                level['steps'].append(dict(
                    box_id=box['id'], candidates=candidates.tolist(), winner=int(selected),
                    features={key: features[key].tolist() for key in FEATURE_KEYS},
                ))
                state.place(box['box'])
            if level['cardboard']:
                state.add_cardboard(level['cardboard_height'])
        best.update(source=str(path.resolve()), teacher=winner)
        return best
    finally:
        for key, value in previous.items():
            setattr(run, key, value)
        RNG.bit_generator.state = random_state


def write_sample(job):
    """Размечает одну паллету в рабочем процессе и возвращает короткую строку лога."""
    split, index, path, output, algorithm, ensemble = job
    result = collect(path, algorithm, ensemble)
    destination = output / split / path.parent.name / (path.stem + '.json')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False) + '\n')
    teacher = result['teacher']
    return (f"{split} {index}: {path.name}, levels={len(result['levels'])}, "
            f"SCORER={teacher['SCORER']}, ROLLOUT_SCORER={teacher['ROLLOUT_SCORER']}, "
            f"CANDIDATES={teacher['CANDIDATES']}")


def main(output=OUT, algorithm=ALGORITHM, ensemble=ENSEMBLE, workers=WORKERS, limit=LIMIT, initializer=None):
    """Распределяет паллеты по процессам; каждый сам записывает свой JSON."""
    paths = sorted(path for path in ROOT.glob('chunk_*/*.csv')
                   if path.parent.name < 'chunk_' + HOLDOUT_FROM)
    random.Random(SEED).shuffle(paths)
    count = int(len(paths) * VAL_FRACTION)
    jobs = []
    for split, files in (('train', paths[count:]), ('val', paths[:count])):
        for index, path in enumerate(files[:limit] if limit else files, 1):
            jobs.append((split, index, path, output, algorithm, ensemble))

    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'), initializer=initializer) as pool:
        futures = [pool.submit(write_sample, job) for job in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == '__main__':
    main()
