import argparse
import csv
import json
from importlib import import_module
from pathlib import Path
from time import perf_counter

import numpy as np

from cardboard.place import choose_height
from engine.native import HEIGHT, State


SCORER = 'random'
ROLLOUT_SCORER = 'random'
SEARCH = 'beam'
CANDIDATES = 1
DEPTH = 1
BEAM_WIDTH = 1

MAX_LENGTH, MAX_WIDTH, MAX_HEIGHT = 600, 500, 600
IOU_THRESHOLD = .8
# HEIGHT_INCREMENTS = (0, 200, 300, 350, 400, 450)
# MAKE_ADDITIVES = True
HEIGHT_INCREMENTS = (2000,)
MAKE_ADDITIVES = False


def load_sequence(path):
    """Читает CSV, отфильтровывает большие коробки и возвращает очередь, описания и исходное число строк."""
    with path.open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    queue = []
    descriptions = {}
    for index, row in enumerate(rows, 1):
        length, height, width, mass = [float(row[key]) for key in ('length', 'height', 'width', 'mass')]
        if height > MAX_HEIGHT or max(length, width) > MAX_LENGTH or min(length, width) > MAX_WIDTH:
            continue
        queue.append([length, width, height, mass, index])
        descriptions[index] = row['description']
    return queue, descriptions, len(rows)


def load_scorer(name):
    """Возвращает функцию расчёта скоров выбранной модели или эвристики."""
    folder = {'attn': 'model_attn', 'mlp': 'model_mlp',
              'pct': 'model_pct', 'gopt': 'model_gopt',
              'custom': 'heuristics.custom', 
              'dbl': 'heuristics.dbl',
              'corner': 'heuristics.corner',
              'random': 'heuristics.random',
              'lash': 'heuristics.lash',
              'macs': 'heuristics.macs'}[name]
    return import_module(f'{folder}.score').score


def level_metric(level):
    """Сравнивает доигровки по плотности, периметру, углам и максимальному EMS."""
    return (round(level['density'], 1), round(level['perimeter_density'], 1),
            round(level['corner_density'], 1), round(level['max_ems_volume'] / 1e6))


def height_metric(level):
    """Сравнивает потолки по плотности, возможности картона, периметру и максимальному EMS."""
    return (round(level['density'], 1), level['can_place_cardboard'], round(level['perimeter_density'], 1),
            round(level['max_ems_volume'] / 1e6))


def iou(a, b):
    """Вычисляет отношение объёма пересечения двух постановок к объёму их объединения."""
    intersection = np.maximum(0, np.minimum(a[:3] + a[3:], b[:3] + b[3:]) - np.maximum(a[:3], b[:3])).prod()
    return intersection / (a[3:].prod() + b[3:].prod() - intersection)


def rank_candidates(state, ceiling, scorer, limit):
    """Формирует кандидатов, сортирует по скору и оставляет до limit постановок после IoU-дедупа."""
    if state.index == len(state.queue):
        return []
    candidates, features = state.candidates(ceiling)
    if not len(candidates):
        return []
    features['context'] = dict(state=state, candidates=candidates, ceiling=ceiling)
    scores = scorer(features)
    selected = []
    for index in np.argsort(-scores, kind='stable'):
        candidate = candidates[index]
        if all(iou(candidate, other) <= IOU_THRESHOLD for other in selected):
            selected.append(candidate)
        if len(selected) == limit:
            break
    return selected


def beam_search(state, candidates, ceiling, scorer, depth, width, limit, evaluate):
    """Ищет продолжение, сохраняя на каждой глубине лучшие width ветвей, и возвращает его первый ход."""
    beam = [(state, None)]
    for _ in range(depth):
        branches = []
        for current, first in beam:
            options = candidates if first is None else rank_candidates(current, ceiling, scorer, limit)
            if not options:
                branches.append((current, first))
            for candidate in options:
                child = current.clone()
                child.place(candidate)
                branches.append((child, candidate if first is None else first))
        beam = sorted(branches, key=lambda branch: evaluate(branch[0]), reverse=True)[:width]
    return beam[0][1]


def full_search(state, candidates, ceiling, scorer, depth, limit, evaluate):
    """Перебирает сочетания отобранных кандидатов до заданной глубины и возвращает первый ход победителя."""
    def visit(current, remaining, first):
        """Рекурсивно оценивает продолжения ветви, сохраняя её первый ход."""
        if not remaining:
            return evaluate(current), first
        options = candidates if first is None else rank_candidates(current, ceiling, scorer, limit)
        if not options:
            return evaluate(current), first
        best = None
        for candidate in options:
            child = current.clone()
            child.place(candidate)
            result = visit(child, remaining - 1, candidate if first is None else first)
            if best is None or result[0] > best[0]:
                best = result
        return best
    return visit(state, depth, None)[1]


def rollout(state, ceiling, scorer):
    """Жадно доигрывает копию состояния до остановки уровня под заданным потолком."""
    state = state.clone()
    while state.index < len(state.queue):
        candidates = rank_candidates(state, ceiling, scorer, 1)
        if not candidates:
            break
        state.place(candidates[0])
    return state


def choose_candidate(state, ceiling, base, scorer, rollout_scorer):
    """Выбирает постановку поиском с доигровками, а единственного кандидата возвращает сразу."""
    candidates = rank_candidates(state, ceiling, scorer, CANDIDATES)
    if len(candidates) <= 1:
        return candidates[0] if candidates else None

    def evaluate(current):
        """Возвращает метрику уровня после жадной доигровки переданного состояния."""
        completed = rollout(current, ceiling, rollout_scorer)
        return level_metric(completed.measure(base))
    
    if SEARCH == 'beam':
        return beam_search(state, candidates, ceiling, scorer, DEPTH, BEAM_WIDTH, CANDIDATES, evaluate)
    if SEARCH == 'full':
        return full_search(state, candidates, ceiling, scorer, DEPTH, CANDIDATES, evaluate)
    raise ValueError(SEARCH)


def build_level(state, ceiling, base, scorer, rollout_scorer):
    """Собирает уровень на копии состояния, повторяя выбор постановки для каждой коробки."""
    state = state.clone()
    while state.index < len(state.queue):
        candidate = choose_candidate(state, ceiling, base, scorer, rollout_scorer)
        if candidate is None:
            break
        state.place(candidate)
    return state


def height_options(state):
    """Формирует уникальные пробные потолки с учётом верха укладки и высоты оставшихся коробок."""
    top = state.measure(np.zeros(13))['top']
    tallest = state.queue[state.index:, 2].max()
    heights = [top + delta for delta in HEIGHT_INCREMENTS]
    
    if MAKE_ADDITIVES:
        heights.append(top + max(tallest, 450))
        if state.index == 0:
            heights.append(600)

    return sorted({min(HEIGHT, height) for height in heights})


def pack(queue, max_levels=0, verbose=True):
    """Собирает до max_levels уровней; 0 означает всю укладку."""
    scorer, rollout_scorer = load_scorer(SCORER), load_scorer(ROLLOUT_SCORER)
    state = State(queue)
    levels = []
    while state.index < len(state.queue) and (not max_levels or len(levels) < max_levels):
        level_started = perf_counter()
        base = state.base()
        floor = state.measure(base)['top']

        best = None
        for ceiling in height_options(state):
            trial = build_level(state, ceiling, base, scorer, rollout_scorer)
            metrics = trial.measure(base)
            if not metrics['count']:
                continue
            metrics['cardboard_height'] = choose_height(trial.bodies(), trial.ems(), trial.queue[trial.index:])
            metrics['can_place_cardboard'] = metrics['cardboard_height'] is not None
            if best is None or height_metric(metrics) > height_metric(best_metrics):
                best, best_metrics, best_ceiling = trial, metrics, ceiling
        if best is None:
            break
        state = best

        sheet = best_metrics['cardboard_height']
        if sheet is not None:
            state.add_cardboard(sheet)
        levels.append(dict(floor=floor, ceiling=best_ceiling, top=best_metrics['top'],
                           density=best_metrics['density'], placed=best_metrics['count'],
                           corner_density=best_metrics['corner_density'],
                           perimeter_density=best_metrics['perimeter_density'],
                           max_ems_volume_mm3=best_metrics['max_ems_volume'],
                           seconds=perf_counter()-level_started,
                           cardboard=sheet is not None, cardboard_height=sheet))
        if verbose:
            print(f'level {len(levels)}: {levels[-1]["top"]:<4.0f}, seconds={levels[-1]["seconds"]:<3.0f}', end=' |\n', flush=True)

    overall = state.measure(np.zeros(13))
    return dict(total=len(queue), placed=state.index, top_mm=overall['top'],
                density=overall['density'], boxes=state.boxes, levels=levels, sheets=state.sheets,
                remaining_input_ids=state.queue[state.index:, 4].astype(int).tolist())


def main():
    """Читает параметры запуска, собирает последовательность и сохраняет результат в JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('result.json'))
    args = parser.parse_args()

    start = perf_counter()

    queue, descriptions, total = load_sequence(args.input)
    result = pack(queue)
    for box in result['boxes']:
        box['description'] = descriptions[box['id']]
    result.update(source=str(args.input), 
                  SCORER=SCORER,
                  ROLLOUT_SCORER=ROLLOUT_SCORER,
                  CANDIDATES=CANDIDATES,
                  original_total=total,
                  removed=total-len(queue),
                  seconds=perf_counter()-start)
    
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(f"\n{'='*50}\n{result['placed']}/{len(queue)}, density={result['density']:.4f}, seconds={result['seconds']:.2f}, top={result['top_mm']:.0f}")


if __name__ == '__main__':
    main()
