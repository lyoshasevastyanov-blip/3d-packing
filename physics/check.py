import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from engine.native import LENGTH, WIDTH
from .engine import simulate


FIRST_LEVELS = 3
SIMULATION_SECONDS = 3
TIME_STEP = 1 / 240
WALL_HEIGHT = 1000
WALL_THICKNESS = 50


def load_layout(path, first_levels=FIRST_LEVELS):
    """Читает JSON и оставляет первые N полных уровней с их картоном; 0 означает всю укладку."""
    data = json.loads(Path(path).read_text())
    if first_levels < 0:
        raise ValueError('Число уровней должно быть неотрицательным.')
    levels = data['levels'][:first_levels] if first_levels else data['levels']
    count = sum(level['placed'] for level in levels)
    return dict(boxes=data['boxes'][:count],
                sheets=[sheet for sheet in data.get('sheets', []) if sheet['after'] <= count],
                levels=levels, pallet=dict(length=LENGTH, width=WIDTH),
                wall=dict(box=[-WALL_THICKNESS, 0, 0, WALL_THICKNESS, WIDTH, WALL_HEIGHT]))


def escaped_boxes(centers, boxes, length=LENGTH, width=WIDTH):
    """Возвращает ID коробок, чей центр масс хотя бы в одном кадре вышел за контур паллеты в XY."""
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim != 3 or centers.shape[1:] != (len(boxes), 3) or not len(centers):
        raise ValueError('Движок должен вернуть непустую траекторию центров масс всех проверяемых коробок.')
    if not np.isfinite(centers).all():
        raise ValueError('В физической траектории есть NaN или бесконечность.')
    outside = ((centers[..., 0] < 0) | (centers[..., 0] > length)
               | (centers[..., 1] < 0) | (centers[..., 1] > width))
    return [box['id'] for box, escaped in zip(boxes, outside.any(axis=0)) if escaped]


def check(path, first_levels=FIRST_LEVELS):
    """Запускает будущую симуляцию и проверяет выход центров масс на всей траектории."""
    layout = load_layout(path, first_levels)
    started = perf_counter()
    centers = simulate(layout, SIMULATION_SECONDS, TIME_STEP)
    escaped = escaped_boxes(centers, layout['boxes'], **layout['pallet'])
    return dict(source=str(Path(path).resolve()), passed=not escaped, escaped_box_ids=escaped,
                checked_boxes=len(layout['boxes']), checked_levels=len(layout['levels']),
                simulation_seconds=SIMULATION_SECONDS, seconds=perf_counter() - started)


def main():
    """Проверяет JSON по пути и при наличии движка сохраняет результат физической проверки."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--levels', type=int, default=FIRST_LEVELS)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    try:
        result = check(args.input, args.levels)
    except (NotImplementedError, ValueError) as error:
        raise SystemExit(str(error)) from None
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
