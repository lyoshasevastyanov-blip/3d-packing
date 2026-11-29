import argparse
import json
from pathlib import Path
from time import perf_counter

from engine.native import LENGTH, WIDTH
from .engine import simulate
from .render import save_frame


FIRST_LEVELS = 3
SIMULATION_SECONDS = 3
TIME_STEP = 1 / 240
WALL_HEIGHT = 1000
WALL_THICKNESS = 50


def load_layout(path, first_levels=FIRST_LEVELS):
    """Оставляет первые N полных уровней; 0 означает всю укладку."""
    data = json.loads(Path(path).read_text())
    levels = data['levels'][:first_levels] if first_levels else data['levels']
    count = sum(level['placed'] for level in levels)
    return dict(boxes=data['boxes'][:count],
                sheets=[sheet for sheet in data.get('sheets', []) if sheet['after'] <= count],
                levels=levels, pallet=dict(length=LENGTH, width=WIDTH),
                wall=dict(box=[-WALL_THICKNESS, 0, 0, WALL_THICKNESS, WIDTH, WALL_HEIGHT]))


def check(path, first_levels=FIRST_LEVELS):
    """Проверяет блоки до картона и сохраняет последний кадр в формате просмотрщика."""
    layout = load_layout(path, first_levels)
    started = perf_counter()
    result = simulate(layout, SIMULATION_SECONDS, TIME_STEP)
    levels, count = [], 0
    for level in layout['levels']:
        count += level['placed']
        if count <= result['checked_boxes']:
            levels.append(level)
    result.update(source=str(Path(path).resolve()), levels=levels, pallet=layout['pallet'],
                  checked_levels=len(levels), requested_levels=len(layout['levels']),
                  simulation_seconds=SIMULATION_SECONDS, seconds=perf_counter() - started)
    return result


def main():
    """Проверяет result.json и записывает физический результат отдельно от исходной раскладки."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('result.json'))
    parser.add_argument('--levels', type=int, default=FIRST_LEVELS)
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('result.json'))
    args = parser.parse_args()
    result = check(args.input, args.levels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    save_frame(load_layout(args.input, args.levels), result, args.out.with_suffix('.png'))
    print(f"passed={result['passed']}, boxes={result['checked_boxes']}/{result['requested_boxes']}, "
          f"escaped={result['escaped_box_ids']}, seconds={result['seconds']:.2f}, out={args.out}")


if __name__ == '__main__':
    main()
