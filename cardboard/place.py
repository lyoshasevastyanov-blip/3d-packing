import numpy as np
from engine.native import LENGTH, WIDTH

'''
Перебираем высоты трёх наивысших углов от большей к меньшей; опору с GAP проверяем
только у углов на выбранной высоте и ниже, более высокие углы не мешают.
Прямо под листом не должно быть EMS, в который помещается основание хотя бы одной
из следующих LOOKAHEAD коробок с учётом поворота на 90°; глубина EMS под листом
должна быть не менее MIN_EMS_DEPTH, высота самой коробки здесь не проверяется.
'''
GAP = 40
CORNER_SIZE, MIN_CORNER_COVERAGE = 100, .5
LOOKAHEAD = 3
MIN_EMS_DEPTH = 100


def overlap(a, b, low, high):
    """Возвращает длины пересечений отрезков [a, b] с диапазоном [low, high]."""
    return np.maximum(0, np.minimum(b, high) - np.maximum(a, low))


def skyline(bodies):
    """Строит сетку по границам тел и высоту верхней поверхности в каждой ячейке паллеты."""
    xs = np.unique(np.clip(np.r_[0, LENGTH, bodies[:, 0], bodies[:, 0] + bodies[:, 3]], 0, LENGTH))
    ys = np.unique(np.clip(np.r_[0, WIDTH, bodies[:, 1], bodies[:, 1] + bodies[:, 4]], 0, WIDTH))
    heights = np.zeros((len(xs) - 1, len(ys) - 1))
    for x, y, z, dx, dy, dz in bodies:
        covered = ((xs[:-1, None] < x + dx) & (xs[1:, None] > x)
                   & (ys[None, :-1] < y + dy) & (ys[None, 1:] > y))
        heights[covered] = np.maximum(heights[covered], z + dz)
    return xs, ys, heights


def fits_upcoming_box(spaces, height, upcoming):
    """Проверяет, помещается ли основание следующей коробки в глубокий EMS под листом с учётом поворота."""
    below = spaces[(height - spaces[:, 2] >= MIN_EMS_DEPTH) & (spaces[:, 5] >= height)]
    dx = overlap(below[:, 0], below[:, 3], 0, LENGTH)
    dy = overlap(below[:, 1], below[:, 4], 0, WIDTH)
    for length, width in upcoming[:LOOKAHEAD, :2]:
        if np.any(((dx >= length) & (dy >= width)) | ((dx >= width) & (dy >= length))):
            return True
    return False


def choose_height(bodies, spaces, upcoming):
    """Выбирает высоту с опорой равных и нижних углов, не закрывая EMS для ближайших коробок."""
    if not len(bodies) or not len(upcoming):
        return None
    xs, ys, heights = skyline(bodies)
    p = CORNER_SIZE
    corners = [(0, 0, p, p), (LENGTH-p, 0, LENGTH, p),
               (0, WIDTH-p, p, WIDTH), (LENGTH-p, WIDTH-p, LENGTH, WIDTH)]

    def areas(rect):
        """Возвращает площади пересечения ячеек сетки с заданным прямоугольником."""
        x0, y0, x1, y1 = rect
        return (overlap(xs[:-1], xs[1:], x0, x1)[:, None]
                * overlap(ys[:-1], ys[1:], y0, y1)[None, :])

    corner_areas = [areas(rect) for rect in corners]
    corner_heights = [heights[area > 0].max() for area in corner_areas]
    highest = sorted(corner_heights, reverse=True)[:3]
    options = sorted(set(highest), reverse=True)
    for height in options:
        if height <= 0:
            continue
        supported = np.abs(height - heights) < GAP
        corner_coverage = [(area * supported).sum() / p**2
                           for area, corner_height in zip(corner_areas, corner_heights)
                           if corner_height <= height]
        if (min(corner_coverage) >= MIN_CORNER_COVERAGE
                and not fits_upcoming_box(spaces, height, upcoming)):
            return float(height)
    return None


def place_cardboard(state):
    """Устанавливает картон на допустимой высоте и возвращает её либо None."""
    height = choose_height(state.bodies(), state.ems(), state.queue[state.index:])
    if height is not None:
        state.add_cardboard(height)
    return height
