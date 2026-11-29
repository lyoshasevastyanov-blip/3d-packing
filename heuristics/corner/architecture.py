import numpy as np

from engine.native import LENGTH, WIDTH


def distance(candidates):
    """Вычисляет расстояние в плоскости XY от центра основания коробки до ближайшего угла паллеты."""
    x = (candidates[:, 0] + candidates[:, 3] / 2) * LENGTH
    y = (candidates[:, 1] + candidates[:, 4] / 2) * WIDTH
    dx = np.minimum(np.abs(x), np.abs(LENGTH - x))
    dy = np.minimum(np.abs(y), np.abs(WIDTH - y))
    return np.hypot(dx, dy)


def order(candidates):
    """Сортирует по меньшему z, затем расстоянию до угла, затем предпочитает длинную сторону вдоль Y."""
    transverse = candidates[:, 4] * WIDTH > candidates[:, 3] * LENGTH
    return np.lexsort((~transverse, distance(candidates), candidates[:, 2]))
