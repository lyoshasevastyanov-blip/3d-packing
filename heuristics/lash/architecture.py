import numpy as np


def surface(candidates, placed):
    """Вычисляет XY + XZ + YZ охватывающего укладку параллелепипеда после каждой постановки."""
    lower = candidates[:, :2]
    upper = candidates[:, :2] + candidates[:, 3:5]
    top = candidates[:, 2] + candidates[:, 5]
    if len(placed):
        lower = np.minimum(lower, placed[:, :2].min(axis=0))
        upper = np.maximum(upper, (placed[:, :2] + placed[:, 3:5]).max(axis=0))
        top = np.maximum(top, (placed[:, 2] + placed[:, 5]).max())
    dx, dy = (upper - lower).T
    return dx * dy + top * (dx + dy)
