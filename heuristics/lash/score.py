import numpy as np

from .architecture import surface


def score(features):
    """Предпочитает постановку с меньшей поверхностью охватывающего параллелепипеда."""
    context = features['context']
    placed = np.asarray([item['box'] for item in context['state'].boxes]).reshape(-1, 6)
    return -surface(context['candidates'], placed)
