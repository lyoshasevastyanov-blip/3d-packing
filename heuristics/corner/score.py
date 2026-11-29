import numpy as np

from .architecture import order


def score(features):
    indices = order(features['candidates'])
    scores = np.empty(len(indices))
    scores[indices] = -np.arange(len(indices))
    return scores
