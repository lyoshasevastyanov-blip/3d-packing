import numpy as np


def order(candidates):
    """Упорядочивает постановки по возрастанию z, затем x, затем y."""
    x, y, z = candidates[:, :3].T
    return np.lexsort((y, x, z))
