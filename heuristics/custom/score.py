from .architecture import BIG, SMALL


def score(features):
    weights = SMALL if features['small'] else BIG
    return features['candidates'][:, 6:13] @ weights
