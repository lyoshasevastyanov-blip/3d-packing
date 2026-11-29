from .architecture import RNG


def score(features):
    """Возвращает случайный скор для каждого допустимого кандидата."""
    return RNG.random(len(features['candidates']))
