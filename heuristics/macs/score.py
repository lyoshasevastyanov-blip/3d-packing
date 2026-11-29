from .architecture import usable_space


def score(features):
    """Предпочитает постановку, сохраняющую больше свободного пространства до потолка уровня."""
    context = features['context']
    return usable_space(context['state'], context['candidates'], context['ceiling'])
