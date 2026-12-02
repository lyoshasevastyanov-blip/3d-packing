"""Разметка attention ансамблем обученной MLP с разным числом кандидатов."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model_mlp import score as mlp
from model_mlp.train_val.dataset import main as build


OUT = Path(__file__).resolve().parent / 'data'
WEIGHTS = Path(__file__).resolve().parents[2] / 'model_mlp/train_val/outputs/best.pt'
WORKERS = 16
LIMIT = 0

ALGORITHM = dict(
    MAX_LEVELS=3,
    SEARCH='beam', CANDIDATES=1, DEPTH=1, BEAM_WIDTH=1,
    MAX_LENGTH=600, MAX_WIDTH=500, MAX_HEIGHT=600,
    IOU_THRESHOLD=.8, HEIGHT_INCREMENTS=(0, 200, 300, 350, 400, 450),
    MAKE_ADDITIVES=True,
)
ENSEMBLE = [
    dict(SCORER='mlp', ROLLOUT_SCORER='mlp', CANDIDATES=count)
    for count in (1, 2, 3, 5, 10, 20, 50)
]


def initialize():
    """Загружает обученную MLP один раз в каждом процессе разметки."""
    mlp.WEIGHTS = WEIGHTS
    mlp.model.cache_clear()
    mlp.model()


if __name__ == '__main__':
    build(OUT, ALGORITHM, ENSEMBLE, WORKERS, LIMIT, initialize)
