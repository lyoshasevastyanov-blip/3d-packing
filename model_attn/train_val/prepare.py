import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model_mlp.train_val.prepare import main


DATA = Path(__file__).resolve().parent / 'data'


if __name__ == '__main__':
    main(DATA)
