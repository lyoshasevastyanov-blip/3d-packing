from functools import lru_cache
from pathlib import Path
import torch
from .architecture import Baseline


WEIGHTS = Path(__file__).with_name('weights.pt')


@lru_cache(maxsize=1)
def model():
    torch.set_num_threads(1)
    net = Baseline()
    net.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    return net.eval()


@torch.inference_mode()
def score(features):
    candidates = torch.from_numpy(features['candidates'])
    return model()(candidates).numpy()
