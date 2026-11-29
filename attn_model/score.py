from functools import lru_cache
from pathlib import Path
import torch
from .architecture import Model


@lru_cache(maxsize=1)
def model():
    torch.set_num_threads(1)
    net = Model()
    net.load_state_dict(torch.load(Path(__file__).with_name('weights.pt'), map_location='cpu', weights_only=True))
    return net.eval()


@torch.inference_mode()
def score(features):
    batch = {key: torch.from_numpy(value).unsqueeze(0)
             for key, value in features.items() if key not in ('small', 'context')}
    return model()(batch)[0].numpy()
