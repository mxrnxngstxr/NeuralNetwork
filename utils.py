# вспомогательные функции
import os
import torch
from config import SEED, RESULTS_DIR


def set_seed(seed=SEED):
    torch.manual_seed(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def result_path(filename):
    # путь для инпутов
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, filename)
