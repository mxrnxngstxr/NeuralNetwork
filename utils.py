# вспомогательные функции
import os
import torch
from config import SEED, RESULTS_DIR, OPTIMIZER, USE_AUGMENTATION


def set_seed(seed=SEED):
    torch.manual_seed(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def result_path(filename):
    # путь для результатов: отдельная папка под каждую комбинацию оптимизатор + аугментации
    tag = f"{OPTIMIZER}_{'aug' if USE_AUGMENTATION else 'noaug'}"
    folder = os.path.join(RESULTS_DIR, tag)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, filename)


def pinn_result_path(filename):
    # результаты задачи 2 лежат отдельно: results/pinn/
    folder = os.path.join(RESULTS_DIR, 'pinn')
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, filename)
