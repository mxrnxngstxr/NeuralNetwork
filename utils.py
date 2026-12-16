"""Вспомогательные функции: seed, подсчёт параметров, пути для результатов."""
import os
import torch
from config import SEED, RESULTS_DIR, OPTIMIZER, USE_AUGMENTATION


def set_seed(seed=SEED):
    """Фиксирует seed генератора случайных чисел PyTorch.

    Args:
        seed: значение seed (по умолчанию ``config.SEED``).
    """
    torch.manual_seed(seed)


def count_params(model):
    """Считает число параметров модели.

    Args:
        model: модель ``torch.nn.Module``.

    Returns:
        Суммарное число элементов во всех параметрах модели.
    """
    return sum(p.numel() for p in model.parameters())


def result_path(filename):
    """Возвращает путь для сохранения результатов задачи 1.

    Результаты каждой комбинации «оптимизатор + аугментации» лежат в своей
    папке, например ``results/adam_aug/`` или ``results/adam_noaug/``.
    Папка создаётся, если её ещё нет.

    Args:
        filename: имя файла (например, ``'MLP.pth'``).

    Returns:
        Путь к файлу внутри папки текущей конфигурации.
    """
    tag = f"{OPTIMIZER}_{'aug' if USE_AUGMENTATION else 'noaug'}"
    folder = os.path.join(RESULTS_DIR, tag)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, filename)


def pinn_result_path(filename):
    """Возвращает путь для сохранения результатов задачи 2 (``results/pinn/``).

    Папка создаётся, если её ещё нет.

    Args:
        filename: имя файла (например, ``'model_4x20.pt'``).

    Returns:
        Путь к файлу внутри ``results/pinn/``.
    """
    folder = os.path.join(RESULTS_DIR, 'pinn')
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, filename)
