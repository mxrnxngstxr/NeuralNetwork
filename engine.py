"""Обучение и оценка моделей классификации: эпоха обучения, accuracy, выбор оптимизатора."""
import sys
import torch
from torch import nn
from tqdm import tqdm
from config import DEVICE, NUM_EPOCHS, OPTIMIZER, LEARNING_RATES


def train(model, device, train_loader, optimizer, epoch, criterion, name=''):
    """Одна эпоха обучения.

    Args:
        model: обучаемая модель.
        device: устройство (``'cpu'`` или ``'cuda'``).
        train_loader: ``DataLoader`` с обучающими примерами.
        optimizer: оптимизатор.
        epoch: номер эпохи (для подписи прогресс-бара).
        criterion: функция потерь.
        name: имя модели (для подписи прогресс-бара).

    Returns:
        Средний loss по батчам за эпоху.
    """
    model.train()
    epoch_loss = 0
    pbar = tqdm(train_loader, desc=f"{name} epoch {epoch}".strip(), file=sys.stdout)
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss_val = criterion(output, target)

        loss_val.backward()
        optimizer.step()
        epoch_loss += loss_val.item()
        pbar.set_postfix_str(f"loss: {epoch_loss / (batch_idx + 1):.3f}")

    return epoch_loss / len(train_loader)


def test(model, device, test_loader):
    """Считает accuracy модели на тестовой выборке.

    Args:
        model: обученная модель.
        device: устройство.
        test_loader: ``DataLoader`` с тестовыми примерами.

    Returns:
        Доля верно классифицированных примеров (от 0 до 1).
    """
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            prediction = model(data).argmax(dim=1)
            correct += (prediction == target).sum().item()
    return correct / len(test_loader.dataset)


def get_optimizer(name, params, lr):
    """Создаёт оптимизатор по имени.

    Args:
        name: ``'adam'``, ``'adamw'``, ``'rmsprop'``, ``'sgd'`` или ``'sgd_momentum'``
            (SGD с momentum = 0.9).
        params: параметры модели (``model.parameters()``).
        lr: скорость обучения.

    Returns:
        Экземпляр ``torch.optim.Optimizer``.

    Raises:
        ValueError: если имя оптимизатора неизвестно.
    """
    factories = {
        'adam': lambda: torch.optim.Adam(params, lr=lr),
        'adamw': lambda: torch.optim.AdamW(params, lr=lr),
        'rmsprop': lambda: torch.optim.RMSprop(params, lr=lr),
        'sgd': lambda: torch.optim.SGD(params, lr=lr),
        'sgd_momentum': lambda: torch.optim.SGD(params, lr=lr, momentum=0.9),
    }
    if name not in factories:
        raise ValueError(f"Неизвестный оптимизатор '{name}'. Доступны: {list(factories)}")
    return factories[name]()


def fit(model, train_loader, num_epochs=NUM_EPOCHS, lr=None, device=DEVICE, name='',
        optimizer_name=OPTIMIZER):
    """Обучает модель заданное число эпох с функцией потерь CrossEntropyLoss.

    Args:
        model: обучаемая модель (уже перенесена на ``device``).
        train_loader: ``DataLoader`` с обучающими примерами.
        num_epochs: число эпох.
        lr: скорость обучения; если ``None``, берётся из ``config.LEARNING_RATES``.
        device: устройство.
        name: имя модели (для подписи прогресс-бара).
        optimizer_name: имя оптимизатора (см. ``get_optimizer``).

    Returns:
        Список средних значений loss по эпохам.
    """
    lr = lr if lr is not None else LEARNING_RATES[optimizer_name]
    optimizer = get_optimizer(optimizer_name, model.parameters(), lr)
    criterion = nn.CrossEntropyLoss()
    return [train(model, device, train_loader, optimizer, epoch, criterion, name)
            for epoch in range(1, num_epochs + 1)]
