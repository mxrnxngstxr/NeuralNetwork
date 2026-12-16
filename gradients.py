"""Задача 1.1: аналитические градиенты против torch.autograd.

Архитектура: Input(1, 4) -> Linear(4, 4) -> Sigmoid -> Linear(4, 4) -> MSELoss.
Ground-truth задаётся случайным тензором.

Обозначения (батч из одного примера):
    z1 = x W1^T + b1,  s = sigmoid(z1),  y_hat = s W2^T + b2,  L = mean((y_hat - y)^2)

Аналитические формулы (N - число элементов в y_hat):
    delta2 = dL/dy_hat = 2/N * (y_hat - y)
    dL/dW2 = delta2^T s            dL/db2 = sum(delta2)
    delta1 = dL/dz1 = (delta2 W2) * s * (1 - s)
    dL/dW1 = delta1^T x            dL/db1 = sum(delta1)

Запуск: ``python gradients.py``.
"""
import torch
from torch import nn
from utils import set_seed


def check_gradients():
    """Сравнивает аналитические градиенты W1, b1, W2, b2 с градиентами autograd.

    Строит сеть, считает loss, получает градиенты через ``loss.backward()``
    и независимо по формулам выше. Печатает оба варианта и максимальную
    абсолютную разницу для каждого параметра.

    Returns:
        ``True``, если все градиенты совпали с точностью ``atol=1e-6``.
    """
    set_seed()

    # данные
    x = torch.randn(1, 4)  # вход
    y = torch.randn(1, 4)  # ground-truth

    # слои
    linear1 = nn.Linear(4, 4)  # веса W1 = linear1.weight, смещение b1 = linear1.bias
    sigmoid = nn.Sigmoid()
    linear2 = nn.Linear(4, 4)  # веса W2 = linear2.weight, смещение b2 = linear2.bias
    criterion = nn.MSELoss()

    # прямой проход
    z1 = linear1(x)         # z1 = x W1^T + b1
    sigma = sigmoid(z1)     # sigma = σ(z1)
    y_hat = linear2(sigma)  # ŷ = σ(z1) W2^T + b2  (прогноз)
    loss = criterion(y_hat, y)

    # градиенты через autograd
    loss.backward()

    # аналитические градиенты
    with torch.no_grad():
        N = y_hat.numel()  # число элементов в MSE (здесь 4)

        delta2 = 2 / N * (y_hat - y)   # δ2 = dL/dŷ,  (1, 4)
        grad_W2 = delta2.T @ sigma     # dL/dW2 = δ2^T σ(z1),  (4, 4)
        grad_b2 = delta2.sum(dim=0)    # dL/db2 = δ2,          (4,)

        delta1 = (delta2 @ linear2.weight) * sigma * (1 - sigma)  # δ1 = dL/dz1, (1, 4)
        grad_W1 = delta1.T @ x         # dL/dW1 = δ1^T x,      (4, 4)
        grad_b1 = delta1.sum(dim=0)    # dL/db1 = δ1,          (4,)

    # сравнение
    pairs = {
        "W1": (grad_W1, linear1.weight.grad),
        "b1": (grad_b1, linear1.bias.grad),
        "W2": (grad_W2, linear2.weight.grad),
        "b2": (grad_b2, linear2.bias.grad),
    }

    print(f"loss = {loss.item():.6f}\n")
    all_ok = True
    for name, (manual, auto) in pairs.items():
        ok = torch.allclose(manual, auto, atol=1e-6)
        all_ok &= ok
        print(f"--- dL/d{name} ---")
        print("аналитически:\n", manual)
        print("автоград:\n", auto)
        print("совпадают :", ok)
        print("max |разница|:", (manual - auto).abs().max().item(), "\n")
    return all_ok


if __name__ == '__main__':
    check_gradients()
