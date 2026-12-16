"""Задача 2: PINN (Physics-Informed Neural Network, Raissi et al., 2017) для уравнения теплопроводности.

Решаемая задача:
    u_t = u_xx,  x in (0, 1),  t in (0, 0.15],
    u(x, 0) = sin(pi x),
    u_x(0, t) = u_x(1, t) = 0   (условия Неймана).

Метод (раздел 2 статьи):
    * f := u_t - u_xx - невязка уравнения, считается автоматическим дифференцированием;
    * MSE = MSE_0 + MSE_b + MSE_f (без весов), где MSE_0 - начальное условие,
      MSE_b - граничные условия, MSE_f - невязка в точках коллокации;
    * сеть: tanh + инициализация Xavier; точки - Latin Hypercube (генерируются один раз);
    * оптимизатор: полнобатчевый L-BFGS (float64).

Модуль содержит сеть, генерацию данных, функцию потерь, обучение, точное решение
и метрики (ошибка относительно точного решения, законы сохранения).
"""
import math
import sys
import numpy as np
import torch
from torch import nn, autograd
from tqdm import tqdm
from config import (DEVICE, PINN_T_END, PINN_N_F, PINN_N_0, PINN_N_B, PINN_LBFGS_STEPS, PINN_LBFGS_ITERS)

DTYPE = torch.float64        # L-BFGS с поиском шага по Вульфу в float32 быстро упирается в точность
MASS_EXACT = 2 / math.pi     # int_0^1 sin(pi x) dx - закон сохранения "тепла" при изолированных границах
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2.x переименовал trapz


class PINN(nn.Module):
    """Полносвязная сеть u(t, x): (t, x) -> u со скрытыми слоями tanh и инициализацией Xavier.

    Вход приводится к отрезку [-1, 1] по каждой координате (как в коде авторов статьи).

    Args:
        hidden_layers: число скрытых слоёв.
        width: число нейронов в каждом скрытом слое.
    """

    def __init__(self, hidden_layers=4, width=20):
        super().__init__()
        layers, in_dim = [], 2
        for _ in range(hidden_layers):
            layers += [nn.Linear(in_dim, width), nn.Tanh()]
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        # границы области: вход приводится к [-1, 1] (так сделано в коде авторов статьи)
        self.register_buffer('lb', torch.tensor([0.0, 0.0]))
        self.register_buffer('ub', torch.tensor([PINN_T_END, 1.0]))

    def forward(self, t, x):
        """Считает u(t, x).

        Args:
            t: тензор времени формы (N, 1).
            x: тензор координаты формы (N, 1).

        Returns:
            Тензор значений решения формы (N, 1).
        """
        tx = torch.cat([t, x], dim=1)
        return self.net(2.0 * (tx - self.lb) / (self.ub - self.lb) - 1.0)


def latin_hypercube(n, dim, rng):
    """Генерирует выборку Latin Hypercube.

    По каждой координате в каждой из ``n`` равных страт лежит ровно одна точка.

    Args:
        n: число точек.
        dim: размерность.
        rng: генератор ``numpy.random.Generator``.

    Returns:
        Массив формы (n, dim) с точками из [0, 1]^dim.
    """
    pts = np.empty((n, dim))
    for d in range(dim):
        pts[:, d] = (rng.permutation(n) + rng.random(n)) / n
    return pts


def make_training_data(n_f=PINN_N_F, n_0=PINN_N_0, n_b=PINN_N_B, t_end=PINN_T_END, seed=0, device=DEVICE):
    """Создаёт обучающие данные (фиксируются один раз, обучение полнобатчевое).

    Args:
        n_f: число точек коллокации для невязки уравнения.
        n_0: число точек для начального условия.
        n_b: число моментов времени для граничных условий.
        t_end: конец отрезка по времени.
        seed: seed генератора точек.
        device: устройство для тензоров.

    Returns:
        Словарь тензоров: ``t_f``, ``x_f`` (точки коллокации), ``x_0``, ``u_0``
        (начальные данные u(x, 0) = sin(pi x)) и ``t_b`` (времена для границ).
    """
    rng = np.random.default_rng(seed)
    f_pts = latin_hypercube(n_f, 2, rng)
    t_f = torch.tensor(t_end * f_pts[:, :1], dtype=DTYPE, device=device)
    x_f = torch.tensor(f_pts[:, 1:], dtype=DTYPE, device=device)
    x_0 = torch.tensor(latin_hypercube(n_0, 1, rng), dtype=DTYPE, device=device)
    t_b = torch.tensor(t_end * latin_hypercube(n_b, 1, rng), dtype=DTYPE, device=device)
    return dict(t_f=t_f, x_f=x_f, x_0=x_0, u_0=torch.sin(math.pi * x_0), t_b=t_b)


def _grad(out, inp):
    """Производная ``out`` по ``inp`` с сохранением графа (для производных высших порядков)."""
    return autograd.grad(out, inp, torch.ones_like(out), create_graph=True)[0]


def loss_terms(model, data):
    """Считает три слагаемых функции потерь PINN.

    Args:
        model: сеть ``PINN``.
        data: словарь данных из ``make_training_data``.

    Returns:
        Кортеж ``(mse_f, mse_0, mse_b)``: невязка уравнения, начальное условие,
        граничные условия Неймана.
    """
    # MSE_f - невязка f = u_t - u_xx в точках коллокации
    t = data['t_f'].clone().requires_grad_(True)
    x = data['x_f'].clone().requires_grad_(True)
    u = model(t, x)
    f = _grad(u, t) - _grad(_grad(u, x), x)
    mse_f = torch.mean(f ** 2)

    # MSE_0 - начальные данные u(0, x) = sin(pi x)
    mse_0 = torch.mean((model(torch.zeros_like(data['x_0']), data['x_0']) - data['u_0']) ** 2)

    # MSE_b - граничные условия Неймана u_x(t, 0) = u_x(t, 1) = 0
    mse_b = 0
    for x_val in (0.0, 1.0):
        xb = torch.full_like(data['t_b'], x_val).requires_grad_(True)
        mse_b = mse_b + torch.mean(_grad(model(data['t_b'], xb), xb) ** 2)
    return mse_f, mse_0, mse_b


def fit_pinn(model, data=None, steps=PINN_LBFGS_STEPS, iters=PINN_LBFGS_ITERS, device=DEVICE, name='',
             verbose=True):
    """Обучает PINN полнобатчевым L-BFGS (с поиском шага по Вульфу).

    Args:
        model: сеть ``PINN`` (переносится на ``device`` в float64).
        data: данные из ``make_training_data``; если ``None``, создаются заново.
        steps: число вызовов ``optimizer.step``.
        iters: максимум итераций L-BFGS внутри одного шага.
        device: устройство.
        name: имя архитектуры (для прогресс-бара).
        verbose: показывать ли прогресс-бар.

    Returns:
        История loss по шагам: словарь списков ``{'total', 'eq', 'ic', 'bc'}``
        (суммарный loss, невязка уравнения, начальное и граничное условия).
    """
    model.to(device, DTYPE).train()
    data = data or make_training_data(device=device)
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=iters, history_size=50,
                                  tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn='strong_wolfe')
    last = {}

    def closure():
        """Считает loss и градиенты (замыкание для L-BFGS) и запоминает значения слагаемых."""
        optimizer.zero_grad()
        mse_f, mse_0, mse_b = loss_terms(model, data)
        loss = mse_0 + mse_b + mse_f       # MSE = MSE_0 + MSE_b + MSE_f, без весов
        loss.backward()
        last.update(total=loss.item(), eq=mse_f.item(), ic=mse_0.item(), bc=mse_b.item())
        return loss

    history = {'total': [], 'eq': [], 'ic': [], 'bc': []}
    pbar = tqdm(range(steps), desc=f"PINN {name}".strip(), file=sys.stdout, mininterval=5.0, disable=not verbose)
    for _ in pbar:
        optimizer.step(closure)
        closure()   # значения loss после шага
        for k in history:
            history[k].append(last[k])
        pbar.set_postfix_str(f"loss: {last['total']:.2e}", refresh=False)
    return history


def exact_solution(x, t, n_terms=200):
    """Точное решение задачи (ряд Фурье по косинусам).

    u = 2/pi - 4/pi * sum_{n>=1} cos(2 n pi x) exp(-4 n^2 pi^2 t) / (4 n^2 - 1)

    Args:
        x: координата (число или numpy-массив).
        t: время (число или numpy-массив, совместимый с ``x`` по форме).
        n_terms: число членов ряда.

    Returns:
        Массив значений u(x, t) формы ``broadcast(x, t)``.
    """
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    u = np.full(np.broadcast(x, t).shape, MASS_EXACT)
    for n in range(1, n_terms + 1):
        u = u - 4 / math.pi * np.cos(2 * n * math.pi * x) * np.exp(-4 * n ** 2 * math.pi ** 2 * t) / (4 * n ** 2 - 1)
    return u


@torch.no_grad()
def predict(model, x, t, device=DEVICE):
    """Считает решение PINN в заданных точках.

    Args:
        model: обученная сеть ``PINN``.
        x: координаты (numpy-массив).
        t: моменты времени (numpy-массив, той же формы, что ``x``, либо broadcast-совместимый).
        device: устройство.

    Returns:
        numpy-массив значений u той же формы, что ``broadcast(x, t)``.
    """
    model.eval()
    shape = np.broadcast(x, t).shape
    xx = torch.tensor(np.broadcast_to(x, shape).reshape(-1, 1), dtype=DTYPE, device=device)
    tt = torch.tensor(np.broadcast_to(t, shape).reshape(-1, 1), dtype=DTYPE, device=device)
    return model(tt, xx).cpu().numpy().reshape(shape)


def solution_grid(model, n_x=401, n_t=151, t_end=PINN_T_END):
    """Считает решение PINN и точное решение на равномерной сетке (t, x).

    Args:
        model: обученная сеть ``PINN``.
        n_x: число узлов по x.
        n_t: число узлов по t.
        t_end: конец отрезка по времени.

    Returns:
        Кортеж ``(x, t, u_pred, u_exact)``; ``u_*`` имеют форму (n_t, n_x).
    """
    x = np.linspace(0, 1, n_x)
    t = np.linspace(0, t_end, n_t)
    X, T = np.meshgrid(x, t)
    return x, t, predict(model, X, T), exact_solution(X, T)


def conservation_metrics(model):
    """Оценивает качество решения: ошибку и выполнение законов сохранения.

    Законы сохранения для задачи с изолированными границами:
        1) масса M(t) = int_0^1 u dx постоянна и равна 2/pi;
        2) энергия E(t) = int_0^1 u^2 dx не растёт (монотонно убывает).

    Args:
        model: обученная сеть ``PINN``.

    Returns:
        Словарь с ключами: ``l2_rel`` (относительная L2-ошибка, как в статье),
        ``max_err`` (максимальная абсолютная ошибка), ``mass_dev`` и
        ``mass_dev_rel`` (максимальное отклонение массы от 2/pi, абсолютное и
        относительное), ``energy_growth`` (максимальный рост E между соседними
        моментами времени, должен быть ~0), а также ``t``, ``mass``, ``energy``
        для построения графиков.
    """
    x, t, u, u_ex = solution_grid(model)
    mass = _trapz(u, x, axis=1)
    energy = _trapz(u ** 2, x, axis=1)
    return dict(
        l2_rel=np.linalg.norm(u - u_ex) / np.linalg.norm(u_ex),
        max_err=np.abs(u - u_ex).max(),
        mass_dev=np.abs(mass - MASS_EXACT).max(),
        mass_dev_rel=np.abs(mass - MASS_EXACT).max() / MASS_EXACT,
        energy_growth=max(0.0, float(np.diff(energy).max())),   # максимальный рост E между соседними t (должен быть ~0)
        t=t, mass=mass, energy=energy,
    )
