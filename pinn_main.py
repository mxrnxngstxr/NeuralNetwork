"""Точка входа для задачи 2 (запуск: ``python pinn_main.py``).

Что делает скрипт:
    1. Обучает PINN для всех архитектур из ``config.PINN_DEPTHS`` x ``config.PINN_WIDTHS``
       на одних и тех же точках (или загружает сохранённые веса ``results/pinn/model_*.pt``).
    2. Печатает таблицу: loss, ошибка относительно точного решения, отклонение
       массы от 2/pi (закон сохранения), максимальный рост энергии.
    3. Рисует кривые обучения и графики законов сохранения для всех архитектур.
    4. Выбирает оптимальную архитектуру (минимальная относительная L2-ошибка) и
       строит её решение в разные моменты времени и тепловые карты u(x, t).

Результаты сохраняются в ``results/pinn/``. Чтобы переобучить сети, удалите ``model_*.pt`` или поставьте ``REUSE_SAVED = False``.
"""
import os
import numpy as np
import torch

import pinn_plots as plots
from config import DEVICE, PINN_DEPTHS, PINN_WIDTHS, PINN_PLOT_TIMES
from pinn import (PINN, MASS_EXACT, DTYPE, fit_pinn, make_training_data, conservation_metrics,
                  solution_grid, predict, exact_solution)
from utils import set_seed, count_params, pinn_result_path

REUSE_SAVED = True   # если для архитектуры уже есть сохранённые веса, не обучать заново


def train_or_load(depth, width, data):
    """Обучает PINN заданной архитектуры или загружает сохранённые веса.

    Args:
        depth: число скрытых слоёв.
        width: число нейронов в слое.
        data: обучающие данные из ``make_training_data``.

    Returns:
        Кортеж ``(model, history)``: обученная сеть и история loss.
    """
    name = f"{depth}x{width}"
    path = pinn_result_path(f'model_{name}.pt')
    model = PINN(depth, width)
    if REUSE_SAVED and os.path.exists(path):
        ckpt = torch.load(path, map_location=DEVICE)
        model.load_state_dict(ckpt['state'])
        model.to(DEVICE, DTYPE)
        print(f"[{name}] загружены сохранённые веса")
        return model, ckpt['history']
    set_seed()   # одинаковый seed для каждой архитектуры
    model = PINN(depth, width)
    history = fit_pinn(model, data=data, name=name)
    torch.save({'state': model.state_dict(), 'history': history}, path)
    return model, history


def print_table(results):
    """Печатает таблицу сравнения архитектур.

    Args:
        results: словарь ``{'слоиxширина': {'params', 'history', 'metrics', 'model'}}``.
    """
    print("\n=== Сравнение архитектур PINN ===")
    print(f"{'слои x ширина':<14}{'параметры':>10}{'loss':>11}{'L2 отн.':>11}{'max |err|':>11}"
          f"{'max|M-2/pi|':>13}{'макс.рост E':>13}")
    for name, r in results.items():
        m = r['metrics']
        print(f"{name:<14}{r['params']:>10}{r['history']['total'][-1]:>11.2e}{m['l2_rel']:>11.2e}"
              f"{m['max_err']:>11.2e}{m['mass_dev']:>13.2e}{m['energy_growth']:>13.1e}")


def main():
    """Запускает эксперимент задачи 2: перебор архитектур, сравнение, выбор лучшей, графики решения."""
    data = make_training_data()   # одни и те же точки (LHS) для всех архитектур
    results = {}
    for depth in PINN_DEPTHS:
        for width in PINN_WIDTHS:
            name = f"{depth}x{width}"
            model, history = train_or_load(depth, width, data)
            results[name] = dict(model=model, history=history, params=count_params(model),
                                 metrics=conservation_metrics(model))

    print_table(results)
    plots.plot_pinn_losses({n: r['history'] for n, r in results.items()})
    plots.plot_pinn_conservation({n: r['metrics'] for n, r in results.items()}, MASS_EXACT)

    # оптимальная архитектура = минимальная относительная L2-ошибка относительно точного решения
    best = min(results, key=lambda n: results[n]['metrics']['l2_rel'])
    b = results[best]
    print(f"\nОптимальная архитектура: {best} (L2 отн. = {b['metrics']['l2_rel']:.2e}, "
          f"max|M-2/pi| = {b['metrics']['mass_dev']:.2e})")

    # решение на разных моментах времени
    x = np.linspace(0, 1, 401)
    u_pred = np.stack([predict(b['model'], x, np.full_like(x, t)).ravel() for t in PINN_PLOT_TIMES])
    u_ex = np.stack([exact_solution(x, t) for t in PINN_PLOT_TIMES])
    plots.plot_pinn_solution(x, PINN_PLOT_TIMES, u_pred, u_ex,
                             f'Решение PINN ({best}) в разные моменты времени', 'pinn_solution_best.png')

    xg, tg, ug, ug_ex = solution_grid(b['model'])
    plots.plot_pinn_heatmaps(xg, tg, ug, ug_ex, f'PINN {best}: решение u(x, t)', 'pinn_heatmaps_best.png')


if __name__ == '__main__':
    main()
