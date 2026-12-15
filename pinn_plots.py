# графики для задачи 2 (PINN); отдельно от plots.py, чтобы не тянуть зависимости задачи 1
import matplotlib.pyplot as plt
import numpy as np
from utils import pinn_result_path


def _finish_pinn(filename):
    plt.savefig(pinn_result_path(filename), dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_pinn_losses(histories, filename='pinn_loss_curves.png'):
    # суммарный loss по эпохам для всех архитектур
    plt.figure(figsize=(8, 5))
    for name, h in histories.items():
        plt.semilogy(range(1, len(h['total']) + 1), h['total'], label=name, lw=1)
    plt.xlabel('Epoch')
    plt.ylabel('Total loss')
    plt.title('PINN: loss по эпохам для разных архитектур')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=8, ncol=3)
    _finish_pinn(filename)


def plot_pinn_conservation(metrics_by_name, mass_exact, filename='pinn_conservation.png'):
    # слева: масса M(t) = int u dx (должна быть константой 2/pi), справа: энергия int u^2 dx (не должна расти)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for name, m in metrics_by_name.items():
        axes[0].plot(m['t'], m['mass'], lw=1, label=name)
        axes[1].plot(m['t'], m['energy'], lw=1, label=name)
    axes[0].axhline(mass_exact, color='k', ls='--', lw=1.5, label='2/π (точно)')
    axes[0].set_title('Закон сохранения: M(t) = ∫u dx')
    axes[1].set_title('Диссипация энергии: E(t) = ∫u² dx')
    for ax, yl in zip(axes, ['M(t)', 'E(t)']):
        ax.set_xlabel('t')
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    _finish_pinn(filename)


def plot_pinn_solution(x, times, u_pred, u_exact, title, filename):
    # u_pred, u_exact: массивы (len(times), len(x)); слева решение (сплошная = PINN, пунктир = точное), справа ошибка
    cmap = plt.get_cmap('viridis')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, t in enumerate(times):
        c = cmap(i / max(len(times) - 1, 1))
        axes[0].plot(x, u_pred[i], color=c, lw=2, label=f't = {t:g}')
        axes[0].plot(x, u_exact[i], color='k', lw=1, ls='--')
        axes[1].plot(x, np.abs(u_pred[i] - u_exact[i]), color=c, lw=1.5, label=f't = {t:g}')
    axes[0].plot([], [], color='k', lw=1, ls='--', label='точное решение')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('u(x, t)')
    axes[0].set_title(title)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('|u_PINN − u_точное|')
    axes[1].set_title('Абсолютная ошибка')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(True, alpha=0.3)
    _finish_pinn(filename)


def plot_pinn_heatmaps(x, t, u_pred, u_exact, title, filename):
    # карта решения в координатах (x, t): PINN, точное решение, ошибка
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, data, sub in [(axes[0], u_pred, 'PINN'), (axes[1], u_exact, 'Точное решение'),
                          (axes[2], np.abs(u_pred - u_exact), 'Абсолютная ошибка')]:
        im = ax.imshow(data, extent=[x[0], x[-1], t[0], t[-1]], origin='lower', aspect='auto',
                       cmap='inferno' if sub == 'Абсолютная ошибка' else 'viridis')
        ax.set_title(sub)
        ax.set_xlabel('x')
        ax.set_ylabel('t')
        fig.colorbar(im, ax=ax)
    fig.suptitle(title)
    _finish_pinn(filename)
