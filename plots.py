# графики
import math
import matplotlib.pyplot as plt
from data import denormalize
from utils import result_path


def _finish(filename):
    plt.savefig(result_path(filename), dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


def show_mnist_samples(dataset, filename='mnist_samples.png', rows=2, cols=5):
    # примеры из MNIST
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    for i, ax in enumerate(axes.flat):
        ax.imshow(dataset.data[i], cmap='gray')
        ax.set_title(f"Label: {dataset.targets[i].item()}")
        ax.axis('off')
    plt.tight_layout()
    _finish(filename)

def show_augmented_samples(dataset, filename='augmented_samples.png', n_digits=4, n_aug=5):
    # оригинал + несколько случайных аугментаций одной и той же цифры
    cols = n_aug + 1
    fig, axes = plt.subplots(n_digits, cols, figsize=(2 * cols, 2 * n_digits))
    for row in range(n_digits):
        axes[row, 0].imshow(dataset.data[row], cmap='gray')
        axes[row, 0].set_title(f"Label: {dataset.targets[row].item()}")
        for col in range(1, cols):
            img, _ = dataset[row]   # при каждом обращении аугментация новая
            axes[row, col].imshow(denormalize(img).squeeze(0).numpy(), cmap='gray', vmin=0, vmax=1)
    for ax in axes.flat:
        ax.axis('off')
    plt.tight_layout()
    _finish(filename)


def plot_loss_curves(losses_by_model, filename='loss_curves.png'):
    """losses_by_model: {'имя модели': [loss по эпохам]}"""
    plt.figure(figsize=(7, 4.5))
    for name, losses in losses_by_model.items():
        plt.plot(range(1, len(losses) + 1), losses, marker='o', label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Train loss')
    plt.title('Training loss per epoch')
    plt.grid(True)
    plt.legend()
    _finish(filename)


def plot_embeddings(emb, pred, title, filename):
    # эмбеддинги, где цвет = предсказанный класс
    cmap = plt.get_cmap('tab10')
    plt.figure(figsize=(8, 7))
    for c in range(10):
        mask = pred == c
        if not mask.any():
            continue
        plt.scatter(emb[mask, 0], emb[mask, 1], s=6, color=cmap(c), alpha=0.6, label=str(c))
        cx, cy = emb[mask].mean(axis=0)               # центр кластера
        plt.text(cx, cy, str(c), fontsize=13, weight='bold', ha='center', va='center',
                 bbox=dict(boxstyle='circle', fc='white', ec=cmap(c)))
    plt.legend(title='Предсказанный класс', markerscale=3)
    plt.xlabel('embedding[0]')
    plt.ylabel('embedding[1]')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    _finish(filename)


def plot_embeddings_pred_vs_true(emb, pred, true, title, filename):
    # эмбеддинги, слева цвет по предсказанию, справа по истинной метке
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, labels, sub in [(axes[0], pred, 'Цвет: предсказанный класс'),
                            (axes[1], true, 'Цвет: истинный класс')]:
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap='tab10', s=5, alpha=0.6)
        ax.set_title(sub)
        ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.colorbar(sc, ax=axes, ticks=range(10), label='класс')
    _finish(filename)


def plot_my_digits(images, labels, preds, conf, title, filename, cols=5):
    # собственные цифры после предобработки, зелёный - верно, красный - ошибка.
    rows = math.ceil(len(images) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for i, ax in enumerate(axes.flat[:len(images)]):
        ax.imshow(denormalize(images[i].squeeze()), cmap='gray')
        ok = preds[i] == labels[i]
        ax.set_title(f"{preds[i].item()} (истина {labels[i].item()})\n{conf[i].item():.2f}",
                     color='green' if ok else 'red', fontsize=9)
    fig.suptitle(title)
    plt.tight_layout()
    _finish(filename)
