"""Точка входа для задачи 1 (запуск: ``python main.py``).

Что делает скрипт:
    1. Проверяет аналитические градиенты против autograd (``gradients.py``).
    2. Загружает MNIST, сохраняет примеры (и аугментации, если они включены).
    3. Обучает модели MLP, CNN, ViT, а также MLP-2D, CNN-2D и ViT-2D (со слоем
       эмбеддинга размерности 2); для каждой считает accuracy на тесте MNIST и на
       собственных цифрах из ``test/``, рисует результаты.
    4. Для моделей с двумерным эмбеддингом рисует точки на плоскости,
       для ViT - карты внимания.
    5. Строит общий график loss по эпохам и печатает сводную таблицу.

Режим работы задаётся в ``config.py`` (``OPTIMIZER``, ``USE_AUGMENTATION``,
``NUM_EPOCHS``). Результаты сохраняются в ``results/<оптимизатор>_<aug|noaug>/``.
"""
from functools import partial
import torch

import plots
from config import DEVICE, MY_DIGITS_DIR, USE_AUGMENTATION
from data import get_loaders
from embeddings import get_embeddings
from engine import fit, test
from gradients import check_gradients
from models import MLP, CNN, ViT
from my_digits import predict_my_digits, print_my_digits_table
from utils import set_seed, count_params, result_path

# -2D = модель для графика эмбеддингов
MODELS = {
    'MLP': MLP,
    'CNN': CNN,
    'ViT': ViT,
    'MLP-2D': partial(MLP, embedding_dim=2),
    'CNN-2D': partial(CNN, embedding_dim=2),
    'ViT-2D': partial(ViT, embedding_dim=2),
}


def run_model(name, model, train_loader, test_loader):
    """Обучает одну модель и оценивает её; сохраняет графики и веса.

    Args:
        name: имя модели (ключ из ``MODELS``).
        model: экземпляр модели.
        train_loader: загрузчик обучающих данных.
        test_loader: загрузчик тестовых данных.

    Returns:
        Словарь ``{'params', 'losses', 'acc', 'my_acc'}``: число параметров,
        loss по эпохам, accuracy на MNIST и accuracy на собственных цифрах.
    """
    model = model.to(DEVICE)
    print(f"\n=== {name}: {count_params(model)} параметров ===")

    # обучение и accuracy на MNIST
    losses = fit(model, train_loader, name=name)
    acc = test(model, DEVICE, test_loader)
    print(f"[{name}] Accuracy на MNIST: {acc:.4f} ({acc * 100:.2f}%)")

    # свои цифры
    names, images, labels, preds, conf = predict_my_digits(model, DEVICE, MY_DIGITS_DIR)
    my_acc = (preds == labels).float().mean().item()
    print(f"[{name}] Accuracy на рисованных картинках: {my_acc:.4f} "
          f"({(preds == labels).sum().item()} из {len(labels)})")
    print_my_digits_table(names, labels, preds, conf)
    plots.plot_my_digits(images, labels, preds, conf, name, f'my_digits_{name}.png')

    # эмбеддинги (только для моделей со слоем на 2 числа)
    if model.embedding_dim == 2:
        emb, pred, true = get_embeddings(model, DEVICE, test_loader)
        plots.plot_embeddings(emb, pred, f'Эмбеддинги {name} (тестовые примеры)',
                              f'embeddings_{name}.png')
        plots.plot_embeddings_pred_vs_true(emb, pred, true, f'Эмбеддинги {name}',
                                           f'embeddings_{name}_pred_vs_true.png')

    # карты внимания (только для трансформера)
    if isinstance(model, ViT):
        show_attention(name, model, test_loader, images, labels)

    torch.save(model.state_dict(), result_path(f'{name}.pth'))
    return dict(params=count_params(model), losses=losses, acc=acc, my_acc=my_acc)


def show_attention(name, model, test_loader, my_images, my_labels):
    """Рисует карты внимания ViT на примерах из теста MNIST и на собственных цифрах.

    Args:
        name: имя модели.
        model: обученный ``models.ViT``.
        test_loader: загрузчик тестовых данных.
        my_images: список тензоров (1, 28, 28) собственных цифр.
        my_labels: их истинные метки.
    """
    dataset = test_loader.dataset
    first = [(dataset.targets == digit).nonzero()[0].item() for digit in range(10)]  # по примеру на цифру
    sets = [
        (torch.stack([dataset[i][0] for i in first]), dataset.targets[first],
         'тест MNIST', f'attention_{name}.png'),
        (torch.stack(my_images), my_labels, 'собственные цифры', f'attention_my_digits_{name}.png'),
    ]
    model.eval()
    for images, labels, source, filename in sets:
        with torch.no_grad():
            batch = images.to(DEVICE)
            preds = model(batch).argmax(dim=1).cpu()
            heads, rollout = model.attention_maps(batch)
        plots.plot_attention(images, heads.cpu(), rollout.cpu(), preds, labels,
                             f'Внимание {name}: {source}', filename)


def print_summary(results):
    """Печатает сводную таблицу сравнения моделей.

    Args:
        results: словарь ``{имя модели: результат run_model}``.
    """
    print("\n=== Сравнение моделей ===")
    print(f"{'модель':<10}{'параметры':>11}{'loss (посл.)':>14}{'accuracy MNIST':>11}{'accuracy собственные цифры':>10}")
    for name, r in results.items():
        print(f"{name:<10}{r['params']:>11}{r['losses'][-1]:>14.4f}{r['acc']:>11.4f}{r['my_acc']:>10.4f}")


def main():
    """Запускает весь эксперимент задачи 1 (градиенты, обучение моделей, графики, сводка)."""
    print("Задача 1.1: аналитические градиенты против autograd")
    check_gradients()

    train_dataset, train_loader, test_loader = get_loaders()
    plots.show_mnist_samples(train_dataset)
    if USE_AUGMENTATION:
        plots.show_augmented_samples(train_dataset)

    results = {}
    for name, factory in MODELS.items():
        set_seed()  # одинаковый seed для каждой модели, чтобы сравнение было честным
        results[name] = run_model(name, factory(), train_loader, test_loader)

    plots.plot_loss_curves({n: r['losses'] for n, r in results.items()})
    print_summary(results)


if __name__ == '__main__':
    main()
