"""Получение эмбеддингов (выходов слоя размерности 2) для визуализации кластеризации."""
import torch


@torch.no_grad()
def get_embeddings(model, device, loader):
    """Прогоняет выборку через модель и собирает эмбеддинги, предсказания и метки.

    Модель должна иметь методы ``features`` (картинка -> эмбеддинг) и
    ``classifier`` (эмбеддинг -> логиты), см. ``models.Classifier``.

    Args:
        model: обученная модель (обычно с ``embedding_dim=2``).
        device: устройство, на котором находится модель.
        loader: ``DataLoader`` с примерами (обычно тестовый).

    Returns:
        Кортеж numpy-массивов ``(embeddings, predictions, targets)``:
        эмбеддинги формы (N, embedding_dim), предсказанные классы (N,),
        истинные метки (N,).
    """
    model.eval()
    embs, preds, targets = [], [], []
    for data, target in loader:
        e = model.features(data.to(device))           # эмбеддинг картинки
        pred = model.classifier(e).argmax(dim=1)      # предсказанный класс
        embs.append(e.cpu())
        preds.append(pred.cpu())
        targets.append(target)
    return torch.cat(embs).numpy(), torch.cat(preds).numpy(), torch.cat(targets).numpy()
