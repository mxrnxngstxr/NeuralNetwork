"""Собственные рукописные цифры (задача 1.3): загрузка, предобработка и классификация.

Картинки лежат в ``config.MY_DIGITS_DIR``; правильный ответ берётся из имени
файла: ``<цифра>_<номер>.png`` (например, ``7_02.png`` - цифра 7).
"""
import os
import torch
from PIL import Image, ImageOps, ImageStat
from config import MY_DIGITS_DIR
from data import transform


def load_my_image(path):
    """Загружает картинку и приводит её к формату MNIST.

    Шаги: оттенки серого -> инверсия, если фон светлый (в MNIST белая цифра
    на чёрном фоне) -> масштаб до 28x28 -> ToTensor + Normalize.

    Args:
        path: путь к файлу с картинкой.

    Returns:
        Нормированный тензор формы (1, 28, 28).
    """
    img = Image.open(path).convert('L')              # в оттенки серого
    if ImageStat.Stat(img).mean[0] > 127:            # светлый фон -> инвертируем
        img = ImageOps.invert(img)
    img = img.resize((28, 28), Image.LANCZOS)        # приводим к размеру MNIST
    return transform(img)                            # ToTensor + Normalize, как для MNIST


def predict_my_digits(model, device, folder=MY_DIGITS_DIR):
    """Классифицирует все картинки из папки.

    Args:
        model: обученная модель.
        device: устройство, на котором находится модель.
        folder: папка с картинками вида ``<цифра>_<номер>.png``.

    Returns:
        Кортеж ``(names, images, labels, preds, conf)``: имена файлов, список
        тензоров (1, 28, 28), истинные метки, предсказанные классы и
        уверенность модели (вероятность предсказанного класса).
    """
    model.eval()
    names, images, labels = [], [], []
    for fname in sorted(os.listdir(folder)):
        label = int(fname.split('_')[0])
        names.append(fname)
        images.append(load_my_image(os.path.join(folder, fname)))
        labels.append(label)

    batch = torch.stack(images).to(device)           # (n, 1, 28, 28)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)
        conf, preds = probs.max(dim=1)               # уверенность и предсказанный класс
    return names, images, torch.tensor(labels), preds.cpu(), conf.cpu()


def print_my_digits_table(names, labels, preds, conf):
    """Печатает таблицу результатов; ошибочные предсказания помечаются ``<-- ошибка``.

    Args:
        names: имена файлов.
        labels: истинные метки.
        preds: предсказанные классы.
        conf: уверенность модели.
    """
    print(f"\n{'файл':<15}{'истина':<10}{'предсказание':<15}{'уверенность'}")
    for n, t, p, c in zip(names, labels, preds, conf):
        mark = '' if t == p else '  <-- ошибка'
        print(f"{n:<15}{t.item():<10}{p.item():<15}{c.item():.3f}{mark}")
