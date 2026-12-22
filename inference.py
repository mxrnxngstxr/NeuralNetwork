"""Работа с обученными моделями: поиск весов, предобработка рисунка и предсказание.

Используется сервером ``api.py``; от Gradio не зависит.
"""
import glob
import os
from functools import lru_cache

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageOps, ImageStat

from config import RESULTS_DIR
from data import transform
from models import MLP, CNN, ViT

# имя файла с весами -> конструктор модели (-2D = модель со слоем эмбеддинга размерности 2)
MODEL_FACTORIES = {
    'MLP': lambda: MLP(),
    'CNN': lambda: CNN(),
    'ViT': lambda: ViT(),
    'MLP-2D': lambda: MLP(embedding_dim=2),
    'CNN-2D': lambda: CNN(embedding_dim=2),
    'ViT-2D': lambda: ViT(embedding_dim=2),
}


def find_checkpoints(results_dir=RESULTS_DIR):
    """Ищет сохранённые веса моделей в папке результатов.

    Args:
        results_dir: корневая папка результатов (``results/``).

    Returns:
        Словарь ``{'adam_aug / CNN': 'results/adam_aug/CNN.pth', ...}``; пустой,
        если ни одних подходящих весов не найдено.
    """
    found = {}
    for path in sorted(glob.glob(os.path.join(results_dir, '*', '*.pth'))):
        model_name = os.path.splitext(os.path.basename(path))[0]
        if model_name in MODEL_FACTORIES:
            run = os.path.basename(os.path.dirname(path))
            found[f'{run} / {model_name}'] = path
    return found


@lru_cache(maxsize=None)
def load_model(path):
    """Создаёт модель по имени файла и загружает в неё веса (результат кэшируется).

    Args:
        path: путь к файлу ``<модель>.pth``.

    Returns:
        Модель в режиме eval на CPU.
    """
    model_name = os.path.splitext(os.path.basename(path))[0]
    model = MODEL_FACTORIES[model_name]()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def preprocess(gray):
    """Приводит рисунок к формату MNIST: белая цифра на чёрном фоне, 28x28, по центру масс.

    Шаги: инверсия (рисуем тёмным по светлому) -> обрезка по рамке цифры ->
    масштаб длинной стороны до 20 пикселей с сохранением пропорций ->
    размещение на холсте 28x28 так, чтобы центр масс был в центре.

    Args:
        gray: ``PIL.Image`` в режиме ``L`` с тёмной цифрой на светлом фоне.

    Returns:
        ``PIL.Image`` 28x28 или ``None``, если на холсте ничего не нарисовано.
    """
    arr = 255 - np.asarray(gray, dtype=np.uint8)      # белая цифра на чёрном
    ys, xs = np.where(arr > 30)
    if len(ys) == 0:
        return None
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = arr.shape
    scale = 20 / max(h, w)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))   # (ширина, высота)
    digit = np.asarray(Image.fromarray(arr).resize(new_size, Image.LANCZOS), dtype=np.float32)

    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - digit.shape[0]) // 2, (28 - digit.shape[1]) // 2
    canvas[top:top + digit.shape[0], left:left + digit.shape[1]] = digit
    ys, xs = np.indices(canvas.shape)                 # сдвиг по центру масс, как в MNIST
    cy, cx = (ys * canvas).sum() / canvas.sum(), (xs * canvas).sum() / canvas.sum()
    canvas = np.roll(canvas, (round(13.5 - cy), round(13.5 - cx)), axis=(0, 1))
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))


def attention_overlay(model, img, batch):
    """Накладывает attention rollout на картинку 28x28.

    Args:
        model: ``models.ViT`` в режиме eval.
        img: ``PIL.Image`` 28x28, которую видит модель.
        batch: она же после нормировки, (1, 1, 28, 28).

    Returns:
        ``PIL.Image`` 140x140 в цвете: чем краснее патч, тем больше внимания.
    """
    with torch.no_grad():
        _, rollout = model.attention_maps(batch)
    heat = rollout[0] / rollout[0].max()
    heat = np.asarray(Image.fromarray(heat.numpy()).resize((140, 140), Image.BILINEAR))
    color = matplotlib.colormaps['jet'](heat)[..., :3] * 255
    digit = np.asarray(img.resize((140, 140), Image.NEAREST).convert('RGB'), dtype=np.float32)
    return Image.fromarray((0.5 * digit + 0.5 * color).astype(np.uint8))


def predict(image, path):
    """Классифицирует цифру на картинке моделью с указанными весами.

    Args:
        image: ``PIL.Image`` с цифрой (тёмной на светлом фоне или наоборот).
        path: путь к файлу весов из ``find_checkpoints``.

    Returns:
        Кортеж ``(вероятности, картинка 28x28, внимание)``: список из 10 чисел,
        то, что увидела модель, и карта внимания (``None`` для моделей без
        attention). Если на картинке ничего не нарисовано - ``(None, None, None)``.
    """
    if image.mode in ('RGBA', 'LA', 'P'):              # прозрачное считаем белым фоном
        rgba = image.convert('RGBA')
        image = Image.alpha_composite(Image.new('RGBA', rgba.size, (255, 255, 255, 255)), rgba)
    gray = image.convert('L')
    if ImageStat.Stat(gray).mean[0] <= 127:            # тёмный фон -> инвертируем
        gray = ImageOps.invert(gray)
    img = preprocess(gray)
    if img is None:
        return None, None, None
    model = load_model(path)
    batch = transform(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)[0]
    attention = attention_overlay(model, img, batch) if isinstance(model, ViT) else None
    return probs.tolist(), img.resize((140, 140), Image.NEAREST), attention
