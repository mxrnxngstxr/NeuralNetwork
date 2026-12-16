"""Демо на Gradio: нарисуйте цифру мышкой (или пальцем), и обученная модель скажет, что это за цифра.

Приложение берёт веса моделей из ``results/<оптимизатор>_<aug|noaug>/<модель>.pth``
(их создаёт ``main.py``), поэтому сначала нужно обучить модели. В выпадающем списке
можно выбрать модель и сравнить, например, CNN с аугментациями и без них.

Предобработка рисунка повторяет MNIST: цифра обрезается по рамке, вписывается в
квадрат 20x20 и центрируется в 28x28 по центру масс. Справа показывается то, что
реально видит модель (28x28).

Зависимости:
    torch, torchvision, albumentations, gradio (остальное см. requirements.txt)

Установка (через uv):
    uv venv
    source .venv/bin/activate
    uv pip install -r requirements.txt

Запуск (из корня репозитория):
    python app.py
    python app.py --port 7861 --share    # --share даёт временную публичную ссылку

После запуска приложение доступно по адресу:
    http://localhost:7860
"""
import argparse
import glob
import os
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from config import RESULTS_DIR
from data import transform
from models import MLP, CNN

# имя файла с весами -> конструктор модели (-2D = модель со слоем эмбеддинга размерности 2)
MODEL_FACTORIES = {
    'MLP': lambda: MLP(),
    'CNN': lambda: CNN(),
    'MLP-2D': lambda: MLP(embedding_dim=2),
    'CNN-2D': lambda: CNN(embedding_dim=2),
}
DEFAULT_CHOICE = 'adam_aug / CNN'   # какую модель выбрать по умолчанию, если веса есть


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
    model.load_state_dict(torch.load(path, map_location='cpu'))
    return model.eval()


def sketch_to_gray(sketch):
    """Превращает значение виджета Sketchpad в картинку в оттенках серого.

    Виджет может отдавать словарь со слоями (ключ ``composite``) или сразу
    массив; прозрачные пиксели считаются белым фоном.

    Args:
        sketch: значение из ``gr.Sketchpad``.

    Returns:
        ``PIL.Image`` в режиме ``L`` или ``None``, если рисунка нет.
    """
    if sketch is None:
        return None
    if isinstance(sketch, dict):
        sketch = sketch.get('composite')
        if sketch is None:
            return None
    img = Image.fromarray(np.asarray(sketch).astype(np.uint8))
    if img.mode in ('RGBA', 'LA'):                    # кладём на белый фон
        bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert('RGBA'))
    return img.convert('L')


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


def predict(sketch, choice, checkpoints):
    """Классифицирует нарисованную цифру выбранной моделью.

    Args:
        sketch: значение из ``gr.Sketchpad``.
        choice: ключ выбранной модели в ``checkpoints``.
        checkpoints: словарь ``{подпись: путь к весам}`` из ``find_checkpoints``.

    Returns:
        Кортеж ``(вероятности, картинка 28x28)``: словарь ``{'0': p0, ..., '9': p9}``
        для ``gr.Label`` и то, что увидела модель. Для пустого холста - ``(None, None)``.
    """
    gray = sketch_to_gray(sketch)
    img = preprocess(gray) if gray is not None else None
    if img is None:
        return None, None
    model = load_model(checkpoints[choice])
    with torch.no_grad():
        probs = torch.softmax(model(transform(img).unsqueeze(0)), dim=1)[0]
    return {str(i): float(p) for i, p in enumerate(probs)}, img.resize((140, 140), Image.NEAREST)


def build_demo(checkpoints):
    """Собирает интерфейс Gradio.

    Args:
        checkpoints: словарь ``{подпись: путь к весам}`` из ``find_checkpoints``.

    Returns:
        Объект ``gradio.Blocks``.
    """
    import gradio as gr

    default = DEFAULT_CHOICE if DEFAULT_CHOICE in checkpoints else next(iter(checkpoints))
    with gr.Blocks(title="Распознавание цифр") as demo:
        gr.Markdown("## Нарисуйте цифру от 0 до 9\nМодель угадывает её сразу после того, как вы отпустите кнопку мыши.")
        with gr.Row():
            with gr.Column():
                sketch = gr.Sketchpad(label="Холст", canvas_size=(280, 280),
                                      brush=gr.Brush(default_size=16, colors=["#000000"], color_mode="fixed"))
                choice = gr.Dropdown(list(checkpoints), value=default, label="Модель (запуск / архитектура)")
            with gr.Column():
                label = gr.Label(num_top_classes=3, label="Предсказание")
                seen = gr.Image(label="Что видит модель (28x28)", width=160, height=160,
                                interactive=False, show_download_button=False)
        fn = lambda s, c: predict(s, c, checkpoints)
        sketch.change(fn, [sketch, choice], [label, seen])
        choice.change(fn, [sketch, choice], [label, seen])
    return demo


def main():
    """Разбирает аргументы командной строки и запускает приложение."""
    parser = argparse.ArgumentParser(description="Gradio-демо: распознавание нарисованной цифры")
    parser.add_argument('--results', default=RESULTS_DIR, help="Папка с результатами (по умолчанию results/)")
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--share', action='store_true', help="Создать временную публичную ссылку")
    args = parser.parse_args()

    checkpoints = find_checkpoints(args.results)
    if not checkpoints:
        raise SystemExit(f"В {args.results} не найдено весов (*.pth). Сначала запустите: python main.py")
    build_demo(checkpoints).launch(server_port=args.port, share=args.share)


if __name__ == '__main__':
    main()
