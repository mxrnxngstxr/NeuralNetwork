"""Демо на Gradio: интерфейс, который обращается к моделям через FastAPI.

Сами модели работают на сервере (``api.py``), здесь torch не нужен.

Запуск::

    python api.py                                   # на машине с моделями
    python app.py --api http://192.168.1.50:8000    # IP этой машины

Интерфейс откроется на http://localhost:7860
"""
import argparse
import base64
import io
import os

import numpy as np
import requests
from PIL import Image

# Gradio проверяет свой локальный адрес через httpx, а тот берёт системный прокси (VPN и т.п.),
# который может оборвать соединение. Поэтому локальные адреса идут напрямую.
os.environ['NO_PROXY'] = ','.join(filter(None, [os.environ.get('NO_PROXY'), 'localhost,127.0.0.1']))
os.environ['no_proxy'] = os.environ['NO_PROXY']

DEFAULT_API = os.environ.get('API_URL', 'http://127.0.0.1:8000')
DEFAULT_CHOICE = 'adam_aug / CNN'   # какую модель выбрать по умолчанию, если она есть
TIMEOUT = 30                        # секунд на ответ сервера

session = requests.Session()
session.trust_env = False           # не пускать запросы к локальным IP через системный прокси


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


def fetch_models(api_url):
    """Запрашивает у сервера список доступных моделей."""
    response = session.get(f'{api_url}/models', timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()['models']


def from_base64(data):
    """Декодирует PNG из base64 в ``PIL.Image``; ``None`` остаётся ``None``."""
    return None if data is None else Image.open(io.BytesIO(base64.b64decode(data)))


def predict(sketch, choice, api_url):
    """Отправляет рисунок на сервер и готовит ответ для виджетов.

    Args:
        sketch: значение из ``gr.Sketchpad``.
        choice: имя модели.
        api_url: адрес сервера, например ``http://192.168.1.50:8000``.

    Returns:
        Кортеж ``(вероятности, картинка 28x28, внимание)``;
        для пустого холста - ``(None, None, None)``.

    Raises:
        requests.RequestException: сервер недоступен или вернул ошибку.
    """
    gray = sketch_to_gray(sketch)
    if gray is None or gray.getextrema()[0] == 255:    # пустой холст - не дёргаем сервер
        return None, None, None
    buf = io.BytesIO()
    gray.save(buf, format='PNG')
    response = session.post(f'{api_url}/predict', data={'model': choice},
                            files={'file': ('digit.png', buf.getvalue(), 'image/png')},
                            timeout=TIMEOUT)
    response.raise_for_status()
    result = response.json()
    if result['probabilities'] is None:
        return None, None, None
    label = {str(i): p for i, p in enumerate(result['probabilities'])}
    return label, from_base64(result['seen']), from_base64(result['attention'])


def build_demo(models, api_url):
    """Собирает интерфейс Gradio.

    Args:
        models: список имён моделей с сервера.
        api_url: адрес сервера.

    Returns:
        Объект ``gradio.Blocks``.
    """
    import gradio as gr

    default = DEFAULT_CHOICE if DEFAULT_CHOICE in models else models[0]
    with gr.Blocks(title="Распознавание цифр") as demo:
        gr.Markdown("## Нарисуйте цифру от 0 до 9\nМодель угадывает её сразу после того, как вы отпустите кнопку мыши.")
        with gr.Row():
            with gr.Column():
                sketch = gr.Sketchpad(label="Холст", canvas_size=(280, 280),
                                      brush=gr.Brush(default_size=16, colors=["#000000"], color_mode="fixed"))
                choice = gr.Dropdown(models, value=default, label="Модель (запуск / архитектура)")
            with gr.Column():
                label = gr.Label(num_top_classes=3, label="Предсказание")
                seen = gr.Image(label="Что видит модель (28x28)", width=160, height=160,
                                interactive=False, show_download_button=False)
                attention = gr.Image(label="Внимание ViT", width=160, height=160,
                                     interactive=False, show_download_button=False)

        def fn(s, c):
            try:
                return predict(s, c, api_url)
            except requests.RequestException as error:
                raise gr.Error(f"Ошибка запроса к {api_url}: {error}")

        sketch.change(fn, [sketch, choice], [label, seen, attention])
        choice.change(fn, [sketch, choice], [label, seen, attention])
    return demo


def main():
    """Разбирает аргументы командной строки и запускает интерфейс."""
    parser = argparse.ArgumentParser(description="Gradio-демо: распознавание нарисованной цифры")
    parser.add_argument('--api', default=DEFAULT_API, help="Адрес сервера моделей, http://IP:порт")
    parser.add_argument('--host', default='127.0.0.1', help="0.0.0.0 - открыть интерфейс по сети")
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--share', action='store_true', help="Создать временную публичную ссылку")
    args = parser.parse_args()

    api_url = args.api.rstrip('/')
    if '://' not in api_url:
        api_url = 'http://' + api_url
    try:
        models = fetch_models(api_url)
    except requests.RequestException as error:
        raise SystemExit(f"Сервер {api_url} недоступен: {error}\nЗапустите на нём: python api.py")
    if not models:
        raise SystemExit("На сервере нет весов (*.pth). Сначала запустите там: python main.py")
    build_demo(models, api_url).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == '__main__':
    main()
