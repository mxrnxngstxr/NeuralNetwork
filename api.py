"""FastAPI-сервер с моделями распознавания цифр.

Запуск (на машине, где лежат веса)::

    python api.py                      # слушает 0.0.0.0:8000
    python api.py --port 9000

Эндпоинты:
    * ``GET  /models``  - список доступных моделей;
    * ``POST /predict`` - картинка (поле ``file``) и имя модели (поле ``model``).

Интерактивная документация: ``http://<ip>:8000/docs``.
"""
import argparse
import base64
import io
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from config import RESULTS_DIR
from inference import find_checkpoints, predict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_UPLOAD = 5 * 1024 * 1024   # максимальный размер картинки, байт


def to_base64(img):
    """Кодирует ``PIL.Image`` в PNG base64; ``None`` остаётся ``None``."""
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def create_app(results_dir=os.path.join(BASE_DIR, RESULTS_DIR)):
    """Создаёт приложение FastAPI для весов из ``results_dir``."""
    app = FastAPI(title="Распознавание цифр")
    checkpoints = find_checkpoints(results_dir)

    @app.get('/models')
    def models():
        return {'models': list(checkpoints)}

    # обычная def (не async): FastAPI выполнит её в пуле потоков и не заблокирует сервер
    @app.post('/predict')
    def predict_digit(file: UploadFile = File(...), model: str = Form(...)):
        if model not in checkpoints:
            raise HTTPException(404, f"Неизвестная модель: {model}")
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Слишком большой файл")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (OSError, Image.DecompressionBombError):
            raise HTTPException(400, "Файл не является картинкой")

        probs, seen, attention = predict(image, checkpoints[model])
        return {
            'prediction': None if probs is None else probs.index(max(probs)),
            'probabilities': probs,
            'seen': to_base64(seen),
            'attention': to_base64(attention),
        }

    return app


app = create_app()   # для запуска через ``uvicorn api:app``


def main():
    """Разбирает аргументы командной строки и запускает сервер."""
    import uvicorn

    parser = argparse.ArgumentParser(description="API моделей распознавания цифр")
    parser.add_argument('--host', default='0.0.0.0', help="0.0.0.0 - доступ по сети")
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--results', default=os.path.join(BASE_DIR, RESULTS_DIR))
    args = parser.parse_args()

    server = create_app(args.results)
    uvicorn.run(server, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
