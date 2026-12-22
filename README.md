# Нейронные сети: MNIST и PINN

Лабораторная работа №3 (PyTorch):

- распознавание рукописных цифр моделями MLP, CNN и ViT;
- решение уравнения теплопроводности с помощью PINN.

Теория, результаты и выводы — в `Отчет.pdf`.

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Обучение

```bash
python main.py        # MNIST: MLP, CNN, ViT
python pinn_main.py   # PINN
```

Настройки лежат в `config.py`, результаты сохраняются в `results/`.

## Демо

Запустите в двух терминалах:

```bash
python api.py    # сервер моделей (FastAPI), порт 8000
python app.py    # интерфейс (Gradio), http://localhost:7860
```

Если сервер на другом компьютере: `python app.py --api http://IP_СЕРВЕРА:8000`.
На машине только с интерфейсом достаточно `pip install -r requirements-client.txt`.
Документация API: http://localhost:8000/docs
