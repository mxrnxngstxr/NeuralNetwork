# мои почеркушки
import os
import torch
from PIL import Image, ImageOps, ImageStat
from config import MY_DIGITS_DIR
from data import transform

def load_my_image(path):
    img = Image.open(path).convert('L')              # в оттенки серого
    if ImageStat.Stat(img).mean[0] > 127:            # светлый фон -> инвертирование
        img = ImageOps.invert(img)                   # проверка чтобы белая цифра на черном фоне была
    img = img.resize((28, 28), Image.LANCZOS)   # приводим к размеру MNIST
    return transform(img)                            # ToTensor + Normalize, как для MNIST


def predict_my_digits(model, device, folder=MY_DIGITS_DIR):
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
    print(f"\n{'файл':<15}{'истина':<10}{'предсказание':<15}{'уверенность'}")
    for n, t, p, c in zip(names, labels, preds, conf):
        mark = '' if t == p else '  <-- ошибка'
        print(f"{n:<15}{t.item():<10}{p.item():<15}{c.item():.3f}{mark}")
