# получение эмбеддингов
import torch


@torch.no_grad()
def get_embeddings(model, device, loader):
    # на вход принимает модель, девайс на котором было обучение и лоадер, на выход дает эмбеддинги как numpy-массивы
    model.eval()
    embs, preds, targets = [], [], []
    for data, target in loader:
        e = model.features(data.to(device))           # эмбеддинг картинки
        pred = model.classifier(e).argmax(dim=1)      # предсказанный класс
        embs.append(e.cpu())
        preds.append(pred.cpu())
        targets.append(target)
    return torch.cat(embs).numpy(), torch.cat(preds).numpy(), torch.cat(targets).numpy()
