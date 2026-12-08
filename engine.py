# обучение и оценка модели
import sys
import torch
from torch import nn
from tqdm import tqdm
from config import DEVICE, NUM_EPOCHS, OPTIMIZER, LEARNING_RATES


def train(model, device, train_loader, optimizer, epoch, criterion, name=''):
    # одна эпоха обучения, возвращает средний loss за 1 эпоху
    model.train()
    epoch_loss = 0
    pbar = tqdm(train_loader, desc=f"{name} epoch {epoch}".strip(), file=sys.stdout)
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss_val = criterion(output, target)

        loss_val.backward()
        optimizer.step()
        epoch_loss += loss_val.item()
        pbar.set_postfix_str(f"loss: {epoch_loss / (batch_idx + 1):.3f}")

    return epoch_loss / len(train_loader)


def test(model, device, test_loader):
    # accuracy
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            prediction = model(data).argmax(dim=1)
            correct += (prediction == target).sum().item()
    return correct / len(test_loader.dataset)

def get_optimizer(name, params, lr):
    # создаёт оптимизатор по имени
    factories = {
        'adam': lambda: torch.optim.Adam(params, lr=lr),
        'adamw': lambda: torch.optim.AdamW(params, lr=lr),
        'rmsprop': lambda: torch.optim.RMSprop(params, lr=lr),
        'sgd': lambda: torch.optim.SGD(params, lr=lr),
        'sgd_momentum': lambda: torch.optim.SGD(params, lr=lr, momentum=0.9),
    }
    if name not in factories:
        raise ValueError(f"Неизвестный оптимизатор '{name}'. Доступны: {list(factories)}")
    return factories[name]()


def fit(model, train_loader, num_epochs=NUM_EPOCHS, lr=None, device=DEVICE, name='',
        optimizer_name=OPTIMIZER):
    # гоняет train столько, сколько эпох указано
    lr = lr if lr is not None else LEARNING_RATES[optimizer_name]
    optimizer = get_optimizer(optimizer_name, model.parameters(), lr)
    criterion = nn.CrossEntropyLoss()
    return [train(model, device, train_loader, optimizer, epoch, criterion, name)
            for epoch in range(1, num_epochs + 1)]
