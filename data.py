"""Данные MNIST: загрузчики, нормировка и аугментации (albumentations).

Если ``config.USE_AUGMENTATION = True``, обучающая выборка отдаётся через
обёртку ``AlbumentationsMNIST``: при каждом обращении к примеру применяется
случайный поворот/сдвиг/масштаб и лёгкая эластичная деформация. Тестовая
выборка никогда не аугментируется.
"""
import numpy as np
import albumentations as A
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from config import (DATA_PATH, MNIST_MEAN, MNIST_STD,
                    TRAIN_BATCH_SIZE, TEST_BATCH_SIZE, USE_AUGMENTATION)

# Обычная предобработка (без аугментаций): PIL -> тензор [0, 1] -> нормировка.
# Используется для теста и для «своих» цифр.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
])

# Аугментации для обучения; в конце та же нормировка, что и в ``transform``.
train_aug = A.Compose([
    A.Affine(rotate=(-15, 15),               # поворот на ±15°
             translate_percent=(-0.1, 0.1),  # сдвиг до 10%
             scale=(0.9, 1.1),               # масштаб ±10%
             p=0.7),
    A.ElasticTransform(alpha=30, sigma=4, p=0.2),  # лёгкие «волны», имитируют почерк
    A.Normalize(mean=MNIST_MEAN, std=MNIST_STD, max_pixel_value=255.0),
    A.ToTensorV2(),                          # (H, W) -> тензор (1, H, W)
])


class AlbumentationsMNIST(Dataset):
    """Обёртка над MNIST, применяющая аугментации albumentations.

    Базовый датасет должен быть создан без ``transform`` (отдаёт PIL-картинки).
    Свойства ``data`` и ``targets`` проброшены наружу, чтобы можно было
    рисовать исходные (неаугментированные) примеры.

    Args:
        base: датасет ``torchvision.datasets.MNIST`` без transform.
        aug: пайплайн ``albumentations.Compose``.
    """

    def __init__(self, base, aug):
        self.base = base
        self.aug = aug

    @property
    def data(self):
        """Исходные картинки базового датасета (тензор N x 28 x 28, uint8)."""
        return self.base.data

    @property
    def targets(self):
        """Метки классов базового датасета."""
        return self.base.targets

    def __len__(self):
        """Число примеров в датасете."""
        return len(self.base)

    def __getitem__(self, idx):
        """Возвращает аугментированную картинку и метку по индексу.

        Аугментация случайна: повторный вызов с тем же ``idx`` даст другую картинку.

        Args:
            idx: индекс примера.

        Returns:
            Пара ``(тензор (1, 28, 28), метка)``.
        """
        img, label = self.base[idx]
        img = np.array(img)
        img = self.aug(image=img)['image']
        return img, label


def denormalize(t):
    """Возвращает нормированную картинку в диапазон [0, 1] (для графиков).

    Args:
        t: тензор, нормированный через ``MNIST_MEAN`` и ``MNIST_STD``.

    Returns:
        Тензор той же формы со значениями пикселей в [0, 1].
    """
    return t * MNIST_STD + MNIST_MEAN


def get_loaders():
    """Создаёт датасеты и загрузчики MNIST (при необходимости скачивает данные).

    Обучающая выборка аугментируется, если ``USE_AUGMENTATION = True``;
    тестовая всегда только нормируется.

    Returns:
        Кортеж ``(train_dataset, train_loader, test_loader)``.
    """
    if USE_AUGMENTATION:
        raw_train = datasets.MNIST(root=DATA_PATH, train=True, download=True)  # без transform
        train_dataset = AlbumentationsMNIST(raw_train, train_aug)
    else:
        train_dataset = datasets.MNIST(root=DATA_PATH, train=True, transform=transform, download=True)
    test_dataset = datasets.MNIST(root=DATA_PATH, train=False, transform=transform, download=True)
    train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=TEST_BATCH_SIZE)
    return train_dataset, train_loader, test_loader
