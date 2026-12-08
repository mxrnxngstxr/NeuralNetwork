# mnist
import numpy as np
import albumentations as A
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from config import (DATA_PATH, MNIST_MEAN, MNIST_STD,
                   TRAIN_BATCH_SIZE, TEST_BATCH_SIZE, USE_AUGMENTATION)

transform = transforms.Compose([
   transforms.ToTensor(),
   transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
])

train_aug = A.Compose([
   A.Affine(rotate=(-15, 15),              # поворот на ±15°
            translate_percent=(-0.1, 0.1), # сдвиг до 10%
            scale=(0.9, 1.1),              # масштаб ±10%
            p=0.7),
   A.ElasticTransform(alpha=30, sigma=4, p=0.2),  # лёгкие «волны», имитируют почерк
   A.Normalize(mean=MNIST_MEAN, std=MNIST_STD, max_pixel_value=255.0),
   A.ToTensorV2(),                           # (H, W) -> тензор (1, H, W)
])

class AlbumentationsMNIST(Dataset):
   # обёртка: берёт MNIST без transform и применяет albumentations
   def __init__(self, base, aug):
       self.base = base
       self.aug = aug

   @property
   def data(self):
       return self.base.data

   @property
   def targets(self):
       return self.base.targets

   def __len__(self):
       return len(self.base)

   def __getitem__(self, idx):
       img, label = self.base[idx]
       img = np.array(img)
       img = self.aug(image=img)['image']
       return img, label

def denormalize(t): # денормализация в отрезок [0, 1] для графиков
   return t * MNIST_STD + MNIST_MEAN


def get_loaders(): # лоадер для mnist
   if USE_AUGMENTATION:
       raw_train = datasets.MNIST(root=DATA_PATH, train=True, download=True)  # без transform
       train_dataset = AlbumentationsMNIST(raw_train, train_aug)
   else:
       train_dataset = datasets.MNIST(root=DATA_PATH, train=True, transform=transform, download=True)
   test_dataset = datasets.MNIST(root=DATA_PATH, train=False, transform=transform, download=True)
   train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
   test_loader = DataLoader(test_dataset, batch_size=TEST_BATCH_SIZE)
   return train_dataset, train_loader, test_loader
