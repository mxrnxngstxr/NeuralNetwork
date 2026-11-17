# mnist
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from config import (DATA_PATH, MNIST_MEAN, MNIST_STD,
                   TRAIN_BATCH_SIZE, TEST_BATCH_SIZE)

transform = transforms.Compose([
   transforms.ToTensor(),
   transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
])


def denormalize(t): # денормализация в отрезок [0, 1] для графиков
   return t * MNIST_STD + MNIST_MEAN


def get_loaders(): # лоадер для mnist
   train_dataset = datasets.MNIST(root=DATA_PATH, train=True, transform=transform, download=True)
   test_dataset = datasets.MNIST(root=DATA_PATH, train=False, transform=transform, download=True)
   train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
   test_loader = DataLoader(test_dataset, batch_size=TEST_BATCH_SIZE)
   return train_dataset, train_loader, test_loader
