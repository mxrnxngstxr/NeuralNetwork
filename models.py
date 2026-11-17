# модели MLP и CNN.

# строение: features -> эмбеддинг -> classifier.
# model.features(x) - даёт эмбеддинг картинки,
# model.classifier(e) - превращает эмбеддинг в 10 логитов.
# embedding_dim = None - обычная сеть;
# embedding_dim = 2 - сеть с координатами в инпуте для графиков эмбеддингов
from torch import nn


class Classifier(nn.Module):
    def __init__(self, features, feature_dim, embedding_dim=None):
        super().__init__()
        layers = list(features)
        if embedding_dim is not None:
            layers.append(nn.Linear(feature_dim, embedding_dim))
            feature_dim = embedding_dim
        self.embedding_dim = embedding_dim
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(feature_dim, 10)

    def forward(self, image):
        return self.classifier(self.features(image))


class MLP(Classifier):
    def __init__(self, embedding_dim=None):
        features = [
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        ]
        super().__init__(features, feature_dim=64, embedding_dim=embedding_dim)


class CNN(Classifier):
    def __init__(self, embedding_dim=None):
        features = [
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),  # (16, 28, 28)
            nn.MaxPool2d(2),    # (16, 14, 14)
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), # (32, 14, 14)
            nn.MaxPool2d(2),    # (32, 7, 7)
            nn.Flatten(),   # 1568
            nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
        ]
        super().__init__(features, feature_dim=128, embedding_dim=embedding_dim)
