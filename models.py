"""Модели классификации MNIST: многослойный перцептрон (MLP) и свёрточная сеть (CNN).

Обе модели построены по одной схеме ``features -> эмбеддинг -> classifier``:

    * ``model.features(x)``   - превращает картинку в вектор признаков (эмбеддинг);
    * ``model.classifier(e)`` - превращает эмбеддинг в 10 логитов.

``embedding_dim=None`` - обычная сеть. ``embedding_dim=2`` - в конец ``features``
добавляется линейный слой размерности 2, и его выход можно нарисовать на
плоскости (задача 1.6, см. ``embeddings.py``).
"""
from torch import nn


class Classifier(nn.Module):
    """Базовый классификатор: блок признаков, (необязательный) слой эмбеддинга и линейный классификатор.

    Args:
        features: список слоёв, которые превращают картинку в вектор признаков.
        feature_dim: размерность выхода ``features``.
        embedding_dim: если задан, после ``features`` добавляется ``nn.Linear(feature_dim, embedding_dim)``,
            и классификатор работает уже с этим эмбеддингом; ``None`` - без такого слоя.
    """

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
        """Возвращает логиты 10 классов.

        Args:
            image: батч картинок формы (B, 1, 28, 28).

        Returns:
            Тензор логитов формы (B, 10).
        """
        return self.classifier(self.features(image))


class MLP(Classifier):
    """Многослойный перцептрон: 784 -> 256 -> 128 -> 64 (ReLU) -> [эмбеддинг] -> 10.

    Args:
        embedding_dim: размерность дополнительного слоя эмбеддинга или ``None``.
    """

    def __init__(self, embedding_dim=None):
        features = [
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        ]
        super().__init__(features, feature_dim=64, embedding_dim=embedding_dim)


class CNN(Classifier):
    """Свёрточная сеть: 2 блока Conv-ReLU-MaxPool, затем Linear(1568, 128) -> [эмбеддинг] -> 10.

    Args:
        embedding_dim: размерность дополнительного слоя эмбеддинга или ``None``.
    """

    def __init__(self, embedding_dim=None):
        features = [
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),   # (16, 28, 28)
            nn.MaxPool2d(2),                                         # (16, 14, 14)
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),  # (32, 14, 14)
            nn.MaxPool2d(2),                                         # (32, 7, 7)
            nn.Flatten(),                                            # 1568
            nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
        ]
        super().__init__(features, feature_dim=128, embedding_dim=embedding_dim)
