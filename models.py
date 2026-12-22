"""Модели классификации MNIST: перцептрон (MLP), свёрточная сеть (CNN) и Vision Transformer (ViT).

Все модели построены по одной схеме ``features -> эмбеддинг -> classifier``:

    * ``model.features(x)``   - превращает картинку в вектор признаков (эмбеддинг);
    * ``model.classifier(e)`` - превращает эмбеддинг в 10 логитов.

``embedding_dim=None`` - обычная сеть. ``embedding_dim=2`` - в конец ``features``
добавляется линейный слой размерности 2, и его выход можно нарисовать на
плоскости (задача 1.6, см. ``embeddings.py``).
"""
import torch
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


class PatchEmbedding(nn.Module):
    """Режет картинку на патчи, проецирует их в токены, добавляет CLS-токен и позиции.

    Свёртка с ``kernel_size = stride = patch_size`` - это одна и та же линейная
    проекция, применённая к каждому непересекающемуся патчу.

    Args:
        patch_size: сторона квадратного патча в пикселях.
        dim: размерность токена.
    """

    def __init__(self, patch_size, dim):
        super().__init__()
        num_patches = (28 // patch_size) ** 2
        self.proj = nn.Conv2d(1, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, image):
        """(B, 1, 28, 28) -> (B, num_patches + 1, dim)."""
        tokens = self.proj(image).flatten(2).transpose(1, 2)      # (B, N, dim)
        cls = self.cls_token.expand(len(image), -1, -1)           # (B, 1, dim)
        return torch.cat([cls, tokens], dim=1) + self.pos_embedding


class MultiHeadSelfAttention(nn.Module):
    """Многоголовое self-attention: ``softmax(Q K^T / sqrt(d_head)) V``.

    Args:
        dim: размерность токена.
        heads: число голов (``dim`` должен делиться на ``heads``).
    """

    def __init__(self, dim, heads):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} не делится на heads={heads}")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)    # Q, K, V всех голов одним слоем
        self.out = nn.Linear(dim, dim)        # смешивает выходы голов

    def forward(self, x):
        """Применяет attention к токенам.

        Args:
            x: токены формы (B, N, dim).

        Returns:
            Пара ``(выход (B, N, dim), веса внимания (B, heads, N, N))``.
        """
        B, N, dim = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)                      # каждый (B, heads, N, head_dim)
        scores = q @ k.transpose(-2, -1) / self.head_dim ** 0.5   # (B, heads, N, N)
        weights = scores.softmax(dim=-1)                          # каждая строка в сумме даёт 1
        out = (weights @ v).transpose(1, 2).reshape(B, N, dim)    # склеиваем головы
        return self.out(out), weights


class EncoderBlock(nn.Module):
    """Блок трансформера (pre-norm): attention и MLP, каждый с residual-связью.

    Args:
        dim: размерность токена.
        heads: число голов внимания.
        mlp_dim: ширина скрытого слоя MLP.
    """

    def __init__(self, dim, heads, mlp_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = MultiHeadSelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim))

    def forward(self, x, return_attention=False):
        """(B, N, dim) -> (B, N, dim); при ``return_attention=True`` ещё и веса внимания."""
        attended, weights = self.attention(self.norm1(x))
        x = x + attended
        x = x + self.mlp(self.norm2(x))
        return (x, weights) if return_attention else x


class ClassToken(nn.Module):
    """Оставляет из всей последовательности только CLS-токен: (B, N, dim) -> (B, dim)."""

    def forward(self, x):
        return x[:, 0]


class ViT(Classifier):
    """Vision Transformer: патчи 4x4 (49 штук) + CLS -> ``depth`` блоков -> [эмбеддинг] -> 10.

    Args:
        embedding_dim: размерность дополнительного слоя эмбеддинга или ``None``.
        patch_size: сторона патча (28 должно делиться на неё).
        dim: размерность токена.
        depth: число блоков энкодера.
        heads: число голов внимания.
        mlp_dim: ширина скрытого слоя MLP внутри блока.
    """

    def __init__(self, embedding_dim=None, patch_size=4, dim=64, depth=4, heads=4, mlp_dim=128):
        features = [
            PatchEmbedding(patch_size, dim),                          # (50, 64)
            *[EncoderBlock(dim, heads, mlp_dim) for _ in range(depth)],
            nn.LayerNorm(dim),
            ClassToken(),                                             # 64
        ]
        super().__init__(features, feature_dim=dim, embedding_dim=embedding_dim)

    def attention_maps(self, image):
        """Карты внимания CLS-токена на патчи.

        Args:
            image: батч картинок (B, 1, 28, 28).

        Returns:
            Пара ``(heads, rollout)``: ``heads`` (B, heads, 7, 7) - внимание каждой
            головы последнего блока; ``rollout`` (B, 7, 7) - attention rollout
            (Abnar & Zuidema, 2020): внимание, прослеженное через все блоки
            с учётом residual-связей.
        """
        x, rollout = image, None
        for layer in self.features:
            if isinstance(layer, EncoderBlock):
                x, weights = layer(x, return_attention=True)
                identity = torch.eye(weights.shape[-1], device=weights.device)
                step = 0.5 * weights.mean(dim=1) + 0.5 * identity     # residual = единичная матрица
                rollout = step if rollout is None else step @ rollout
            else:
                x = layer(x)
        side = int((weights.shape[-1] - 1) ** 0.5)
        heads = weights[:, :, 0, 1:].reshape(len(image), -1, side, side)
        return heads, rollout[:, 0, 1:].reshape(len(image), side, side)
