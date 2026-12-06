"""Багатошаровий перцептрон на NumPy (ReLU + softmax + SGD з momentum).

Реалізація повторює архітектуру з методички (Keras Dense):
вхід 784 -> приховані шари -> 10 виходів.
"""

from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, sizes: list[int], seed: int = 42) -> None:
        self.sizes = sizes
        self.rng = np.random.default_rng(seed)
        self.params: list[list[np.ndarray]] = []
        self.velocity: list[list[np.ndarray]] = []
        for i in range(len(sizes) - 1):
            scale = np.sqrt(2.0 / sizes[i])
            w = (self.rng.standard_normal((sizes[i], sizes[i + 1])) * scale).astype(np.float32)
            b = np.zeros(sizes[i + 1], dtype=np.float32)
            self.params.append([w, b])
            self.velocity.append([np.zeros_like(w), np.zeros_like(b)])
        self.activations: list[np.ndarray] = []

    # ------------------------------------------------------------------
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.activations = [x]
        h = x
        last = len(self.params) - 1
        for i, (w, b) in enumerate(self.params):
            z = h @ w + b
            h = z if i == last else np.maximum(z, 0.0)
            self.activations.append(h)
        return h

    def predict(self, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
        result = []
        for start in range(0, len(x), batch_size):
            result.append(self.forward(x[start:start + batch_size]).argmax(axis=1))
        return np.concatenate(result)

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> float:
        pred = self.predict(x)
        return float((pred == y).mean())

    # ------------------------------------------------------------------
    def train_epoch(self, x, y, batch_size: int, lr: float, momentum: float) -> float:
        order = self.rng.permutation(len(x))
        total_loss = 0.0
        for start in range(0, len(x), batch_size):
            idx = order[start:start + batch_size]
            xb, yb = x[idx], y[idx]
            probs = self.forward(xb)
            probs = np.clip(probs, 1e-9, 1.0)
            total_loss += float(-np.log(probs[np.arange(len(yb)), yb]).sum())

            onehot = np.zeros_like(probs)
            onehot[np.arange(len(yb)), yb] = 1.0
            delta = (probs - onehot) / len(yb)

            grads: list[tuple[int, np.ndarray, np.ndarray]] = []
            for i in range(len(self.params) - 1, -1, -1):
                w, _ = self.params[i]
                h_prev = self.activations[i]
                dw = h_prev.T @ delta
                db = delta.sum(axis=0)
                grads.append((i, dw, db))
                if i > 0:
                    delta = (delta @ w.T) * (h_prev > 0)

            for i, dw, db in grads:
                self.velocity[i][0] = momentum * self.velocity[i][0] - lr * dw
                self.velocity[i][1] = momentum * self.velocity[i][1] - lr * db
                self.params[i][0] += self.velocity[i][0]
                self.params[i][1] += self.velocity[i][1]

        return total_loss / len(x)
