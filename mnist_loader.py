"""Читання файлів MNIST у форматі IDX."""

from __future__ import annotations

import gzip
import struct

import numpy as np


def load_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Невірний magic number для зображень: {magic}")
        buf = f.read(count * rows * cols)
    return np.frombuffer(buf, dtype=np.uint8).reshape(count, rows * cols)


def load_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Невірний magic number для міток: {magic}")
        buf = f.read(count)
    return np.frombuffer(buf, dtype=np.uint8)


def load_mnist(data_dir: str = "data") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train = load_images(f"{data_dir}/train-images-idx3-ubyte.gz")
    y_train = load_labels(f"{data_dir}/train-labels-idx1-ubyte.gz")
    x_test = load_images(f"{data_dir}/t10k-images-idx3-ubyte.gz")
    y_test = load_labels(f"{data_dir}/t10k-labels-idx1-ubyte.gz")
    return x_train, y_train, x_test, y_test
