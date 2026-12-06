"""Завантаження набору MNIST (файли IDX у форматі .gz)."""

from __future__ import annotations

import os
import urllib.request

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz": "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz": "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz": "t10k-labels-idx1-ubyte.gz",
}


def download(data_dir: str = "data") -> None:
    os.makedirs(data_dir, exist_ok=True)
    for name in FILES:
        dest = os.path.join(data_dir, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            print(f"[OK] {name} вже завантажено")
            continue
        url = BASE_URL + name
        print(f"[..] Завантаження {url}")
        urllib.request.urlretrieve(url, dest)
        size = os.path.getsize(dest)
        print(f"[OK] {name}: {size / 1024 / 1024:.1f} МБ")


if __name__ == "__main__":
    download()
