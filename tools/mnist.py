"""The data of examples/mnist.pat and bench/mnist_torch.py: MNIST (LeCun,
Cortes and Burges) downloaded from a public mirror and written as .npy
files into DIR:

    train_x.npy, test_x.npy   float32, one row of 784 pixels per image,
                              scaled to [0, 1]
    train_y.npy, test_y.npy   float32, the digit

    python3 tools/mnist.py [DIR]      (default data/mnist; needs NumPy)

MIRROR (an environment variable) replaces the mirror's base URL; the
four files are the original idx files, gzipped.
"""
import gzip
import os
import sys
import urllib.request

import numpy as np

base = os.environ.get("MIRROR", "https://storage.googleapis.com/cvdf-datasets/mnist/")
d = sys.argv[1] if len(sys.argv) > 1 else "data/mnist"
os.makedirs(d, exist_ok=True)


def idx(name):
    path = os.path.join(d, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(base + name, path)
    with gzip.open(path, "rb") as f:
        raw = f.read()
    dims = raw[3]
    shape = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * dims).reshape(shape)


for part, prefix in (("train", "train"), ("test", "t10k")):
    x = idx(f"{prefix}-images-idx3-ubyte.gz")
    y = idx(f"{prefix}-labels-idx1-ubyte.gz")
    np.save(os.path.join(d, f"{part}_x.npy"), (x.reshape(len(x), 784).astype(np.float32) / np.float32(255.0)))
    np.save(os.path.join(d, f"{part}_y.npy"), y.astype(np.float32))
    print(part, len(x), "images")
