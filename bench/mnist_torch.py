"""PyTorch's side of examples/mnist.pat: the same networks, optimizer,
batch size and epochs, the dataset on the device, the loss read every
50 steps; the test accuracy and seconds per epoch.

    python3 bench/mnist_torch.py mlp cpu [epochs] [data dir]   # or: cnn, mps, cuda
"""
import sys, time
import numpy as np
import torch
import torch.nn as nn

model = sys.argv[1] if len(sys.argv) > 1 else "mlp"
dev = torch.device(sys.argv[2] if len(sys.argv) > 2 else "cpu")
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 5
d = sys.argv[4] if len(sys.argv) > 4 else "data/mnist"
xtr = torch.tensor(np.load(f"{d}/train_x.npy")); ytr = torch.tensor(np.load(f"{d}/train_y.npy")).long()
xte = torch.tensor(np.load(f"{d}/test_x.npy")); yte = torch.tensor(np.load(f"{d}/test_y.npy")).long()
torch.manual_seed(0)
if model == "cnn":
    m = nn.Sequential(
        nn.Unflatten(1, (1, 28, 28)),
        nn.Conv2d(1, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 10),
    )
else:
    m = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))
m = m.to(dev)
xtr, ytr, xte, yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
for ep in range(epochs):
    t0 = time.perf_counter()
    perm = torch.randperm(len(xtr)).to(dev)
    total, seen = 0.0, 0
    for step, lo in enumerate(range(0, len(xtr), 128)):
        idx = perm[lo:lo + 128]
        loss = nn.functional.cross_entropy(m(xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            total += loss.item(); seen += 1
    with torch.no_grad():
        acc = sum((m(xte[i:i + 1000]).argmax(1) == yte[i:i + 1000]).sum().item() for i in range(0, len(xte), 1000)) / len(xte)
    print("epoch", ep + 1, "loss", total / seen, "test accuracy", acc, "seconds", time.perf_counter() - t0)
