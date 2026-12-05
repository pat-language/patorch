"""PyTorch's side of examples/dna.pat: the same network (attention by
F.scaled_dot_product_attention, PyTorch's fused path), optimizer, batch
size and batches (the epochs' orders from `dna prep`), the dataset on
the device, the loss read every 50 steps; the test accuracy and the
seconds of each epoch's training and test.

    python3 bench/dna_torch.py mps [epochs] [data dir]   # or: cpu, cuda
"""
import sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
d = sys.argv[3] if len(sys.argv) > 3 else "data/dnaclass"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(5, 32)
        self.c1 = nn.Conv1d(32, 64, 9, padding=4)
        self.c2 = nn.Conv1d(64, 128, 4, stride=4)
        self.c3 = nn.Conv1d(128, 128, 4, stride=4)
        self.n1 = nn.LayerNorm(128)
        self.q, self.k, self.v, self.o = (nn.Linear(128, 128) for _ in range(4))
        self.n2 = nn.LayerNorm(128)
        self.m1 = nn.Linear(128, 256)
        self.m2 = nn.Linear(256, 128)
        self.n3 = nn.LayerNorm(128)
        self.out = nn.Linear(128, 3)

    def heads(self, z):
        b, l, _ = z.shape
        return z.reshape(b, l, 4, 32).transpose(1, 2)

    def forward(self, idx):
        h = self.emb(idx).transpose(1, 2)
        h = F.gelu(self.c1(h), approximate="tanh")
        h = F.gelu(self.c2(h), approximate="tanh")
        h = F.gelu(self.c3(h), approximate="tanh").transpose(1, 2)
        b, l, _ = h.shape
        n = self.n1(h)
        a = F.scaled_dot_product_attention(self.heads(self.q(n)), self.heads(self.k(n)), self.heads(self.v(n)))
        h = h + self.o(a.transpose(1, 2).reshape(b, l, 128))
        h = h + self.m2(F.gelu(self.m1(self.n2(h)), approximate="tanh"))
        return self.out(self.n3(h).mean(1))


torch.manual_seed(0)
xtr = torch.tensor(np.load(f"{d}/train_x.npy").astype(np.int32)).to(dev)
ytr = torch.tensor(np.load(f"{d}/train_y.npy")).long().to(dev)
xte = torch.tensor(np.load(f"{d}/test_x.npy").astype(np.int32)).to(dev)
yte = torch.tensor(np.load(f"{d}/test_y.npy")).long().to(dev)
orders = torch.tensor(np.load(f"{d}/orders.npy").astype(np.int64)).to(dev)
m = Net().to(dev)
print("device", dev, "parameters", sum(p.numel() for p in m.parameters()), "train", len(xtr), "test", len(xte))
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
for ep in range(epochs):
    t0 = time.perf_counter()
    m.train()
    total, seen = 0.0, 0
    for step, lo in enumerate(range(0, len(xtr), 64)):
        idx = orders[ep, lo:lo + 64]
        loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            total += loss.item()
            seen += 1
    if dev.type == "mps":
        torch.mps.synchronize()
    t1 = time.perf_counter()
    m.eval()
    with torch.no_grad():
        pred = torch.cat([m(xte[i:i + 256]).argmax(1) for i in range(0, len(xte), 256)]).cpu().numpy()
    t2 = time.perf_counter()
    conf = np.bincount(3 * yte.cpu().numpy() + pred, minlength=9).reshape(3, 3)
    print("epoch", ep + 1, "loss", total / seen, "test accuracy", np.trace(conf) / len(xte),
          "train seconds", t1 - t0, "test seconds", t2 - t1)
    if ep == epochs - 1:
        for c, name in enumerate(["chromosome", "plasmid", "phage"]):
            print("  true", name, "predicted", " ".join(f"{n} {conf[c, j]}" for j, n in enumerate(["chromosome", "plasmid", "phage"])))
