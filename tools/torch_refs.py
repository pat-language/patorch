"""patorch's reference values: for each op, inputs and what PyTorch
computes, forward and backward (tests/data/<op>_*.npy).

    python3 tools/torch_refs.py      (from the repository root)

Each case: inputs a (and b), a weighting r of the output's shape; the
expected output y = op(a, b), and the gradients of sum(y * r) with
respect to a and b. PyTorch 2.15 made the checked-in files.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

os.makedirs("tests/data", exist_ok=True)
rs = np.random.RandomState(0)


def t(shape, lo=-2.0, hi=2.0):
    return torch.tensor(rs.uniform(lo, hi, size=shape).astype(np.float32), requires_grad=True)


def save(name, arrays):
    for k, v in arrays.items():
        a = np.asarray(v.detach().numpy() if hasattr(v, "detach") else v, dtype=np.float32)
        np.save(f"tests/data/{name}_{k}.npy", a.reshape(1) if a.ndim == 0 else a)


def case(name, fn, a, b=None, labels=None):
    y = fn(a, b) if b is not None else fn(a)
    r = torch.tensor(rs.uniform(-1, 1, size=tuple(y.shape)).astype(np.float32))
    (y * r).sum().backward()
    out = {"a": a, "y": y, "r": r, "ga": a.grad}
    if b is not None:
        out["b"] = b
        out["gb"] = b.grad
    save(name, out)


case("add", lambda a, b: a + b, t((4, 5)), t((4, 5)))
case("add_row", lambda a, b: a + b, t((4, 5)), t((5,)))
case("sub_col", lambda a, b: a - b, t((4, 5)), t((4, 1)))
case("mul_bcast", lambda a, b: a * b, t((3, 1, 4)), t((2, 4)))
case("div", lambda a, b: a / b, t((4, 5)), t((4, 5), 0.5, 2.0))
case("mm", lambda a, b: a @ b, t((6, 4)), t((4, 3)))
case("relu", F.relu, t((5, 7)))
case("sigmoid", torch.sigmoid, t((5, 7)))
case("tanh", torch.tanh, t((5, 7)))
case("exp", torch.exp, t((5, 7)))
case("log", torch.log, t((5, 7), 0.1, 3.0))
case("square", lambda a: a * a, t((5, 7)))
case("sum", torch.sum, t((5, 7)))
case("mean", torch.mean, t((5, 7)))
case("reshape", lambda a: a.reshape(7, 5), t((5, 7)))

# linear: x (n x in), w (out x in), bias
x, w, bb = t((6, 4)), t((3, 4)), t((3,))
y = F.linear(x, w, bb)
r = torch.tensor(rs.uniform(-1, 1, size=(6, 3)).astype(np.float32))
(y * r).sum().backward()
save("linear", {"x": x, "w": w, "bias": bb, "y": y, "r": r, "gx": x.grad, "gw": w.grad, "gbias": bb.grad})

# cross entropy (mean) over 8 samples of 5 classes
z = t((8, 5))
lab = torch.tensor(rs.randint(0, 5, size=8))
loss = F.cross_entropy(z, lab)
loss.backward()
save("cross_entropy", {"z": z, "labels": lab.float(), "loss": loss.reshape(1), "gz": z.grad})

# mse
p, q = t((4, 3)), t((4, 3))
loss = F.mse_loss(p, q)
loss.backward()
save("mse", {"p": p, "q": q, "loss": loss.reshape(1), "gp": p.grad, "gq": q.grad})

# one Adam step and one SGD-momentum step on a fixed gradient sequence
w0 = rs.uniform(-1, 1, size=(5,)).astype(np.float32)
gseq = rs.uniform(-1, 1, size=(3, 5)).astype(np.float32)
for name, mk in [
    ("adam", lambda ps: torch.optim.Adam(ps, lr=0.01)),
    ("adamw", lambda ps: torch.optim.AdamW(ps, lr=0.01, weight_decay=0.1)),
    ("sgd", lambda ps: torch.optim.SGD(ps, lr=0.1, momentum=0.9, weight_decay=0.01)),
]:
    wt = torch.tensor(w0.copy(), requires_grad=True)
    opt = mk([wt])
    for k in range(3):
        opt.zero_grad()
        wt.grad = torch.tensor(gseq[k])
        opt.step()
    save(name, {"w0": w0, "g": gseq, "w": wt})
# convolutions (stride 1, padding 0; stride 2, padding 1) and max pooling
# (2 x 2, stride 2; 3 x 3, stride 1): appended after the cases above so
# their draws stay the same
for name, stride, pad in [("conv", 1, 0), ("conv_s2p1", 2, 1)]:
    x, w, bb = t((2, 3, 7, 6)), t((4, 3, 3, 3)), t((4,))
    y = F.conv2d(x, w, bb, stride=stride, padding=pad)
    r = torch.tensor(rs.uniform(-1, 1, size=tuple(y.shape)).astype(np.float32))
    (y * r).sum().backward()
    save(name, {"x": x, "w": w, "bias": bb, "y": y, "r": r, "gx": x.grad, "gw": w.grad, "gbias": bb.grad})
case("maxpool", lambda a: F.max_pool2d(a, 2, 2), t((2, 3, 6, 8)))
case("maxpool_k3s1", lambda a: F.max_pool2d(a, 3, 1), t((2, 2, 5, 6)))
# batch normalization (training on N x C and N x C x H x W, evaluation on
# images, with the running statistics after) and an embedding with
# repeated indices: appended so the draws above stay the same
for name, shape, train in [("bn1d", (6, 4), True), ("bn2d", (3, 4, 5, 6), True), ("bn2d_eval", (3, 4, 5, 6), False)]:
    x, gm, bt = t(shape), t((shape[1],), 0.5, 1.5), t((shape[1],))
    rm = torch.tensor(rs.uniform(-0.5, 0.5, size=shape[1]).astype(np.float32))
    rv = torch.tensor(rs.uniform(0.5, 1.5, size=shape[1]).astype(np.float32))
    rm0, rv0 = rm.clone(), rv.clone()
    y = F.batch_norm(x, rm, rv, gm, bt, training=train, momentum=0.1, eps=1e-5)
    r = torch.tensor(rs.uniform(-1, 1, size=shape).astype(np.float32))
    (y * r).sum().backward()
    save(name, {"x": x, "gamma": gm, "beta": bt, "rm0": rm0, "rv0": rv0, "y": y, "r": r, "gx": x.grad, "ggamma": gm.grad, "gbeta": bt.grad, "rm": rm, "rv": rv})
w = t((7, 5))
idx = torch.tensor([[1, 3, 3, 0], [6, 1, 3, 2]])
y = F.embedding(idx, w)
r = torch.tensor(rs.uniform(-1, 1, size=(2, 4, 5)).astype(np.float32))
(y * r).sum().backward()
save("embedding", {"w": w, "idx": idx.float(), "y": y, "r": r, "gw": w.grad})
# the sequence model's ops: GELU (tanh form), softmax over the last
# dimension, batched products (each operand transposed or not), a
# permutation, a sum over a middle dimension, layer normalization, a 1-D
# convolution on channels-last sequences, and multi-head self-attention:
# appended so the draws above stay the same
case("gelu", lambda a: F.gelu(a, approximate="tanh"), t((5, 7), -4.0, 4.0))
case("softmax", lambda a: F.softmax(a, -1), t((3, 4, 6)))
case("bmm", torch.bmm, t((3, 4, 5)), t((3, 5, 2)))
case("bmm_nt", lambda a, b: torch.bmm(a, b.transpose(1, 2)), t((3, 4, 5)), t((3, 2, 5)))
case("bmm_tn", lambda a, b: torch.bmm(a.transpose(1, 2), b), t((3, 5, 4)), t((3, 5, 2)))
case("bmm_tt", lambda a, b: torch.bmm(a.transpose(1, 2), b.transpose(1, 2)), t((3, 5, 4)), t((3, 2, 5)))
case("permute", lambda a: a.permute(0, 2, 1, 3).contiguous(), t((2, 3, 4, 5)))
case("sum_mid", lambda a: a.sum(1, keepdim=True), t((3, 4, 5)))
x, gm, bt = t((2, 5, 6)), t((6,), 0.5, 1.5), t((6,))
y = F.layer_norm(x, (6,), gm, bt, 1e-5)
r = torch.tensor(rs.uniform(-1, 1, size=(2, 5, 6)).astype(np.float32))
(y * r).sum().backward()
save("layernorm", {"x": x, "gamma": gm, "beta": bt, "y": y, "r": r, "gx": x.grad, "ggamma": gm.grad, "gbeta": bt.grad})
for name, stride, pad in [("conv1d", 1, 1), ("conv1d_s2", 2, 1), ("conv1d_s3p0", 3, 0)]:
    x, w, bb = t((2, 10, 3)), t((4, 3, 3)), t((4,))
    y = F.conv1d(x.transpose(1, 2), w, bb, stride=stride, padding=pad).transpose(1, 2)
    r = torch.tensor(rs.uniform(-1, 1, size=tuple(y.shape)).astype(np.float32))
    (y * r).sum().backward()
    save(name, {"x": x, "w": w, "bias": bb, "y": y, "r": r, "gx": x.grad, "gw": w.grad, "gbias": bb.grad})
# self-attention: x (2 x 5 x 8), 2 heads, the q, k, v and output Linear
# layers' weights and biases
x = t((2, 5, 8), -1.0, 1.0)
ws = [t((8, 8), -0.4, 0.4) for _ in range(4)]
bs = [t((8,), -0.2, 0.2) for _ in range(4)]
def heads(z):
    return z.reshape(2, 5, 2, 4).permute(0, 2, 1, 3).reshape(4, 5, 4)
q, k, v = (heads(F.linear(x, ws[i], bs[i])) for i in range(3))
att = F.softmax(torch.bmm(q, k.transpose(1, 2)) / 2.0, -1)
o = torch.bmm(att, v).reshape(2, 2, 5, 4).permute(0, 2, 1, 3).reshape(2, 5, 8)
y = F.linear(o, ws[3], bs[3])
r = torch.tensor(rs.uniform(-1, 1, size=(2, 5, 8)).astype(np.float32))
(y * r).sum().backward()
out = {"x": x, "y": y, "r": r, "gx": x.grad}
for i, n in enumerate("qkvo"):
    out["w" + n] = ws[i]
    out["b" + n] = bs[i]
    out["gw" + n] = ws[i].grad
    out["gb" + n] = bs[i].grad
save("attention", out)
# Conv1d then GELU (the fused bias and activation): appended so the
# draws above stay the same
x, w, bb = t((2, 10, 3)), t((4, 3, 3)), t((4,))
y = F.gelu(F.conv1d(x.transpose(1, 2), w, bb, stride=1, padding=1), approximate="tanh").transpose(1, 2)
r = torch.tensor(rs.uniform(-1, 1, size=tuple(y.shape)).astype(np.float32))
(y * r).sum().backward()
save("conv1d_gelu", {"x": x, "w": w, "bias": bb, "y": y, "r": r, "gx": x.grad, "gw": w.grad, "gbias": bb.grad})
print("written")
