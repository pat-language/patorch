"""DNA with patorch: 1,024-nucleotide fragments classified as bacterial
chromosome, plasmid or phage, by a frugal nucleotide-level network: an
embedding of the 5 codes, three Conv1d layers that shorten the sequence
16-fold (GELU), one transformer block (self-attention, 4 heads, and a
GELU MLP, each after a LayerNorm, with residuals), a LayerNorm, the mean
over positions, then a linear layer to the 3 classes. Adam, batches of
64, on the CPU or the GPU; the test accuracy and the seconds of each
epoch.

    tools/dna_data.sh data/dnaclass                 # RefSeq, once
    patc examples/dna.pat -o dna --release
    ./dna prep data/dnaclass [per class] [epochs]   # the fragments
    ./dna train gpu [epochs] [data dir]               # or: cpu

`prep` streams the three FASTA files (patorch.fasta) and samples each
class's fragments evenly along its sequences (per class, about the
number asked for), leaving out those with more than 1% N. Train and
test are split by genus (the host's, for a plasmid or a phage): the
genera whose name hashes to 0 mod 5 are the test set, so no genus is
on both sides. It writes the fragments (uint8 codes), their labels, and
the order of every epoch's batches, which bench/dna_torch.py reads too:
both train on the same batches.
"""

from std.gpu import GpuError
from std.crypto import sha256, encode_utf8
from patorch.tensor import ACT_GELU, Tensor, zeros, from_array, to_gpu, to_cpu, argmax_rows, argmax_rows_into, gather_rows
from patorch.autograd import Graph, Var, PROFILE, PROF_MS, prof_mark
from patorch.nn import Params, Linear, linear, Conv1d, conv1d, Embedding, embedding, LayerNorm, layer_norm, SelfAttention, self_attention, rng, Rng
from patorch.optim import Adam
from patorch.gpu import use_gpu, end_step, GPU
from patorch.fasta import open_fasta, genus_of, unknown_share

# a fragment's length
FRAG = 1024
# the first convolution's padding, at each end
PAD = 4
CLASSES = ["chromosome", "plasmid", "phage"]

class Net:
    """The network.

    emb: the nucleotide embedding (5 x 32).
    c1: Conv1d 32 to 64, window 9 (the length kept: the fragments come
        with 4 positions of index -1 at each end, which the embedding
        makes zero vectors, the padding of PyTorch's Conv1d(padding=4)).
    c2: Conv1d 64 to 128, window 4, stride 4.
    c3: Conv1d 128 to 128, window 4, stride 4 (1,024 to 64 positions).
    n1: the LayerNorm before the attention.
    att: the self-attention (128, 4 heads).
    n2: the LayerNorm before the MLP.
    m1: the MLP's first layer (128 to 256).
    m2: its second (256 to 128).
    n3: the final LayerNorm.
    out: the classifier (128 to 3).
    """
    emb: Embedding
    c1: Conv1d
    c2: Conv1d
    c3: Conv1d
    n1: LayerNorm
    att: SelfAttention
    n2: LayerNorm
    m1: Linear
    m2: Linear
    n3: LayerNorm
    out: Linear

    def forward(self, g: var Graph, ps: list[Var], idx: Tensor) -> Var:
        """The logits.

        g: the tape.
        ps: the parameters on the tape.
        idx: a batch of fragments' codes (B x (4 + 1024 + 4), float32, -1
            at the ends).
        returns: B x 3.
        """
        var bb = idx.shape[0]
        var e = self.emb.forward(g, ps, idx)
        var h = self.c1.forward_act(g, ps, e, ACT_GELU)
        h = self.c2.forward_act(g, ps, h, ACT_GELU)
        h = self.c3.forward_act(g, ps, h, ACT_GELU)
        h = g.add(h, self.att.forward(g, ps, self.n1.forward(g, ps, h)))
        var ll = g.shape(h)[1]
        var flat = g.reshape(self.n2.forward(g, ps, h), [bb * ll, 128])
        var mlp = self.m2.forward(g, ps, g.gelu(self.m1.forward(g, ps, flat)))
        h = g.add(h, g.reshape(mlp, [bb, ll, 128]))
        var pooled = g.scale(g.sum_to(self.n3.forward(g, ps, h), [bb, 1, 128]), 1.0 / float(ll))
        return self.out.forward(g, ps, g.reshape(pooled, [bb, 128]))

def net(params: var Params) -> Net:
    """The network, its parameters initialized as PyTorch's layers do (in
    the order bench/dna_torch.py lists them).

    params: the store.
    returns: the network.
    """
    var r = rng(0)
    var emb = embedding(params, 5, 32, r)
    var c1 = conv1d(params, 32, 64, 9, 1, 0, r)
    var c2 = conv1d(params, 64, 128, 4, 4, 0, r)
    var c3 = conv1d(params, 128, 128, 4, 4, 0, r)
    var n1 = layer_norm(params, 128)
    var att = self_attention(params, 128, 4, r)
    var n2 = layer_norm(params, 128)
    var m1 = linear(params, 128, 256, r)
    var m2 = linear(params, 256, 128, r)
    var n3 = layer_norm(params, 128)
    var out = linear(params, 128, 3, r)
    return Net(emb, c1, c2, c3, n1, att, n2, m1, m2, n3, out)

# ---------------------------------------------------------------- prep

def is_test(genus: str) -> bool:
    """Is a genus on the test side?

    genus: the genus.
    returns: its name's SHA-256 is 0 mod 5 (its first byte).
    """
    return int(sha256(encode_utf8(genus))[0]) % 5 == 0

def total_length(path: str) -> int throws IoError:
    """The nucleotides of a FASTA file's records of at least FRAG.

    path: the file.
    returns: their sum.
    throws IoError: the file.
    """
    var n = 0
    var f = open_fasta(path)
    for rec in f:
        if len(rec.codes) >= FRAG:
            n += len(rec.codes)
    return n

def sample(
    path: str,
    label: int,
    per_class: int,
    r: var Rng,
    xs: var list[list[ndarray[uint8, 1]]],
    ys: var list[list[int]],
) throws IoError:
    """A class's fragments: windows FRAG long, one every `stride`
    nucleotides from a random offset in each record (stride: the
    class's length over the number asked, at least FRAG), those with
    more than 1% N left out; appended to the train or test side by
    genus.

    path: the class's FASTA.
    label: its class.
    per_class: about how many fragments.
    r: the generator of the offsets.
    xs: the fragments of each side (0 train, 1 test).
    ys: their labels.
    throws IoError: the file.
    """
    var stride = max(FRAG, total_length(path) / per_class)
    var f = open_fasta(path)
    for rec in f:
        var n = len(rec.codes)
        if n < FRAG:
            continue
        var side = 1 if is_test(genus_of(rec.header)) else 0
        var p = r.randint(stride)
        while p + FRAG <= n:
            if unknown_share(rec.codes, p, FRAG) <= 0.01:
                xs[side].append(rec.codes[p:p + FRAG].clone())
                ys[side].append(label)
            p += stride

def save_side(dir: str, name: str, xs: list[ndarray[uint8, 1]], ys: list[int]) throws IoError:
    """One side's fragments and labels as .npy (uint8 N x FRAG, float32
    N).

    dir: the data directory.
    name: "train" or "test".
    xs: the fragments.
    ys: the labels.
    throws IoError: writing.
    """
    var n = xs.len()
    var x: ndarray[uint8, 2] = ndarray((n, FRAG), uint8(0))
    var y: ndarray[float32, 1] = ndarray(n, float32(0.0))
    for i in range(n):
        x[i, :] = xs[i]
        y[i] = float32(ys[i])
    save_npy(dir + "/" + name + "_x.npy", x)?
    save_npy(dir + "/" + name + "_y.npy", y)?

def prep(dir: str, per_class: int, epochs: int) throws IoError:
    """The fragments, their split and every epoch's order, written to the
    data directory.

    dir: the data directory (chromosome, plasmid and phage .fna.gz).
    per_class: about how many fragments per class.
    epochs: the epochs whose orders are drawn.
    throws IoError: reading or writing.
    """
    var r = rng(2)
    var xs: list[list[ndarray[uint8, 1]]] = [[], []]
    var ys: list[list[int]] = [[], []]
    for c in range(CLASSES.len()):
        var t0 = perf_counter()
        sample(dir + "/" + CLASSES[c] + ".fna.gz", c, per_class, r, xs, ys)
        print(CLASSES[c], "seconds", perf_counter() - t0)
    for side in range(2):
        var counts = [0, 0, 0]
        for y in ys[side]:
            counts[y] += 1
        print(
            "train" if side == 0 else "test",
            xs[side].len(),
            "fragments; per class",
            counts[0],
            counts[1],
            counts[2],
        )
    save_side(dir, "train", xs[0], ys[0])
    save_side(dir, "test", xs[1], ys[1])
    # every epoch's order of the training fragments
    var n = xs[0].len()
    var orders: ndarray[int32, 2] = ndarray((epochs, n), int32(0))
    for e in range(epochs):
        var idx: list[int] = []
        for i in range(n):
            idx.append(i)
        r.shuffle(idx)
        for i in range(n):
            orders[e, i] = int32(idx[i])
    save_npy(dir + "/orders.npy", orders)?

# ---------------------------------------------------------------- train

def confusion(m: Net, params: var Params, x: Tensor, y: ndarray[float32, 1]) -> list[int]:
    """The test fragments' confusion matrix, 256 at a time (on the GPU,
    every batch's predictions into one buffer, read once).

    m: the network.
    params: its parameters.
    x: the fragments (on the parameters' device).
    y: the labels.
    returns: counts[3 true + predicted], the classes in CLASSES' order.
    """
    var n = x.shape[0]
    var idx: list[int] = []
    for i in range(n):
        idx.append(i)
    var preds = to_gpu(zeros([n]), true) if x.is_gpu() else zeros([n])
    var lo = 0
    while lo < n:
        var hi = min(lo + 256, n)
        var g = Graph()
        var ps = params.on(g)
        var logits = g.value(m.forward(g, ps, gather_rows(x, idx, lo, hi)))
        params.back(g)
        if x.is_gpu():
            argmax_rows_into(logits, preds, lo)
        else:
            var p = argmax_rows(logits)
            for r in range(hi - lo):
                preds.data[lo + r] = float32(p[r])
        end_step()
        lo = hi
    var got = to_cpu(preds)
    var counts = [0, 0, 0, 0, 0, 0, 0, 0, 0]
    for i in range(n):
        counts[3 * int(y[i]) + int(got.data[i])] += 1
    return counts

def codes_tensor(a: ndarray[uint8, 2]) -> Tensor:
    """Fragments' codes as a float32 tensor (an embedding's indices), PAD
    positions of -1 at each end (zero vectors: the first convolution's
    padding).

    a: N x FRAG codes.
    returns: the tensor (N x (FRAG + 2 PAD)), on the CPU.
    """
    var n = len(a)
    var w = FRAG + 2 * PAD
    var f: ndarray[float32, 1] = ndarray(n * w, float32(-1.0))
    var flat = a.reshape((n * FRAG,))
    for i in range(n):
        for j in range(FRAG):
            f[i * w + PAD + j] = float32(flat[i * FRAG + j])
    return from_array(f, [n, w])

def train(on_gpu: bool, epochs: int, dir: str) throws IoError, GpuError:
    """Train and report.

    on_gpu: on the GPU (else the CPU).
    epochs: the epochs (at most prep's).
    dir: the data directory.
    throws IoError: the data is missing.
    throws GpuError: no GPU.
    """
    var xtr: ndarray[uint8, 2] = load_npy(dir + "/train_x.npy")?
    var ytr: ndarray[float32, 1] = load_npy(dir + "/train_y.npy")?
    var xte: ndarray[uint8, 2] = load_npy(dir + "/test_x.npy")?
    var yte: ndarray[float32, 1] = load_npy(dir + "/test_y.npy")?
    var orders: ndarray[int32, 2] = load_npy(dir + "/orders.npy")?
    var n = len(xtr)
    var x = codes_tensor(xtr)
    var y = from_array(ytr, [n])
    var xt = codes_tensor(xte)
    var params = Params()
    var m = net(params)
    if on_gpu:
        print(use_gpu())
        params.to_gpu()
        x = to_gpu(x, true)
        y = to_gpu(y, true)
        xt = to_gpu(xt, true)
    print(
        "device",
        "gpu" if on_gpu else "cpu",
        "parameters",
        params.count(),
        "train",
        n,
        "test",
        len(xte),
    )
    var opt = Adam(lr = 0.001)
    var bs = 64
    for ep in range(epochs):
        var t0 = perf_counter()
        var idx: list[int] = []
        for i in range(n):
            idx.append(int(orders[ep, i]))
        var lo = 0
        var total = 0.0
        var seen = 0
        var step = 0
        while lo < n:
            var hi = min(lo + bs, n)
            var g = Graph()
            var ps = params.on(g)
            var loss = g.cross_entropy(
                m.forward(g, ps, gather_rows(x, idx, lo, hi)),
                gather_rows(y, idx, lo, hi),
            )
            var grads = g.backward(loss)
            params.back(g)
            opt.step(params, ps, grads)
            # the loss read every 50 steps (a read waits for the GPU)
            if step % 50 == 0:
                total += g.value(loss).item()
                seen += 1
            end_step()
            step += 1
            lo = hi
        var t1 = perf_counter()
        var conf = confusion(m, params, xt, yte)
        var acc = float(conf[0] + conf[4] + conf[8]) / float(len(yte))
        print(
            "epoch",
            ep + 1,
            "loss",
            total / float(seen),
            "test accuracy",
            acc,
            "train seconds",
            t1 - t0,
            "test seconds",
            perf_counter() - t1,
        )
        if ep == epochs - 1:
            # each class's fragments: how many were classified as each
            for c in range(3):
                print(
                    "  true",
                    CLASSES[c],
                    "predicted",
                    CLASSES[0],
                    conf[3 * c],
                    CLASSES[1],
                    conf[3 * c + 1],
                    CLASSES[2],
                    conf[3 * c + 2],
                )

def profile(steps: int, dir: str) throws IoError, GpuError:
    """A training step's GPU time by node kind (forward, backward), over
    steps on the GPU: each node waited for (patorch.autograd.PROFILE).

    steps: the steps profiled (after 3 unprofiled).
    dir: the data directory.
    throws IoError: the data is missing.
    throws GpuError: no GPU.
    """
    var xtr: ndarray[uint8, 2] = load_npy(dir + "/test_x.npy")?
    var ytr: ndarray[float32, 1] = load_npy(dir + "/test_y.npy")?
    var n = 64 * (steps + 3)
    print(use_gpu())
    var x = to_gpu(codes_tensor(xtr[0:n, :].clone()), true)
    var y = to_gpu(from_array(ytr[0:n].clone(), [n]), true)
    var idx: list[int] = []
    for i in range(n):
        idx.append(i)
    var params = Params()
    var m = net(params)
    params.to_gpu()
    var opt = Adam(lr = 0.001)
    var other = 0.0
    for step in range(steps + 3):
        PROFILE[0] = step >= 3
        var t0 = perf_counter()
        prof_mark()
        var g = Graph()
        var ps = params.on(g)
        var loss = g.cross_entropy(
            m.forward(g, ps, gather_rows(x, idx, 64 * step, 64 * step + 64)),
            gather_rows(y, idx, 64 * step, 64 * step + 64),
        )
        prof_mark()
        var grads = g.backward(loss)
        params.back(g)
        var t1 = perf_counter()
        opt.step(params, ps, grads)
        end_step()
        if step >= 3:
            GPU[0].flush()
            other += (perf_counter() - t1) * 1000.0
    PROFILE[0] = false
    var total = other
    for k in range(PROF_MS.len()):
        total += PROF_MS[k]
    for k in range(PROF_MS.len()):
        if PROF_MS[k] > 0.0:
            print(
                "backward" if k >= 100 else "forward",
                "kind",
                k % 100,
                "ms/step",
                PROF_MS[k] / float(steps),
            )
    print("optimizer ms/step", other / float(steps), "total ms/step", total / float(steps))

def main() throws IoError, GpuError:
    """prep or train, from the arguments.

    throws IoError: the data.
    throws GpuError: no GPU (train gpu).
    """
    var args = argv()
    var home = "data/dnaclass"
    if args.len() > 0 and args[0] == "profile":
        profile(20, args[1] if args.len() > 1 else home)
        return
    if args.len() > 0 and args[0] == "prep":
        var dir = args[1] if args.len() > 1 else home
        var per = args[2].parse_int().unwrap() if args.len() > 2 else 50000
        var ep = args[3].parse_int().unwrap() if args.len() > 3 else 10
        prep(dir, per, ep)
        return
    var on_gpu = args.len() > 1 and args[1] == "gpu"
    var epochs = args[2].parse_int().unwrap() if args.len() > 2 else 5
    var dir = args[3] if args.len() > 3 else home
    train(on_gpu, epochs, dir)
