"""patorch.nn: parameters and layers.

A model's parameters live in one `Params` store; a layer holds the
positions of its own. A forward pass registers them on the tape
(`params.on(g)` gives one `Var` per parameter), so the backward pass's
gradients come back in the store's order for the optimizer.
"""

from tensor import Tensor, zeros, full, numel_of, to_gpu, ACT_NONE, ACT_GELU
from autograd import Graph, Var

class Rng:
    """xoshiro256** seeded by SplitMix64: patorch's initialization and
    dropout draws (the same in every mode and on every machine).

    s0, s1, s2, s3: the state.
    """
    s0: uint64
    s1: uint64
    s2: uint64
    s3: uint64

    def next_u64(var self) -> uint64:
        """The next 64 random bits.

        returns: the bits.
        """
        var r = __rotl(self.s1.wrapping_mul(5), 7).wrapping_mul(9)
        var t = self.s1 << 17
        self.s2 = self.s2 ^ self.s0
        self.s3 = self.s3 ^ self.s1
        self.s1 = self.s1 ^ self.s2
        self.s0 = self.s0 ^ self.s3
        self.s2 = self.s2 ^ t
        self.s3 = __rotl(self.s3, 45)
        return r

    def uniform(var self) -> float:
        """A float in [0, 1).

        returns: the float.
        """
        return float(self.next_u64() >> 11) * 1.1102230246251565e-16

    def randint(var self, n: int) -> int:
        """An int in [0, n) (by the top bits; n far below 2^53).

        n: the bound.
        returns: the int.
        """
        return int(floor(self.uniform() * float(n)))

    def shuffle(var self, xs: var list[int]):
        """Shuffle in place (Fisher-Yates).

        xs: the list.
        """
        var i = xs.len() - 1
        while i > 0:
            var j = self.randint(i + 1)
            var t = xs[i]
            xs[i] = xs[j]
            xs[j] = t
            i -= 1

def rng(seed: int) -> Rng:
    """A generator from a seed (SplitMix64 fills the state).

    seed: the seed (at least 0).
    returns: the generator.
    """
    var x = uint64(seed)
    var s: list[uint64] = []
    for i in range(4):
        x = x.wrapping_add(11400714819323198485)
        var z = x
        z = (z ^ (z >> 30)).wrapping_mul(13787848793156543929)
        z = (z ^ (z >> 27)).wrapping_mul(10723151780598845931)
        s.append(z ^ (z >> 31))
    return Rng(s[0], s[1], s[2], s[3])

def __rotl(x: uint64, k: int) -> uint64:
    """Rotate left.

    x: the bits.
    k: the count.
    returns: the rotated bits.
    """
    return (x << k) | (x >> (64 - k))

def uniform_tensor(shape: list[int], lo: float, hi: float, r: var Rng) -> Tensor:
    """A tensor of uniform draws in [lo, hi).

    shape: the extents.
    lo: the lower end.
    hi: the upper end.
    r: the generator.
    returns: the tensor.
    """
    var t = zeros(shape)
    for i in range(t.numel()):
        t.data[i] = float32(lo + (hi - lo) * r.uniform())
    return t

def normal_tensor(shape: list[int], r: var Rng) -> Tensor:
    """A tensor of standard normal draws (Box-Muller).

    shape: the extents.
    r: the generator.
    returns: the tensor.
    """
    var t = zeros(shape)
    var i = 0
    while i < t.numel():
        var u = max(r.uniform(), 1e-300)
        var a = 6.283185307179586 * r.uniform()
        var rad = sqrt(-2.0 * log(u))
        t.data[i] = float32(rad * cos(a))
        if i + 1 < t.numel():
            t.data[i + 1] = float32(rad * sin(a))
        i += 2
    return t

class Params:
    """A model's parameters, in registration order.

    ts: the tensors.
    """
    ts: list[Tensor] = []

    def add(var self, t: own Tensor) -> int:
        """Register a parameter.

        t: its initial value.
        returns: its position.
        """
        self.ts.append(move t)
        return self.ts.len() - 1

    def to_gpu(var self):
        """Move every parameter to the GPU (kept buffers; use_gpu()
        first)."""
        var ts: list[Tensor] = []
        for t in self.ts:
            ts.append(to_gpu(t, true))
        self.ts = move ts

    def on(var self, g: var Graph) -> list[Var]:
        """Every parameter onto a tape (a forward pass's first step): the
        tape takes them, without a copy, until `back` takes them back.

        g: the tape.
        returns: one Var per parameter, in order.
        """
        var rev: list[Tensor] = []
        while self.ts.len() > 0:
            rev.append(self.ts.pop().unwrap())
        var out: list[Var] = []
        while rev.len() > 0:
            out.append(g.take_param(rev.pop().unwrap()))
        return out

    def back(var self, g: var Graph):
        """Take the parameters back from a tape (after its backward pass,
        before an optimizer's step).

        g: the tape.
        """
        self.ts = g.give_params()

    def count(self) -> int:
        """The number of scalar parameters.

        returns: the total element count.
        """
        var n = 0
        for t in self.ts:
            n += t.numel()
        return n

@copy
class Linear:
    """y = x W^T + b (PyTorch's nn.Linear): W out x in and b initialized
    uniform in +-1/sqrt(in) (PyTorch's kaiming_uniform with a = sqrt(5)).

    w: the weight's position in the store.
    b: the bias's position.
    """
    w: int
    b: int

    def forward(self, g: var Graph, ps: list[Var], x: Var) -> Var:
        """Apply the layer.

        g: the tape.
        ps: the store's nodes on the tape.
        x: n x in.
        returns: n x out.
        """
        return g.linear(x, ps[self.w], ps[self.b])

def linear(params: var Params, n_in: int, n_out: int, r: var Rng) -> Linear:
    """A new Linear layer, its parameters added to the store.

    params: the store.
    n_in: the input features.
    n_out: the output features.
    r: the initialization's generator.
    returns: the layer.
    """
    var bound = 1.0 / sqrt(float(n_in))
    var w = params.add(uniform_tensor([n_out, n_in], -bound, bound, r))
    var b = params.add(uniform_tensor([n_out], -bound, bound, r))
    return Linear(w, b)

class Conv2d:
    """A 2-D convolution (PyTorch's nn.Conv2d, square kernel): weight
    O x C x k x k and bias O, initialized uniform in +-1/sqrt(C k k)
    (PyTorch's kaiming_uniform with a = sqrt(5)).

    w: the weight's position in the store.
    b: the bias's position.
    stride: the step.
    pad: the zeros added on each side.
    """
    w: int
    b: int
    stride: int
    pad: int

    def forward(self, g: var Graph, ps: list[Var], x: Var) -> Var:
        """Apply the layer.

        g: the tape.
        ps: the store's nodes on the tape.
        x: N x C x H x W.
        returns: N x O x ho x wo.
        """
        return g.conv2d(x, ps[self.w], ps[self.b], self.stride, self.pad)

def conv2d(
    params: var Params,
    c_in: int,
    c_out: int,
    k: int,
    stride: int,
    pad: int,
    r: var Rng,
) -> Conv2d:
    """A new Conv2d layer, its parameters added to the store.

    params: the store.
    c_in: the input channels.
    c_out: the output channels.
    k: the kernel's size.
    stride: the step.
    pad: the zeros added on each side.
    r: the initialization's generator.
    returns: the layer.
    """
    var bound = 1.0 / sqrt(float(c_in * k * k))
    var w = params.add(uniform_tensor([c_out, c_in, k, k], -bound, bound, r))
    var b = params.add(uniform_tensor([c_out], -bound, bound, r))
    return Conv2d(w, b, stride, pad)

def dropout_mask(shape: list[int], p: float, r: var Rng) -> Tensor:
    """A dropout mask: each element 0 with probability p, else 1 / (1 - p).

    shape: the extents.
    p: the drop probability.
    r: the generator.
    returns: the mask.
    """
    var t = zeros(shape)
    var keep = float32(1.0 / (1.0 - p))
    for i in range(t.numel()):
        if r.uniform() >= p:
            t.data[i] = keep
    return t

class BatchNorm:
    """Batch normalization of the channels (PyTorch's nn.BatchNorm1d on
    N x C, nn.BatchNorm2d on N x C x H x W): a scale (1) and a shift (0)
    per channel in the store, the running mean (0) and variance (1) in
    the layer.

    gamma: the scale's position in the store.
    beta: the shift's position.
    stats: the running mean and variance.
    momentum: the running statistics' step.
    eps: added to the variance.
    """
    gamma: int
    beta: int
    stats: list[Tensor]
    momentum: float = 0.1
    eps: float = 1e-05

    def forward(var self, g: var Graph, ps: list[Var], x: Var, train: bool) -> Var:
        """Apply the layer (training: the batch's statistics, and the
        running ones updated; else the running ones).

        g: the tape.
        ps: the store's nodes on the tape.
        x: N x C or N x C x H x W.
        train: training.
        returns: x's shape.
        """
        return g.batch_norm(
            x,
            ps[self.gamma],
            ps[self.beta],
            self.stats,
            train,
            self.momentum,
            self.eps,
        )

    def to_gpu(var self):
        """The running statistics to the GPU (with the store's
        to_gpu)."""
        var ts: list[Tensor] = []
        for t in self.stats:
            ts.append(to_gpu(t, true))
        self.stats = move ts

def batch_norm(params: var Params, channels: int) -> BatchNorm:
    """A new BatchNorm layer, its scale and shift added to the store.

    params: the store.
    channels: C.
    returns: the layer.
    """
    var gamma = params.add(full([channels], 1.0))
    var beta = params.add(zeros([channels]))
    return BatchNorm(gamma, beta, [zeros([channels]), full([channels], 1.0)])

class Embedding:
    """A table of vectors looked up by index (PyTorch's nn.Embedding):
    rows x dim, initialized standard normal.

    w: the table's position in the store.
    """
    w: int

    def forward(self, g: var Graph, ps: list[Var], idx: Tensor) -> Var:
        """Look the indices up.

        g: the tape.
        ps: the store's nodes on the tape.
        idx: the indices (float32 integers, on the table's device).
        returns: idx's shape, then dim.
        """
        return g.embedding(ps[self.w], idx)

def embedding(params: var Params, rows: int, dim: int, r: var Rng) -> Embedding:
    """A new Embedding layer, its table added to the store.

    params: the store.
    rows: the number of vectors.
    dim: their width.
    r: the initialization's generator.
    returns: the layer.
    """
    return Embedding(params.add(normal_tensor([rows, dim], r)))

class Conv1d:
    """A 1-D convolution over sequences laid out channels last, B x L x C
    (PyTorch's nn.Conv1d on x.transpose(1, 2), its result transposed
    back): weight O x C x k and bias O, initialized uniform in
    +-1/sqrt(C k) (PyTorch's kaiming_uniform with a = sqrt(5)). The
    windows times the weight (Graph.conv1d: on the GPU, read in place).

    w: the weight's position in the store.
    b: the bias's position.
    k: the window.
    stride: the step.
    pad: the zeros added on each side.
    """
    w: int
    b: int
    k: int
    stride: int
    pad: int

    def forward(self, g: var Graph, ps: list[Var], x: Var) -> Var:
        """Apply the layer.

        g: the tape.
        ps: the store's nodes on the tape.
        x: B x L x C.
        returns: B x Lo x O.
        """
        return self.forward_act(g, ps, x, ACT_NONE)

    def forward_act(self, g: var Graph, ps: list[Var], x: Var, act: int) -> Var:
        """Apply the layer, then an activation (in the bias's pass: GELU
        after a convolution costs no pass of its own).

        g: the tape.
        ps: the store's nodes on the tape.
        x: B x L x C.
        act: tensor.ACT_NONE or ACT_GELU.
        returns: B x Lo x O.
        """
        var ws = g.shape(ps[self.w])
        # the weight in the order (O, K, C): a window is then a run of the
        # sequence
        var wkc = g.reshape(
            g.permute(g.reshape(ps[self.w], [1, ws[0], ws[1], ws[2]]), [0, 1, 3, 2]),
            [ws[0], ws[2] * ws[1]],
        )
        return g.conv1d(x, wkc, ps[self.b], self.k, self.stride, self.pad, act)

def conv1d(
    params: var Params,
    c_in: int,
    c_out: int,
    k: int,
    stride: int,
    pad: int,
    r: var Rng,
) -> Conv1d:
    """A new Conv1d layer, its parameters added to the store.

    params: the store.
    c_in: the input channels.
    c_out: the output channels.
    k: the window.
    stride: the step.
    pad: the zeros added on each side.
    r: the initialization's generator.
    returns: the layer.
    """
    var bound = 1.0 / sqrt(float(c_in * k))
    var w = params.add(uniform_tensor([c_out, c_in, k], -bound, bound, r))
    var b = params.add(uniform_tensor([c_out], -bound, bound, r))
    return Conv1d(w, b, k, stride, pad)

class LayerNorm:
    """Layer normalization over the last dimension (PyTorch's
    nn.LayerNorm(d)): a scale (1) and a shift (0) per feature.

    gamma: the scale's position in the store.
    beta: the shift's position.
    eps: added to the variance.
    """
    gamma: int
    beta: int
    eps: float = 1e-05

    def forward(self, g: var Graph, ps: list[Var], x: Var) -> Var:
        """Apply the layer.

        g: the tape.
        ps: the store's nodes on the tape.
        x: ... x d.
        returns: x's shape.
        """
        return g.layer_norm(x, ps[self.gamma], ps[self.beta], self.eps)

def layer_norm(params: var Params, d: int) -> LayerNorm:
    """A new LayerNorm layer, its scale and shift added to the store.

    params: the store.
    d: the features.
    returns: the layer.
    """
    var gamma = params.add(full([d], 1.0))
    var beta = params.add(zeros([d]))
    return LayerNorm(gamma, beta)

class SelfAttention:
    """Multi-head self-attention over B x L x d (the attention of
    "Attention is all you need", as PyTorch's
    F.scaled_dot_product_attention between Linear projections): per
    head, softmax(q k^T / sqrt(d / heads)) v; the heads concatenated,
    then projected. Four Linear(d, d) layers: q, k, v and the output.

    q: the query projection.
    k: the key projection.
    v: the value projection.
    o: the output projection.
    heads: the head count (dividing d).
    """
    q: Linear
    k: Linear
    v: Linear
    o: Linear
    heads: int

    def __heads(
        self,
        g: var Graph,
        ps: list[Var],
        lin: Linear,
        x2: Var,
        bb: int,
        ll: int,
        d: int,
    ) -> Var:
        """One projection split into its heads.

        g: the tape.
        ps: the store's nodes.
        lin: the projection.
        x2: the input as (B L) x d.
        bb: B.
        ll: L.
        d: the width.
        returns: (B heads) x L x (d / heads).
        """
        var dh = d / self.heads
        var y = g.reshape(lin.forward(g, ps, x2), [bb, ll, self.heads, dh])
        return g.reshape(g.permute(y, [0, 2, 1, 3]), [bb * self.heads, ll, dh])

    def forward(self, g: var Graph, ps: list[Var], x: Var) -> Var:
        """Apply the layer.

        g: the tape.
        ps: the store's nodes on the tape.
        x: B x L x d.
        returns: B x L x d.
        """
        var s = g.shape(x)
        var bb = s[0]
        var ll = s[1]
        var d = s[2]
        var dh = d / self.heads
        var x2 = g.reshape(x, [bb * ll, d])
        var q = self.__heads(g, ps, self.q, x2, bb, ll, d)
        var k = self.__heads(g, ps, self.k, x2, bb, ll, d)
        var v = self.__heads(g, ps, self.v, x2, bb, ll, d)
        var att = g.softmax(g.scale(g.bmm(q, k, false, true), 1.0 / sqrt(float(dh))))
        var o = g.reshape(g.bmm(att, v, false, false), [bb, self.heads, ll, dh])
        var cat = g.reshape(g.permute(o, [0, 2, 1, 3]), [bb * ll, d])
        return g.reshape(self.o.forward(g, ps, cat), [bb, ll, d])

def self_attention(params: var Params, d: int, heads: int, r: var Rng) -> SelfAttention:
    """A new SelfAttention layer, its projections added to the store (q,
    k, v, then the output's; each initialized as nn.Linear).

    params: the store.
    d: the width.
    heads: the head count (dividing d).
    r: the initialization's generator.
    returns: the layer.
    """
    if d % heads != 0:
        panic("ValueError: " + str(heads) + " heads do not divide a width of " + str(d))
    var q = linear(params, d, d, r)
    var k = linear(params, d, d, r)
    var v = linear(params, d, d, r)
    var o = linear(params, d, d, r)
    return SelfAttention(q, k, v, o, heads)
