"""patorch.autograd: reverse-mode differentiation on an explicit tape.

A `Graph` records each operation of a forward pass as a node (its kind,
its inputs, the values its gradient needs, its output); `backward(loss)`
walks the nodes in reverse and returns the gradient of every node, the
parameters' among them. Nodes are named by `Var`s (their position).
The tensors may be on the CPU or the GPU (all of one graph on one): every
operation and its gradient runs on either.
"""

from tensor import Tensor, zeros, full, full_like, binary, unary, grad_of, mm_t, sum_to, scale, sum_all, log_softmax_rows, nll_rows, nll_back, reshape, same_shape, numel_of, im2col, col2im, to_images, from_images, images_bias, embed_rows, embed_back, maxpool, maxpool_back, conv_out, bmm, permute, inverse_axes, softmax_last, softmax_back, layer_norm, layer_norm_back, unfold1d, fold1d, pad_seq, seq_conv, seq_conv_weight_grad, bias_act, bias_act_grad, ACT_NONE, ACT_GELU, OP_ADD, OP_SUB, OP_MUL, OP_DIV, U_NEG, U_EXP, U_LOG, U_RELU, U_SIGMOID, U_TANH, U_SQUARE, U_SQRT, U_GELU, G_RELU, G_SIGMOID, G_TANH, G_GELU
from gpu import GPU, on_gpu

# profiling (a benchmark's switch): with PROFILE[0], every recorded node
# and every node's backward waits for the GPU, and the time since the
# previous one is added to PROF_MS[kind] (forward) or PROF_MS[100 +
# kind] (backward)
var PROFILE: list[bool] = [false]
var PROF_MS: list[float] = []
var PROF_T: list[float] = [0.0]

def __prof(slot: int):
    """Add the time since the last mark to a profile slot (the GPU's work
    waited for).

    slot: the slot (a node kind, plus 100 for its backward).
    """
    if on_gpu():
        GPU[0].flush()
    while PROF_MS.len() < 200:
        PROF_MS.append(0.0)
    var t = perf_counter()
    PROF_MS[slot] = PROF_MS[slot] + (t - PROF_T[0]) * 1000.0
    PROF_T[0] = t

def prof_mark():
    """Start a profiled interval (before a forward or backward pass)."""
    if on_gpu():
        GPU[0].flush()
    PROF_T[0] = perf_counter()

@copy
class Var:
    """A node of a graph.

    id: its position.
    """
    id: int

# the node kinds
K_INPUT = 0
K_PARAM = 1
K_ADD = 2
K_SUB = 3
K_MUL = 4
K_DIV = 5
K_MM = 6
K_RELU = 7
K_SIGMOID = 8
K_TANH = 9
K_EXP = 10
K_LOG = 11
K_SUM = 12
K_MEAN = 13
K_LINEAR = 14
K_CROSS_ENTROPY = 15
K_MSE = 16
K_RESHAPE = 17
K_SCALE = 18
K_DROPOUT = 19
K_NEG = 20
K_SQUARE = 21
K_CONV2D = 22
K_MAXPOOL2D = 23
K_BATCHNORM = 24
K_EMBEDDING = 25
K_GELU = 26
K_SOFTMAX = 27
K_BMM = 28
K_PERMUTE = 29
K_LAYERNORM = 30
K_UNFOLD1D = 31
K_SUM_TO = 32
K_CONV1D = 33

@clone
class Node:
    """One recorded operation.

    kind: its K_ code.
    a: its first input (-1: none).
    b: its second input (-1: none).
    c: its third input (-1: none).
    value: its output.
    saved: a value its gradient needs (a mask, log-probabilities, the
        patches of a convolution, the maxima's positions).
    saved2: a second one (the labels of a cross-entropy).
    k: a scalar (scale's factor).
    ints: integer settings (a convolution's stride and padding, a
        pooling's window and stride).
    """
    kind: int
    a: int
    b: int
    c: int
    value: Tensor
    saved: Tensor
    saved2: Tensor
    k: float = 0.0
    ints: list[int] = []

class Grads:
    """The gradients of a backward pass, one per node (absent where
    nothing flowed).

    g: each node's gradient (a placeholder where none flowed).
    has: whether the node has one.
    shapes: each node's shape.
    """
    g: list[Tensor]
    has: list[bool]
    shapes: list[list[int]]

    def of(self, v: Var) -> Tensor:
        """A node's gradient (zeros of its shape, on the CPU, when none
        flowed).

        v: the node.
        returns: the gradient.
        """
        if self.has[v.id]:
            return self.g[v.id].clone()
        return zeros(self.shapes[v.id])

def __empty() -> Tensor:
    """A placeholder tensor.

    returns: a one-element zero.
    """
    return zeros([1])

class Graph:
    """The tape of a forward pass.

    nodes: the operations, in order.
    params: the parameters on the tape, taken from their store
        (nn.Params.on) until it takes them back (nn.Params.back): a
        parameter node's value is params[its a].
    """
    nodes: list[Node] = []
    params: list[Tensor] = []

    def val(self, i: int) -> ref Tensor:
        """A node's value (a parameter's, from the tape's parameters).

        i: the node.
        returns: its value.
        """
        if self.nodes[i].kind == K_PARAM and self.nodes[i].a >= 0:
            return self.params[self.nodes[i].a]
        return self.nodes[i].value

    def take_param(var self, t: own Tensor) -> Var:
        """A parameter taken onto the tape (no copy): a leaf whose
        gradient backward returns.

        t: the value.
        returns: the node.
        """
        self.params.append(move t)
        self.nodes.append(
            Node(K_PARAM, self.params.len() - 1, -1, -1, __empty(), __empty(), __empty()),
        )
        return Var(self.nodes.len() - 1)

    def give_params(var self) -> list[Tensor]:
        """The parameters taken onto the tape, given back in order (their
        nodes have no value after).

        returns: them.
        """
        var rev: list[Tensor] = []
        while self.params.len() > 0:
            rev.append(self.params.pop().unwrap())
        var out: list[Tensor] = []
        while rev.len() > 0:
            out.append(rev.pop().unwrap())
        return out

    def __push(
        var self,
        kind: int,
        a: int,
        b: int,
        c: int,
        value: own Tensor,
        saved: own Tensor,
    ) -> Var:
        """Record a node.

        kind: the kind.
        a, b, c: the inputs.
        value: the output.
        saved: the value kept for the gradient.
        returns: the node.
        """
        self.nodes.append(Node(kind, a, b, c, move value, move saved, __empty()))
        if PROFILE[0]:
            __prof(kind)
        return Var(self.nodes.len() - 1)

    def value(self, v: Var) -> Tensor:
        """A node's output.

        v: the node.
        returns: its value.
        """
        return self.val(v.id).clone()

    def shape(self, v: Var) -> list[int]:
        """A node's shape.

        v: the node.
        returns: its extents.
        """
        return self.val(v.id).shape.clone()

    def input(var self, t: own Tensor) -> Var:
        """A constant input (no gradient wanted, none returned).

        t: the value, taken.
        returns: the node.
        """
        return self.__push(K_INPUT, -1, -1, -1, move t, __empty())

    def param(var self, t: Tensor) -> Var:
        """A parameter: a leaf whose gradient backward returns.

        t: the value.
        returns: the node.
        """
        return self.__push(K_PARAM, -1, -1, -1, t.clone(), __empty())

    def __bin(var self, kind: int, a: Var, b: Var, op: int) -> Var:
        """A broadcasting binary node.

        kind: the node kind.
        a, b: the operands.
        op: the OP_ code.
        returns: the node.
        """
        var out = binary(self.val(a.id), self.val(b.id), op)
        return self.__push(kind, a.id, b.id, -1, out, __empty())

    def add(var self, a: Var, b: Var) -> Var:
        """a + b, broadcasting.

        a, b: the operands.
        returns: the node.
        """
        return self.__bin(K_ADD, a, b, OP_ADD)

    def sub(var self, a: Var, b: Var) -> Var:
        """a - b, broadcasting.

        a, b: the operands.
        returns: the node.
        """
        return self.__bin(K_SUB, a, b, OP_SUB)

    def mul(var self, a: Var, b: Var) -> Var:
        """a * b elementwise, broadcasting.

        a, b: the operands.
        returns: the node.
        """
        return self.__bin(K_MUL, a, b, OP_MUL)

    def div(var self, a: Var, b: Var) -> Var:
        """a / b elementwise, broadcasting.

        a, b: the operands.
        returns: the node.
        """
        return self.__bin(K_DIV, a, b, OP_DIV)

    def scale(var self, a: Var, k: float) -> Var:
        """a times a constant.

        a: the operand.
        k: the constant.
        returns: the node.
        """
        var out = scale(self.val(a.id), k)
        var v = self.__push(K_SCALE, a.id, -1, -1, out, __empty())
        self.nodes[v.id].k = k
        return v

    def __un(var self, kind: int, a: Var, op: int) -> Var:
        """An elementwise node.

        kind: the node kind.
        a: the operand.
        op: the U_ code.
        returns: the node.
        """
        var out = unary(self.val(a.id), op)
        return self.__push(kind, a.id, -1, -1, out, __empty())

    def neg(var self, a: Var) -> Var:
        """-a.

        a: the operand.
        returns: the node.
        """
        return self.__un(K_NEG, a, U_NEG)

    def relu(var self, a: Var) -> Var:
        """max(a, 0).

        a: the operand.
        returns: the node.
        """
        return self.__un(K_RELU, a, U_RELU)

    def sigmoid(var self, a: Var) -> Var:
        """1 / (1 + exp(-a)).

        a: the operand.
        returns: the node.
        """
        return self.__un(K_SIGMOID, a, U_SIGMOID)

    def tanh(var self, a: Var) -> Var:
        """tanh(a).

        a: the operand.
        returns: the node.
        """
        return self.__un(K_TANH, a, U_TANH)

    def exp(var self, a: Var) -> Var:
        """exp(a).

        a: the operand.
        returns: the node.
        """
        return self.__un(K_EXP, a, U_EXP)

    def log(var self, a: Var) -> Var:
        """log(a).

        a: the operand.
        returns: the node.
        """
        return self.__un(K_LOG, a, U_LOG)

    def gelu(var self, a: Var) -> Var:
        """GELU in its tanh form (PyTorch's F.gelu(approximate="tanh")):
        a (1 + tanh(sqrt(2 / pi) (a + 0.044715 a^3))) / 2.

        a: the operand.
        returns: the node.
        """
        return self.__un(K_GELU, a, U_GELU)

    def square(var self, a: Var) -> Var:
        """a * a.

        a: the operand.
        returns: the node.
        """
        return self.__un(K_SQUARE, a, U_SQUARE)

    def mm(var self, a: Var, b: Var) -> Var:
        """The matrix product of two 2-D nodes.

        a: n x k.
        b: k x m.
        returns: the n x m node.
        """
        var out = mm_t(self.val(a.id), self.val(b.id), false, false)
        return self.__push(K_MM, a.id, b.id, -1, out, __empty())

    def linear(var self, x: Var, w: Var, b: Var) -> Var:
        """x W^T + b (PyTorch's F.linear: W is out x in).

        x: n x in.
        w: out x in.
        b: out (the bias).
        returns: the n x out node.
        """
        var y = mm_t(self.val(x.id), self.val(w.id), false, true)
        var out = bias_act(y, self.val(b.id), ACT_NONE)
        return self.__push(K_LINEAR, x.id, w.id, b.id, out, __empty())

    def bmm(var self, a: Var, b: Var, ta: bool, tb: bool) -> Var:
        """The batched matrix product op(a[z]) op(b[z]) (torch.bmm, op a
        transpose where flagged).

        a: B x m x k (B x k x m transposed).
        b: B x k x n (B x n x k transposed).
        ta: a's matrices are transposed.
        tb: b's are.
        returns: the B x m x n node.
        """
        var out = bmm(self.val(a.id), self.val(b.id), ta, tb)
        var v = self.__push(K_BMM, a.id, b.id, -1, out, __empty())
        self.nodes[v.id].ints = [1 if ta else 0, 1 if tb else 0]
        return v

    def softmax(var self, a: Var) -> Var:
        """softmax along the last dimension (F.softmax(a, -1)).

        a: the operand.
        returns: the node.
        """
        var out = softmax_last(self.val(a.id))
        return self.__push(K_SOFTMAX, a.id, -1, -1, out, __empty())

    def permute(var self, a: Var, axes: list[int]) -> Var:
        """The dimensions reordered (a.permute(axes), copied).

        a: the operand (at most 4 dimensions).
        axes: the result's dimension d is a's axes[d].
        returns: the node.
        """
        var out = permute(self.val(a.id), axes)
        var v = self.__push(K_PERMUTE, a.id, -1, -1, out, __empty())
        self.nodes[v.id].ints = axes.clone()
        return v

    def layer_norm(var self, x: Var, gamma: Var, beta: Var, eps: float) -> Var:
        """Layer normalization over the last dimension (F.layer_norm).

        x: the operand (rows along the last dimension, d).
        gamma: the scale (d).
        beta: the shift (d).
        eps: added to the variance (PyTorch's 1e-5).
        returns: the node, of x's shape.
        """
        var r = layer_norm(self.val(x.id), self.val(gamma.id), self.val(beta.id), eps)
        var v = self.__push(K_LAYERNORM, x.id, gamma.id, beta.id, r[0].clone(), r[1].clone())
        self.nodes[v.id].saved2 = r[2].clone()
        return v

    def unfold1d(var self, x: Var, k: int, stride: int, pad: int) -> Var:
        """The windows of sequences, channels last (tensor.unfold1d): a
        Conv1d is then a linear map of them.

        x: B x L x C.
        k: the window.
        stride: the step.
        pad: the zeros added on each side.
        returns: the B x Lo x (C k) node.
        """
        var out = unfold1d(self.val(x.id), k, stride, pad)
        var v = self.__push(K_UNFOLD1D, x.id, -1, -1, out, __empty())
        self.nodes[v.id].ints = [k, stride, pad]
        return v

    def conv1d(var self, x: Var, w: Var, b: Var, k: int, stride: int, pad: int, act: int) -> Var:
        """A 1-D convolution of sequences laid out channels last, the
        weight in the order (O, K, C): on the GPU the windows are read in
        place (tensor.seq_conv: the padded sequence's windows are the rows
        of a strided matrix); on the CPU, written out (unfold1d) and
        multiplied. The bias and an activation follow in one pass
        (tensor.bias_act).

        x: B x L x C.
        w: O x (K C), window position major.
        b: the bias (O).
        k: the window.
        stride: the step.
        pad: the zeros added on each side.
        act: the activation after the bias (tensor.ACT_NONE, ACT_GELU).
        returns: the B x Lo x O node.
        """
        var xv = self.val(x.id)
        var wv = self.val(w.id)
        var bb = xv.shape[0]
        var oo = wv.shape[0]
        var y = __empty()
        var saved = __empty()
        if xv.is_gpu():
            saved = pad_seq(xv, pad)
            y = seq_conv(saved, wv, k, stride)
        else:
            saved = unfold1d(xv, k, stride, pad)
            var lo = saved.shape[1]
            y = reshape(mm_t(reshape(saved, [bb * lo, wv.shape[1]]), wv, false, true), [bb, lo, oo])
        var out = bias_act(y, self.val(b.id), act)
        var v = self.__push(K_CONV1D, x.id, w.id, b.id, out, saved)
        self.nodes[v.id].ints = [k, stride, pad, act]
        if act != ACT_NONE:
            # the values before the bias, for the activation's gradient
            self.nodes[v.id].saved2 = move y
        return v

    def sum_to(var self, a: Var, shape: list[int]) -> Var:
        """a summed to a shape it broadcasts from (the dimensions of extent
        1 in shape summed over): a.sum(dims, keepdim=True).

        a: the operand.
        shape: the kept shape.
        returns: the node.
        """
        var out = sum_to(self.val(a.id), shape)
        return self.__push(K_SUM_TO, a.id, -1, -1, out, __empty())

    def sum(var self, a: Var) -> Var:
        """The sum of every element.

        a: the operand.
        returns: the scalar node.
        """
        var out = sum_all(self.val(a.id))
        return self.__push(K_SUM, a.id, -1, -1, out, __empty())

    def mean(var self, a: Var) -> Var:
        """The mean of every element.

        a: the operand.
        returns: the scalar node.
        """
        var t = self.val(a.id)
        var out = scale(sum_all(t), 1.0 / float(t.numel()))
        return self.__push(K_MEAN, a.id, -1, -1, out, __empty())

    def reshape(var self, a: Var, shape: list[int]) -> Var:
        """The same elements under another shape (one extent may be -1).

        a: the operand.
        shape: the new extents.
        returns: the node.
        """
        var out = reshape(self.val(a.id), shape)
        return self.__push(K_RESHAPE, a.id, -1, -1, out, __empty())

    def flatten(var self, a: Var) -> Var:
        """Every dimension but the first in one (nn.Flatten).

        a: the operand (n x ...).
        returns: the n x rest node.
        """
        return self.reshape(a, [self.val(a.id).shape[0], -1])

    def dropout(var self, a: Var, mask: Tensor) -> Var:
        """a times a dropout mask (0 or 1 / (1 - p) per element, drawn by
        nn.dropout_mask).

        a: the operand.
        mask: the mask, of a's shape and device.
        returns: the node.
        """
        var out = binary(self.val(a.id), mask, OP_MUL)
        return self.__push(K_DROPOUT, a.id, -1, -1, out, mask.clone())

    def conv2d(var self, x: Var, w: Var, b: Var, stride: int, pad: int) -> Var:
        """A 2-D convolution (PyTorch's F.conv2d, cross-correlation): the
        patches of x (im2col) times the filters, plus the bias.

        x: N x C x H x W.
        w: O x C x kh x kw.
        b: O (the bias).
        stride: the step.
        pad: the zeros added on each side.
        returns: the N x O x ho x wo node.
        """
        var xs = self.val(x.id).shape.clone()
        var ws = self.val(w.id).shape.clone()
        var ho = conv_out(xs[2], ws[2], stride, pad)
        var wo = conv_out(xs[3], ws[3], stride, pad)
        var cols = im2col(self.val(x.id), ws[2], ws[3], stride, pad)
        var wm = reshape(self.val(w.id), [ws[0], ws[1] * ws[2] * ws[3]])
        var y = mm_t(wm, cols, false, false)
        var out = reshape(
            images_bias(y, self.val(b.id), xs[0], ws[0], ho * wo),
            [xs[0], ws[0], ho, wo],
        )
        var v = self.__push(K_CONV2D, x.id, w.id, b.id, out, cols)
        self.nodes[v.id].ints = [stride, pad]
        return v

    def max_pool2d(var self, x: Var, k: int, stride: int) -> Var:
        """Max pooling over k x k windows (PyTorch's F.max_pool2d, no
        padding).

        x: N x C x H x W.
        k: the window.
        stride: the step (PyTorch's default is k).
        returns: the N x C x ho x wo node.
        """
        var r = maxpool(self.val(x.id), k, stride)
        var v = self.__push(K_MAXPOOL2D, x.id, -1, -1, r[0].clone(), r[1].clone())
        self.nodes[v.id].ints = [k, stride]
        return v

    def batch_norm(
        var self,
        x: Var,
        gamma: Var,
        beta: Var,
        stats: var list[Tensor],
        train: bool,
        momentum: float,
        eps: float,
    ) -> Var:
        """Batch normalization over every dimension but the channels' (the
        second): PyTorch's F.batch_norm. Training normalizes by the
        batch's mean and biased variance and moves the running ones
        toward them (the variance unbiased); evaluation normalizes by the
        running ones.

        x: N x C, or N x C x ... (images).
        gamma: the scale (C).
        beta: the shift (C).
        stats: the running mean and variance (C each, on x's device),
            updated when training.
        train: training (else evaluation).
        momentum: the running statistics' step (PyTorch's 0.1).
        eps: added to the variance (PyTorch's 1e-5).
        returns: the node, of x's shape.
        """
        var xs = self.val(x.id).shape.clone()
        var nn = xs[0]
        var cc = xs[1]
        var ss = numel_of(xs) / (nn * cc)
        var x3 = reshape(self.val(x.id), [nn, cc, ss])
        var mean = reshape(stats[0], [cc, 1])
        var v = reshape(stats[1], [cc, 1])
        if train:
            var m = float(nn * ss)
            mean = scale(sum_to(x3, [cc, 1]), 1.0 / m)
            v = scale(sum_to(unary(binary(x3, mean, OP_SUB), U_SQUARE), [cc, 1]), 1.0 / m)
            var unbiased = m / max(m - 1.0, 1.0)
            stats[0] = binary(
                scale(stats[0], 1.0 - momentum),
                scale(reshape(mean, [cc]), momentum),
                OP_ADD,
            )
            stats[1] = binary(
                scale(stats[1], 1.0 - momentum),
                scale(reshape(v, [cc]), momentum * unbiased),
                OP_ADD,
            )
        var inv = binary(
            full_like(v, 1.0),
            unary(binary(v, full_like(v, eps), OP_ADD), U_SQRT),
            OP_DIV,
        )
        var xhat = binary(binary(x3, mean, OP_SUB), inv, OP_MUL)
        var y = binary(
            binary(xhat, reshape(self.val(gamma.id), [cc, 1]), OP_MUL),
            reshape(self.val(beta.id), [cc, 1]),
            OP_ADD,
        )
        var node = self.__push(K_BATCHNORM, x.id, gamma.id, beta.id, reshape(y, xs), xhat)
        self.nodes[node.id].saved2 = inv
        self.nodes[node.id].ints = [1 if train else 0]
        return node

    def embedding(var self, w: Var, idx: Tensor) -> Var:
        """The rows of a table by index (PyTorch's F.embedding).

        w: the table (rows x dim).
        idx: the indices (float32 integers, on w's device), of any shape;
            a negative index gives a zero vector and no gradient.
        returns: idx's shape, then dim.
        """
        var out = embed_rows(self.val(w.id), idx)
        return self.__push(K_EMBEDDING, w.id, -1, -1, out, idx.clone())

    def cross_entropy(var self, logits: Var, labels: Tensor) -> Var:
        """The mean cross-entropy of logits against class labels (PyTorch's
        F.cross_entropy: log-softmax, then the mean negative
        log-likelihood of the labels).

        logits: n x classes.
        labels: n class indices (float32, on the logits' device).
        returns: the scalar node.
        """
        var lp = log_softmax_rows(self.val(logits.id))
        var n = lp.shape[0]
        var loss = scale(sum_all(nll_rows(lp, labels)), 1.0 / float(n))
        var v = self.__push(K_CROSS_ENTROPY, logits.id, -1, -1, loss, lp)
        self.nodes[v.id].saved2 = labels.clone()
        return v

    def mse_loss(var self, a: Var, b: Var) -> Var:
        """The mean squared error of two nodes of one shape.

        a: the prediction.
        b: the target.
        returns: the scalar node.
        """
        var d = binary(self.val(a.id), self.val(b.id), OP_SUB)
        var loss = scale(sum_all(unary(d, U_SQUARE)), 1.0 / float(d.numel()))
        return self.__push(K_MSE, a.id, b.id, -1, loss, d)

    def backward(self, loss: Var) -> Grads:
        """The gradient of a scalar node with respect to every node.

        loss: the scalar node.
        returns: the gradients.
        """
        var n = self.nodes.len()
        var gs: list[Tensor] = []
        var has: list[bool] = []
        var shapes: list[list[int]] = []
        # which nodes a gradient is wanted for: the parameters and what
        # depends on one (an input's, and a constant's, is not computed)
        var needs: list[bool] = []
        for i in range(n):
            gs.append(__empty())
            has.append(false)
            shapes.append(self.val(i).shape.clone())
            var nd = self.nodes[i]
            var need = nd.kind == K_PARAM
            if nd.kind != K_PARAM and nd.kind != K_INPUT:
                need = (nd.a >= 0 and needs[nd.a]) or (nd.b >= 0 and needs[nd.b]) or (nd.c >= 0 and needs[nd.c])
            needs.append(need)
        gs[loss.id] = full_like(self.val(loss.id), 1.0)
        has[loss.id] = true
        var i = loss.id
        while i >= 0:
            if not has[i] or self.nodes[i].kind == K_INPUT or self.nodes[i].kind == K_PARAM:
                i -= 1
                continue
            var nd = self.nodes[i]
            var g = gs[i].clone()
            var k = nd.kind
            if k == K_ADD or k == K_SUB:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, sum_to(g, shapes[nd.a]))
                if needs[nd.b]:
                    var gb = sum_to(g, shapes[nd.b])
                    if k == K_SUB:
                        gb = scale(gb, -1.0)
                    __acc(gs, has, nd.b, gb)
            elif k == K_MUL:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, sum_to(binary(g, self.val(nd.b), OP_MUL), shapes[nd.a]))
                if needs[nd.b]:
                    __acc(gs, has, nd.b, sum_to(binary(g, self.val(nd.a), OP_MUL), shapes[nd.b]))
            elif k == K_DIV:
                var bv = self.val(nd.b)
                if needs[nd.a]:
                    __acc(gs, has, nd.a, sum_to(binary(g, bv, OP_DIV), shapes[nd.a]))
                # d(a / b)/db = -a / b^2 = -out / b
                var t = binary(binary(g, nd.value, OP_MUL), bv, OP_DIV)
                if needs[nd.b]:
                    __acc(gs, has, nd.b, sum_to(scale(t, -1.0), shapes[nd.b]))
            elif k == K_SCALE:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, scale(g, nd.k))
            elif k == K_NEG:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, scale(g, -1.0))
            elif k == K_MM:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, mm_t(g, self.val(nd.b), false, true))
                if needs[nd.b]:
                    __acc(gs, has, nd.b, mm_t(self.val(nd.a), g, true, false))
            elif k == K_LINEAR:
                # y = x W^T + b: dx = g W, dW = g^T x, db = column sums of g
                if needs[nd.a]:
                    __acc(gs, has, nd.a, mm_t(g, self.val(nd.b), false, false))
                if needs[nd.b]:
                    __acc(gs, has, nd.b, mm_t(g, self.val(nd.a), true, false))
                if needs[nd.c]:
                    __acc(gs, has, nd.c, sum_to(g, shapes[nd.c]))
            elif k == K_RELU:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, grad_of(g, self.val(nd.a), G_RELU))
            elif k == K_SIGMOID:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, grad_of(g, nd.value, G_SIGMOID))
            elif k == K_TANH:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, grad_of(g, nd.value, G_TANH))
            elif k == K_EXP:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, binary(g, nd.value, OP_MUL))
            elif k == K_LOG:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, binary(g, self.val(nd.a), OP_DIV))
            elif k == K_SQUARE:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, scale(binary(g, self.val(nd.a), OP_MUL), 2.0))
            elif k == K_SUM:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, binary(full_like(self.val(nd.a), 1.0), g, OP_MUL))
            elif k == K_MEAN:
                var cnt = float(numel_of(shapes[nd.a]))
                if needs[nd.a]:
                    __acc(gs, has, nd.a, binary(full_like(self.val(nd.a), 1.0 / cnt), g, OP_MUL))
            elif k == K_RESHAPE:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, reshape(g, shapes[nd.a]))
            elif k == K_DROPOUT:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, binary(g, nd.saved, OP_MUL))
            elif k == K_CROSS_ENTROPY:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, nll_back(nd.saved, nd.saved2, g))
            elif k == K_MSE:
                var f = 2.0 / float(nd.saved.numel())
                var d = binary(scale(nd.saved, f), g, OP_MUL)
                if needs[nd.a]:
                    __acc(gs, has, nd.a, d.clone())
                if needs[nd.b]:
                    __acc(gs, has, nd.b, scale(d, -1.0))
            elif k == K_CONV2D:
                # y = W cols + b (per image): dW = g cols^T, dcols = W^T g,
                # dx = col2im(dcols), db = sums of g over N, ho, wo
                var xs = shapes[nd.a]
                var ws = shapes[nd.b]
                var o = ws[0]
                var ss = g.numel() / (xs[0] * o)
                var gm = from_images(g, xs[0], o, ss)
                var wm = reshape(self.val(nd.b), [o, ws[1] * ws[2] * ws[3]])
                if needs[nd.b]:
                    __acc(gs, has, nd.b, reshape(mm_t(gm, nd.saved, false, true), ws))
                if needs[nd.a]:
                    __acc(
                        gs,
                        has,
                        nd.a,
                        col2im(mm_t(wm, gm, true, false), xs, ws[2], ws[3], nd.ints[0], nd.ints[1]),
                    )
                if needs[nd.c]:
                    __acc(gs, has, nd.c, reshape(sum_to(reshape(g, [xs[0], o, ss]), [o, 1]), [o]))
            elif k == K_BATCHNORM:
                # with xhat the normalized x and inv 1 / sqrt(var + eps):
                # dbeta = sum g, dgamma = sum g xhat; training: dx = gamma
                # inv / m (m g - dbeta - xhat dgamma), evaluation: dx =
                # gamma inv g
                var xs = shapes[nd.a]
                var cc = xs[1]
                var m = numel_of(xs) / cc
                var g3 = reshape(g, [xs[0], cc, m / xs[0]])
                var gam = reshape(self.val(nd.b), [cc, 1])
                var dbeta = sum_to(g3, [cc, 1])
                var dgamma = sum_to(binary(g3, nd.saved, OP_MUL), [cc, 1])
                if needs[nd.c]:
                    __acc(gs, has, nd.c, reshape(dbeta, [cc]))
                if needs[nd.b]:
                    __acc(gs, has, nd.b, reshape(dgamma, [cc]))
                if needs[nd.a]:
                    var f = binary(gam, nd.saved2, OP_MUL)
                    var dx = binary(g3, f, OP_MUL)
                    if nd.ints[0] == 1:
                        var t = binary(
                            binary(scale(g3, float(m)), dbeta, OP_SUB),
                            binary(nd.saved, dgamma, OP_MUL),
                            OP_SUB,
                        )
                        dx = binary(t, scale(f, 1.0 / float(m)), OP_MUL)
                    __acc(gs, has, nd.a, reshape(dx, xs))
            elif k == K_GELU:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, grad_of(g, self.val(nd.a), G_GELU))
            elif k == K_SOFTMAX:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, softmax_back(nd.value, g))
            elif k == K_BMM:
                # c = op(a) op(b): d op(a) = g op(b)^T, d op(b) = op(a)^T g
                var ta = nd.ints[0] == 1
                var tb = nd.ints[1] == 1
                var av = self.val(nd.a)
                var bv = self.val(nd.b)
                if needs[nd.a]:
                    if ta:
                        __acc(gs, has, nd.a, bmm(bv, g, tb, true))
                    else:
                        __acc(gs, has, nd.a, bmm(g, bv, false, not tb))
                if needs[nd.b]:
                    if tb:
                        __acc(gs, has, nd.b, bmm(g, av, true, ta))
                    else:
                        __acc(gs, has, nd.b, bmm(av, g, not ta, false))
            elif k == K_PERMUTE:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, permute(g, inverse_axes(nd.ints)))
            elif k == K_LAYERNORM:
                # dbeta = sum g, dgamma = sum g xhat over the rows
                var d = shapes[nd.b][0]
                if needs[nd.c]:
                    __acc(gs, has, nd.c, sum_to(reshape(g, [-1, d]), [d]))
                if needs[nd.b]:
                    __acc(gs, has, nd.b, sum_to(reshape(binary(g, nd.saved, OP_MUL), [-1, d]), [d]))
                if needs[nd.a]:
                    __acc(gs, has, nd.a, layer_norm_back(g, nd.saved, nd.saved2, self.val(nd.b)))
            elif k == K_UNFOLD1D:
                if needs[nd.a]:
                    __acc(
                        gs,
                        has,
                        nd.a,
                        fold1d(g, shapes[nd.a], nd.ints[0], nd.ints[1], nd.ints[2]),
                    )
            elif k == K_CONV1D:
                # y = windows(x) W^T + b: dW = g^T windows (the windows read
                # in place on the GPU), dx = the windows' gradient g W
                # folded back, db = g summed
                var xs = shapes[nd.a]
                var ws = shapes[nd.b]
                var kw = nd.ints[0]
                var st = nd.ints[1]
                var lo = g.shape[1]
                if nd.ints[3] == ACT_GELU:
                    g = bias_act_grad(g, nd.saved2, self.val(nd.c))
                var g2 = reshape(g, [xs[0] * lo, ws[0]])
                if needs[nd.c]:
                    __acc(gs, has, nd.c, sum_to(g2, [ws[0]]))
                if needs[nd.b]:
                    if g.is_gpu():
                        __acc(gs, has, nd.b, seq_conv_weight_grad(g, nd.saved, kw, st))
                    else:
                        __acc(
                            gs,
                            has,
                            nd.b,
                            mm_t(g2, reshape(nd.saved, [xs[0] * lo, ws[1]]), true, false),
                        )
                if needs[nd.a]:
                    var dcols = reshape(mm_t(g2, self.val(nd.b), false, false), [xs[0], lo, ws[1]])
                    __acc(gs, has, nd.a, fold1d(dcols, xs, kw, st, nd.ints[2]))
            elif k == K_SUM_TO:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, binary(full_like(self.val(nd.a), 0.0), g, OP_ADD))
            elif k == K_EMBEDDING:
                if needs[nd.a]:
                    __acc(gs, has, nd.a, embed_back(g, nd.saved, shapes[nd.a][0]))
            elif k == K_MAXPOOL2D:
                if needs[nd.a]:
                    __acc(
                        gs,
                        has,
                        nd.a,
                        maxpool_back(g, nd.saved, shapes[nd.a], nd.ints[0], nd.ints[1]),
                    )
            if PROFILE[0]:
                __prof(100 + k)
            i -= 1
        return Grads(gs, has, shapes)

def __acc(gs: var list[Tensor], has: var list[bool], i: int, g: own Tensor):
    """Add a gradient contribution to a node's.

    gs: the gradients.
    has: which nodes have one.
    i: the node.
    g: the contribution.
    """
    if has[i]:
        gs[i] = binary(gs[i], g, OP_ADD)
    else:
        gs[i] = move g
        has[i] = true
