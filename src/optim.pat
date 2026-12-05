"""patorch.optim: SGD and Adam (PyTorch's torch.optim update rules), on
the device of the parameters."""

from tensor import Tensor, zeros, to_gpu
from autograd import Grads, Var
from nn import Params
from gpu import GPU, run_grid_params, grid_width, K_ADAM, K_SGD, k_adam__params, k_sgd__params

def __check(params: Params, ps: list[Var]):
    """The store holds its parameters again (the tape gives them back).

    params: the store.
    ps: the tape's parameter nodes.
    """
    if params.ts.len() != ps.len():
        panic("RuntimeError: the parameters are on the tape: call params.back(g) after the backward pass")

class SGD:
    """Stochastic gradient descent with momentum and weight decay, by
    PyTorch's rule (g += wd p; v = momentum v + g, dampening 0; p -= lr v,
    or p -= lr (g + momentum v) with Nesterov).

    lr: the learning rate.
    momentum: the momentum factor.
    weight_decay: the L2 penalty.
    nesterov: Nesterov momentum.
    velocity: the momentum buffers, one per parameter.
    """
    lr: float = 0.01
    momentum: float = 0.0
    weight_decay: float = 0.0
    nesterov: bool = false
    velocity: list[Tensor] = []

    def step(var self, params: var Params, ps: list[Var], grads: Grads):
        """Update every parameter from its gradient.

        params: the store.
        ps: the store's nodes on the tape whose gradients these are.
        grads: the backward pass's gradients.
        """
        __check(params, ps)
        var first = self.velocity.len() == 0
        for i in range(ps.len()):
            if first:
                var v = zeros(params.ts[i].shape)
                if params.ts[i].h >= 0:
                    v = to_gpu(v, true)
                self.velocity.append(move v)
            var g = grads.g[ps[i].id]
            if params.ts[i].h >= 0:
                var n = params.ts[i].numel()
                var w = k_sgd__params(
                    n,
                    grid_width(n),
                    float32(self.lr),
                    float32(self.momentum),
                    float32(self.weight_decay),
                    first,
                    self.nesterov,
                )
                var args = [
                    GPU[0].bufs[params.ts[i].h].arg(),
                    GPU[0].bufs[self.velocity[i].h].arg(),
                    GPU[0].bufs[g.h].arg(),
                ]
                run_grid_params(K_SGD, args, n, w)
                continue
            __sgd(
                params.ts[i].data,
                self.velocity[i].data,
                g.data,
                float32(self.lr),
                float32(self.momentum),
                float32(self.weight_decay),
                first,
                self.nesterov,
            )

def __sgd(
    p: var ndarray[float32, 1],
    v: var ndarray[float32, 1],
    g: ndarray[float32, 1],
    lr: float32,
    mo: float32,
    wd: float32,
    first: bool,
    nesterov: bool,
):
    """One SGD update of one parameter, in place.

    p: the parameter.
    v: its momentum buffer.
    g: its gradient.
    lr: the learning rate.
    mo: the momentum.
    wd: the weight decay.
    first: the first step (the buffer starts at the gradient).
    nesterov: Nesterov momentum.
    """
    for e in range(len(p)):
        var d = g[e] + wd * p[e]
        if mo != float32(0.0):
            var b = d
            if not first:
                b = mo * v[e] + d
            v[e] = b
            if nesterov:
                d = d + mo * b
            else:
                d = b
        p[e] = p[e] - lr * d

class Adam:
    """Adam (PyTorch's rule, bias-corrected; AdamW's decoupled weight decay
    when decoupled): m = b1 m + (1 - b1) g; v = b2 v + (1 - b2) g^2;
    p -= lr m_hat / (sqrt(v_hat) + eps).

    lr: the learning rate.
    beta1: the first moment's decay.
    beta2: the second moment's decay.
    eps: the denominator's term.
    weight_decay: the penalty.
    decoupled: AdamW (decay the weights directly).
    t: the steps taken.
    moments: per parameter, its first moments then its second ones (one
        tensor of twice its size, on its device).
    """
    lr: float = 0.001
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-08
    weight_decay: float = 0.0
    decoupled: bool = false
    t: int = 0
    moments: list[Tensor] = []

    def step(var self, params: var Params, ps: list[Var], grads: Grads):
        """Update every parameter from its gradient.

        params: the store.
        ps: the store's nodes on the tape.
        grads: the backward pass's gradients.
        """
        __check(params, ps)
        if self.moments.len() == 0:
            for t in params.ts:
                var m = zeros([2 * t.numel()])
                if t.h >= 0:
                    m = to_gpu(m, true)
                self.moments.append(move m)
        self.t += 1
        var c1 = 1.0 - self.beta1 ** float(self.t)
        var c2 = 1.0 - self.beta2 ** float(self.t)
        var decay = 1.0 - self.lr * self.weight_decay if self.decoupled else 1.0
        var l2 = 0.0 if self.decoupled else self.weight_decay
        var c = [
            self.lr / c1,
            sqrt(c2),
            self.eps,
            self.beta1,
            1.0 - self.beta1,
            self.beta2,
            1.0 - self.beta2,
            decay,
            l2,
        ]
        for i in range(ps.len()):
            var g = grads.g[ps[i].id]
            if params.ts[i].h >= 0:
                var n = params.ts[i].numel()
                var w = k_adam__params(
                    n,
                    grid_width(n),
                    float32(c[0]),
                    float32(c[1]),
                    float32(c[2]),
                    float32(c[3]),
                    float32(c[4]),
                    float32(c[5]),
                    float32(c[6]),
                    float32(c[7]),
                    float32(c[8]),
                )
                var args = [
                    GPU[0].bufs[params.ts[i].h].arg(),
                    GPU[0].bufs[self.moments[i].h].arg(),
                    GPU[0].bufs[g.h].arg(),
                ]
                run_grid_params(K_ADAM, args, n, w)
                continue
            __adam(params.ts[i].data, self.moments[i].data, g.data, c)

def __adam(
    p: var ndarray[float32, 1],
    mv: var ndarray[float32, 1],
    g: ndarray[float32, 1],
    c: list[float],
):
    """One Adam update of one parameter, in place (float32 arithmetic, as
    PyTorch's): d = g + l2 p; m = b1 m + (1 - b1) d; v = b2 v + (1 - b2)
    d^2; p = decay p - step m / (sqrt(v) / sqrt(c2) + eps).

    p: the parameter.
    mv: its first moments, then its second ones.
    g: its gradient.
    c: step (lr / c1), sqrt(c2), eps, b1, 1 - b1, b2, 1 - b2, decay, l2.
    """
    var step = float32(c[0])
    var root_c2 = float32(c[1])
    var eps = float32(c[2])
    var f1 = float32(c[3])
    var g1 = float32(c[4])
    var f2 = float32(c[5])
    var g2 = float32(c[6])
    var decay = float32(c[7])
    var l2 = float32(c[8])
    var n = len(p)
    # (the lengths stated: the compiler drops the loop's bounds checks)
    assert len(g) == n and len(mv) == 2 * n
    for e in range(n):
        var x = p[e]
        var d = g[e] + l2 * x
        var m = f1 * mv[e] + g1 * d
        var v = f2 * mv[n + e] + g2 * d * d
        mv[e] = m
        mv[n + e] = v
        p[e] = x * decay - step * m / (float32(sqrt(float(v))) / root_c2 + eps)
