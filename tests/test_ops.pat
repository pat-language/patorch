"""patorch against PyTorch: each op's value and gradients on the inputs
of tools/torch_refs.py (tests/data), to 1e-5 relative (float32), and the
optimizers' steps."""

from std.fs import exists as file_exists
from patorch.tensor import Tensor, zeros, to_list, from_list, ACT_NONE, ACT_GELU
from patorch.autograd import Graph, Var, Grads
from patorch.nn import Params, BatchNorm, Embedding, Conv1d, LayerNorm, Linear, SelfAttention
from patorch.optim import Adam, SGD

def __path(name: str) -> str:
    """A data file's path, from tests/ or from the repository.

    name: the file in tests/data.
    returns: a path that exists.
    """
    if file_exists("data/" + name):
        return "data/" + name
    return "tests/data/" + name

def load(name: str, shape: list[int]) -> Tensor throws IoError:
    """A reference array as a tensor.

    name: the file's stem (tests/data/<name>.npy).
    shape: its shape (rank 1 to 4).
    returns: the tensor.
    throws IoError: the file is missing or of another rank.
    """
    var t = zeros(shape)
    var p = __path(name + ".npy")
    if shape.len() <= 1:
        var a: ndarray[float32, 1] = load_npy(p)?
        for i in range(len(a)):
            t.data[i] = a[i]
    elif shape.len() == 2:
        var a: ndarray[float32, 2] = load_npy(p)?
        for i in range(shape[0]):
            for j in range(shape[1]):
                t.data[i * shape[1] + j] = a[i, j]
    elif shape.len() == 3:
        var a: ndarray[float32, 3] = load_npy(p)?
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    t.data[(i * shape[1] + j) * shape[2] + k] = a[i, j, k]
    else:
        var a: ndarray[float32, 4] = load_npy(p)?
        var flat = a.reshape((t.numel(),))
        for i in range(t.numel()):
            t.data[i] = flat[i]
    return t

def close(label: str, got: Tensor, want: Tensor, bad: var list[str]):
    """Compare two tensors elementwise (1e-5 relative, 1e-6 absolute).

    label: the case.
    got: patorch's.
    want: PyTorch's.
    bad: the mismatches, appended.
    """
    if got.numel() != want.numel():
        bad.append(label + ": " + str(got.numel()) + " elements, PyTorch " + str(want.numel()))
        return
    for i in range(got.numel()):
        var g = float(got.data[i])
        var w = float(want.data[i])
        if fabs(g - w) > 1e-05 * fabs(w) + 1e-06:
            bad.append(label + "[" + str(i) + "]: patorch " + str(g) + ", PyTorch " + str(w))
            return

def unary_case(
    name: str,
    shape: list[int],
    yshape: list[int],
    op: int,
    bad: var list[str],
) throws IoError:
    """A one-input op: value and gradient.

    name: the case.
    shape: the input's shape.
    yshape: the output's shape.
    op: which op (0 relu, 1 sigmoid, 2 tanh, 3 exp, 4 log, 5 square, 6 sum,
        7 mean, 8 reshape to 7 x 5).
    bad: the mismatches.
    throws IoError: missing data.
    """
    var a = load(name + "_a", shape)
    var r = load(name + "_r", yshape)
    var g = Graph()
    var va = g.param(a)
    var y = va
    if op == 0:
        y = g.relu(va)
    elif op == 1:
        y = g.sigmoid(va)
    elif op == 2:
        y = g.tanh(va)
    elif op == 3:
        y = g.exp(va)
    elif op == 4:
        y = g.log(va)
    elif op == 5:
        y = g.square(va)
    elif op == 6:
        y = g.sum(va)
    elif op == 7:
        y = g.mean(va)
    else:
        y = g.reshape(va, [7, 5])
    var vr = g.input(r)
    var prod = g.mul(y, vr)
    var loss = g.sum(prod)
    var gr = g.backward(loss)
    close(name + ".y", g.value(y), load(name + "_y", yshape), bad)
    close(name + ".ga", gr.of(va), load(name + "_ga", shape), bad)

def binary_case(
    name: str,
    sa: list[int],
    sb: list[int],
    sy: list[int],
    op: int,
    bad: var list[str],
) throws IoError:
    """A two-input op: value and both gradients.

    name: the case.
    sa: a's shape.
    sb: b's shape.
    sy: the output's shape.
    op: 0 add, 1 sub, 2 mul, 3 div, 4 mm.
    bad: the mismatches.
    throws IoError: missing data.
    """
    var a = load(name + "_a", sa)
    var b = load(name + "_b", sb)
    var r = load(name + "_r", sy)
    var g = Graph()
    var va = g.param(a)
    var vb = g.param(b)
    var y = va
    if op == 0:
        y = g.add(va, vb)
    elif op == 1:
        y = g.sub(va, vb)
    elif op == 2:
        y = g.mul(va, vb)
    elif op == 3:
        y = g.div(va, vb)
    else:
        y = g.mm(va, vb)
    var vr = g.input(r)
    var prod = g.mul(y, vr)
    var loss = g.sum(prod)
    var gr = g.backward(loss)
    close(name + ".y", g.value(y), load(name + "_y", sy), bad)
    close(name + ".ga", gr.of(va), load(name + "_ga", sa), bad)
    close(name + ".gb", gr.of(vb), load(name + "_gb", sb), bad)

def report(bad: list[str]):
    """Fail on any mismatch.

    bad: the mismatches.
    """
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"

def test_elementwise() throws IoError:
    """Broadcasting arithmetic and the elementwise functions.

    throws IoError: missing data.
    """
    var bad: list[str] = []
    binary_case("add", [4, 5], [4, 5], [4, 5], 0, bad)
    binary_case("add_row", [4, 5], [5], [4, 5], 0, bad)
    binary_case("sub_col", [4, 5], [4, 1], [4, 5], 1, bad)
    binary_case("mul_bcast", [3, 1, 4], [2, 4], [3, 2, 4], 2, bad)
    binary_case("div", [4, 5], [4, 5], [4, 5], 3, bad)
    var names = ["relu", "sigmoid", "tanh", "exp", "log", "square"]
    for k in range(names.len()):
        unary_case(names[k], [5, 7], [5, 7], k, bad)
    unary_case("sum", [5, 7], [], 6, bad)
    unary_case("mean", [5, 7], [], 7, bad)
    unary_case("reshape", [5, 7], [7, 5], 8, bad)
    report(bad)

def test_linear_algebra() throws IoError:
    """The matrix product and the linear layer.

    throws IoError: missing data.
    """
    var bad: list[str] = []
    binary_case("mm", [6, 4], [4, 3], [6, 3], 4, bad)
    var x = load("linear_x", [6, 4])
    var w = load("linear_w", [3, 4])
    var b = load("linear_bias", [3])
    var r = load("linear_r", [6, 3])
    var g = Graph()
    var vx = g.param(x)
    var vw = g.param(w)
    var vb = g.param(b)
    var y = g.linear(vx, vw, vb)
    var vr = g.input(r)
    var prod = g.mul(y, vr)
    var loss = g.sum(prod)
    var gr = g.backward(loss)
    close("linear.y", g.value(y), load("linear_y", [6, 3]), bad)
    close("linear.gx", gr.of(vx), load("linear_gx", [6, 4]), bad)
    close("linear.gw", gr.of(vw), load("linear_gw", [3, 4]), bad)
    close("linear.gbias", gr.of(vb), load("linear_gbias", [3]), bad)
    report(bad)

def test_losses() throws IoError:
    """Cross entropy and mean squared error.

    throws IoError: missing data.
    """
    var bad: list[str] = []
    var z = load("cross_entropy_z", [8, 5])
    var labels = load("cross_entropy_labels", [8])
    var g = Graph()
    var vz = g.param(z)
    var loss = g.cross_entropy(vz, labels)
    var gr = g.backward(loss)
    close("cross_entropy.loss", g.value(loss), load("cross_entropy_loss", [1]), bad)
    close("cross_entropy.gz", gr.of(vz), load("cross_entropy_gz", [8, 5]), bad)
    var p = load("mse_p", [4, 3])
    var q = load("mse_q", [4, 3])
    var h = Graph()
    var vp = h.param(p)
    var vq = h.param(q)
    var l2 = h.mse_loss(vp, vq)
    var g2 = h.backward(l2)
    close("mse.loss", h.value(l2), load("mse_loss", [1]), bad)
    close("mse.gp", g2.of(vp), load("mse_gp", [4, 3]), bad)
    close("mse.gq", g2.of(vq), load("mse_gq", [4, 3]), bad)
    report(bad)

def opt_case(name: str, bad: var list[str]) throws IoError:
    """Three optimizer steps on a fixed gradient sequence.

    name: "adam", "adamw" or "sgd".
    bad: the mismatches.
    throws IoError: missing data.
    """
    var w0 = load(name + "_w0", [5])
    var gs = load(name + "_g", [3, 5])
    var params = Params()
    params.add(w0)
    var adam = Adam(lr = 0.01)
    if name == "adamw":
        adam = Adam(lr = 0.01, weight_decay = 0.1, decoupled = true)
    var sgd = SGD(lr = 0.1, momentum = 0.9, weight_decay = 0.01)
    for k in range(3):
        var g = Graph()
        var ps = params.on(g)
        var gt = zeros([5])
        for e in range(5):
            gt.data[e] = gs.data[k * 5 + e]
        var gr = Grads([gt], [true], [[5]])
        params.back(g)
        if name == "sgd":
            sgd.step(params, ps, gr)
        else:
            adam.step(params, ps, gr)
    close(name + ".w", params.ts[0], load(name + "_w", [5]), bad)

def test_optimizers() throws IoError:
    """Adam, AdamW and SGD with momentum and weight decay.

    throws IoError: missing data.
    """
    var bad: list[str] = []
    opt_case("adam", bad)
    opt_case("adamw", bad)
    opt_case("sgd", bad)
    report(bad)

def conv_case(name: str, stride: int, pad: int, bad: var list[str]) throws IoError:
    """A convolution: value and the gradients of the input, the weight and
    the bias.

    name: the case.
    stride: the step.
    pad: the padding.
    bad: the mismatches.
    throws IoError: missing data.
    """
    var ho = (7 + 2 * pad - 3) / stride + 1
    var wo = (6 + 2 * pad - 3) / stride + 1
    var g = Graph()
    var vx = g.param(load(name + "_x", [2, 3, 7, 6]))
    var vw = g.param(load(name + "_w", [4, 3, 3, 3]))
    var vb = g.param(load(name + "_bias", [4]))
    var y = g.conv2d(vx, vw, vb, stride, pad)
    var vr = g.input(load(name + "_r", [2, 4, ho, wo]))
    var prod = g.mul(y, vr)
    var loss = g.sum(prod)
    var gr = g.backward(loss)
    close(name + ".y", g.value(y), load(name + "_y", [2, 4, ho, wo]), bad)
    close(name + ".gx", gr.of(vx), load(name + "_gx", [2, 3, 7, 6]), bad)
    close(name + ".gw", gr.of(vw), load(name + "_gw", [4, 3, 3, 3]), bad)
    close(name + ".gbias", gr.of(vb), load(name + "_gbias", [4]), bad)

def pool_case(name: str, shape: list[int], k: int, stride: int, bad: var list[str]) throws IoError:
    """A max pooling: value and the input's gradient.

    name: the case.
    shape: the input's shape.
    k: the window.
    stride: the step.
    bad: the mismatches.
    throws IoError: missing data.
    """
    var ys = [shape[0], shape[1], (shape[2] - k) / stride + 1, (shape[3] - k) / stride + 1]
    var g = Graph()
    var va = g.param(load(name + "_a", shape))
    var y = g.max_pool2d(va, k, stride)
    var vr = g.input(load(name + "_r", ys))
    var prod = g.mul(y, vr)
    var loss = g.sum(prod)
    var gr = g.backward(loss)
    close(name + ".y", g.value(y), load(name + "_y", ys), bad)
    close(name + ".ga", gr.of(va), load(name + "_ga", shape), bad)

def test_convolution() throws IoError:
    """Conv2d (two strides and paddings) and max pooling (two windows).

    throws IoError: missing data.
    """
    var bad: list[str] = []
    conv_case("conv", 1, 0, bad)
    conv_case("conv_s2p1", 2, 1, bad)
    pool_case("maxpool", [2, 3, 6, 8], 2, 2, bad)
    pool_case("maxpool_k3s1", [2, 2, 5, 6], 3, 1, bad)
    report(bad)

def bn_case(name: str, shape: list[int], train: bool, bad: var list[str]) throws IoError:
    """A batch normalization against PyTorch's F.batch_norm: the output,
    the gradients of sum(y * r) and the running statistics after.

    name: the case's files.
    shape: x's shape.
    train: training (else evaluation).
    bad: the mismatches, appended.
    throws IoError: missing data.
    """
    var c = [shape[1]]
    var params = Params()
    var gi = params.add(load(name + "_gamma", c))
    var bi = params.add(load(name + "_beta", c))
    var bn = BatchNorm(gi, bi, [load(name + "_rm0", c), load(name + "_rv0", c)])
    var g = Graph()
    var ps = params.on(g)
    var vx = g.param(load(name + "_x", shape))
    var y = bn.forward(g, ps, vx, train)
    var loss = g.sum(g.mul(y, g.input(load(name + "_r", shape))))
    var gr = g.backward(loss)
    close(name + ".y", g.value(y), load(name + "_y", shape), bad)
    close(name + ".gx", gr.of(vx), load(name + "_gx", shape), bad)
    close(name + ".ggamma", gr.of(ps[gi]), load(name + "_ggamma", c), bad)
    close(name + ".gbeta", gr.of(ps[bi]), load(name + "_gbeta", c), bad)
    close(name + ".running_mean", bn.stats[0], load(name + "_rm", c), bad)
    close(name + ".running_var", bn.stats[1], load(name + "_rv", c), bad)
    params.back(g)

def test_normalization_and_embedding() throws IoError:
    """BatchNorm (training on N x C and on images, evaluation) and an
    embedding with repeated indices.

    throws IoError: missing data.
    """
    var bad: list[str] = []
    bn_case("bn1d", [6, 4], true, bad)
    bn_case("bn2d", [3, 4, 5, 6], true, bad)
    bn_case("bn2d_eval", [3, 4, 5, 6], false, bad)
    var params = Params()
    var e = Embedding(params.add(load("embedding_w", [7, 5])))
    var g = Graph()
    var ps = params.on(g)
    var y = e.forward(g, ps, load("embedding_idx", [2, 4]))
    var loss = g.sum(g.mul(y, g.input(load("embedding_r", [2, 4, 5]))))
    var gr = g.backward(loss)
    close("embedding.y", g.value(y), load("embedding_y", [2, 4, 5]), bad)
    close("embedding.gw", gr.of(ps[e.w]), load("embedding_gw", [7, 5]), bad)
    params.back(g)
    # a negative index: a zero vector, and no gradient (padding)
    var g2 = Graph()
    var ps2 = params.on(g2)
    var y2 = e.forward(g2, ps2, from_list([2.0, -1.0, 2.0], [3]))
    var gr2 = g2.backward(g2.sum(y2))
    var v2 = g2.value(y2)
    for d in range(5):
        if v2.data[5 + d] != float32(0.0) or v2.data[d] != v2.data[10 + d]:
            bad.append("embedding padding: row 1 not zero")
    var gw2 = gr2.of(ps2[e.w])
    for rr in range(7):
        for d in range(5):
            var want = 2.0 if rr == 2 else 0.0
            if float(gw2.data[rr * 5 + d]) != want:
                bad.append("embedding padding gradient at " + str(rr))
    params.back(g2)
    report(bad)

def seq_unary_case(
    name: str,
    shape: list[int],
    yshape: list[int],
    op: int,
    bad: var list[str],
) throws IoError:
    """A one-input op of the sequence model: value and gradient.

    name: the case.
    shape: the input's shape.
    yshape: the output's shape.
    op: 0 GELU, 1 softmax, 2 permute (0, 2, 1, 3), 3 sum over dimension 1.
    bad: the mismatches.
    throws IoError: missing data.
    """
    var g = Graph()
    var va = g.param(load(name + "_a", shape))
    var y = va
    if op == 0:
        y = g.gelu(va)
    elif op == 1:
        y = g.softmax(va)
    elif op == 2:
        y = g.permute(va, [0, 2, 1, 3])
    else:
        y = g.sum_to(va, yshape)
    var loss = g.sum(g.mul(y, g.input(load(name + "_r", yshape))))
    var gr = g.backward(loss)
    close(name + ".y", g.value(y), load(name + "_y", yshape), bad)
    close(name + ".ga", gr.of(va), load(name + "_ga", shape), bad)

def bmm_case(
    name: str,
    sa: list[int],
    sb: list[int],
    ta: bool,
    tb: bool,
    bad: var list[str],
) throws IoError:
    """A batched product: value and both gradients.

    name: the case.
    sa: a's shape.
    sb: b's shape.
    ta: a's matrices transposed.
    tb: b's.
    bad: the mismatches.
    throws IoError: missing data.
    """
    var sy = [sa[0], sa[2] if ta else sa[1], sb[1] if tb else sb[2]]
    var g = Graph()
    var va = g.param(load(name + "_a", sa))
    var vb = g.param(load(name + "_b", sb))
    var y = g.bmm(va, vb, ta, tb)
    var loss = g.sum(g.mul(y, g.input(load(name + "_r", sy))))
    var gr = g.backward(loss)
    close(name + ".y", g.value(y), load(name + "_y", sy), bad)
    close(name + ".ga", gr.of(va), load(name + "_ga", sa), bad)
    close(name + ".gb", gr.of(vb), load(name + "_gb", sb), bad)

def test_sequence_ops() throws IoError:
    """GELU, softmax, batched products, permute and a partial sum.

    throws IoError: missing data.
    """
    var bad: list[str] = []
    seq_unary_case("gelu", [5, 7], [5, 7], 0, bad)
    seq_unary_case("softmax", [3, 4, 6], [3, 4, 6], 1, bad)
    seq_unary_case("permute", [2, 3, 4, 5], [2, 4, 3, 5], 2, bad)
    seq_unary_case("sum_mid", [3, 4, 5], [3, 1, 5], 3, bad)
    bmm_case("bmm", [3, 4, 5], [3, 5, 2], false, false, bad)
    bmm_case("bmm_nt", [3, 4, 5], [3, 2, 5], false, true, bad)
    bmm_case("bmm_tn", [3, 5, 4], [3, 5, 2], true, false, bad)
    bmm_case("bmm_tt", [3, 5, 4], [3, 2, 5], true, true, bad)
    report(bad)

def conv1d_case(name: str, stride: int, pad: int, act: int, bad: var list[str]) throws IoError:
    """A Conv1d on channels-last sequences: value and the gradients of the
    input, the weight and the bias.

    name: the case.
    stride: the step.
    pad: the padding.
    act: the activation after it (ACT_NONE, ACT_GELU).
    bad: the mismatches.
    throws IoError: missing data.
    """
    var lo = (10 + 2 * pad - 3) / stride + 1
    var params = Params()
    var wi = params.add(load(name + "_w", [4, 3, 3]))
    var bi = params.add(load(name + "_bias", [4]))
    var conv = Conv1d(wi, bi, 3, stride, pad)
    var g = Graph()
    var ps = params.on(g)
    var vx = g.param(load(name + "_x", [2, 10, 3]))
    var y = conv.forward_act(g, ps, vx, act)
    var loss = g.sum(g.mul(y, g.input(load(name + "_r", [2, lo, 4]))))
    var gr = g.backward(loss)
    close(name + ".y", g.value(y), load(name + "_y", [2, lo, 4]), bad)
    close(name + ".gx", gr.of(vx), load(name + "_gx", [2, 10, 3]), bad)
    close(name + ".gw", gr.of(ps[wi]), load(name + "_gw", [4, 3, 3]), bad)
    close(name + ".gbias", gr.of(ps[bi]), load(name + "_gbias", [4]), bad)
    params.back(g)

def test_conv1d_and_layer_norm() throws IoError:
    """Conv1d (three strides and paddings; then GELU, fused) and
    LayerNorm.

    throws IoError: missing data.
    """
    var bad: list[str] = []
    conv1d_case("conv1d", 1, 1, ACT_NONE, bad)
    conv1d_case("conv1d_s2", 2, 1, ACT_NONE, bad)
    conv1d_case("conv1d_s3p0", 3, 0, ACT_NONE, bad)
    conv1d_case("conv1d_gelu", 1, 1, ACT_GELU, bad)
    var params = Params()
    var gi = params.add(load("layernorm_gamma", [6]))
    var bi = params.add(load("layernorm_beta", [6]))
    var ln = LayerNorm(gi, bi)
    var g = Graph()
    var ps = params.on(g)
    var vx = g.param(load("layernorm_x", [2, 5, 6]))
    var y = ln.forward(g, ps, vx)
    var loss = g.sum(g.mul(y, g.input(load("layernorm_r", [2, 5, 6]))))
    var gr = g.backward(loss)
    close("layernorm.y", g.value(y), load("layernorm_y", [2, 5, 6]), bad)
    close("layernorm.gx", gr.of(vx), load("layernorm_gx", [2, 5, 6]), bad)
    close("layernorm.ggamma", gr.of(ps[gi]), load("layernorm_ggamma", [6]), bad)
    close("layernorm.gbeta", gr.of(ps[bi]), load("layernorm_gbeta", [6]), bad)
    params.back(g)
    report(bad)

def test_self_attention() throws IoError:
    """Multi-head self-attention (2 heads over a width of 8): the output
    and the gradients of the input and of every projection.

    throws IoError: missing data.
    """
    var bad: list[str] = []
    var params = Params()
    var lins: list[Linear] = []
    var names = ["q", "k", "v", "o"]
    for n in names:
        var w = params.add(load("attention_w" + n, [8, 8]))
        var b = params.add(load("attention_b" + n, [8]))
        lins.append(Linear(w, b))
    var att = SelfAttention(lins[0], lins[1], lins[2], lins[3], 2)
    var g = Graph()
    var ps = params.on(g)
    var vx = g.param(load("attention_x", [2, 5, 8]))
    var y = att.forward(g, ps, vx)
    var loss = g.sum(g.mul(y, g.input(load("attention_r", [2, 5, 8]))))
    var gr = g.backward(loss)
    close("attention.y", g.value(y), load("attention_y", [2, 5, 8]), bad)
    close("attention.gx", gr.of(vx), load("attention_gx", [2, 5, 8]), bad)
    for i in range(4):
        close(
            "attention.gw" + names[i],
            gr.of(ps[lins[i].w]),
            load("attention_gw" + names[i], [8, 8]),
            bad,
        )
        close(
            "attention.gb" + names[i],
            gr.of(ps[lins[i].b]),
            load("attention_gb" + names[i], [8]),
            bad,
        )
    params.back(g)
    report(bad)
