# patorch — design

Neural networks in pat, after PyTorch: tensors, reverse-mode automatic
differentiation, layers, losses and optimizers, on the CPU (BLAS, SIMD,
the task pool) and on the GPU through pat's std.gpu (wgpu: Metal,
Vulkan, DX12).

## Tensors

A `Tensor` is a float32 array with a shape: its elements in one
contiguous row-major `ndarray[float32, 1]` on the CPU, or a
`GpuBuffer[float32]` on a device. Operations take tensors of one device
and return a tensor there; `to_gpu(dev)` / `to_cpu()` move one.
Elementwise operations broadcast as NumPy and PyTorch do (shapes aligned
on the last dimension, an extent of 1 repeats).

## Automatic differentiation: the tape

Pat has no mutation through shared references (`Rc` is read-only;
interior mutability is `Mutex`), and closures do not capture mutably.
A tensor therefore does not point at its graph node as in PyTorch.
The graph is an explicit tape, `Graph`, that the forward pass writes:

```pat
var g = Graph()
var x = g.input(batch)  # a node: no gradient
var h = g.relu(g.linear(x, model.w1, model.b1))
var loss = g.cross_entropy(g.linear(h, model.w2, model.b2), labels)
var grads = g.backward(loss)  # the gradient of every parameter node
opt.step(model.params(), grads)
```

- Each op appends a node: its kind (an enum), its inputs, the values the
  backward pass needs (saved tensors), and its output.
- `backward(loss)` walks the tape in reverse, accumulating each node's
  gradient into its inputs' (the vector-Jacobian product of its kind).
- Parameters are tensors owned by the model; `g.param(t)` (called by the
  layers) records one as a leaf whose gradient is returned.
- `no_grad` evaluation is the same ops on tensors, without a graph.

## Modules, losses, optimizers

PyTorch's names and defaults: `Linear`, `Conv2d`, `MaxPool2d`, `ReLU`,
`Dropout`, `BatchNorm1d`, `Embedding`, `Sequential`-like composition by
plain classes; `mse_loss`, `cross_entropy` (log-softmax + NLL),
`binary_cross_entropy_with_logits`; `SGD` (momentum, weight decay),
`Adam`, `AdamW`. Initialization as PyTorch's (Kaiming uniform for
`Linear` and `Conv2d`), from patorch's generator.

## Devices

- **CPU**: matrix products through std.array's matmul (BLAS: Accelerate,
  OpenBLAS), transposes passed as BLAS flags (pat's `a.transpose()`
  views); elementwise loops over `ndarray[float32]`.
- **GPU**: one context per process (`use_gpu()`, patorch.gpu): a tensor
  on the GPU is a handle to one of the context's float32 buffers, and
  every op of tensor.pat dispatches on it, so the tape, the losses and
  the optimizers are the same code on both devices. The kernels are pat
  `@kernel`s (lowered to WGSL). A step's kernels go into one command
  batch, queued without waiting at `end_step()` (a read waits); the
  step's buffers then return to a pool where the next step's requests of
  the same size take them. A kernel error panics: the kernels and their
  bindings are patorch's own.

## Verification

`tools/torch_refs.py` (PyTorch 2.15) writes inputs and
expected outputs and gradients (`tests/data/*.npy`); `tests/` compares
every op's forward value and its gradients to PyTorch's (float32: 1e-5
relative), and checks gradients by central finite differences in
float64 on small inputs. The end-to-end condition: a network trained on
MNIST reaches at least 97% test accuracy, on the CPU, then on the GPU.

## Order of work

1. `Tensor` (CPU), the ops and their gradients, the tape; tests against
   PyTorch.
2. `Linear`, activations, losses, `SGD`, `Adam`; an MLP on MNIST to 97%
   on the CPU.
3. `Conv2d`, pooling, a small CNN.
4. std.gpu: batches, mixed buffers, parameters, transfers.
5. The GPU tensor: kernels for every op; MNIST to 97% on the GPU.
6. `@kernel` features (workgroup memory, barriers) and the tiled matmul
   in pat.

## Status (2026-11-16)

All steps are in, with BatchNorm (1-d and 2-d, running statistics) and
Embedding. tests/ matches PyTorch on every op (convolution, pooling,
batch normalization and embeddings included) and optimizer, and the GPU
matches the CPU on every op, gradient and matmul kernel (with and
without the matrix units), on convolutions and pooling over strides,
paddings and windows, and on large sums. MNIST, against PyTorch 2.15 on
an M2 Pro (median epoch): the MLP reaches 97.9% in 5 epochs at 0.47x
PyTorch's time per epoch on the CPU and 0.66x on the GPU (MPS); the CNN
reaches 98.5% in 3 epochs at 0.73x on the CPU and 0.85x on the GPU.

Where the time goes. CPU: pat's element loops are versioned (bounds
checked once per loop) and vectorized by LLVM; BLAS for the products;
im2col / col2im over runs of 8 to 24 elements and the allocation of each
op's result are what remains. Write a loop's reads before a conditional
(`var x = a[i]`, then `x if c else 0`) and float reductions as
interleaved partial sums (`__block_sum`): both keep a loop vectorized.
GPU: the step's kernels are recorded into one compute pass with cached
bind groups and queued without a wait. The matmul kernel is chosen by
shape: on the matrix units (8 x 8 cooperative matrices, Apple's SIMD-group
matrices) 64 x 64, 32 x 128 for few rows, 16 x 256 for 16 rows, 16 x 32
for a small product; without them the scalar kernels (64 x 64,
32 x 128, 16 x 32). A product of few blocks is split along k until the
GPU's cores have work (a linear layer of a batch of 128: 8 blocks of
64 x 64 over k = 784 run 4x faster split), its layers summed by a
workgroup per element (few elements) or an invocation per element
(many); a sum to few outputs splits each over several workgroups too.
Integer division is emulated on the GPU and costs more than a kernel's
memory traffic: the image kernels take their coordinates from a 3-D
grid or a carried counter (im2col: a column and a channel per
invocation; col2im, the image permutations and the bias add fused into
the convolution's: an element, a channel and an image; max pooling's
gradient: a window per invocation when the windows tile the image;
sums: mixed-radix digits carried, not divided). The embedding's
gradient splits the indices into chunks (a few hundred each, at most
256), an invocation per column of each chunk adding its terms in index
order into the chunk's own table, the tables then summed: no atomics,
deterministic sums (65,536 indices into a table of 5: 28.9 ms with one
invocation per column, 0.26 ms by chunks). bench/step_gpu.pat
times a step in parts (the CNN: forward 0.9 ms, backward 1.3 ms of
2.3; the MLP 0.5 ms), bench/ops_gpu.pat the CNN's ops one by one.

## Sequences (2026-11-20)

Conv1d, LayerNorm, GELU, softmax, batched products, permute, sums to a
shape and multi-head self-attention, on both devices, checked against
PyTorch and the GPU against the CPU; patorch.fasta reads DNA record by
record. examples/dna.pat classifies RefSeq fragments as chromosome,
plasmid or phage (train and test split by genus) with a conv +
attention network of 250k parameters: 41.2% test accuracy, as
PyTorch, at 0.69x PyTorch's time per training epoch on the GPU (MPS)
and 1.17x its test time, on the same batches.

- Sequences are channels last (B x L x C), and a window's elements are
  in the order (position, channel): a window is a run of the sequence,
  and a sequence's windows are the rows of a matrix whose rows are
  stride C elements apart. On the GPU a Conv1d is that strided matrix
  times the weight (in the order (O, K, C)), one product per sequence of
  the batch, the padded sequence read in place (`seq_conv`); its weight
  gradient the same, transposed (`seq_conv_weight_grad`, the batch's
  products summed); its input gradient the windows' gradient folded
  back. The matrix kernels take each operand's row stride for this. The
  CPU writes the windows out (unfold1d) and multiplies.
- A Conv1d's bias and activation are one pass (`bias_act`: GELU after
  the bias; its gradient recomputed from the values before the bias);
  a Linear's bias is the same pass without activation. An elementwise
  pass over the first convolution's output (a batch of 256: 16.8M
  floats) costs about 0.7 ms at the memory's bandwidth.
- A padding position is an embedding index of -1: a zero vector, no
  gradient. The DNA example stores its fragments padded so, and its
  first convolution has no padding of its own (no copy of the padded
  sequence).
- LayerNorm and softmax take 32 invocations per row, 8 rows per
  workgroup, the sums reduced in workgroup memory (16,384 rows of 128:
  0.77 ms with an invocation per row, 0.19 ms so).
- Attention: q, k, v by three Linear layers, the heads by a reshape and
  a permute to (B heads) x L x d_head, the scores and the output by
  batched products (every matmul kernel takes a batch along z: matrix z
  of each operand, a stride apart).
- GELU is PyTorch's tanh form (`approximate="tanh"`): WGSL has no erf.
- The matrix units: a block inside the product, when k is a multiple of
  8, loads each 8 x 8 fragment straight from the operands (`coop_load`,
  `coop_load_t` for an operand stored transposed), with no workgroup
  memory and no barrier: 3.8 TFLOPS at 2048^3 on an M2 Pro, against 1.4
  through tiles staged in workgroup memory, which remain for the edges.
  naga takes a matrix operation's control flow as uniform only under
  conditions on the parameter words themselves (a local variable,
  `group_id` among them, does not count), while a loop's bounds may be
  anything: each path is a loop that runs no step unless it applies.
- An elementwise operation on two tensors of one shape skips the
  broadcast's index arithmetic (integer division is emulated).
- Short sums (a mean over a sequence's positions: many outputs of few
  terms each) take an invocation per output, not a workgroup.
- An evaluation writes each batch's predictions into one kept buffer at
  its offset (`argmax_rows_into`) and reads it once: a read waits for the
  GPU, 1.5 to 2 ms each.
- Timing an op: queue it 20 times, then wait; a buffer written just
  before (a dataset uploaded) is copied at that wait, inside the
  timing.

Where the time goes (an evaluation batch of 256 fragments, about 13 ms
against PyTorch's 11): the first convolution's product 3.3 ms (9.7
GFLOP, at the kernel's ceiling), its bias and GELU 0.8 ms, the second
convolution 1.3 ms, attention's products and softmax 2.2 ms.

Next: patorch under the interpreter (`--interp` has no std.gpu), the
CPU's per-op allocations, and the matrix units on Vulkan (an RTX 3060:
the direct loads are checked on Metal only).
