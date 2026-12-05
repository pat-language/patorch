# patorch

Neural networks in [pat](../pat), after PyTorch: float32 tensors on the
CPU or the GPU, reverse-mode automatic differentiation on an explicit
tape, layers, losses and optimizers with PyTorch's rules. The CPU runs
BLAS and pat loops; the GPU runs patorch's kernels, written in pat
(`@kernel`, lowered to WGSL) through pat's std.gpu (wgpu: Metal,
Vulkan, DX12).

```pat
var params = Params()
var r = rng(0)
var c1 = conv2d(params, 1, 16, 5, 1, 0, r)
var l1 = linear(params, 2304, 10, r)
var opt = Adam(lr = 0.001)
use_gpu()  # leave out for the CPU
params.to_gpu()
# one training step
var g = Graph()
var ps = params.on(g)  # the parameters onto the tape (no copy)
var x = g.input(to_gpu(batch, false))
var h = g.max_pool2d(g.relu(c1.forward(g, ps, x)), 2, 2)
var loss = g.cross_entropy(l1.forward(g, ps, g.flatten(h)), labels)
var grads = g.backward(loss)
params.back(g)  # ... and back
opt.step(params, ps, grads)
end_step()  # the step's GPU work queued, its buffers pooled
```

| module | contents |
|---|---|
| `tensor` | Tensor (float32, row-major, on the CPU or as a GPU buffer), broadcasting arithmetic, elementwise functions (GELU included), matrix products and batched products with either operand transposed (BLAS / a tiled kernel), reshape, permute, reductions and sums to a shape, softmax and log-softmax, layer normalization, im2col / col2im, the windows of channels-last sequences (unfold1d / fold1d), max pooling, batch gathering |
| `autograd` | Graph (the tape): input, param, add, sub, mul, div, scale, neg, mm, bmm, linear, conv2d, unfold1d, max_pool2d, batch_norm, layer_norm, embedding, relu, gelu, sigmoid, tanh, exp, log, square, softmax, sum, sum_to, mean, reshape, permute, flatten, dropout, cross_entropy, mse_loss; backward (gradients only where a parameter needs them); PROFILE, a benchmark's switch timing each node kind |
| `nn` | Params (a model's parameters), Linear, Conv2d, Conv1d (channels-last sequences; its windows read in place on the GPU; an activation fused with the bias), BatchNorm (1-d and 2-d, running statistics), LayerNorm, Embedding and SelfAttention (multi-head; PyTorch's initialization), dropout masks, patorch's generator |
| `optim` | SGD (momentum, Nesterov, weight decay), Adam, AdamW |
| `gpu` | the process's GPU context (`use_gpu`), its pooled buffers, and the kernels in pat: broadcasting binary ops, elementwise functions and their gradients, broadcast sums, tiled matmuls, batched or not (on the matrix units — 8 x 8 cooperative matrices, Apple's SIMD-group matrices — where the device has them: 64 x 64 blocks, 32 x 128 for few rows, 16 x 256 for 16 rows, the fragments of a block inside the product loaded straight from the operands; else scalar 64 x 64, 32 x 128, 16 x 32; split along a long k), softmax, log-softmax and NLL, layer normalization, permutations, im2col / col2im and the sequence windows, max pooling, embeddings, Adam, SGD, gathering |
| `fasta` | FASTA read record by record (gzip, BGZF or plain), nucleotides coded 0 to 4 for an Embedding, RefSeq genera |

## Checks

- `tests/test_ops.pat` (`pat test`): every op's value and gradients —
  convolution, max pooling, batch normalization and embeddings included
  — against PyTorch 2.15 on the
  inputs of `tools/torch_refs.py`, to 1e-5 relative, and the optimizers'
  steps.
- `tests/test_gpu.pat`: every node of a tape touching every op, and every
  gradient, computed on the GPU against the CPU (1e-4); every matmul
  kernel, with and without the matrix units; convolutions and pooling
  over strides, paddings and windows; large sums; batch normalization
  and embeddings; the optimizers' GPU steps against their CPU steps; a
  tape of the sequence ops (Conv1d over strides and paddings, GELU,
  LayerNorm, self-attention, softmax, batched products, permute, sums to
  a shape) and batched products through each kernel, with and without
  the matrix units.
- `tests/test_fasta.pat`: records from plain and gzip FASTA, their
  codes, a record longer than the reader's buffer, RefSeq genera.
- MNIST (`examples/mnist.pat`, `patc --release`), on an M2 Pro:

  | model | device | test accuracy | s / epoch | PyTorch 2.15 s / epoch | ratio |
  |---|---|---|---|---|---|
  | MLP 784-256-128-10, 5 epochs | CPU | 97.94% | 0.22 | 0.48 | 0.47 |
  | MLP | GPU (Metal) | 97.89% | 0.26 | 0.42 (MPS) | 0.62 |
  | CNN (2 conv + pool, 512-128-10), 3 epochs | CPU | 98.62% | 8.3 | 11.3 | 0.73 |
  | CNN | GPU (Metal) | 98.54% | 1.00 | 1.41 (MPS) | 0.71 |

  `bench/mnist_torch.py` is PyTorch's side (same networks, batches and
  loss reads); the median epoch of each run. `bench/ops_cpu.pat` and
  `bench/ops_gpu.pat` time the CNN's ops one by one, `bench/step_gpu.pat`
  its GPU step in parts. `tools/coop_kernels.py` writes the matrix-unit
  kernels.
- DNA (`examples/dna.pat`): 1,024-nucleotide fragments of RefSeq
  classified as bacterial chromosome, plasmid or phage
  (`tools/dna_data.sh`: one complete genome for each of 300 genera, the
  plasmids of release file plasmid.1.1, the phages of viral.1.1;
  `dna prep`: about 50,000 fragments per class, train and test split by
  genus, the host's for a plasmid or a phage, so no genus is on both
  sides: 102,747 train, 45,430 test). The network: an embedding of the
  nucleotides, three Conv1d (the length shortened 16-fold), one
  transformer block (self-attention, 4 heads; a GELU MLP), the mean over
  positions, a linear layer; 250,339 parameters. Adam, batches of 64,
  5 epochs, on an M2 Pro:

  | | test accuracy | train s / epoch | test s | PyTorch 2.15 (MPS): accuracy, train s, test s | ratio (train) |
  |---|---|---|---|---|---|
  | GPU (Metal) | 41.2% | 19.7 | 2.3 | 41.2%, 28.4, 2.0 | 0.69 (test: 1.17) |

  `bench/dna_torch.py` is PyTorch's side (the same network, attention by
  `F.scaled_dot_product_attention`; the same batches, from the epochs'
  orders `dna prep` writes); the median epoch. Both frameworks generalize
  the same way to the held-out genera: chromosomes 75 to 77% right,
  phages 86 to 88%, plasmids 2% (87 to 90% of them called chromosome). Plasmids tend to share
  their host's composition, and the test genera are hosts the network
  has not seen: what it learns is mostly the genera of its training set.
  `bench/ops_dna.pat` times the example's ops one by one (20 calls per
  wait: the reliable measure); `./dna profile` a step by node kind, each
  node waited for (a wait costs 1.5 to 2 ms, which dominates the small
  nodes).

## Data

The examples read public datasets, downloaded once into a directory
given on the command line (`data/` by default, ignored by git):

- MNIST: `python3 tools/mnist.py data/mnist` fetches the four idx files
  from a public mirror (`MIRROR` overrides it) and writes the `.npy`
  files `examples/mnist.pat` and `bench/mnist_torch.py` read.
- DNA: `tools/dna_data.sh data/dnaclass` fetches the genomes from NCBI
  RefSeq (`ftp.ncbi.nlm.nih.gov`); `./dna prep data/dnaclass` cuts the
  fragments.

`tests/` needs no download: its `.npy` files are `tools/torch_refs.py`'s
seeded random inputs and PyTorch's outputs, and `tests/data/small.fa`
is a made-up FASTA file.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or
  <http://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.
