"""patorch: neural networks after PyTorch (see README.md).

The modules: tensor (float32 tensors and their kernels), autograd (the
tape), nn (parameters, layers, initialization), optim (SGD, Adam), gpu
(the device and its kernels), fasta (DNA sequences, record by record).
A program imports them as `from patorch.autograd import Graph`.
"""

import tensor
import autograd
import nn
import optim
import gpu
import fasta
