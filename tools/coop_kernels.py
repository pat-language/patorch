"""Writes patorch's matrix-unit kernels (src/gpu.pat, k_matmul_coop*):
one template unrolled per block shape, since a kernel cannot index an
array of cooperative matrices. Prints the four kernels; they replace
the block from `def k_matmul_coop(` up to `def k_softmax_back(`.

    python3 tools/coop_kernels.py > /tmp/coop.pat

A block is BM x BN, four SIMD groups in SGR x SGC, each FR x FC
accumulators of 8 x 8. A block inside c (k a multiple of 8) loads its
fragments from the buffers directly: 4.0 TFLOPS at 2048^3 on an M2 Pro,
against 1.4 through workgroup memory. Elsewhere, tiles BM x BK and BK x
BN in workgroup memory,
their rows padded by PA and PB elements (BK 16 and padding 4 measured
best on an M2 Pro; a deeper BK is slower).
"""
def gen(name, BM, BN, SGR, SGC, FR, FC, BK=16, PA=4, PB=4):
    assert BM == SGR*FR*8 and BN == SGC*FC*8 and SGR*SGC == 4
    NA = BM*BK//128; NB = BK*BN//128
    AK = BK + PA; BNP = BN + PB
    SA = BM*AK; SH = SA + BK*BNP
    assert 4*FC*64 <= SH
    L=[]; w=L.append
    w(f'''@kernel(WorkgroupSize[128, 1, 1])
def {name}(
    a: GpuBuffer[float32],
    b: GpuBuffer[float32],
    c: GpuBuffer[float32],
    p: GpuBuffer[uint32],
    sh: Workgroup[float32, {SH}],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """k_matmul on the GPU's matrix units (cooperative 8 x 8 matrices: Apple
    SIMD-group matrices, tensor cores): a workgroup of four SIMD groups
    ({SGR} x {SGC}) computes a {BM} x {BN} block of c, each SIMD group {FR*8} x
    {FC*8} of it as {FR} x {FC} accumulators. A block inside c, when k is a
    multiple of 8, loads its fragments straight from a and b (coop_load,
    coop_load_t where transposed); else through {BM} x {BK} tiles of op(a)
    and {BK} x {BN} tiles of op(b) staged in workgroup memory (zeros past
    the edges). A block inside c is stored directly; an edge block goes
    through workgroup memory, 8 rows at a time. Same parameters as
    k_matmul, split-K included (accumulate unused).

    a: the left matrix (m x k, or k x m transposed).
    b: the right (k x n, or n x k transposed).
    c: the product.
    p: m, n, k, a transposed, b transposed, accumulate, the k chunk of
        a workgroup along z (split-K: its block of c at z m n), a's and
        b's batch strides, batched (1: workgroup z multiplies matrix z),
        direct (1: k a multiple of 8, the blocks inside c load their
        fragments from a and b), a's and b's row strides as stored.
    sh: op(a)'s tile at sh[r * {AK} + kk], op(b)'s at sh[{SA} + kk * {BNP} +
        col]; then a SIMD group's 8 x {FC*8} rows of c at sh[g * {FC*64} + rr *
        {FC*8} + cc].
    group_id: the workgroup ({BN}-column block, {BM}-row block, k chunk).
    local_id: the invocation in its workgroup.
    """
    var m = int(p[0])
    var n = int(p[1])
    var k = int(p[2])
    var tra = p[3] == 1
    var trb = p[4] == 1
    var chunk = int(p[6])
    # a batch (p[9] = 1): workgroup z multiplies matrix z of a and of b
    # (p[7] and p[8] elements apart; 0: one matrix for all) over the whole
    # of k, into its block of c
    var zb = group_id[2]
    var kbeg = 0 if p[9] == 1 else zb * chunk
    var abase = zb * int(p[7])
    var bbase = zb * int(p[8])
    # the operands\' row strides as stored (p[11], p[12]): k or m, n or
    # k, or wider (a sequence\'s windows, rows apart by a stride)
    var lda = int(p[11])
    var ldb = int(p[12])
    var kend = min(k, kbeg + chunk)
    var cbase = group_id[2] * m * n
    var lin = local_id[0]
    var g = lin / 32
    var sr = (g / {SGC}) * {FR*8}
    var sc = (g % {SGC}) * {FC*8}
    var row0 = group_id[1] * {BM}
    var col0 = group_id[0] * {BN}''')
    for i in range(FR):
        for j in range(FC):
            w(f'    var c{i}_{j}: CoopMat[8, 8, float32, C] = coop_mat()')
    # the direct path: every fragment straight from a and b
    w(f'''    # the block inside c and k a multiple of 8: each SIMD group loads
    # its fragments from a and b (transposed where they are), no
    # workgroup memory, no barrier. Each path is a loop that runs no step
    # unless it applies: naga takes a matrix operation's control flow as
    # uniform only under conditions on the parameter words themselves,
    # while a loop's bounds may be anything
    var direct = 1 if p[10] == 1 and row0 + {BM} <= m and col0 + {BN} <= n else 0
    var ar = row0 + sr
    var bc = col0 + sc
    var d0 = kbeg / 8''')
    def loop(ta, tb):
        nm = ("t" if ta else "n") + ("t" if tb else "n")
        cond = ("p[3] == 1" if ta else "p[3] == 0") + " and " + ("p[4] == 1" if tb else "p[4] == 0")
        w(f"    var d_{nm} = kend / 8 if direct == 1 and {cond} else d0")
        w(f"    for t in range(d0, d_{nm}):")
        w(f"        var k0 = t * 8")
        for i in range(FR):
            if ta:
                w(f"        var a{i}: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + {8*i}, lda)")
            else:
                w(f"        var a{i}: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + {8*i}) * lda + k0, lda)")
        for j in range(FC):
            if tb:
                w(f"        var b{j}: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + {8*j}) * ldb + k0, ldb)")
            else:
                w(f"        var b{j}: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + {8*j}, ldb)")
        for i in range(FR):
            for j in range(FC):
                w(f"        c{i}_{j} = coop_mul_add(a{i}, b{j}, c{i}_{j})")
    for ta in (True, False):
        for tb in (True, False):
            loop(ta, tb)
    w(f"    # else the staged path")
    w(f"    var s1 = kbeg / {BK} if direct == 1 else (kend + {BK-1}) / {BK}")
    w(f'''    for t in range(kbeg / {BK}, s1):
        var k0 = t * {BK}
        for e in range(0, {NA}):
            var idx = lin + e * 128
            # op(a)'s element (r, kk), read along a's rows
            var r = idx / {BK}
            var kk = idx % {BK}
            if tra:
                r = idx % {BM}
                kk = idx / {BM}
            var av: float32 = 0.0
            if row0 + r < m and k0 + kk < kend:
                if tra:
                    av = a[abase + (k0 + kk) * lda + row0 + r]
                else:
                    av = a[abase + (row0 + r) * lda + k0 + kk]
            sh[r * {AK} + kk] = av
        for e in range(0, {NB}):
            var idx = lin + e * 128
            # op(b)'s element (kk, col)
            var col = idx % {BN}
            var kb = idx / {BN}
            if trb:
                col = idx / {BK}
                kb = idx % {BK}
            var bv: float32 = 0.0
            if col0 + col < n and k0 + kb < kend:
                if trb:
                    bv = b[bbase + (col0 + col) * ldb + k0 + kb]
                else:
                    bv = b[bbase + (k0 + kb) * ldb + col0 + col]
            sh[{SA} + kb * {BNP} + col] = bv
        workgroup_barrier()
        for s in range(0, {BK//8}):''')
    for i in range(FR):
        w(f'            var a{i}: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + {8*i}) * {AK} + s * 8, {AK})')
    for j in range(FC):
        w(f'            var b{j}: CoopMat[8, 8, float32, B] = coop_load(sh, {SA} + s * {8*BNP} + sc + {8*j}, {BNP})')
    for i in range(FR):
        for j in range(FC):
            w(f'            c{i}_{j} = coop_mul_add(a{i}, b{j}, c{i}_{j})')
    w(f'''        workgroup_barrier()
    if row0 + {BM} <= m and col0 + {BN} <= n:
        var o = cbase + (row0 + sr) * n + col0 + sc''')
    for i in range(FR):
        for j in range(FC):
            w(f'        coop_store(c, o + {8*i} * n + {8*j}, n, c{i}_{j})')
    w('    else:')
    for i in range(FR):
        w(f"        # rows {8*i}..{8*i+7} of each SIMD group's block")
        for j in range(FC):
            w(f'        coop_store(sh, g * {FC*64} + {8*j}, {FC*8}, c{i}_{j})')
        w(f'''        workgroup_barrier()
        for e in range(0, {FC*2}):
            var idx = lin + e * 128
            var q = idx / {FC*64}
            var row = row0 + (q / {SGC}) * {FR*8} + {8*i} + (idx % {FC*64}) / {FC*8}
            var col = col0 + (q % {SGC}) * {FC*8} + idx % {FC*8}
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()''')
    return '\n'.join(L)+'\n'

SPECS = {
    "k_matmul_coop": (64, 64, 2, 2, 4, 4),
    "k_matmul_coop_wide": (32, 128, 1, 4, 4, 4),
    "k_matmul_coop_thin": (16, 256, 1, 4, 2, 8),
    "k_matmul_coop_small": (16, 32, 2, 2, 1, 2),
}

if __name__ == "__main__":
    print("\n".join(gen(n, *v) for n, v in SPECS.items()), end="")
