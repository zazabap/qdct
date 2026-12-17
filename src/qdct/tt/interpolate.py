"""Functions and vectors as tensor trains, most significant bit first.

from_function, from_vector, to_vector and evaluate are part of the public interface."""
import operator
import warnings

import numpy as np

from qdct.tt.ops import check_n, check_tol, check_train, compress, eval_mps, int_bits, product_mps, svd, tail_rank

_SAMPLED_BITS = 10          # up to this many bits from_function samples every point


def from_function(g, n, tol=1e-12):
    """Tensor train of the 2^n values g((j + 1/2) / 2^n), j = 0 ... 2^n - 1.

    g takes an array of points in [0, 1).  For n > 10 it is interpolated by polynomials of degree 23 on
    32 intervals, so it has to be smooth at that scale.  This is checked at 4096 of the points and at
    j = 0, 1, 2, 4, 8, ..., where a peak near 0 shows, and a warning gives the error found if it is too large.
    A feature that falls between these points goes unseen."""
    n = check_n(n)
    check_tol(tol)

    def values(x):
        v = np.broadcast_to(np.asarray(g(x)), np.shape(x))
        if not np.all(np.isfinite(v)):
            raise ValueError("the function is not finite at every sampled point")
        return v

    if n <= _SAMPLED_BITS:
        return from_vector(values((np.arange(2**n) + 0.5) / 2**n), tol)
    f, _ = compress(func_qtt(values, n), tol)
    # one random point in each of 2^m equal intervals, then j = 0 and the powers of two
    m = min(n, 12)
    bits = np.random.default_rng(0).integers(0, 2, (2**m, n))
    bits[:, :m] = np.arange(2**m)[:, None] >> np.arange(m - 1, -1, -1) & 1
    bits = np.vstack([bits, np.zeros((1, n), dtype=int), np.eye(n, dtype=int)])
    exact = values(bits @ 0.5 ** np.arange(1, n + 1) + 0.5 ** (n + 1))
    error = np.linalg.norm(eval_mps(f, bits) - exact)
    if error > max(100 * tol, 1e-12) * np.linalg.norm(exact):
        size = error / max(np.linalg.norm(exact), np.finfo(float).tiny)
        warnings.warn(f"from_function: the function is not resolved, relative error about {size:.0e}", stacklevel=2)
    return f


def from_vector(x, tol=1e-12):
    """Tensor train of a vector of length 2^n, compressed to tol."""
    check_tol(tol)
    x = np.asarray(x)
    n = x.size.bit_length() - 1
    if x.ndim != 1 or n < 1 or x.size != 2**n:
        raise ValueError(f"expected a vector whose length is a power of two and at least 2, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("the vector has entries that are not finite")
    drop = tol * np.linalg.norm(x) / np.sqrt(max(n - 1, 1))         # per bond, as in qdct.tt.ops.compress
    cores, rest = [], x.reshape(1, -1)
    for _ in range(n - 1):
        left = rest.shape[0]
        U, S, Vh = svd(rest.reshape(2 * left, -1))
        keep = tail_rank(S, drop)
        cores.append(U[:, :keep].reshape(left, 2, keep))
        rest = S[:keep, None] * Vh[:keep]
    cores.append(rest.reshape(-1, 2, 1))
    return cores


def to_vector(f):
    """The vector of length 2^n that the tensor train f stands for; for small n only."""
    check_train(f)
    v = f[0]
    for c in f[1:]:
        v = np.tensordot(v, c, 1)
    return v.reshape(-1)


def evaluate(f, indices):
    """The entries of the tensor train f at the given positions, without forming the vector.

    indices is an integer from 0 to 2^len(f) - 1 or an array of them; the result has its shape.  In a train of
    two variables, with n bits for the second, the entry (i, j) is at (i << n) + j.  From 64 bits on this needs
    Python integers, as those of NumPy overflow without an error: i.astype(object) converts an array."""
    check_train(f)
    indices = np.asarray(indices, dtype=object)
    flat = [operator.index(i) for i in indices.reshape(-1)]
    for i in flat:
        if not 0 <= i < 2 ** len(f):
            raise IndexError(f"index {i} is outside a tensor train of 2^{len(f)} entries")
    return eval_mps(f, int_bits(flat, len(f))).reshape(indices.shape)[()]


# ------------------------------------------------------------------ interpolation
def cheb_nodes(K):
    return 0.5 * (1 - np.cos(np.pi * (np.arange(K) + 0.5) / K))      # in (0,1)


def lagrange_matrix(nodes, x):
    """L[i, a] = ell_a(x_i) for Lagrange basis on 'nodes' (barycentric)."""
    K = len(nodes)
    w = np.array([1.0 / np.prod(nodes[a] - np.delete(nodes, a)) for a in range(K)])
    x = np.atleast_1d(x)
    D = x[:, None] - nodes[None, :]
    exact = np.isclose(D, 0.0, atol=1e-15)
    D[exact] = 1.0
    T = w[None, :] / D
    L = T / T.sum(axis=1, keepdims=True)
    hit = exact.any(axis=1)
    L[hit] = exact[hit].astype(float)
    return L


def func_qtt(g, n, K=24, L0=5, off=0.5):
    """QTT (MSB-first) of g((j+off)/N), j=0..N-1.  Exact binary tree for the first L0 bits,
    then Chebyshev-Lagrange interpolation cores (Lindsey-type interpolative construction).
    Accuracy requires g to be resolved by degree-(K-1) polynomials on intervals of length 2^-L0."""
    L0 = max(1, min(L0, n - 1))
    c = cheb_nodes(K)
    cores = []
    for s in range(L0 - 1):
        G = np.zeros((2**s, 2, 2 ** (s + 1)))
        for a in range(2**s):
            for b in range(2):
                G[a, b, 2 * a + b] = 1.0
        cores.append(G)
    xI = np.arange(2**L0) / 2.0**L0
    V = g(xI[:, None] + c[None, :] / 2.0**L0)                         # (2^L0, K)
    cores.append(V.reshape(2 ** (L0 - 1), 2, K))
    Pb = [lagrange_matrix(c, (b + c) / 2.0) for b in range(2)]         # Pb[b][beta, alpha]
    for s in range(L0, n - 1):
        cores.append(np.stack([Pb[0].T, Pb[1].T], axis=1))             # (alpha, b, beta)
    last = np.stack([lagrange_matrix(c, np.array([(b + off) / 2.0]))[0] for b in range(2)], axis=1)
    cores.append(last.reshape(K, 2, 1))
    return cores


def func_qtt_sing(g, n, g0, g1, K=32):
    """QTT (MSB-first) of a function of the integer k with multiscale structure at k -> 0:
    value g(k/N) for k >= 2 (g smooth on each dyadic shell [2^-s-1, 2^-s)), g0 at k=0, g1 at k=1.
    Bond K+1: state 0 = 'all bits so far zero', states 1..K = Chebyshev values on a shell."""
    c = cheb_nodes(K)
    Pb = [lagrange_matrix(c, (b + c) / 2.0) for b in range(2)]
    cores = []
    for s in range(n - 1):
        G = np.zeros((K + 1, 2, K + 1))
        G[0, 0, 0] = 1.0
        G[0, 1, 1:] = g(2.0 ** (-1 - s) * (1.0 + c))
        G[1:, 0, 1:] = Pb[0].T
        G[1:, 1, 1:] = Pb[1].T
        cores.append(G)
    G = np.zeros((K + 1, 2, 1))
    G[0, 0, 0] = g0
    G[0, 1, 0] = g1
    for b in range(2):
        G[1:, b, 0] = lagrange_matrix(c, np.array([b / 2.0]))[0]
    cores.append(G)
    cores[0] = cores[0][:1]
    return cores


def indicator_less(J, n):
    """MSB-first QTT of [j < J], 0 <= J <= 2^n (python int).  Exact, bond 2."""
    if J >= 2**n:
        return product_mps([np.ones(2)] * n)
    cores = []
    for s in range(n):
        Jb = (J >> (n - 1 - s)) & 1
        G = np.zeros((2, 2, 2))                 # states: 0 = equal so far, 1 = already less
        for b in range(2):
            G[1, b, 1] = 1.0
            if b < Jb:
                G[0, b, 1] = 1.0
            elif b == Jb:
                G[0, b, 0] = 1.0
        cores.append(G)
    cores[0] = cores[0][:1]
    cores[-1] = cores[-1][:, :, 1:2]
    return cores


def phase_product(n, num, den_pow, const=0.0, msb_first=True):
    """Complex product state exp(i*pi*(num*k)/2^den_pow + i*pi*const), num a python int (exact
    reduction mod 2^(den_pow+1))."""
    vecs = []
    mod = 1 << (den_pow + 1)
    for s in range(n):
        a = n - 1 - s if msb_first else s
        r = (num * (1 << a)) % mod
        vecs.append(np.array([1.0, np.exp(1j * np.pi * (r / float(1 << den_pow)))]))
    X = product_mps(vecs)
    X[0] = X[0] * np.exp(1j * np.pi * const)
    return X
