"""Tensor trains: lists of cores (left, d, right) with outer bonds 1, and their algebra.

Nothing here forms the full vector.  The sites can be bits (d = 2) or the sites of an operator (d = 4;
see qdct.tt.mpo and qdct.tt.sites).  compress bounds the relative error of the whole train, in the
Frobenius norm."""
import operator

import numpy as np
import scipy.linalg as sla


def svd(M):
    """Thin SVD, for the whole package.  SciPy's and not NumPy's: a few singular values of the transforms
    lie at 1e-14 of the largest, and the bonds quoted in the paper at that tolerance were counted with it."""
    try:
        return sla.svd(M, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    except Exception:                                   # noqa: BLE001
        return sla.svd(M, full_matrices=False, lapack_driver="gesvd")


def tail_rank(S, drop):
    """The number of singular values to keep so that the norm of the others is at most `drop`."""
    return max(1, int(np.sum(np.sqrt(np.cumsum(S[::-1] ** 2))[::-1] > drop)))


def bonds(c):
    return [x.shape[2] for x in c[:-1]]


def canon_left(cores):
    cores = list(cores)
    for s in range(len(cores) - 1):
        l, d, r = cores[s].shape
        Q, R = np.linalg.qr(cores[s].reshape(l * d, r))
        cores[s] = Q.reshape(l, d, -1)
        cores[s + 1] = np.tensordot(R, cores[s + 1], 1)
    return cores


def norm(cores):
    return float(np.linalg.norm(canon_left(cores)[-1]))


def compress(cores, eps=1e-12, cap=None):
    """Two-sweep SVD recompression.  eps = relative Frobenius target for the whole tensor
    (eps/sqrt(P-1) per bond, tail-sum criterion).  Returns (cores, rel. discarded weight)."""
    P = len(cores)
    cores = canon_left(cores)
    nrm = np.linalg.norm(cores[-1])
    if nrm == 0:
        return cores, 0.0
    delta = eps * nrm / np.sqrt(max(P - 1, 1))
    disc = 0.0
    for s in range(P - 1, 0, -1):
        l, d, r = cores[s].shape
        U, S, Vh = svd(cores[s].reshape(l, d * r))
        keep = tail_rank(S, delta)
        if cap:
            keep = min(keep, cap)
        disc += float(np.sum(S[keep:] ** 2))
        cores[s] = Vh[:keep].reshape(keep, d, r)
        cores[s - 1] = np.tensordot(cores[s - 1], U[:, :keep] * S[:keep], 1)
    return cores, float(np.sqrt(disc) / nrm)


def truncate(W, cap=None, eps=1e-16):
    return compress(W, eps, cap)


def swap(A, B, drop, centre):
    """Exchange two neighbouring sites; singular values of norm up to `drop` are left out, and the
    weights go to the site named by `centre`."""
    (a, p, _), (_, q, b) = A.shape, B.shape
    U, S, Vh = svd(np.tensordot(A, B, 1).transpose(0, 2, 1, 3).reshape(a * q, p * b))
    keep = tail_rank(S, drop)
    U, S, Vh = U[:, :keep], S[:keep], Vh[:keep]
    if centre == "right":
        Vh = S[:, None] * Vh
    else:
        U = U * S
    return U.reshape(a, q, keep), Vh.reshape(keep, p, b)


def add(A, B, ca=1.0, cb=1.0):
    """ca*A + cb*B by direct sum of bonds."""
    P = len(A)
    out = []
    for s in range(P):
        a, b = A[s], B[s]
        if s == 0:
            a = a * ca
            b = b * cb
        la, d, ra = a.shape
        lb, _, rb = b.shape
        if P == 1:
            out.append(a + b)
        elif s == 0:
            out.append(np.concatenate([a, b], axis=2))
        elif s == P - 1:
            out.append(np.concatenate([a, b], axis=0))
        else:
            c = np.zeros((la + lb, d, ra + rb), dtype=np.result_type(a, b))
            c[:la, :, :ra] = a
            c[la:, :, ra:] = b
            out.append(c)
    return out


def scale(A, c):
    A = list(A)
    A[0] = A[0] * c
    return A


def hadamard(A, B):
    out = []
    for a, b in zip(A, B):
        la, d, ra = a.shape
        lb, _, rb = b.shape
        out.append(np.einsum("adb,cde->acdbe", a, b).reshape(la * lb, d, ra * rb))
    return out


def dot(A, B):
    E = np.ones((1, 1))
    for a, b in zip(A, B):
        E = np.einsum("ac,adb,cde->be", E, a, b, optimize=True)
    return float(E[0, 0])


def rel_diff(A, B):
    """||A - B|| / ||B||, by canonicalising the direct sum (no cancellation floor)."""
    return norm(add(A, B, 1.0, -1.0)) / norm(B)


def reverse(A):
    return [np.ascontiguousarray(c.transpose(2, 1, 0)) for c in A[::-1]]


def product_mps(vecs):
    return [np.asarray(v).reshape(1, -1, 1) for v in vecs]


def realify(X, take="re"):
    """Real MPS equal to Re(X) (or Im(X)) for a complex MPS X; bond 2*chi."""
    X = list(X)
    if take == "im":
        X[0] = X[0] * (-1j)
    P = len(X)
    out = []
    for s, c in enumerate(X):
        re, im = c.real, c.imag
        if P == 1:
            out.append(re.copy())
        elif s == 0:
            out.append(np.concatenate([re, -im], axis=2))
        elif s == P - 1:
            out.append(np.concatenate([re, im], axis=0))
        else:
            top = np.concatenate([re, -im], axis=2)
            bot = np.concatenate([im, re], axis=2)
            out.append(np.concatenate([top, bot], axis=0))
    return out


def eval_mps(A, bits):
    """bits: (M, P) int array of physical indices.  Returns the M entries."""
    M = bits.shape[0]
    dtype = np.result_type(*{c.dtype for c in A})
    out = np.empty(M, dtype=dtype)
    for i0 in range(0, M, 20000):
        b = bits[i0:i0 + 20000]
        v = np.ones((b.shape[0], 1), dtype=dtype)
        for s, c in enumerate(A):
            w = np.empty((b.shape[0], c.shape[2]), dtype=dtype)
            for value in range(c.shape[1]):             # one matrix product for all rows with this index
                rows = b[:, s] == value
                w[rows] = v[rows] @ c[:, value]
            v = w
        out[i0:i0 + 20000] = v[:, 0]
    return out


def int_bits(idx, n, msb_first=True):
    """idx: object array of python ints -> (M, n) bit array."""
    idx = np.asarray(idx, dtype=object)
    cols = []
    for s in range(n):
        a = n - 1 - s if msb_first else s
        cols.append(np.array([(int(i) >> a) & 1 for i in idx], dtype=np.int64))
    return np.stack(cols, axis=1)


# ------------------------------------------------------------------ checks of the input
def check_n(n):
    n = operator.index(n)
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    return n


def check_tol(tol):
    if not 0 <= tol < 1:
        raise ValueError(f"tol must be in [0, 1), got {tol}")


def check_train(f):
    if not isinstance(f, (list, tuple)):
        raise TypeError(f"expected a tensor train (a list of cores), got {type(f).__name__}; qdct.from_vector converts a vector")
    shapes = [np.shape(c) for c in f]
    left = 1
    for s, shape in enumerate(shapes):
        if len(shape) != 3 or shape[:2] != (left, 2):
            raise ValueError(f"core {s} of the tensor train has shape {shape}, expected ({left}, 2, right)")
        left = shape[2]
    if not shapes or left != 1:
        raise ValueError("a tensor train needs at least one core, and its last bond must be 1")
