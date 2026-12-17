"""The public interface: the orthonormal DCT and DST of types II, III and IV on 2^n points as matrix
product operators (MPOs), and tensor trains to apply them to.

    W = dct_mpo(12, type=4)          # the transform
    y = W @ from_function(g, 12)     # its action on a tensor train
    x = W.T @ y                      # the transpose is the inverse

A tensor train is a plain list of n arrays of shape (left, 2, right), one per bit of the index, most
significant bit first, with outer bonds 1; this holds for the input and the output of a transform.

A train of several variables is the same list with the bits of one variable after the other, and a
transform can act on one of them: W.apply(f, start=12) takes the bits from position 12 on.

Tolerances are relative errors in the Frobenius norm, for an MPO as for a tensor train (for the latter
this is the 2-norm of the vector).  For an MPO this is an average over the inputs: on one input of
norm 1 the error can in principle reach sqrt(2^n) tol.  For constant and other smooth inputs the
error is of the order of 1e-12 at the default tolerance for all six transforms, up to n = 60.
"""
import operator
import warnings
from dataclasses import dataclass

import numpy as np
from threadpoolctl import ThreadpoolController

from qdct import network_mpo as nm
from qdct import qtt
from qdct.mpo import to_dense

_WORKING_TOL = 1e-14        # of the contraction of the gate network; the result is then rounded to tol
# NumPy and SciPy can each bring a BLAS with its own threads.  Building a transform alternates between the
# two on small matrices, which on default settings took up to 40 times longer than on one thread.
_BLAS = ThreadpoolController()
_SAMPLED_BITS = 10          # up to this many bits from_function samples every point


@dataclass(frozen=True, repr=False, eq=False)
class TransformMPO:
    """A transform on 2^n points as an MPO; made by dct_mpo and dst_mpo.

    cores: n arrays (left, out, in, right).  Core s holds the output bit of weight 2^(n-1-s) and the
    input bit of weight 2^s: the output runs from its most significant bit, the input from its least
    significant one.  `apply` takes care of this."""
    kind: str
    type: int
    n: int
    cores: list

    @property
    def bonds(self):
        """The n - 1 bond dimensions."""
        return [c.shape[3] for c in self.cores[:-1]]

    @property
    def T(self):
        """The transpose, which is the inverse: types II and III are exchanged, type IV is symmetric."""
        return TransformMPO(self.kind, {2: 3, 3: 2, 4: 4}[self.type], self.n, nm.transpose_mirrored_mpo(self.cores))

    def apply(self, f, tol=1e-12, start=None):
        """The transform of the tensor train f, as a tensor train compressed to tol.

        With `start`, f may be longer than the transform, which then acts on the bits start, ...,
        start + n - 1 and leaves the others alone: one variable of a function of several."""
        _check_tol(tol)
        _check_train(f)
        if start is None:
            if len(f) != self.n:
                raise ValueError(f"the transform acts on {self.n} bits, the tensor train has {len(f)}; "
                                 "use start to transform part of a longer train")
            return qtt.compress(self._contract(f), tol)[0]
        start = operator.index(start)
        if not 0 <= start <= len(f) - self.n:
            raise ValueError(f"bits {start} to {start + self.n - 1} are not all in a tensor train of {len(f)} bits")
        if len(f) == self.n:
            return qtt.compress(self._contract(f), tol)[0]
        return self._apply_inside(f, tol, start)

    def _contract(self, f):
        """The product without truncation.  The cores of f are taken in reverse, as the input runs from
        its least significant bit: a bond left of f ends up on the right, and the other way round."""
        out = []
        for w, a in zip(self.cores, qtt.reverse(f)):
            c = np.einsum("aoib,cid->acobd", w, a, optimize=True)
            out.append(c.reshape(w.shape[0] * a.shape[0], 2, w.shape[3] * a.shape[2]))
        return out

    def _apply_inside(self, f, tol, start):
        """The transform of the bits start, ..., start + n - 1.  It exchanges the two bonds that join them
        to the rest, so these become sites of the chain and are moved past the bits, back to their sides.
        The rest is kept orthogonal, so an error made on the block is the error of the whole; each of the
        four truncating sweeps gets a quarter of tol."""
        tol = tol / 4
        left = qtt.canon_left(f[:start + 1])
        block = [left.pop(), *f[start + 1:start + self.n]]
        right = qtt.canon_left(qtt.reverse([block.pop(), *f[start + self.n:]]))
        block.append(qtt.reverse([right.pop()])[0])
        right = qtt.reverse(right)
        dl, dr = block[0].shape[0], block[-1].shape[2]
        chain = [np.eye(dr)[None], *self._contract(block), np.eye(dl)[:, :, None]]
        chain, _ = qtt.compress(chain, tol)
        drop = tol * np.linalg.norm(chain[0]) / np.sqrt(self.n + 1)
        for s in range(self.n):                             # the right bond, from the left end
            chain[s], chain[s + 1] = _swap(chain[s], chain[s + 1], drop, "right")
        for s in range(self.n, -1, -1):                     # the left bond, from the right end
            chain[s], chain[s + 1] = _swap(chain[s], chain[s + 1], drop, "left")
        first, *out, last = chain
        out[0] = np.tensordot(first[0], out[0], 1)
        out[-1] = np.tensordot(out[-1], last[:, :, 0], 1)
        return qtt.compress(left + out + right, tol)[0]

    def __matmul__(self, f):
        return self.apply(f)

    def to_dense(self):
        """The 2^n x 2^n matrix; for small n only."""
        return to_dense(self.cores, "mirror")

    def __repr__(self):
        name = {2: "II", 3: "III", 4: "IV"}[self.type]
        return f"<{self.kind.upper()}-{name} on 2^{self.n} points, max bond {max(self.bonds, default=1)}>"


def dct_mpo(n, type=2, tol=1e-12):
    """The orthonormal DCT of type 2, 3 or 4 on 2^n points, as in scipy.fft.dct(..., norm="ortho")."""
    return _transform("dct", n, type, tol)


def dst_mpo(n, type=2, tol=1e-12):
    """The orthonormal DST of type 2, 3 or 4 on 2^n points, as in scipy.fft.dst(..., norm="ortho")."""
    return _transform("dst", n, type, tol)


def from_function(g, n, tol=1e-12):
    """Tensor train of the 2^n values g((j + 1/2) / 2^n), j = 0 ... 2^n - 1.

    g takes an array of points in [0, 1).  For n > 10 it is interpolated by polynomials of degree 23 on
    32 intervals, so it has to be smooth at that scale.  This is checked on 4096 of the points, and a
    warning gives the error found if it is too large; a feature that falls between them goes unseen."""
    n = _check_n(n)
    _check_tol(tol)

    def values(x):
        v = np.broadcast_to(np.asarray(g(x)), np.shape(x))
        if not np.all(np.isfinite(v)):
            raise ValueError("the function is not finite at every sampled point")
        return v

    if n <= _SAMPLED_BITS:
        return from_vector(values((np.arange(2**n) + 0.5) / 2**n), tol)
    f, _ = qtt.compress(qtt.func_qtt(values, n), tol)
    # one random point in each of 2^m equal intervals
    m = min(n, 12)
    bits = np.random.default_rng(0).integers(0, 2, (2**m, n))
    bits[:, :m] = np.arange(2**m)[:, None] >> np.arange(m - 1, -1, -1) & 1
    exact = values(bits @ 0.5 ** np.arange(1, n + 1) + 0.5 ** (n + 1))
    error = np.linalg.norm(qtt.eval_mps(f, bits) - exact)
    if error > max(100 * tol, 1e-12) * np.linalg.norm(exact):
        size = error / max(np.linalg.norm(exact), np.finfo(float).tiny)
        warnings.warn(f"from_function: the function is not resolved, relative error about {size:.0e}", stacklevel=2)
    return f


def from_vector(x, tol=1e-12):
    """Tensor train of a vector of length 2^n, compressed to tol."""
    _check_tol(tol)
    x = np.asarray(x)
    n = x.size.bit_length() - 1
    if x.ndim != 1 or n < 1 or x.size != 2**n:
        raise ValueError(f"expected a vector whose length is a power of two and at least 2, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("the vector has entries that are not finite")
    drop = tol * np.linalg.norm(x) / np.sqrt(max(n - 1, 1))         # per bond, as in qtt.compress
    cores, rest = [], x.reshape(1, -1)
    for _ in range(n - 1):
        left = rest.shape[0]
        U, S, Vh = qtt.svd(rest.reshape(2 * left, -1))
        keep = _rank(S, drop)
        cores.append(U[:, :keep].reshape(left, 2, keep))
        rest = S[:keep, None] * Vh[:keep]
    cores.append(rest.reshape(-1, 2, 1))
    return cores


def to_vector(f):
    """The vector of length 2^n that the tensor train f stands for; for small n only."""
    _check_train(f)
    v = f[0]
    for c in f[1:]:
        v = np.tensordot(v, c, 1)
    return v.reshape(-1)


def _transform(kind, n, type, tol):
    n = _check_n(n)
    _check_tol(tol)
    if type not in (2, 3, 4):
        raise ValueError(f"type must be 2, 3 or 4, got {type!r}")
    with _BLAS.limit(limits=1, user_api="blas"):
        cores = _round(nm.cell_recursion_mpo(n, _WORKING_TOL), tol) if type == 4 else _dct2(n, tol)
    if type == 3:
        cores = nm.transpose_mirrored_mpo(cores)
    if kind == "dst":                                       # reverse one index, alternate the signs of the other
        signs = dict(out_all_X=True, in_last_Z=True) if type == 2 else dict(out_last_Z=True, in_all_X=True)
        cores = nm.dress_mirrored_mpo(cores, **signs)
    return TransformMPO(kind, type, n, cores)


def _round(cores, tol):
    cores, _ = qtt.compress([c.reshape(c.shape[0], 4, c.shape[3]) for c in cores], tol)
    return [c.reshape(c.shape[0], 2, 2, c.shape[2]) for c in cores]


def _dct2(n, tol):
    """DCT-II: its kernel rounded to tol, plus the exact term of rank one that scales row k = 0.  The sum is
    not rounded, which would lose the accuracy of that row again; see network_mpo.dct2_kernel_mpo."""
    kernel = [c.reshape(c.shape[0], 4, c.shape[3]) for c in _round(nm.dct2_kernel_mpo(n, _WORKING_TOL), tol)]
    row = [np.array([1.0, 1.0, 0.0, 0.0]).reshape(1, 4, 1) / np.sqrt(2)] * n          # |0><+| on every site
    cores = qtt.add(kernel, row, 1.0, 1.0 - np.sqrt(2))
    # near the ends the sum has more columns than rows: a QR removes the excess without truncating
    for _ in range(2):
        for s in range(n - 1):
            a, d, b = cores[s].shape
            if a * d >= b:
                break
            Q, R = np.linalg.qr(cores[s].reshape(a * d, b))
            cores[s], cores[s + 1] = Q.reshape(a, d, -1), np.tensordot(R, cores[s + 1], 1)
        cores = qtt.reverse(cores)
    return [c.reshape(c.shape[0], 2, 2, c.shape[2]) for c in cores]


def _swap(A, B, drop, centre):
    """Exchange two neighbouring sites; singular values of norm up to `drop` are left out, and the
    weights go to the site named by `centre`."""
    (a, p, _), (_, q, b) = A.shape, B.shape
    U, S, Vh = qtt.svd(np.tensordot(A, B, 1).transpose(0, 2, 1, 3).reshape(a * q, p * b))
    keep = _rank(S, drop)
    U, S, Vh = U[:, :keep], S[:keep], Vh[:keep]
    if centre == "right":
        Vh = S[:, None] * Vh
    else:
        U = U * S
    return U.reshape(a, q, keep), Vh.reshape(keep, p, b)


def _rank(S, drop):
    """The number of singular values to keep so that the norm of the others is at most `drop`."""
    return max(1, int(np.sum(np.sqrt(np.cumsum(S[::-1] ** 2))[::-1] > drop)))


def _check_n(n):
    n = operator.index(n)
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    return n


def _check_tol(tol):
    if not 0 <= tol < 1:
        raise ValueError(f"tol must be in [0, 1), got {tol}")


def _check_train(f):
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
