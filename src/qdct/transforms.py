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
from dataclasses import dataclass

import numpy as np
from threadpoolctl import ThreadpoolController

from qdct import network_mpo as nm
from qdct.tt import mpo, ops
from qdct.tt.ops import check_n, check_tol, check_train

_WORKING_TOL = 1e-14        # of the contraction of the gate network; the result is then rounded to tol
# NumPy and SciPy can each bring a BLAS with its own threads.  Building a transform alternates between the
# two on small matrices, which on default settings took up to 40 times longer than on one thread.
_BLAS = ThreadpoolController()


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
        return mpo.bonds(self.cores)

    @property
    def T(self):
        """The transpose, which is the inverse: types II and III are exchanged, type IV is symmetric."""
        return TransformMPO(self.kind, {2: 3, 3: 2, 4: 4}[self.type], self.n, nm.transpose_mirrored_mpo(self.cores))

    def apply(self, f, tol=1e-12, start=None):
        """The transform of the tensor train f, as a tensor train compressed to tol.

        With `start`, f may be longer than the transform, which then acts on the bits start, ...,
        start + n - 1 and leaves the others alone: one variable of a function of several."""
        check_tol(tol)
        check_train(f)
        if start is None:
            if len(f) != self.n:
                raise ValueError(f"the transform acts on {self.n} bits, the tensor train has {len(f)}; "
                                 "use start to transform part of a longer train")
            start = 0
        start = operator.index(start)
        if not 0 <= start <= len(f) - self.n:
            raise ValueError(f"bits {start} to {start + self.n - 1} are not all in a tensor train of {len(f)} bits")
        if len(f) == self.n:
            return ops.compress(mpo.contract(self.cores, f), tol)[0]
        return mpo.apply_inside(self.cores, f, tol, start)

    def __matmul__(self, f):
        return self.apply(f)

    def to_dense(self):
        """The 2^n x 2^n matrix; for small n only."""
        return mpo.to_dense(self.cores, "mirror")

    def __repr__(self):
        name = {2: "II", 3: "III", 4: "IV"}[self.type]
        return f"<{self.kind.upper()}-{name} on 2^{self.n} points, max bond {max(self.bonds, default=1)}>"


def dct_mpo(n, type=2, tol=1e-12):
    """The orthonormal DCT of type 2, 3 or 4 on 2^n points, as in scipy.fft.dct(..., norm="ortho")."""
    return _transform("dct", n, type, tol)


def dst_mpo(n, type=2, tol=1e-12):
    """The orthonormal DST of type 2, 3 or 4 on 2^n points, as in scipy.fft.dst(..., norm="ortho")."""
    return _transform("dst", n, type, tol)


def _transform(kind, n, type, tol):
    n = check_n(n)
    check_tol(tol)
    if type not in (2, 3, 4):
        raise ValueError(f"type must be 2, 3 or 4, got {type!r}")
    with _BLAS.limit(limits=1, user_api="blas"):
        cores = mpo.round_to(nm.cell_recursion_mpo(n, _WORKING_TOL), tol) if type == 4 else _dct2(n, tol)
    if type == 3:
        cores = nm.transpose_mirrored_mpo(cores)
    if kind == "dst":                                       # reverse one index, alternate the signs of the other
        signs = dict(out_all_X=True, in_last_Z=True) if type == 2 else dict(out_last_Z=True, in_all_X=True)
        cores = nm.dress_mirrored_mpo(cores, **signs)
    return TransformMPO(kind, type, n, cores)


def _dct2(n, tol):
    """DCT-II: its kernel rounded to tol, plus the exact term of rank one that scales row k = 0.  The sum is
    not rounded, which would lose the accuracy of that row again; see network_mpo.dct2_kernel_mpo."""
    kernel = mpo.flat(mpo.round_to(nm.dct2_kernel_mpo(n, _WORKING_TOL), tol))
    row = [np.array([1.0, 1.0, 0.0, 0.0]).reshape(1, 4, 1) / np.sqrt(2)] * n          # |0><+| on every site
    cores = ops.add(kernel, row, 1.0, 1.0 - np.sqrt(2))
    # near the ends the sum has more columns than rows: a QR removes the excess without truncating
    for _ in range(2):
        for s in range(n - 1):
            a, d, b = cores[s].shape
            if a * d >= b:
                break
            Q, R = np.linalg.qr(cores[s].reshape(a * d, b))
            cores[s], cores[s + 1] = Q.reshape(a, d, -1), np.tensordot(R, cores[s + 1], 1)
        cores = ops.reverse(cores)
    return mpo.unflat(cores)
