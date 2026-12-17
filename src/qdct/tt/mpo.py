"""Matrix product operators with four-index cores (left, out, in, right) of the operator itself.

Two pairings of the output and input bits on the sites occur: 'wire' (site s holds output wire s and
input wire s) and 'mirror' (output wire s and input wire m-1-s, the pairing of the transforms).

There are two rules of truncation.  compress keeps, bond by bond, the singular values s_i > tol * s_0: the
bonds quoted in the paper for the gate networks are counted this way.  round_to bounds the relative
Frobenius error of the whole operator, as qdct.tt.ops.compress does for a tensor train: this is the
tolerance of the public interface.

The other format of an operator, with three-index cores and a list of sites, is in qdct.tt.sites."""
import numpy as np

from qdct.tt import ops
from qdct.tt.ops import svd


def bonds(M):
    return [c.shape[3] for c in M[:-1]]


def kept(S, tol, cap=None):
    """number of singular values kept: s_i > tol * s_0, at least one, at most cap"""
    keep = max(1, int(np.sum(S > tol * S[0])))
    return keep if cap is None else min(keep, cap)


def pairing_axes(m, pairing):
    """axes (out_0, ..., out_{m-1}, in_0, ..., in_{m-1}) of a dense matrix in the order of the sites"""
    return [ax for s in range(m) for ax in (s, m + (s if pairing == 'wire' else m - 1 - s))]


def tt_svd(T, pairing, tol):
    """dense 2^m x 2^m matrix -> MPO cores"""
    m = int(round(np.log2(T.shape[0])))
    psi = np.transpose(T.reshape([2] * (2 * m)), pairing_axes(m, pairing)).reshape(1, -1)
    cores, chi = [], 1
    for _ in range(m - 1):
        U, S, Vh = svd(psi.reshape(chi * 4, -1))
        keep = kept(S, tol)
        cores.append(U[:, :keep].reshape(chi, 2, 2, keep))
        psi, chi = S[:keep, None] * Vh[:keep], keep
    cores.append(psi.reshape(chi, 2, 2, 1))
    return cores


def to_dense(cores, pairing):
    """MPO cores -> dense 2^m x 2^m matrix"""
    m = len(cores)
    A = cores[0][0]                                   # (o, i, r)
    for c in cores[1:]:
        A = np.tensordot(A, c, axes=([-1], [0]))
    return np.transpose(A[..., 0], np.argsort(pairing_axes(m, pairing))).reshape(2 ** m, 2 ** m)


def absorb_out(M, G, a):
    """G (wire cores on wires a..) applied AFTER M: acts on the output legs, wire w on site w"""
    M = list(M)
    for k, c in enumerate(G):
        s = a + k
        T = np.einsum('aopb,cpid->acoibd', c, M[s])
        sh = T.shape
        M[s] = T.reshape(sh[0] * sh[1], 2, 2, sh[4] * sh[5])
    return M


def absorb_in(M, G, a):
    """G (wire cores on wires a..) applied BEFORE M: acts on the input legs, wire w on site
    n-1-w, so the gate chain is laid on the sites in reverse and its bonds are flipped"""
    M = list(M)
    n = len(M)
    for k, c in enumerate(G):
        s = n - 1 - (a + k)
        T = np.einsum('aopb,dpic->acoibd', M[s], c)   # gate's left bond faces right
        sh = T.shape
        M[s] = T.reshape(sh[0] * sh[1], 2, 2, sh[4] * sh[5])
    return M


def canon_right(M):
    """QR sweep right to left: sites 1..n-1 become right-isometric, the norm sits at site 0"""
    M = list(M)
    for s in range(len(M) - 1, 0, -1):
        l, o, i, r = M[s].shape
        Q, R = np.linalg.qr(M[s].reshape(l, o * i * r).T)
        M[s] = Q.T.reshape(-1, o, i, r)
        M[s - 1] = np.tensordot(M[s - 1], R.T, axes=([3], [0]))
    return M


def compress(M, tol, cap=None):
    """QR sweep right to left, then SVD sweep left to right with s_i > tol * s_0 and at most cap values"""
    M = canon_right(M)
    for s in range(len(M) - 1):
        l, o, i, r = M[s].shape
        U, S, Vh = svd(M[s].reshape(l * o * i, r))
        keep = kept(S, tol, cap)
        M[s] = U[:, :keep].reshape(l, o, i, keep)
        M[s + 1] = np.tensordot(S[:keep, None] * Vh[:keep], M[s + 1], axes=([1], [0]))
    return M


def flat(M):
    """the cores as those of a tensor train, (left, 2 * out + in, right)"""
    return [c.reshape(c.shape[0], 4, c.shape[3]) for c in M]


def unflat(W):
    """the inverse of flat"""
    return [c.reshape(c.shape[0], 2, 2, c.shape[2]) for c in W]


def round_to(M, tol):
    """compression with a relative Frobenius error of at most tol for the whole operator"""
    return unflat(ops.compress(flat(M), tol)[0])


# ------------------------------------------------------------------ action on tensor trains
def contract(M, f):
    """The MPO M in the mirror pairing times the tensor train f, without truncation.  The cores of f are
    taken in reverse, as the input runs from its least significant bit: a bond left of f ends up on the
    right, and the other way round."""
    out = []
    for w, a in zip(M, ops.reverse(f)):
        c = np.einsum("aoib,cid->acobd", w, a, optimize=True)
        out.append(c.reshape(w.shape[0] * a.shape[0], 2, w.shape[3] * a.shape[2]))
    return out


def apply_inside(M, f, tol, start):
    """The MPO M in the mirror pairing on the bits start, ..., start + len(M) - 1 of the tensor train f,
    compressed to tol.  The product exchanges the two bonds that join these bits to the rest, so the bonds
    become sites of the chain and are moved past the bits, back to their sides.  The rest is kept
    orthogonal, so an error made on the block is the error of the whole; each of the four truncating
    sweeps gets a quarter of tol."""
    n, tol = len(M), tol / 4
    left = ops.canon_left(f[:start + 1])
    block = [left.pop(), *f[start + 1:start + n]]
    right = ops.canon_left(ops.reverse([block.pop(), *f[start + n:]]))
    block.append(ops.reverse([right.pop()])[0])
    right = ops.reverse(right)
    dl, dr = block[0].shape[0], block[-1].shape[2]
    chain = [np.eye(dr)[None], *contract(M, block), np.eye(dl)[:, :, None]]
    chain, _ = ops.compress(chain, tol)
    drop = tol * np.linalg.norm(chain[0]) / np.sqrt(n + 1)
    for s in range(n):                                  # the right bond, from the left end
        chain[s], chain[s + 1] = ops.swap(chain[s], chain[s + 1], drop, "right")
    for s in range(n, -1, -1):                          # the left bond, from the right end
        chain[s], chain[s + 1] = ops.swap(chain[s], chain[s + 1], drop, "left")
    first, *out, last = chain
    out[0] = np.tensordot(first[0], out[0], 1)
    out[-1] = np.tensordot(out[-1], last[:, :, 0], 1)
    return ops.compress(left + out + right, tol)[0]
