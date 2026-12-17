"""Matrix product operators with four-index cores (left, out, in, right) of the operator itself.

Two pairings of the output and input bits on the sites occur: 'wire' (site s holds output wire s and
input wire s) and 'mirror' (output wire s and input wire m-1-s, the pairing of the transforms).

Truncation here keeps, bond by bond, the singular values s_i > tol * s_0.  qdct.qtt.compress follows
another rule: it bounds the relative Frobenius error of the whole chain.  The bonds quoted in the
paper for the gate networks belong to the first rule, the tolerance of the public interface is the second.
"""
import numpy as np

from qdct.qtt import svd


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
