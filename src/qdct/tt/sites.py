"""Operators as tensor trains of unit Frobenius norm, with a list that says which bits a site holds.

  core  : (left, dk * dj, right), physical index kbit * dj + jbit
  sites : [(a, b), ...], a = position of the OUTPUT bit k_a held by the site (or None),
                         b = position of the INPUT bit j_b (or None)
  layouts : 'cl'    n sites,   site p holds (k_{n-1-p}, j_p)      (the paper's ordering)
            'shift' n+1 sites, site p holds (k_{n-p},   j_p)      (the F_{2N} embedding;
                    site 0 has no output leg, site n has no input leg)
Both take an input train with bits LSB-first and return an output train with bits MSB-first.

This format exists for the shifted layout, where the two end sites carry one bit only.  Layout 'cl' is the
mirror pairing of qdct.tt.mpo, and to_sites and from_sites are the one place where the two formats meet:

    qdct.tt.mpo     cores (left, out, in, right), the operator itself, Frobenius norm 2^(n/2)
    qdct.tt.sites   cores (left, 2 * out + in, right), norm 1, plus the list of sites"""
import numpy as np

from qdct.tt import mpo
from qdct.tt.ops import eval_mps, reverse


def to_sites(M):
    """(W, sites) in layout 'cl' from the cores (left, out, in, right) of an orthogonal operator in the mirror
    pairing.  A reshape and the factor 2^(-n/2) on the first core; no recompression."""
    W = mpo.flat(M)
    W[0] = W[0] * 2.0 ** (-len(M) / 2.0)
    return W, layout(len(M), 'cl')


def from_sites(W, sites):
    """The inverse of to_sites.  The shifted layout has no such form: its end sites hold one bit."""
    if sites != layout(len(W), "cl"):
        raise ValueError("only the layout 'cl' has four-index cores (left, 2, 2, right) on every site")
    return mpo.unflat([W[0] * 2.0 ** (len(W) / 2.0), *W[1:]])


def layout(n, kind):
    if kind == "cl":
        return [(n - 1 - p, p) for p in range(n)]
    if kind == "shift":
        return [((n - p) if p >= 1 else None, p if p <= n - 1 else None) for p in range(n + 1)]
    raise ValueError(kind)


def site_dims(sites):
    return [(2 if a is not None else 1, 2 if b is not None else 1) for a, b in sites]


def as_operator(W, n):
    """Rescale a unit-norm operator-state so that it is the actual operator (norm sqrt N)."""
    f = 2.0 ** (n / (2.0 * len(W)))
    return [c * f for c in W]


def mpo_transpose(W, sites):
    dims = site_dims(sites)
    out = []
    for c, (dk, dj) in zip(W, dims):
        l, _, r = c.shape
        out.append(np.ascontiguousarray(c.reshape(l, dk, dj, r).transpose(0, 2, 1, 3)).reshape(l, dk * dj, r))
    return out, [(b, a) for a, b in sites]


def mpo_mirror(W, sites):
    return reverse(W), sites[::-1]


def apply_mpo(W, sites, A):
    """Exact MPO-MPS contraction (no truncation).  A: the sub-chain of MPS cores carrying the
    input bits in the order in which the MPO sites hold them; outer bonds of A are arbitrary.
    Returns the output sub-chain (one core per output bit), bond = chi_MPO * chi_MPS."""
    dims = site_dims(sites)
    out = []
    ia = 0
    for p, (dk, dj) in enumerate(dims):
        w = W[p].reshape(W[p].shape[0], dk, dj, W[p].shape[2])
        if dj == 2:
            a = A[ia]
            ia += 1
        else:
            Dd = A[ia].shape[0] if ia < len(A) else A[-1].shape[2]
            a = np.eye(Dd).reshape(Dd, 1, Dd)
        b = np.einsum("akjb,ljr->lakrb", w, a, optimize=True)
        out.append(b.reshape(a.shape[0] * w.shape[0], dk, a.shape[2] * w.shape[3]))
    assert ia == len(A)
    res, pending = [], None
    for b in out:
        if b.shape[1] == 1:
            m = b[:, 0, :]
            if res:
                res[-1] = np.tensordot(res[-1], m, 1)
            else:
                pending = m if pending is None else pending @ m
        else:
            if pending is not None:
                b = np.tensordot(pending, b, 1)
                pending = None
            res.append(b)
    return res


def mpo_entries(W, sites, ks, js):
    """Entries T[k,j] of the operator-state at python-int index arrays ks, js."""
    dims = site_dims(sites)
    M = len(ks)
    bits = np.zeros((M, len(sites)), dtype=np.int64)
    for p, ((a, b), (dk, dj)) in enumerate(zip(sites, dims)):
        kb = np.array([(int(k) >> a) & 1 for k in ks]) if a is not None else 0
        jb = np.array([(int(j) >> b) & 1 for j in js]) if b is not None else 0
        bits[:, p] = kb * dj + jb
    return eval_mps(W, bits)
