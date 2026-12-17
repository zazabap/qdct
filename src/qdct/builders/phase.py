"""MPOs of the DCT-II and DCT-IV from their phase kernel exp(i pi k j / N), in the format of qdct.tt.sites.

Independent of the gate networks in qdct.builders.network.  Nothing here forms an N x N matrix."""
import numpy as np

from qdct.tt.ops import add, bonds, compress, realify, scale
from qdct.tt.sites import layout, site_dims


def phase_mpo(n, kind, alpha, beta, gamma, tol=1e-15, verbose=False):
    """Unit-norm complex MPS (operator-as-state) of
         X[k,j] = exp(i*pi*(k*j + alpha*k + beta*j + gamma)/N) / N ,  N = 2^n,
    built as a product state times n diagonal bond-2 layers (one per input bit), each followed
    by an SVD recompression at relative tolerance tol.  No N x N object is formed."""
    sites = layout(n, kind)
    dims = site_dims(sites)
    P = len(sites)
    cores = []
    for (a, b), (dk, dj) in zip(sites, dims):
        c = np.zeros((dk, dj), complex)
        for kb in range(dk):
            for jb in range(dj):
                ph = 0.0
                if kb:
                    ph += alpha * 2.0 ** (a - n)
                if jb:
                    ph += beta * 2.0 ** (b - n)
                if kb and jb and a + b - n < 1:
                    ph += 2.0 ** (a + b - n)
                c[kb, jb] = np.exp(1j * np.pi * ph)
        cores.append((c / np.sqrt(dk * dj)).reshape(1, dk * dj, 1))
    cores[0] = cores[0] * np.exp(1j * np.pi * gamma * 2.0 ** (-n))
    for t in range(P):
        b = sites[t][1]
        if b is None:
            continue
        tg = {}
        for s in range(P):
            a = sites[s][0]
            if s == t or a is None:
                continue
            e = a + b - n
            if -64 < e < 1:
                tg[s] = e
        if not tg:
            continue
        smin, smax = min([t] + list(tg)), max([t] + list(tg))
        for s in range(smin, smax + 1):
            A = cores[s]
            l, d, r = A.shape
            dk, dj = dims[s]
            kb = np.arange(d) // dj
            jb = np.arange(d) % dj
            cl, cr = (s > smin), (s < smax)
            new = np.zeros((l, 2 if cl else 1, d, r, 2 if cr else 1), complex)
            for c in range(2):
                if s == t:
                    fac = (jb == c).astype(complex)
                elif s in tg:
                    fac = np.exp(1j * np.pi * c * kb * 2.0 ** tg[s])
                else:
                    fac = np.ones(d, complex)
                new[:, c if cl else 0, :, :, c if cr else 0] += A * fac[None, :, None]
            cores[s] = new.transpose(0, 1, 2, 3, 4).reshape(l * (2 if cl else 1), d, r * (2 if cr else 1))
        cores, _ = compress(cores, tol)
        if verbose:
            print("  layer", t, "max bond", max(bonds(cores)), flush=True)
    return cores, sites


def dct4_mpo(n, kind="cl", tol=1e-15):
    """Reference MPO of the orthonormal DCT-IV, C[k,j] = sqrt(2/N) cos(pi(2k+1)(2j+1)/(4N)).
    Returned normalised to unit Frobenius norm (operator = sqrt(N) * state)."""
    X, sites = phase_mpo(n, kind, 0.5, 0.5, 0.25, tol)
    R = scale(realify(X), np.sqrt(2.0))
    R, _ = compress(R, tol)
    return R, sites


def dct2_mpo(n, kind="cl", tol=1e-15):
    """Reference MPO of the orthonormal DCT-II, C[k,j] = c_k sqrt(2/N) cos(pi k(2j+1)/(2N)),
    c_0 = 1/sqrt 2.  Unit Frobenius norm (operator = sqrt(N) * state)."""
    X, sites = phase_mpo(n, kind, 0.5, 0.0, 0.0, tol)
    R = scale(realify(X), np.sqrt(2.0))
    # row k=0 of sqrt(2/N)cos(...) is sqrt(2/N); orthonormal value is sqrt(1/N).
    # In the unit-norm state (operator/sqrt N): entries change by (1 - sqrt 2)/N on the row k=0.
    dims = site_dims(sites)
    corr = []
    for dk, dj in dims:
        v = np.zeros((dk, dj))
        v[0, :] = 1.0
        corr.append(v.reshape(1, dk * dj, 1))
    R = add(R, corr, 1.0, (1.0 - np.sqrt(2.0)) * 2.0 ** (-n))
    R, _ = compress(R, tol)
    return R, sites
