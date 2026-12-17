"""qtt.py -- dense-free QTT/MPS toolkit for the DCT/DST MPOs.

Nothing here forms an N x N matrix or an N-vector.  Conventions
  MPS core : (l, d, r)
  MPO core : (l, dk*dj, r) with physical index d = kbit*dj + jbit, plus a 'sites' list
             [(a, b), ...]: a = position of the OUTPUT bit k_a held by the site (or None),
             b = position of the INPUT bit j_b (or None).
  layouts  : 'cl'    n sites,   site p holds (k_{n-1-p}, j_p)      (the paper's ordering)
             'shift' n+1 sites, site p holds (k_{n-p},   j_p)      (the F_{2N} embedding;
                     site 0 has no output leg, site n has no input leg)
  Both take an input MPS with bits LSB-first and return an output MPS with bits MSB-first.
"""
import numpy as np
import scipy.linalg as sla


# ------------------------------------------------------------------ basic MPS algebra
def svd(M):
    """Thin SVD, for the whole package.  SciPy's and not NumPy's: a few singular values of the transforms
    lie at 1e-14 of the largest, and the bonds quoted in the paper at that tolerance were counted with it."""
    try:
        return sla.svd(M, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    except Exception:                                   # noqa: BLE001
        return sla.svd(M, full_matrices=False, lapack_driver="gesvd")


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
        tail = np.sqrt(np.cumsum(S[::-1] ** 2))[::-1]
        keep = max(1, int(np.sum(tail > delta)))
        if cap:
            keep = min(keep, cap)
        disc += float(np.sum(S[keep:] ** 2))
        cores[s] = Vh[:keep].reshape(keep, d, r)
        cores[s - 1] = np.tensordot(cores[s - 1], U[:, :keep] * S[:keep], 1)
    return cores, float(np.sqrt(disc) / nrm)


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


def kron_chain(A, B):
    """Concatenate two chains (tensor product state)."""
    return list(A) + list(B)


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
    out = np.empty(M, dtype=A[0].dtype)
    for i0 in range(0, M, 20000):
        b = bits[i0:i0 + 20000]
        v = np.ones((b.shape[0], 1), dtype=A[0].dtype)
        for s, c in enumerate(A):
            v = np.einsum("ml,lmr->mr", v, c[:, b[:, s], :])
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


# ------------------------------------------------------------------ function -> QTT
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


# ------------------------------------------------------------------ transform MPOs
def layout(n, kind):
    if kind == "cl":
        return [(n - 1 - p, p) for p in range(n)]
    if kind == "shift":
        return [((n - p) if p >= 1 else None, p if p <= n - 1 else None) for p in range(n + 1)]
    raise ValueError(kind)


def site_dims(sites):
    return [(2 if a is not None else 1, 2 if b is not None else 1) for a, b in sites]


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


def truncate(W, cap=None, eps=1e-16):
    return compress(W, eps, cap)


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
