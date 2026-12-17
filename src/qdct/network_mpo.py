"""network_mpo.py -- the MPO of C^IV_N contracted from THIS PAPER'S radix-2 gate network.

Provenance (what this file is and is not)
  * Gate list: contract_orders.network(n) (layers P0a A0 P0b | P1a A1 P1b K D1 H1 S1 | D0 H0 S0), and
    its continuation network_rec(n, depth) which opens the child `depth` times with the SAME cell
        C_M = sigma_l . H_l . D_l . (1 (x) C_{M/2}) . P_l . A_l . P_l ,   M = N / 2^l .
    network_rec(n, 2) is gate-by-gate identical to contract_orders.network(n).
    network_rec(n, n-1) is the fully opened network; its innermost K is C^IV_2, one 2x2 gate.
  * Contraction: cell_recursion_mpo(n, tol, cap=None, log=None, mode='pap') applies the cell
    recursion from the innermost C^IV_2 outward in the mirrored site structure (site s = output of
    wire q_s, input of wire q_{n-1-s}), using two exact algebraic simplifications:
      1. sigma_l . (1 (x) C_{M/2}) IS the child's MPO with one identity site appended -- sigma is
         exactly the relabelling that aligns the child's sites with the parent's.  D_l and H_l
         conjugated through sigma act only on the last two output sites (apply_dh_tail).
      2. Exactly as in Chen-Stoudenmire-White (PRX Quantum 4, 040318, Eqs. 55-58), each multi-wire
         input layer collapses analytically into an exact real isometric wire-MPO:
           - P_l (CNOT fan):       exact real bond-2 isometric MPO (fan_mpo);
           - A_l (CR_y ladder):    exact real bond-2 isometric MPO via SO(2) transfer matrices
                                   (ladder_mpo);
           - P_l A_l P_l (merged): exact real bond-4 isometric MPO (pap_mpo).
         Contracted via left-to-right CSW zip-up (zipup_in_lr, sweeping into the isometric bulk
         after a cheap right-canonicalizing QR sweep), this reduces the complexity from
         O(n^3 chi_peak^3) (gate-by-gate, mode='gate') to O(n^2 chi^3) (mode='pap' default, or
         mode='layers' for separate bond-2 P, A, P layers).  No bond KEPT by a truncation exceeds
         the bond of the result in the runs for the paper (mode='pap': n <= 64; mode='layers': n <= 48,
         then 46 against 44).  Before each truncation the bond is the product of the two bonds being
         merged, up to 4 chi (2 chi in mode 'layers'): 'peak_raw' in the log.
  * The legacy gate-by-gate contraction is retained as mode='gate' (cell_recursion_mpo_gate).
  * NOT used to build the MPO: qtt.dct4_mpo / qtt.phase_mpo (phase-MPO route) and TT-SVD of the
    dense C^IV.
"""
import numpy as np
import scipy.linalg as sla

from qdct.core import dct4
import qdct.contract_orders as co
from qdct.contract_orders import Gate, Ry, CRy, CNOT, CZ, H2, sigma

SIGMA_DENSE_MAX = 10          # sigma on more wires than this is kept symbolic (mat = None)


def _svd(M):
    try:
        return sla.svd(M, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    except Exception:                                   # noqa: BLE001
        return sla.svd(M, full_matrices=False, lapack_driver="gesvd")


# ------------------------------------------------------------------ the gate list
def network_rec(n, depth):
    """contract_orders.network(n) with the child opened `depth` times (depth = 2 reproduces it)."""
    N = 2 ** n
    assert 1 <= depth <= n - 1
    g = []

    def fan(l, tag):
        for p in range(l + 1, n):
            g.append(Gate(f'CNOT(q{l}->q{p})', tag, (l, p), CNOT))

    def ladder(l, tag):
        M = N // 2 ** l
        g.append(Gate(f'Ry(pi/{2 * M})[q{l}]', tag, (l,), Ry(np.pi / (2 * M))))
        for p in range(l + 1, n):
            g.append(Gate(f'CRy(pi/{M // 2 ** (n - 1 - p)})[q{p}->q{l}]', tag, (l, p),
                          CRy(2 ** (n - 1 - p) * np.pi / M)))

    for l in range(depth):
        fan(l, f'P{l}a'); ladder(l, f'A{l}'); fan(l, f'P{l}b')
    g.append(Gate(f'C^IV_{N >> depth}', 'K', range(depth, n), dct4(N >> depth)))
    for l in range(depth - 1, -1, -1):
        m = n - l
        g.append(Gate(f'CZ(q{l},q{n - 1})', f'D{l}', (l, n - 1), CZ))
        g.append(Gate(f'H[q{l}]', f'H{l}', (l,), H2))
        g.append(Gate(f'sigma{l}', f'S{l}', range(l, n), sigma(m) if m <= SIGMA_DENSE_MAX else None))
    return g


def layers_of(gates):
    out = []
    for x in gates:
        if not out or out[-1] != x.layer:
            out.append(x.layer)
    return out


# ------------------------------------------------------------------ gate -> wire MPO, no dense span
def sigma_cores(m):
    """bit rotation on m wires (output wire w-1 <- input wire w, output wire m-1 <- input wire 0) as
    a wire MPO of bond 4: the bond carries (input bit of wire 0, input bit of the next wire)."""
    if m == 1:
        return [np.eye(2).reshape(1, 2, 2, 1)]
    cores = []
    c = np.zeros((1, 2, 2, 2, 2))                      # l, o, i, a, b'
    for i in range(2):
        for o in range(2):
            c[0, o, i, i, o] = 1.0
    cores.append(c.reshape(1, 2, 2, 4))
    for _ in range(m - 2):
        c = np.zeros((2, 2, 2, 2, 2, 2))               # a, b, o, i, a', b'
        for a in range(2):
            for b in range(2):
                for o in range(2):
                    c[a, b, o, b, a, o] = 1.0
        cores.append(c.reshape(4, 2, 2, 4))
    c = np.zeros((2, 2, 2, 2, 1))                      # a, b, o, i
    for a in range(2):
        for b in range(2):
            c[a, b, a, b, 0] = 1.0
    cores.append(c.reshape(4, 2, 2, 1))
    return cores


def fast_cores(gate):
    """exact wire MPO of one gate on its span min(wires)..max(wires); same contract as
    contract_orders.gate_cores but without the dense 2^span matrix.  Returns (cores, first wire)."""
    w = gate.wires
    a = min(w)
    if gate.layer.startswith('S'):
        return sigma_cores(len(w)), a
    if len(w) == 1:
        return [gate.mat.reshape(1, 2, 2, 1)], a
    if len(w) == 2:
        assert w[0] < w[1]
        T = gate.mat.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)   # (o_a i_a),(o_b i_b)
        U, S, Vh = np.linalg.svd(T)
        r = int(np.sum(S > 1e-14 * S[0]))
        first = (U[:, :r] * S[:r]).reshape(1, 2, 2, r)
        last = Vh[:r].reshape(r, 2, 2, 1)
        mid = np.einsum('ab,oi->aoib', np.eye(r), np.eye(2))
        return [first] + [mid] * (w[1] - w[0] - 1) + [last], a
    return co.tt_svd(gate.mat, 'wire', 1e-14), a        # K: contiguous dense block (small)


def apply_gates(gates, X, n):
    """the gate-network product applied to the columns of X (N x k), gate by gate, no N x N embed"""
    k = X.shape[1]
    X = X.reshape([2] * n + [k])
    for g in gates:
        w = list(g.wires)
        if g.layer.startswith('S'):
            X = np.moveaxis(X, w[0], w[-1])
        else:
            q = len(w)
            T = g.mat.reshape([2] * (2 * q))
            X = np.moveaxis(np.tensordot(T, X, axes=(list(range(q, 2 * q)), w)), list(range(q)), w)
    return np.ascontiguousarray(X).reshape(2 ** n, k)


# ------------------------------------------------------------------ CSW-style exact layer MPOs
def _rot2(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


def fan_mpo(m):
    """Exact real bond-2 isometric wire-MPO of the CNOT fan P_l = prod_{w=1}^{m-1} CNOT(0 -> w)
    on local wires 0..m-1 (cores shape (l, out, in, r))."""
    assert m >= 2
    I2 = np.eye(2)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    c0 = np.zeros((1, 2, 2, 2))
    c0[0, 0, 0, 0] = 1.0
    c0[0, 1, 1, 1] = 1.0
    mid = np.zeros((2, 2, 2, 2))
    mid[0, :, :, 0] = I2
    mid[1, :, :, 1] = X2
    cl = np.zeros((2, 2, 2, 1))
    cl[0, :, :, 0] = I2
    cl[1, :, :, 0] = X2
    return [c0] + [mid.copy() for _ in range(m - 2)] + [cl]


def ladder_mpo(m):
    """Exact real bond-2 isometric wire-MPO of the rotation ladder A_l on local wires 0..m-1
    (M = 2^m): R_y(pi/(2M))[0] * prod_{w=1}^{m-1} CR_y(pi/2^{w+1}; ctrl=w, targ=0)."""
    assert m >= 2
    M = 2 ** m
    phi0 = np.pi / (4.0 * M)
    J = np.array([[0.0, -1.0], [1.0, 0.0]])
    R0 = _rot2(phi0)
    c0 = np.zeros((1, 2, 2, 2))
    c0[0, :, :, 0] = R0
    c0[0, :, :, 1] = R0 @ J
    cores = [c0]
    for w in range(1, m - 1):
        phi = np.pi / (2.0 ** (w + 2))
        cw = np.zeros((2, 2, 2, 2))
        cw[:, 0, 0, :] = np.eye(2)
        cw[:, 1, 1, :] = _rot2(phi)
        cores.append(cw)
    phi_last = np.pi / (2.0 ** (m + 1))
    cl = np.zeros((2, 2, 2, 1))
    cl[:, 0, 0, 0] = [1.0, 0.0]
    cl[:, 1, 1, 0] = [np.cos(phi_last), np.sin(phi_last)]
    cores.append(cl)
    return cores


def pap_mpo(m):
    """Exact real bond-4 isometric wire-MPO of P_l A_l P_l on local wires 0..m-1 (M = 2^m).
    Bond index gamma = 2*s + c: s=0 diagonal sector (I), s=1 bit-flip sector (X), c in {0, 1}
    propagating (cos Phi', sin Phi') via SO(2) rotations; uses theta_{d_bar} = pi/4 - theta_d."""
    assert m >= 2
    M = 2 ** m
    phi0 = np.pi / (4.0 * M)
    psi0 = np.pi / 4.0 - phi0
    c0 = np.zeros((1, 2, 2, 4))
    c0[0, 0, 0, 0] = np.cos(phi0)
    c0[0, 0, 0, 1] = -np.sin(phi0)
    c0[0, 1, 1, 0] = np.cos(psi0)
    c0[0, 1, 1, 1] = np.sin(psi0)
    c0[0, 1, 0, 2] = np.sin(phi0)
    c0[0, 1, 0, 3] = np.cos(phi0)
    c0[0, 0, 1, 2] = -np.sin(psi0)
    c0[0, 0, 1, 3] = np.cos(psi0)
    cores = [c0]
    for w in range(1, m - 1):
        phi = np.pi / (2.0 ** (w + 2))
        R = _rot2(phi)
        cw = np.zeros((4, 2, 2, 4))
        cw[0:2, 0, 0, 0:2] = np.eye(2)
        cw[0:2, 1, 1, 0:2] = R
        cw[2:4, 1, 0, 2:4] = np.eye(2)
        cw[2:4, 0, 1, 2:4] = R
        cores.append(cw)
    phi_last = np.pi / (2.0 ** (m + 1))
    v0 = np.array([1.0, 0.0])
    v1 = np.array([np.cos(phi_last), np.sin(phi_last)])
    cl = np.zeros((4, 2, 2, 1))
    cl[0:2, 0, 0, 0] = v0
    cl[0:2, 1, 1, 0] = v1
    cl[2:4, 1, 0, 0] = v0
    cl[2:4, 0, 1, 0] = v1
    cores.append(cl)
    return cores


def flip_for_in(G):
    """Map wire-MPO G (wires 0..m-1) to mirrored input sites s = m-1-w, flipping bonds (l <-> r)."""
    return [np.ascontiguousarray(c.transpose(3, 1, 2, 0)) for c in G[::-1]]


def canon_right_mpo(M):
    """QR sweep right-to-left: sites 1..m-1 become right-isometric, center at site 0."""
    M = list(M)
    for s in range(len(M) - 1, 0, -1):
        l, o, i, r = M[s].shape
        Q, R = np.linalg.qr(M[s].reshape(l, o * i * r).T)
        M[s] = Q.T.reshape(-1, o, i, r)
        M[s - 1] = np.tensordot(M[s - 1], R.T, axes=([3], [0]))
    return M


def apply_dh_tail(M):
    """Exact sigma_l . (1 (x) M) followed by conjugated CZ(m-2, m-1) and H(m-1) on the last two
    output legs; local QR keeps m-2 left-isometric and places the center at m-1."""
    M = list(M) + [np.eye(2).reshape(1, 2, 2, 1)]
    m = len(M)
    A = M[m - 2][:, :, :, 0]                                   # (l, o1, i1)
    T = np.einsum('loi,pq->loipq', A, np.eye(2))               # (l, o1, i1, o2, i2)
    T[:, 1, :, 1, :] *= -1.0                                   # CZ on (o1, o2)
    T = np.einsum('ab,loibq->loiaq', H2, T)                    # H on o2
    l = T.shape[0]
    Q, R = np.linalg.qr(T.reshape(l * 4, 4))
    M[m - 2] = Q.reshape(l, 2, 2, -1)
    M[m - 1] = R.reshape(-1, 2, 2, 1)
    return M


def zipup_in_lr(M, G_rev, tol, cap=None):
    """Left-to-right CSW zip-up of G_rev onto input legs of right-canonical M (center at site 0).
    Sweeps from site 0 into the right-isometric bulk of M and G_rev, truncating on the fly.
    Returns (left-canonical M, max_kept_bond, max_svd_dim)."""
    m = len(M)
    out = [None] * m
    C = np.ones((1, 1, 1))                                     # (new_l, l_M, l_G)
    peak_b, peak_raw = 1, 1
    for s in range(m):
        Ms, Gs = M[s], G_rev[s]
        X = np.tensordot(C, Ms, axes=([1], [0]))               # (new_l, l_G, o, i_mid, r_M)
        Y = np.tensordot(X, Gs, axes=([1, 3], [0, 1])).transpose(0, 1, 3, 2, 4)
        nl, _, _, rM, rG = Y.shape
        if s < m - 1:
            peak_raw = max(peak_raw, min(nl * 4, rM * rG))
            U, S, Vh = _svd(Y.reshape(nl * 4, rM * rG))
            keep = max(1, int(np.sum(S > tol * S[0])))
            if cap is not None:
                keep = min(keep, cap)
            peak_b = max(peak_b, keep)
            out[s] = U[:, :keep].reshape(nl, 2, 2, keep)
            C = (S[:keep, None] * Vh[:keep]).reshape(keep, rM, rG)
        else:
            out[s] = Y.reshape(nl, 2, 2, 1)
    # Trim the final bond (m-2, m-1) after contracting the non-isometric boundary tensor G_rev[m-1]
    if m >= 2:
        nl_last = out[m - 1].shape[0]
        U, S, Vh = _svd(out[m - 1].reshape(nl_last, 4))
        keep = max(1, int(np.sum(S > tol * S[0])))
        if cap is not None:
            keep = min(keep, cap)
        out[m - 2] = np.tensordot(out[m - 2], U[:, :keep] * S[:keep], axes=([3], [0]))
        out[m - 1] = Vh[:keep].reshape(keep, 2, 2, 1)
    return out, peak_b, peak_raw


# ------------------------------------------------------------------ the contractions
def cell_recursion_mpo_gate(n, tol=1e-12, cap=None, log=None):
    """Legacy gate-by-gate contraction of network_rec(n, n-1) (O(n^3 chi_peak^3)); kept for
    reproducibility and direct comparison against the CSW-style layer zip-up."""
    gates = network_rec(n, n - 1)
    L = {}
    for x in gates:
        L.setdefault(x.layer, []).append(x)
    info = dict(n=n, tol=tol, cap=cap, mode='gate', gates=len(gates),
                peak=1, peak_raw=1, peak_at=None, levels=[])

    def comp(M, what):
        raw = max(co.bonds(M)) if len(M) > 1 else 1
        M = compress_cap(M, tol, cap)
        b = max(co.bonds(M)) if len(M) > 1 else 1
        if b > info['peak']:
            info['peak'], info['peak_at'] = b, what
        info['peak_raw'] = max(info['peak_raw'], raw)
        return M

    K = L['K'][0]
    M = [K.mat.reshape(1, 2, 2, 1)]                                   # C^IV_2 on wire n-1
    for l in range(n - 2, -1, -1):
        m = n - l
        assert L[f'S{l}'][0].wires == tuple(range(l, n))
        M = list(M) + [np.eye(2).reshape(1, 2, 2, 1)]
        d, h = L[f'D{l}'][0], L[f'H{l}'][0]
        assert d.wires == (l, n - 1) and h.wires == (l,)
        G, _ = fast_cores(Gate(d.name, d.layer, (m - 2, m - 1), d.mat))
        M = comp(co.absorb_out(M, G, m - 2), f'{d.layer}:{d.name}')
        M = comp(co.absorb_out(M, [h.mat.reshape(1, 2, 2, 1)], m - 1), f'{h.layer}:{h.name}')
        for lay in (f'P{l}b', f'A{l}', f'P{l}a'):
            for x in L[lay][::-1]:
                G, a = fast_cores(x)
                M = comp(co.absorb_in(M, G, a - l), f'{x.layer}:{x.name}')
        info['levels'].append(dict(level=l, wires=m, bonds=[int(b) for b in co.bonds(M)]))
    info['final'] = [int(b) for b in co.bonds(M)]
    if log is not None:
        log.update(info)
    return M


def cell_recursion_mpo(n, tol=1e-12, cap=None, log=None, mode='pap'):
    """MPO (cores (l, out, in, r), mirrored pairing) of C^IV_{2^n} contracted from the radix-2
    gate network.
      mode = 'pap'    : merged bond-4 isometric P_l A_l P_l + L->R CSW zip-up (default, fastest)
      mode = 'layers' : three bond-2 isometric layers P_l, A_l, P_l + L->R CSW zip-up
      mode = 'gate'   : legacy gate-by-gate absorb + full-chain QR/SVD compress
    cap: optional hard bond cap applied inside every SVD truncation."""
    if mode == 'gate':
        return cell_recursion_mpo_gate(n, tol=tol, cap=cap, log=log)
    if mode not in ('pap', 'layers'):
        raise ValueError(f"unknown mode {mode!r}; expected 'pap', 'layers', or 'gate'")

    n_gates = 3 * n * (n + 1) // 2 - 1
    info = dict(n=n, tol=tol, cap=cap, mode=mode, gates=n_gates,
                peak=1, peak_raw=1, peak_at=None, levels=[])
    M = [dct4(2).reshape(1, 2, 2, 1)]                                 # C^IV_2 on wire n-1
    for l in range(n - 2, -1, -1):
        m = n - l
        M = apply_dh_tail(M)
        if mode == 'pap':
            steps = ((f'PAP{l}', pap_mpo(m)),)
        else:
            steps = ((f'P{l}b', fan_mpo(m)), (f'A{l}', ladder_mpo(m)), (f'P{l}a', fan_mpo(m)))
        for tag, G in steps:
            M = canon_right_mpo(M)
            M, b, raw = zipup_in_lr(M, flip_for_in(G), tol, cap=cap)
            if b > info['peak']:
                info['peak'], info['peak_at'] = int(b), tag
            info['peak_raw'] = max(info['peak_raw'], int(raw))
        info['levels'].append(dict(level=l, wires=m, bonds=[int(x) for x in co.bonds(M)]))
    info['final'] = [int(x) for x in co.bonds(M)]
    if log is not None:
        log.update(info)
    return M


def compress_cap(M, tol, cap=None):
    """contract_orders.compress (QR right-to-left, SVD left-to-right, keep s_i > tol*s_0), plus an
    optional hard cap.  cap=None is exactly contract_orders.compress."""
    if cap is None:
        return co.compress(M, tol)
    M = list(M)
    n = len(M)
    for s in range(n - 1, 0, -1):
        l, o, i, r = M[s].shape
        Q, R = np.linalg.qr(M[s].reshape(l, o * i * r).T)
        M[s] = Q.T.reshape(-1, o, i, r)
        M[s - 1] = np.tensordot(M[s - 1], R.T, axes=([3], [0]))
    for s in range(n - 1):
        l, o, i, r = M[s].shape
        U, S, Vh = _svd(M[s].reshape(l * o * i, r))
        keep = min(cap, max(1, int(np.sum(S > tol * S[0]))))
        M[s] = U[:, :keep].reshape(l, o, i, keep)
        M[s + 1] = np.tensordot(S[:keep, None] * Vh[:keep], M[s + 1], axes=([1], [0]))
    return M


def to_qtt(M):
    """mirrored cores (l, out, in, r) -> the operator-as-state format of qdct.qtt, layout 'cl'
    (site p: output bit n-1-p = wire q_p, input bit p = wire q_{n-1-p}; d = out*2 + in), normalised
    to unit Frobenius norm exactly like qtt.dct4_mpo.  Pure reshape + one scalar; no recompression."""
    from qdct.qtt import layout
    n = len(M)
    W = [c.reshape(c.shape[0], 4, c.shape[3]) for c in M]
    W[0] = W[0] * 2.0 ** (-n / 2.0)
    return W, layout(n, 'cl')


def network_base(n, tol=1e-14, cap=None, log=None, mode='pap'):
    """(W0, sites) drop-in for qtt.dct4_mpo(n, 'cl', tol), from the gate network."""
    return to_qtt(cell_recursion_mpo(n, tol, cap, log, mode=mode))


# ------------------------------------------------------------------ types II, III and sines (no ancillas)
def dct2_recursion_mpo(n, tol=1e-12, cap=None, log=None):
    """Ancilla-free O(chi^3 n^2) mirrored MPO of C^II_{2^n} from Eq. (4.2):
        C^II_M = sigma_l (C^II_{M/2} (+) C^IV_{M/2}) H_{q0} P_l ,   C^II_2 = H .
    The direct sum is a block-diagonal MPO on sites 0..m-2, sigma_l and H_{q0} append a single
    site holding (|0><+|, |1><-|), and one L->R zip-up with the bond-2 isometric fan_mpo(m)
    completes level m.  The direct sum is not truncated before the zip-up: its bond is the sum
    of the bonds of the two children (info['peak_sum'], about twice the final bond); the bonds
    kept by the zip-up (info['peak']) do not exceed the final one in the runs logged."""
    info = dict(n=n, tol=tol, cap=cap, peak=1, peak_raw=1, peak_c4=1, peak_sum=1, levels=[])
    M4 = [dct4(2).reshape(1, 2, 2, 1)]
    M2 = [H2.reshape(1, 2, 2, 1)]
    for l in range(n - 2, -1, -1):
        m = n - l
        # Direct sum M2 (+) M4 on sites 0..m-2, joined at appended site m-1 by (|0><0|H, |1><1|H)
        ds = []
        for s in range(m - 1):
            a, b = M2[s], M4[s]
            la, _, _, ra = a.shape
            lb, _, _, rb = b.shape
            if m - 1 == 1:
                c = np.zeros((1, 2, 2, 2))
                c[0, :, :, 0] = a[0, :, :, 0]
                c[0, :, :, 1] = b[0, :, :, 0]
            elif s == 0:
                c = np.concatenate([a, b], axis=3)
            else:
                c = np.zeros((la + lb, 2, 2, ra + rb))
                c[:la, :, :, :ra] = a
                c[la:, :, :, ra:] = b
            ds.append(c)
        last = np.zeros((2, 2, 2, 1))
        last[0, 0, :, 0] = H2[0, :]
        last[1, 1, :, 0] = H2[1, :]
        ds.append(last)
        info['peak_sum'] = max(info['peak_sum'], max(int(x) for x in co.bonds(ds)))
        ds = canon_right_mpo(ds)
        M2, b2, raw2 = zipup_in_lr(ds, flip_for_in(fan_mpo(m)), tol, cap=cap)
        info['peak'] = max(info['peak'], int(b2))
        info['peak_raw'] = max(info['peak_raw'], int(raw2))
        info['levels'].append(dict(level=l, wires=m, bonds=[int(x) for x in co.bonds(M2)]))
        if l > 0:
            M4 = canon_right_mpo(apply_dh_tail(M4))
            M4, b4, _ = zipup_in_lr(M4, flip_for_in(pap_mpo(m)), tol, cap=cap)
            info['peak_c4'] = max(info['peak_c4'], int(b4))
    info['final'] = [int(x) for x in co.bonds(M2)]
    if log is not None:
        log.update(info)
    return M2


def transpose_mirrored_mpo(M):
    """Exact transpose of a mirrored MPO (e.g. C^III = (C^II)^T): swap out/in legs and reverse
    site order (swapping virtual bonds) so output remains MSB-first and input LSB-first."""
    return [np.ascontiguousarray(c.transpose(3, 2, 1, 0)) for c in M[::-1]]


def dress_mirrored_mpo(M, out_last_Z=False, in_all_X=False, out_all_X=False, in_last_Z=False):
    """Apply single-wire X/Z mirror dressings (bond 1) to a mirrored MPO (site s holds output
    wire s and input wire n-1-s; so last output wire q_{n-1} is site n-1 and last input wire
    q_{n-1} is site 0)."""
    out = [c.copy() for c in M]
    if in_all_X:
        out = [c[:, :, ::-1, :].copy() for c in out]
    if out_all_X:
        out = [c[:, ::-1, :, :].copy() for c in out]
    if out_last_Z:
        out[-1][:, 1, :, :] *= -1.0
    if in_last_Z:
        out[0][:, :, 1, :] *= -1.0
    return out


def dct3_recursion_mpo(n, tol=1e-12, cap=None, log=None):
    return transpose_mirrored_mpo(dct2_recursion_mpo(n, tol=tol, cap=cap, log=log))


def dst4_recursion_mpo(n, tol=1e-12, cap=None, log=None, mode='pap'):
    return dress_mirrored_mpo(cell_recursion_mpo(n, tol=tol, cap=cap, log=log, mode=mode),
                              out_last_Z=True, in_all_X=True)


def dst2_recursion_mpo(n, tol=1e-12, cap=None, log=None):
    return dress_mirrored_mpo(dct2_recursion_mpo(n, tol=tol, cap=cap, log=log),
                              out_all_X=True, in_last_Z=True)


def dst3_recursion_mpo(n, tol=1e-12, cap=None, log=None):
    return dress_mirrored_mpo(dct3_recursion_mpo(n, tol=tol, cap=cap, log=log),
                              out_last_Z=True, in_all_X=True)
