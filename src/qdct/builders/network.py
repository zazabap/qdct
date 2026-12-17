"""The MPOs of the six transforms contracted from THIS PAPER'S radix-2 gate network.

Provenance (what this file is and is not)
  * Gate network: qdct.circuits.gate_network.network(n, depth), the cell
        C_M = sigma_l . H_l . D_l . (1 (x) C_{M/2}) . P_l . A_l . P_l ,   M = N / 2^l ,
    opened `depth` times.  network(n, n-1) is the fully opened network; its innermost K is C^IV_2, one 2x2
    gate.  The builder here never lists the gates: it contracts whole layers.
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
         O(n^3 chi_peak^3) (gate by gate) to O(n^2 chi^3) (mode='pap' default, or
         mode='layers' for separate bond-2 P, A, P layers).  No bond KEPT by a truncation exceeds
         the bond of the result in the runs for the paper (mode='pap': n <= 64; mode='layers': n <= 48,
         then 46 against 44).  Before each truncation the bond is the product of the two bonds being
         merged, up to 4 chi (2 chi in mode 'layers'): 'peak_raw' in the log.
  * The contraction gate by gate, for comparison, is qdct.circuits.contract_orders (gate_by_gate_mpo and the
    orders of the two-level network).
  * NOT used to build the MPO: phase.dct4_mpo / phase.phase_mpo (phase-MPO route) and TT-SVD of the
    dense C^IV.
"""
import numpy as np

from qdct.circuits.gates import H2, X2, Ry
from qdct.circuits.reference import dct4
from qdct.tt.mpo import bonds, canon_right, flat, kept, round_to, unflat
from qdct.tt.ops import add, reverse, svd
from qdct.tt.sites import to_sites


# ------------------------------------------------------------------ CSW-style exact layer MPOs
def fan_mpo(m):
    """Exact real bond-2 isometric wire-MPO of the CNOT fan P_l = prod_{w=1}^{m-1} CNOT(0 -> w)
    on local wires 0..m-1 (cores shape (l, out, in, r))."""
    assert m >= 2
    I2 = np.eye(2)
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
    R0 = Ry(2 * phi0)
    c0 = np.zeros((1, 2, 2, 2))
    c0[0, :, :, 0] = R0
    c0[0, :, :, 1] = R0 @ J
    cores = [c0]
    for w in range(1, m - 1):
        phi = np.pi / (2.0 ** (w + 2))
        cw = np.zeros((2, 2, 2, 2))
        cw[:, 0, 0, :] = np.eye(2)
        cw[:, 1, 1, :] = Ry(2 * phi)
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
        R = Ry(2 * phi)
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
            U, S, Vh = svd(Y.reshape(nl * 4, rM * rG))
            keep = kept(S, tol, cap)
            peak_b = max(peak_b, keep)
            out[s] = U[:, :keep].reshape(nl, 2, 2, keep)
            C = (S[:keep, None] * Vh[:keep]).reshape(keep, rM, rG)
        else:
            out[s] = Y.reshape(nl, 2, 2, 1)
    # Trim the final bond (m-2, m-1) after contracting the non-isometric boundary tensor G_rev[m-1]
    if m >= 2:
        nl_last = out[m - 1].shape[0]
        U, S, Vh = svd(out[m - 1].reshape(nl_last, 4))
        keep = kept(S, tol, cap)
        out[m - 2] = np.tensordot(out[m - 2], U[:, :keep] * S[:keep], axes=([3], [0]))
        out[m - 1] = Vh[:keep].reshape(keep, 2, 2, 1)
    return out, peak_b, peak_raw


# ------------------------------------------------------------------ the contractions
def cell_recursion_mpo(n, tol=1e-12, cap=None, log=None, mode='pap'):
    """MPO (cores (l, out, in, r), mirrored pairing) of C^IV_{2^n} contracted from the radix-2
    gate network.
      mode = 'pap'    : merged bond-4 isometric P_l A_l P_l + L->R CSW zip-up (default, fastest)
      mode = 'layers' : three bond-2 isometric layers P_l, A_l, P_l + L->R CSW zip-up
    cap: optional hard bond cap applied inside every SVD truncation."""
    if mode not in ('pap', 'layers'):
        raise ValueError(f"unknown mode {mode!r}; expected 'pap' or 'layers'")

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
            M = canon_right(M)
            M, b, raw = zipup_in_lr(M, flip_for_in(G), tol, cap=cap)
            if b > info['peak']:
                info['peak'], info['peak_at'] = int(b), tag
            info['peak_raw'] = max(info['peak_raw'], int(raw))
        info['levels'].append(dict(level=l, wires=m, bonds=[int(x) for x in bonds(M)]))
    info['final'] = [int(x) for x in bonds(M)]
    if log is not None:
        log.update(info)
    return M


def network_base(n, tol=1e-14, cap=None, log=None, mode='pap'):
    """(W0, sites) drop-in for phase.dct4_mpo(n, 'cl', tol), from the gate network."""
    return to_sites(cell_recursion_mpo(n, tol, cap, log, mode=mode))


# ------------------------------------------------------------------ types II, III and sines (no ancillas)
def dct2_recursion_mpo(n, tol=1e-12, cap=None, log=None, innermost=H2):
    """Ancilla-free O(chi^3 n^2) mirrored MPO of C^II_{2^n} from Eq. (4.2):
        C^II_M = sigma_l (C^II_{M/2} (+) C^IV_{M/2}) H_{q0} P_l ,   C^II_2 = H .
    The direct sum is a block-diagonal MPO on sites 0..m-2, sigma_l and H_{q0} append a single
    site holding (|0><+|, |1><-|), and one L->R zip-up with the bond-2 isometric fan_mpo(m)
    completes level m.  The direct sum is not truncated before the zip-up: its bond is the sum
    of the bonds of the two children (info['peak_sum'], about twice the final bond); the bonds
    kept by the zip-up (info['peak']) do not exceed the final one in the runs logged.
    `innermost` replaces the block C^II_2; see dct2_kernel_mpo."""
    info = dict(n=n, tol=tol, cap=cap, peak=1, peak_raw=1, peak_c4=1, peak_sum=1, levels=[])
    M4 = [dct4(2).reshape(1, 2, 2, 1)]
    M2 = [innermost.reshape(1, 2, 2, 1)]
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
        info['peak_sum'] = max(info['peak_sum'], max(int(x) for x in bonds(ds)))
        ds = canon_right(ds)
        M2, b2, raw2 = zipup_in_lr(ds, flip_for_in(fan_mpo(m)), tol, cap=cap)
        info['peak'] = max(info['peak'], int(b2))
        info['peak_raw'] = max(info['peak_raw'], int(raw2))
        info['levels'].append(dict(level=l, wires=m, bonds=[int(x) for x in bonds(M2)]))
        if l > 0:
            M4 = canon_right(apply_dh_tail(M4))
            M4, b4, _ = zipup_in_lr(M4, flip_for_in(pap_mpo(m)), tol, cap=cap)
            info['peak_c4'] = max(info['peak_c4'], int(b4))
    info['final'] = [int(x) for x in bonds(M2)]
    if log is not None:
        log.update(info)
    return M2


def dct2_kernel_mpo(n, tol=1e-12):
    """Mirrored MPO of sqrt(2/N) cos(pi k (j + 1/2) / N) for all k, N = 2^n: C^II without the factor
    1/sqrt2 in row k = 0.  The recursion is that of C^II, only its innermost block differs.

    That row is why C^II loses accuracy at large n.  The factor is a term of rank one and norm
    (sqrt2 - 1) in an operator of norm sqrt(N), so a truncation or rounding error relative to the
    operator is sqrt(N) times larger relative to the term.  The kernel has no such row."""
    return dct2_recursion_mpo(n, tol, innermost=np.array([[1.0, 1.0], [np.sqrt(0.5), -np.sqrt(0.5)]]))


def dct2_exact_row_mpo(n, tol=1e-12, working_tol=1e-14):
    """Mirrored MPO of C^II_{2^n} that stays accurate at large n: dct2_kernel_mpo contracted at working_tol and
    rounded to tol (relative Frobenius error), plus the exact term of rank one that scales row k = 0.  The
    sum is not rounded, which would lose the accuracy of that row again."""
    kernel = flat(round_to(dct2_kernel_mpo(n, working_tol), tol))
    row = [np.array([1.0, 1.0, 0.0, 0.0]).reshape(1, 4, 1) / np.sqrt(2)] * n          # |0><+| on every site
    cores = add(kernel, row, 1.0, 1.0 - np.sqrt(2))
    # near the ends the sum has more columns than rows: a QR removes the excess without truncating
    for _ in range(2):
        for s in range(n - 1):
            a, d, b = cores[s].shape
            if a * d >= b:
                break
            Q, R = np.linalg.qr(cores[s].reshape(a * d, b))
            cores[s], cores[s + 1] = Q.reshape(a, d, -1), np.tensordot(R, cores[s + 1], 1)
        cores = reverse(cores)
    return unflat(cores)


def transpose_mirrored_mpo(M):
    """Exact transpose of a mirrored MPO (e.g. C^III = (C^II)^T): swap out/in legs and reverse
    site order (swapping virtual bonds) so output remains MSB-first and input LSB-first."""
    return [np.ascontiguousarray(c.transpose(3, 2, 1, 0)) for c in M[::-1]]


def dst_from_dct(M, type):
    """The mirrored MPO of the DST of type 2, 3 or 4 from that of the DCT of the same type: one index is
    reversed and the signs of the other alternate.  Single-wire factors, so the bonds stay the same."""
    if type == 2:                                   # S[k, j] = (-1)^j C[N-1-k, j]; the last input bit is on site 0
        M = [c[:, ::-1].copy() for c in M]
        M[0][:, :, 1] *= -1.0
    else:                                           # S[k, j] = (-1)^k C[k, N-1-j]; the last output bit is on site n-1
        M = [c[:, :, ::-1].copy() for c in M]
        M[-1][:, 1] *= -1.0
    return M


def dct3_recursion_mpo(n, tol=1e-12, cap=None, log=None):
    return transpose_mirrored_mpo(dct2_recursion_mpo(n, tol=tol, cap=cap, log=log))


def dst4_recursion_mpo(n, tol=1e-12, cap=None, log=None, mode='pap'):
    return dst_from_dct(cell_recursion_mpo(n, tol=tol, cap=cap, log=log, mode=mode), 4)


def dst2_recursion_mpo(n, tol=1e-12, cap=None, log=None):
    return dst_from_dct(dct2_recursion_mpo(n, tol=tol, cap=cap, log=log), 2)


def dst3_recursion_mpo(n, tol=1e-12, cap=None, log=None):
    return dst_from_dct(dct3_recursion_mpo(n, tol=tol, cap=cap, log=log), 3)
