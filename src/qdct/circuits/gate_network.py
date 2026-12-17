"""The radix-2 network of C^IV_N as a list of gates, and the gates as matrices and as wire MPOs.

One level on wires q_l..q_{n-1}, with M = N / 2^l, is

    C^IV_M = sigma_l . H_l . D_l . (1 (x) C^IV_{M/2}) . P_l . A_l . P_l          (right factor acts first)

    P_l : fan, CNOT(q_l -> q_p), p > l                  (n-1-l gates; the layers P{l}a and P{l}b)
    A_l : R_y(pi/2M) on q_l and CR_y(2^{n-1-p} pi/M; control q_p, target q_l)
    D_l : CZ(q_l, q_{n-1}),  H_l : Hadamard on q_l,  S_l : the bit rotation sigma on q_l..q_{n-1}

and the child C^IV_{M/2} is opened again or kept as one tensor K.
"""
import numpy as np

from qdct.circuits.gates import CNOT, CZ, H2, CRy, Gate, Ry, on_wires, sigma
from qdct.circuits.reference import dct4
from qdct.tt.mpo import tt_svd
from qdct.tt.ops import svd

SIGMA_DENSE_MAX = 10          # sigma on more wires than this is kept symbolic (mat = None)


def network(n, depth=2):
    """The network of C^IV_{2^n} with `depth` levels opened, as a list of gates in circuit order (first applied
    first).  K, the child C^IV_{2^(n - depth)} that stays closed, is one dense matrix: keep n - depth small."""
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


def embed(gate, n):
    """the gate as a dense matrix on all n wires"""
    return on_wires(gate.mat, gate.wires, n)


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
    """exact wire MPO of one gate on its span min(wires)..max(wires), without the dense matrix on the span
    that contract_orders.gate_cores starts from.  Returns (cores, first wire)."""
    w = gate.wires
    a = min(w)
    if gate.layer.startswith('S'):
        return sigma_cores(len(w)), a
    if len(w) == 1:
        return [gate.mat.reshape(1, 2, 2, 1)], a
    if len(w) == 2:
        assert w[0] < w[1]
        T = gate.mat.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)   # (o_a i_a),(o_b i_b)
        U, S, Vh = svd(T)
        r = int(np.sum(S > 1e-14 * S[0]))
        first = (U[:, :r] * S[:r]).reshape(1, 2, 2, r)
        last = Vh[:r].reshape(r, 2, 2, 1)
        mid = np.einsum('ab,oi->aoib', np.eye(r), np.eye(2))
        return [first] + [mid] * (w[1] - w[0] - 1) + [last], a
    return tt_svd(gate.mat, 'wire', 1e-14), a        # K: contiguous dense block (small)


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
