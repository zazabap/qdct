"""Contraction orders for the two-level gate-level network of C^IV_N.

STEP 1.  The network.  One radix-2 level of C^IV_N on wires q_0..q_{n-1} (q_0 = branch, MSB) is

    C^IV_N = sigma0 . H0 . D0 . (1 (x) C^IV_{N/2}) . P0 . A0 . P0          (right factor acts first)

and the child is opened once more on q_1..q_{n-1}, so the network holds, in circuit order,

    P0  A0  P0 | P1  A1  P1  K  D1  H1  S1 | D0  H0  S0

    P_l : fan, CNOT(q_l -> q_p), p > l                  (n-1-l gates)
    A_l : R_y(pi/2M) on q_l and CR_y(2^{n-1-p} pi/M; control q_p, target q_l), M = N/2^l
    K   : the innermost child C^IV_{N/4} on q_2..q_{n-1}, one tensor
    D_l : CZ(q_l, q_{n-1}),  H_l : Hadamard on q_l,  S_l : the bit rotation sigma on q_l..q_{n-1}

Every gate is one tensor on the wires it touches.  The target is the MPO of the note (Sec. 5.1):
site s carries the OUTPUT bit of wire q_s and the INPUT bit of wire q_{n-1-s} (output MSB first,
input LSB first, "mirrored pairing").  In that site structure

    a gate applied AFTER  the current block acts on output legs: wire w lives on site w;
    a gate applied BEFORE the current block acts on input  legs: wire w lives on site n-1-w;

so a block can absorb its circuit neighbour on either side by a local MPO-times-MPO product.
After every absorbed gate the MPO is compressed: QR sweep right to left, SVD sweep left to right,
keeping singular values s_i > tol * s_0 on each bond.

STEP 2.  Orders.  (i) left to right from P0, (ii) right to left from S0, (iii) inside-out from K,
alternating outwards layer by layer, (iv) zip-up: prefix P0 A0 P0 left to right, the child
contracted separately into its own wire MPO (output and input of the same wire on one site) and
then zipped onto the prefix as one unit, then D0 H0 S0.  As a check that nothing better was
missed, the bond of EVERY contiguous sub-product of the 13 layers is also computed by dense SVD
and the best single-seed order (grow one block from one layer, absorbing a neighbour layer left
or right) is found by exhaustive minimax over the interval lattice.
"""
import numpy as np

from qdct.circuits.reference import dct4
from qdct.circuits.gates import CNOT, CZ, H2, CRy, Gate, Ry, on_wires, sigma
from qdct.tt.mpo import absorb_in, absorb_out, bonds, compress, pairing_axes, tt_svd


# ------------------------------------------------------------------ STEP 1: the network
def network(n):
    """the two-level network as a list of gates in circuit order (first applied first)"""
    N = 2 ** n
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

    fan(0, 'P0a'); ladder(0, 'A0'); fan(0, 'P0b')
    fan(1, 'P1a'); ladder(1, 'A1'); fan(1, 'P1b')
    g.append(Gate(f'C^IV_{N // 4}', 'K', range(2, n), dct4(N // 4)))
    g.append(Gate(f'CZ(q1,q{n - 1})', 'D1', (1, n - 1), CZ))
    g.append(Gate('H[q1]', 'H1', (1,), H2))
    g.append(Gate('sigma1', 'S1', range(1, n), sigma(n - 1)))
    g.append(Gate(f'CZ(q0,q{n - 1})', 'D0', (0, n - 1), CZ))
    g.append(Gate('H[q0]', 'H0', (0,), H2))
    g.append(Gate('sigma0', 'S0', range(0, n), sigma(n)))
    return g


LAYERS = ['P0a', 'A0', 'P0b', 'P1a', 'A1', 'P1b', 'K', 'D1', 'H1', 'S1', 'D0', 'H0', 'S0']


def embed(gate, n):
    """the gate as a dense matrix on all n wires"""
    return on_wires(gate.mat, gate.wires, n)


# ------------------------------------------------------------------ the contraction
def gate_cores(gate):
    """exact wire MPO of one gate on its span; returns (cores, first wire)"""
    D, a = gate.span_dense()
    return tt_svd(D, 'wire', 1e-14), a


class Run:
    """one contraction in a prescribed order, with a log of every step"""

    def __init__(self, n, tol):
        self.n, self.tol, self.log, self.M = n, tol, [], None
        self.aux_peak = 0

    def _rec(self, what, layer, side, raw):
        b = bonds(self.M)
        self.log.append(dict(step=len(self.log), gate=what, layer=layer, side=side,
                             raw_max=int(max(raw)), bonds=[int(x) for x in b]))

    def seed(self, gate):
        self.M = tt_svd(embed(gate, self.n), 'mirror', self.tol)
        self._rec(gate.name, gate.layer, 'seed', bonds(self.M))

    def out(self, gate):
        G, a = gate_cores(gate)
        self.M = absorb_out(self.M, G, a); raw = bonds(self.M)
        self.M = compress(self.M, self.tol); self._rec(gate.name, gate.layer, 'out', raw)

    def inn(self, gate):
        G, a = gate_cores(gate)
        self.M = absorb_in(self.M, G, a); raw = bonds(self.M)
        self.M = compress(self.M, self.tol); self._rec(gate.name, gate.layer, 'in', raw)

    def out_block(self, cores, name):
        self.M = absorb_out(self.M, cores, 0); raw = bonds(self.M)
        self.M = compress(self.M, self.tol); self._rec(name, name, 'out', raw)

    def summary(self):
        peak = max(max(e['bonds']) for e in self.log)
        at = next(e for e in self.log if max(e['bonds']) == peak)
        return dict(max_intermediate=int(max(peak, self.aux_peak)), peak_main=int(peak),
                    peak_aux=int(self.aux_peak), peak_at=f"{at['layer']}:{at['gate']}",
                    raw_peak=int(max(e['raw_max'] for e in self.log)),
                    final=[int(x) for x in bonds(self.M)], final_max=int(max(bonds(self.M))))


def by_layer(gates):
    return {L: [g for g in gates if g.layer == L] for L in LAYERS}


def order_i(n, tol):
    """left to right, gate by gate, starting at P0"""
    g = network(n); r = Run(n, tol); r.seed(g[0])
    for x in g[1:]:
        r.out(x)
    return r


def order_ii(n, tol):
    """right to left, gate by gate, starting at sigma0"""
    g = network(n); r = Run(n, tol); r.seed(g[-1])
    for x in g[-2::-1]:
        r.inn(x)
    return r


def order_iii(n, tol):
    """inside-out: K first, then alternately the layer on its left and the layer on its right"""
    L = by_layer(network(n)); r = Run(n, tol); r.seed(L['K'][0])
    left = ['P1b', 'A1', 'P1a', 'P0b', 'A0', 'P0a']
    right = ['D1', 'H1', 'S1', 'D0', 'H0', 'S0']
    for a, b in zip(left, right):
        for x in L[a][::-1]:
            r.inn(x)
        for x in L[b]:
            r.out(x)
    return r


def order_iv(n, tol):
    """zip-up: prefix left to right; the child as its own wire MPO, zipped on as one unit"""
    g = network(n); L = by_layer(g); r = Run(n, tol)
    pre = L['P0a'] + L['A0'] + L['P0b']
    r.seed(pre[0])
    for x in pre[1:]:
        r.out(x)
    kid = [x for lay in ['P1a', 'A1', 'P1b', 'K', 'D1', 'H1', 'S1'] for x in L[lay]]
    C = [np.eye(2).reshape(1, 2, 2, 1) for _ in range(n)]          # identity, wire pairing
    for x in kid:
        G, a = gate_cores(x)
        C = compress(absorb_out(C, G, a), tol)
        r.aux_peak = max(r.aux_peak, max(bonds(C)))
    r.aux_final = [int(b) for b in bonds(C)]
    r.out_block(C, 'child C^IV_{N/2} (wire MPO)')
    for x in L['D0'] + L['H0'] + L['S0']:
        r.out(x)
    return r


ORDERS = [('(i) left to right from P0', order_i), ('(ii) right to left from S0', order_ii),
          ('(iii) inside-out from K', order_iii), ('(iv) zip-up, child as a unit', order_iv)]


# ------------------------------------------------------------------ exhaustive check
def schmidt_bonds(T, tol, pairing='mirror'):
    m = int(round(np.log2(T.shape[0])))
    A = np.transpose(T.reshape([2] * (2 * m)), pairing_axes(m, pairing))
    out = []
    for c in range(1, m):
        S = np.linalg.svd(A.reshape(4 ** c, -1), compute_uv=False)
        out.append(int(np.sum(S > tol * S[0])))
    return out


def interval_table(n, tol):
    """max bond (mirrored pairing, dense SVD) of every contiguous product of layers a..b"""
    L = by_layer(network(n)); N = 2 ** n
    mats = []
    for lay in LAYERS:
        U = np.eye(N)
        for x in L[lay]:
            U = embed(x, n) @ U
        mats.append(U)
    k = len(LAYERS)
    tab = [[None] * k for _ in range(k)]
    for a in range(k):
        U = np.eye(N)
        for b in range(a, k):
            U = mats[b] @ U
            tab[a][b] = max(schmidt_bonds(U, tol))
    return tab


def best_single_seed(tab):
    """minimax over all orders that grow one block from one layer to the whole network"""
    k = len(tab)
    INF = 10 ** 9
    cost = [[INF] * k for _ in range(k)]
    prev = [[None] * k for _ in range(k)]
    for a in range(k):
        cost[a][a] = tab[a][a]
    for w in range(1, k):
        for a in range(k - w):
            b = a + w
            for pa, pb in ((a + 1, b), (a, b - 1)):
                c = max(cost[pa][pb], tab[a][b])
                if c < cost[a][b]:
                    cost[a][b], prev[a][b] = c, (pa, pb)
    path, cur = [], (0, k - 1)
    while cur is not None:
        path.append(cur); cur = prev[cur[0]][cur[1]]
    path = path[::-1]
    names = [LAYERS[path[0][0]]]
    for (a0, b0), (a1, b1) in zip(path, path[1:]):
        names.append(LAYERS[a1] if a1 < a0 else LAYERS[b1])
    return cost[0][k - 1], names
