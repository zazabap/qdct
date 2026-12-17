"""Flag-controlled radix-2 cell unifying DCT-II and DCT-IV (and, by dressing and
transposition, DST-II/IV and DCT/DST-III).

    W_N(f) = sigma . X_f . [ (+)_b W_{N/2}(f OR b) ] . Y_f . Q ,     f in {0,1}
    Y_0 = H_{q0},          X_0 = 1
    Y_1 = (I (+) R) A,     X_1 = (H (x) I)(I (+) D)
    W_N(1) = C^IV_N ,  W_N(0) = C^II_N ,  W_1(f) = [1].

Unrolled, level l (branch wire q_l, wires q_l..q_{n-1}) sees the flag
    f_l = f_0 OR b_0 OR ... OR b_{l-1},
b_k being the bit on q_k between Y and X of level k.  Two realisations are built from
ONE gate list (gate_list):

  * n-qubit form  (build_n):    the flag is the predicate f_0 OR q_0 OR ... OR q_{l-1}
                                 of the wires above; no extra wire, but the control is
                                 an l-fold OR.
  * rail form     (build_rail): n flag bits F_0..F_{n-1}; F_{l+1} = F_l OR q_l is
                                 computed by one OR gate after Y of level l and
                                 uncomputed before X.  Every gate then has ONE flag
                                 control.  2n wires: F_0..F_{n-1}, q_0..q_{n-1}.

Basis convention and elementary gates are those of qdct.dst_circuit (branch qubit
first = most significant; sigma moves q_l behind q_{n-1}).
"""
import numpy as np
from qdct import dst_circuit as G          # one_q, cnot, cry, cz, bitrot

Hm = np.array([[1, 1], [1, -1]])/np.sqrt(2)
Xm = np.array([[0., 1], [1, 0]])
Zm = np.diag([1., -1])
def Rym(th):
    return np.array([[np.cos(th/2), -np.sin(th/2)], [np.sin(th/2), np.cos(th/2)]])

# --------------------------------------------------------------- the gate list
# A gate is a dict:
#   name   label
#   level  l (its flag is f_l) or None
#   flag   None | 1 | 0     act iff f_l == flag  (None: unconditional)
#   wires  data wires it acts on (global indices 0..n-1), in the order of `mat`
#   mat    2^k x 2^k real matrix on those wires (first wire most significant)
#   kind   'gate' | 'perm' (sigma, costs nothing) | 'or' (rail bookkeeping)
def gate_list(n):
    g = []
    def add(name, level, flag, wires, mat, kind='gate', layer=''):
        g.append(dict(name=name, level=level, flag=flag, wires=list(wires),
                      mat=np.asarray(mat, float), kind=kind, layer=layer))
    def level(l):
        m = n - l; N = 2**m; q = l
        if m == 1:                       # W_2(f) = H Ry(pi/4)^f ;  W_2(0)=C^II_2, W_2(1)=C^IV_2
            add('Ry', l, 1, [q], Rym(np.pi/(2*N)), layer='A')
            add('H', l, None, [q], Hm, layer='H')
            return
        for p in range(l+1, n):                                    # Q : mirror pairing
            add('CNOT', l, None, [q, p], G.cnot(2, 0, 1), layer='Q')
        add('H', l, 0, [q], Hm, layer='Y0')                        # Y_0 = H
        add('Ry', l, 1, [q], Rym(np.pi/(2*N)), layer='A')          # Y_1 = (I+R) A
        for p in range(l+1, n):
            th = 2**(n-1-p)*np.pi/N
            add('CRy', l, 1, [p, q], G.cry(2, 0, 1, th), layer='A')
        for p in range(l+1, n):
            add('CNOT', l, 1, [q, p], G.cnot(2, 0, 1), layer='R')
        add('OR', l, None, [q], np.eye(2), kind='or', layer='OR')  # F_{l+1} = F_l OR q_l
        level(l+1)
        add('OR', l, None, [q], np.eye(2), kind='or', layer='OR')  # uncompute
        add('CZ', l, 1, [q, n-1], np.real(G.cz(2, 0, 1)), layer='D')   # X_1 = (H x I)(I+D)
        add('H', l, 1, [q], Hm, layer='X1')
        add('sigma', l, None, list(range(l, n)), G.bitrot(m), kind='perm', layer='sigma')
    level(0)
    return g

def adjoint(gl):
    """reversed list of transposed gates: the type-III network"""
    out = []
    for x in reversed(gl):
        y = dict(x); y['mat'] = x['mat'].T.copy(); out.append(y)
    return out

# ------------------------------------------------------------- dense appliers
def _apply(T, M, wires, K):
    """T: array [2]*K + [cols]; apply M (on `wires`) to the first K (row) legs."""
    k = len(wires)
    Mt = M.reshape([2]*(2*k))
    T = np.tensordot(Mt, T, axes=(list(range(k, 2*k)), wires))
    return np.moveaxis(T, list(range(k)), wires)

def build_n(gl, n, f0):
    """n-qubit form.  Flag of level l = f0 OR (any of q_0..q_{l-1} set)."""
    N = 2**n
    T = np.eye(N).reshape([2]*n + [N])
    for x in gl:
        if x['kind'] == 'or':
            continue
        l = x['level']
        if x['flag'] is None:
            T = _apply(T, x['mat'], x['wires'], n); continue
        # predicate on the upper wires 0..l-1 ; gate acts on wires >= l
        Tn = _apply(T, x['mat'], x['wires'], n)
        up = T.reshape(2**l, -1); upn = Tn.reshape(2**l, -1)
        out = np.empty_like(up)
        for u in range(2**l):
            fl = 1 if (f0 or u != 0) else 0
            out[u] = upn[u] if fl == x['flag'] else up[u]
        T = out.reshape([2]*n + [N])
    return T.reshape(N, N)

def _ctrl(M, val):
    """controlled-M with the control as first (most significant) wire, active on `val`"""
    d = M.shape[0]; Z = np.zeros((d, d)); I = np.eye(d)
    return np.block([[I, Z], [Z, M]]) if val == 1 else np.block([[M, Z], [Z, I]])

OR3 = np.zeros((8, 8))                         # |f,b,a> -> |f,b,a xor (f or b)>
for f in (0, 1):
    for b in (0, 1):
        for a in (0, 1):
            OR3[(f << 2) | (b << 1) | (a ^ (f | b)), (f << 2) | (b << 1) | a] = 1.0

def build_rail(gl, n):
    """rail form on 2n wires (F_0..F_{n-1}, q_0..q_{n-1}).  Columns: F_0 and the data
    register free, F_1..F_{n-1} = 0.  Returns (W0, W1, leak): the data blocks for
    F_0 = 0, 1 with all flags back in |F_0,0..0>, and the norm of everything else."""
    K = 2*n; N = 2**n
    cols = np.zeros((2**K, 2*N))
    for f0 in (0, 1):
        for j in range(N):
            cols[(f0 << (K-1)) | j, f0*N + j] = 1.0      # F_0 is the top wire, F_1.. = 0
    T = cols.reshape([2]*K + [2*N])
    for x in gl:
        l = x['level']; dw = [n + w for w in x['wires']]
        if x['kind'] == 'or':
            T = _apply(T, OR3, [l, n + l, l + 1], K)
        elif x['flag'] is None:
            T = _apply(T, x['mat'], dw, K)
        else:
            T = _apply(T, _ctrl(x['mat'], x['flag']), [l] + dw, K)
    T = T.reshape(2**K, 2*N)
    W = []; rest = T.copy()
    for f0 in (0, 1):
        rows = (f0 << (K-1)) + np.arange(N)
        W.append(T[rows][:, f0*N:(f0+1)*N].copy())
        rest[np.ix_(rows, f0*N + np.arange(N))] = 0.0
    leak = np.linalg.norm(rest)
    return W[0], W[1], leak

# --------------------------------------------------------------------- counts
def arity(x, rail=True):
    """number of wires of the gate in the rail form (flag control counted as one wire)"""
    if x['kind'] == 'or': return 3
    return len(x['wires']) + (1 if x['flag'] is not None else 0)

def counts(n):
    gl = gate_list(n)
    per = {}
    for x in gl:
        if x['kind'] == 'perm': continue
        d = per.setdefault(x['level'], {})
        key = ('f:' if x['flag'] == 1 else 'notf:' if x['flag'] == 0 else '') + x['name']
        d[key] = d.get(key, 0) + 1
    tot = sum(sum(d.values()) for d in per.values())
    ar = {}
    for x in gl:
        if x['kind'] == 'perm': continue
        ar[arity(x)] = ar.get(arity(x), 0) + 1
    return per, tot, ar

def count_fixed(n, f0):
    """gates left when the top flag is a classical constant: at f0=1 every flag is 1
    (controls and ORs drop, notf-gates vanish); at f0=0 level 0 loses its f-gates and
    F_1 = q_0 needs no OR."""
    gl = gate_list(n); c = 0
    for x in gl:
        if x['kind'] == 'perm': continue
        l = x['level']
        if f0 == 1:
            if x['kind'] == 'or' or x['flag'] == 0: continue
        else:
            if l == 0 and (x['kind'] == 'or' or x['flag'] == 1): continue
        c += 1
    return c
