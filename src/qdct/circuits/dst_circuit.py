"""Fully decomposed (gate-level) DCT-IV cell and its DST-IV counterpart.

Wires: q0 = branch (MSB of the intermediate index), q1..q_{n-1} = child index v
(q_p has weight 2^{n-1-p} in v).  Gates follow eq. (11) of arXiv:2608.00053
decomposed as in its Table 3:

  Q  = prod_p CNOT(q0 -> q_p)                     (pair input with its mirror)
  A  = [prod_p C-Ry(2^{n-1-p} pi/N) ] Ry(pi/(2N)) (block-diagonal pair rotation)
  R  = prod_p CNOT(q0 -> q_p)                     (reverse the lower branch)
  C  = C^IV_{N/2} on the lower wires
  D  = CZ(q0, q_{n-1})                            (I (+) diag((-1)^v))
  H  = H on q0
  P  = bit rotation (q0 moved to the last position)
"""
import numpy as np

from qdct.circuits import gates
from qdct.circuits.reference import dct4
from qdct.circuits.gates import sigma as bitrot          # the bit rotation: q0 moves to the last position

# dense matrices on an n-wire register, q0 most significant

def one_q(g, n, wire):
    return gates.on_wires(g, [wire], n)

def cnot(n, ctrl, targ):
    return gates.on_wires(gates.CNOT, [ctrl, targ], n)

def cry(n, ctrl, targ, th):
    """controlled Ry(th) on targ"""
    return gates.on_wires(gates.CRy(th), [targ, ctrl], n)

def cz(n, a, b):
    return gates.on_wires(gates.CZ, [a, b], n)

def cell_gates(n):
    """list of (name, matrix) applied right-to-left = circuit order left-to-right"""
    N=2**n; g=[]
    Q=np.eye(N)
    for p in range(1,n): Q=cnot(n,0,p)@Q
    g.append(('Q',Q))
    A=one_q(gates.Ry(np.pi/(2*N)),n,0)
    for p in range(1,n): A=cry(n,p,0,2**(n-1-p)*np.pi/N)@A
    g.append(('A',A))
    R=np.eye(N)
    for p in range(1,n): R=cnot(n,0,p)@R
    g.append(('R',R))
    return g

def build_cell(n):
    N=2**n
    g=cell_gates(n)
    U=np.eye(N,dtype=complex)
    for _,M in g: U=M@U
    child=np.kron(np.eye(2),dct4(N//2)) if N>2 else np.eye(N)
    U=child@U
    U=cz(n,0,n-1)@U
    U=one_q(gates.H2,n,0)@U
    U=bitrot(n)@U
    return U

def build_cell_dst(n):
    """S^IV = D C^IV J : input bit reversal (X on every wire) + output Z on the last wire"""
    N=2**n
    J=np.eye(N)[::-1]
    Z=np.diag((-1.0)**np.arange(N))
    return Z@build_cell(n)@J
