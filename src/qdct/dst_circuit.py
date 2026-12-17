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
from qdct.core import dct4

def _axis(n, p):
    """axis of wire q_p in an n-wire register, q0 most significant"""
    return p

def one_q(g, n, wire):
    return np.kron(np.kron(np.eye(2**wire), g), np.eye(2**(n-wire-1)))

def cnot(n, ctrl, targ):
    d=2**n; U=np.zeros((d,d))
    for i in range(d):
        bits=[(i>>(n-1-w))&1 for w in range(n)]
        if bits[ctrl]: bits[targ]^=1
        j=sum(b<<(n-1-w) for w,b in enumerate(bits))
        U[j,i]=1.0
    return U

def cry(n, ctrl, targ, th):
    """controlled Ry(th) on targ"""
    Ry=np.array([[np.cos(th/2),-np.sin(th/2)],[np.sin(th/2),np.cos(th/2)]])
    return np.kron(np.eye(2**ctrl),np.kron(np.diag([1,0]),np.eye(2**(n-ctrl-1)))) @ \
           (np.eye(2**n) - np.kron(np.eye(2**ctrl),np.kron(np.diag([0,1]),np.eye(2**(n-ctrl-1))))) + \
           np.kron(np.eye(2**ctrl),np.kron(np.diag([0,1]),np.eye(2**(n-ctrl-1)))) @ one_q(Ry,n,targ)

def cz(n, a, b):
    d=2**n; U=np.eye(d,dtype=complex)
    for i in range(d):
        if ((i>>(n-1-a))&1) and ((i>>(n-1-b))&1): U[i,i]=-1
    return U

def bitrot(n):
    """move q0 (MSB) to the last position"""
    d=2**n; U=np.zeros((d,d))
    for i in range(d):
        bits=[(i>>(n-1-w))&1 for w in range(n)]
        j=sum(bits[w]<<(n-1-((w-1)%n)) for w in range(n))
        U[j,i]=1.0
    return U

def cell_gates(n):
    """list of (name, matrix) applied right-to-left = circuit order left-to-right"""
    N=2**n; g=[]
    Q=np.eye(N)
    for p in range(1,n): Q=cnot(n,0,p)@Q
    g.append(('Q',Q))
    Ry=np.array([[np.cos(np.pi/(4*N)),-np.sin(np.pi/(4*N))],[np.sin(np.pi/(4*N)),np.cos(np.pi/(4*N))]])
    A=one_q(Ry,n,0)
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
    U=one_q(np.array([[1,1],[1,-1]])/np.sqrt(2),n,0)@U
    U=bitrot(n)@U
    return U

def build_cell_dst(n):
    """S^IV = D C^IV J : input bit reversal (X on every wire) + output Z on the last wire"""
    N=2**n
    J=np.eye(N)[::-1]
    Z=np.diag((-1.0)**np.arange(N))
    return Z@build_cell(n)@J
