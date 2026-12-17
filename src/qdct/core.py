"""
Core: orthonormal DCT-I..IV, DST-I..IV, DFT, and Klappenecker-Roetteler (KR) audit objects.

Conventions (all transforms orthogonal, T^T T = I):
  DCT-I_M  : M points, i,j = 0..M-1,  sqrt(2/(M-1)) k_i k_j cos(pi i j/(M-1)), k_0=k_{M-1}=1/sqrt2
             (M-1 plays the role of "N" in the paper)
  DCT-II_N : sqrt(2/N) k_i cos(pi i (j+1/2)/N),      k_0 = 1/sqrt2
  DCT-III_N: DCT-II_N^T
  DCT-IV_N : sqrt(2/N) cos(pi (i+1/2)(j+1/2)/N)
  DST-I_M  : M points, i,j = 1..M, sqrt(2/(M+1)) sin(pi i j/(M+1))
  DST-II_N : sqrt(2/N) e_i sin(pi (i+1)(j+1/2)/N),   e_{N-1} = 1/sqrt2
  DST-III_N: DST-II_N^T
  DST-IV_N : sqrt(2/N) sin(pi (i+1/2)(j+1/2)/N)
  DFT_N    : (1/sqrt N) exp(2 pi i k l / N)
"""
import numpy as np

I = 1j

# ---------------------------------------------------------------- transforms
def dct1(M):
    """DCT-I on M points (M-1 = N)."""
    N = M - 1
    i = np.arange(M)[:, None]
    j = np.arange(M)[None, :]
    k = np.ones(M); k[0] = k[-1] = 1/np.sqrt(2)
    return np.sqrt(2.0/N) * k[:, None]*k[None, :] * np.cos(np.pi*i*j/N)

def dct1_alt(M):
    """DCT-I with k_M = 1 (as literally written in KR, omitting k_N) -- not orthogonal."""
    N = M - 1
    i = np.arange(M)[:, None]; j = np.arange(M)[None, :]
    k = np.ones(M); k[0] = 1/np.sqrt(2)
    return np.sqrt(2.0/N) * k[:, None]*k[None, :] * np.cos(np.pi*i*j/N)

def dct2(N):
    i = np.arange(N)[:, None]; j = np.arange(N)[None, :]
    k = np.ones(N); k[0] = 1/np.sqrt(2)
    return np.sqrt(2.0/N) * k[:, None] * np.cos(np.pi*i*(j+0.5)/N)

def dct3(N):
    return dct2(N).T

def dct4(N):
    i = np.arange(N)[:, None]; j = np.arange(N)[None, :]
    return np.sqrt(2.0/N) * np.cos(np.pi*(i+0.5)*(j+0.5)/N)

def dst1(M):
    """DST-I on M points (M+1 = N)."""
    i = np.arange(1, M+1)[:, None]; j = np.arange(1, M+1)[None, :]
    return np.sqrt(2.0/(M+1)) * np.sin(np.pi*i*j/(M+1))

def dst2(N):
    i = np.arange(N)[:, None]; j = np.arange(N)[None, :]
    e = np.ones(N); e[-1] = 1/np.sqrt(2)
    return np.sqrt(2.0/N) * e[:, None] * np.sin(np.pi*(i+1)*(j+0.5)/N)

def dst3(N):
    return dst2(N).T

def dst4(N):
    i = np.arange(N)[:, None]; j = np.arange(N)[None, :]
    return np.sqrt(2.0/N) * np.sin(np.pi*(i+0.5)*(j+0.5)/N)

def dft(N):
    k = np.arange(N)[:, None]; l = np.arange(N)[None, :]
    return np.exp(2j*np.pi*k*l/N)/np.sqrt(N)

TRANSFORMS = {
    'DCT-I':  lambda N: dct1(N+1),          # N = M-1, size N+1
    'DCT-II': dct2, 'DCT-III': dct3, 'DCT-IV': dct4,
    'DST-I':  lambda N: dst1(N-1),          # N = M+1, size N-1
    'DST-II': dst2, 'DST-III': dst3, 'DST-IV': dst4,
    'DFT':    dft,
}

# ------------------------------------------- Klappenecker-Roetteler objects
def omega(N):
    return np.exp(2j*np.pi/(4*N))

def bit_reverse_complement(x, n):
    """one's complement of an n-bit integer"""
    return (2**n - 1) - x

def twos_complement(x, n):
    """x' = 2^n - x  (mod 2^n), i.e. 0 -> 0"""
    return (-x) % (2**n)

def perm_matrix(n, fn):
    """permutation P with P|x> = |fn(x)>, x an n-bit integer.  Returns (2^n x 2^n)."""
    N = 2**n
    P = np.zeros((N, N))
    for x in range(N):
        P[fn(x), x] = 1.0
    return P

def kr_B():
    return np.array([[1, 1j], [1, -1j]])/np.sqrt(2)

def kr_Bbar():
    return np.conj(kr_B())

def kr_D(n):
    """operator D of KR: D|0,0>=|0,0>; D|1,0>=|1,0>; D|0,x>=(|0,x>+|1,x>)/sqrt2;
       D|1,x>=(i|0,x>-i|1,x>)/sqrt2 for 1<=x<2^n."""
    N = 2**n
    B = kr_B()
    D = np.zeros((2*N, 2*N), dtype=complex)
    # blocks: D[(b',x'),(b,x)]
    D[0, 0] = 1.0
    D[N+0, N+0] = 1.0
    for x in range(1, N):
        D[x, x] = B[0, 0]; D[N+x, x] = B[1, 0]
        D[x, N+x] = B[0, 1]; D[N+x, N+x] = B[1, 1]
    return D

def kr_D1(n):
    """D_1 = diag(1, w, ..., w^{N-1}, wbar^N, ..., wbar^2, wbar), N=2^n, w=e^{2 pi i/(4N)}."""
    N = 2**n
    w = omega(N)
    d = np.concatenate([w**np.arange(N), np.conj(w)**np.arange(N, 0, -1)])
    return np.diag(d)

def kr_pi(n):
    """pi: |0,x>->|0,x>, |1,x>->|1,x'> with x' = 2^n - x (two's complement)."""
    N = 2**n
    def f(y):
        b, x = divmod(y, N)
        return y if b == 0 else N + twos_complement(x, n)
    return perm_matrix(n+1, f)

def kr_pi1(n):
    """pi_1: |0,x>->|0,x>, |1,x>->|1,xbar> (one's complement)."""
    N = 2**n
    def f(y):
        b, x = divmod(y, N)
        return y if b == 0 else N + bit_reverse_complement(x, n)
    return perm_matrix(n+1, f)

def kr_pi1_alt(n):
    """variant stated in the V_N lemma proof: pi_1|0x>=|1x>, pi_1|1x>=|1xbar>."""
    N = 2**n
    def f(y):
        b, x = divmod(y, N)
        return N + x if b == 0 else N + bit_reverse_complement(x, n)
    return perm_matrix(n+1, f)

def kr_pi2(n):
    """pi_2: |0,x>->|0,x>, |1,x>->|1,(x+1 mod 2^n)>."""
    N = 2**n
    def f(y):
        b, x = divmod(y, N)
        return y if b == 0 else N + (x+1) % N
    return perm_matrix(n+1, f)

def kr_pi2_inv(n):
    N = 2**n
    def f(y):
        b, x = divmod(y, N)
        return y if b == 0 else N + (x-1) % N
    return perm_matrix(n+1, f)

def kr_D0(n):
    """D_0: |1,0> -> i|1,0>, identity otherwise."""
    N = 2**n
    D = np.eye(2*N, dtype=complex)
    D[N, N] = 1j
    return D

def kr_T(n):
    """T_N = pi . D"""
    return kr_pi(n) @ kr_D(n)

def kr_R(n, pi1='def', d1='text'):
    """R_N = pi_1 . D_1 . (Bbar (x) 1_N)."""
    N = 2**n
    P = {'def': kr_pi1, 'alt': kr_pi1_alt}[pi1](n)
    return P @ kr_D1(n) @ np.kron(kr_Bbar(), np.eye(N))

def kr_R_display(n):
    """R_N exactly as the displayed array in the paper (anti-diagonal lower blocks).

    Row/col structure: rows (0,x') and (1,x') for the output, cols (0,x) and (1,x).
      R[(0,x'),(0,x)]   = w^x /sqrt2 * delta_{x,x'}
      R[(1,x'),(0,x)]   = wbar^{N-x'} /sqrt2 * delta_{x, N-1-x'}
      R[(0,x'),(1,x)]   = -i w^x /sqrt2 * delta_{x,x'}
      R[(1,x'),(1,x)]   = i wbar^{N-x'} /sqrt2 * delta_{x, N-1-x'}
    """
    N = 2**n
    w = omega(N)
    R = np.zeros((2*N, 2*N), dtype=complex)
    for x in range(N):
        y = N-1-x
        R[0, x] = w**x/np.sqrt(2)
        R[N+y, x] = np.conj(w)**(N-y)/np.sqrt(2)
        R[0, N+x] = -1j*w**x/np.sqrt(2)
        R[N+y, N+x] = 1j*np.conj(w)**(N-y)/np.sqrt(2)
    return R

# ------------------------------------------------------- audit helper
def block_residuals(M, C, S, signS=-1j):
    """M is (p+q)x(p+q) with p=len(C), q=len(S).
    Returns (||TL-C||, ||BR-signS*S||, ||offdiag||)."""
    p = C.shape[0]
    a = np.linalg.norm(M[:p, :p] - C)
    b = np.linalg.norm(M[p:, p:] - signS*S)
    c = max(np.linalg.norm(M[:p, p:]), np.linalg.norm(M[p:, :p]))
    return a, b, c

def unitarity_err(M):
    return np.linalg.norm(M.conj().T @ M - np.eye(M.shape[0]))
