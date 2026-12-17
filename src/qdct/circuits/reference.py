"""
Dense reference matrices of the orthonormal DCT-I..IV, DST-I..IV and the DFT.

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

# ---------------------------------------------------------------- transforms
def dct1(M):
    """DCT-I on M points (M-1 = N)."""
    N = M - 1
    i = np.arange(M)[:, None]
    j = np.arange(M)[None, :]
    k = np.ones(M); k[0] = k[-1] = 1/np.sqrt(2)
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
