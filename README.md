# qdct

[![PyPI](https://img.shields.io/pypi/v/qdct)](https://pypi.org/project/qdct/)
[![CI](https://github.com/zazabap/qdct/actions/workflows/ci.yml/badge.svg)](https://github.com/zazabap/qdct/actions/workflows/ci.yml)

Quantum discrete cosine and sine transforms as matrix product operators (MPOs).

`qdct` applies the DCT and DST of types II, III and IV to functions on 2<sup>n</sup> points, also when that is far too
many to store: function and transform are both tensor trains (matrix product states and operators). The
transforms are contracted from radix-2 gate networks on *n* wires, without ancillas. At the default tolerance of
10<sup>−12</sup> their largest bond is 40 or 41 at every size tested, from *n* = 10 to *n* = 60.

## Install

```
pip install qdct
```

Python 3.11 or newer.

## Example

```python
import numpy as np
import qdct

W = qdct.dct_mpo(12, type=4)                                    # the DCT-IV on 2^12 points
f = qdct.from_function(lambda x: np.exp(-40 * (x - 0.3) ** 2), 12)
y = W @ f                                                       # apply, then compress
x = W.T @ y                                                     # the inverse is the transpose

print(W)                                                        # <DCT-IV on 2^12 points, max bond 40>
print(qdct.to_vector(y)[:3])                                    # the first three coefficients
```

## When to use it

For functions with small bonds, such as smooth ones, on more points than fit in memory. The cost grows with *n*, not
with 2<sup>n</sup>:

| *n* | 12 | 20 | 40 | 60 |
|---|---|---|---|---|
| build the DCT-II | 0.05 s | 0.3 s | 1.7 s | 4.2 s |
| apply it to a Gaussian | 0.01 s | 0.03 s | 0.04 s | 0.04 s |

(AMD Ryzen 5 9600X.) For a vector that fits in memory, `scipy.fft` is simpler and usually faster.

## Interface

| Name | Meaning |
|---|---|
| `dct_mpo(n, type=2, tol=1e-12)`, `dst_mpo(...)` | the transform, as in `scipy.fft` with `norm="ortho"` |
| `W @ f`, `W.apply(f, tol=1e-12, start=None)` | apply it to a tensor train, or to its *n* bits from `start` on |
| `W.T` | the transpose, which is the inverse |
| `W.bonds`, `W.cores`, `W.to_dense()` | bond dimensions, cores `(left, out, in, right)`, the matrix (small *n* only) |
| `from_function(g, n, tol=1e-12)` | tensor train of a smooth `g` at the points (*j* + 1/2)/2<sup>n</sup>; warns if `g` is not resolved |
| `from_vector(x, tol=1e-12)`, `to_vector(f)` | from and to an array of length 2<sup>n</sup> |
| `evaluate(f, indices)` | single entries, at any *n* |

A tensor train is a plain list of arrays `(left, 2, right)`, most significant bit first. `tol` is a relative error in
the Frobenius norm, for a transform an average over all inputs. Only these names are stable; `qdct.tt`,
`qdct.builders` and `qdct.circuits` are the implementation and can change in any release.

### Several variables

Put the bits of one variable after those of the other, and choose the variable with `start`:

```python
W = qdct.dct_mpo(20)
g = qdct.from_function(lambda x: np.exp(-40 * (x - 0.3) ** 2), 20)
h = qdct.from_function(lambda y: np.cos(3 * y), 20)
F = g + h                                                       # two lists joined: the product g(x) h(y)
Y = W.apply(W.apply(F, start=0), start=20)                      # the two-dimensional DCT-II
Y_ij = qdct.evaluate(Y, (3 << 20) + 5)                          # its entry (3, 5)
```

[examples/heat_2d.py](https://github.com/zazabap/qdct/blob/main/examples/heat_2d.py) solves the heat equation this way
on 2<sup>14</sup> × 2<sup>14</sup> points.

### Boundary conditions

On the N = 2<sup>n</sup> points (*j* + 1/2)/N, each transform diagonalizes the second difference (2 on the diagonal, −1 next
to it) for one pair of boundary conditions. The corner entry is 1 at a Neumann end and 3 at a Dirichlet end.

| Left | Right | Transform | Eigenvalues, *k* = 0, …, N − 1 |
|---|---|---|---|
| Neumann | Neumann | `dct_mpo(n, type=2)` | 4 sin²(π*k* / 2N) |
| Dirichlet | Dirichlet | `dst_mpo(n, type=2)` | 4 sin²(π(*k* + 1) / 2N) |
| Neumann | Dirichlet | `dct_mpo(n, type=4)` | 4 sin²(π(2*k* + 1) / 4N) |
| Dirichlet | Neumann | `dst_mpo(n, type=4)` | 4 sin²(π(2*k* + 1) / 4N) |

### The cores in other code

`W.cores[s]` holds the output bit of weight 2<sup>n−1−s</sup> and the input bit of weight 2<sup>s</sup>. To contract the cores
yourself, reverse the input first: `[c.transpose(2, 1, 0) for c in reversed(f)]`.

## Development

```
git clone https://github.com/zazabap/qdct.git
cd qdct
pip install -e ".[dev]"
pytest
```

See the [changelog](https://github.com/zazabap/qdct/blob/main/CHANGELOG.md). To cite `qdct`, use
[CITATION.cff](https://github.com/zazabap/qdct/blob/main/CITATION.cff); a paper is in preparation. License:
[MIT](https://github.com/zazabap/qdct/blob/main/LICENSE).
