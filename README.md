# qdct

Quantum discrete cosine and sine transforms as matrix product operators (MPOs).

The package gives the DCT and DST of types II, III and IV on 2<sup>n</sup> points as MPOs of small bond dimension
and applies them to tensor trains (also called matrix product states, or quantized tensor trains). It
contracts the MPOs from radix-2 gate networks on *n* wires, without ancillas and without ever forming a
2<sup>n</sup> × 2<sup>n</sup> matrix. At the default tolerance of 10<sup>−12</sup> the largest bond is 40 for type IV and 41 for
types II and III, at every size tested from *n* = 10 to *n* = 60.

## When to use it

For functions on more points than you can store that still have a tensor train of small bond, as smooth
functions do. The cost grows with the bonds and with *n*, not with the number of points 2<sup>n</sup>:

| *n* | 12 | 20 | 40 | 60 |
|---|---|---|---|---|
| build the DCT-II | 0.05 s | 0.3 s | 1.7 s | 4.2 s |
| apply it to a Gaussian | 0.01 s | 0.03 s | 0.04 s | 0.05 s |

(AMD Ryzen 5 9600X.) While the vector fits in memory, `scipy.fft` is the simpler choice, and at 2<sup>20</sup> points
it is faster too. Data without such structure, noise for example, has large bonds and gains nothing.

## Install

```
pip install qdct
```

It needs Python 3.11 or newer; NumPy, SciPy and threadpoolctl are installed with it.

## Example

The DCT-IV of a smooth function on 2<sup>12</sup> points, with both function and transform as tensor trains:

```python
import numpy as np
import qdct

W = qdct.dct_mpo(12, type=4)                                    # the transform on 2^12 points
f = qdct.from_function(lambda x: np.exp(-40 * (x - 0.3) ** 2), 12)
y = W @ f                                                       # apply, then compress
x = W.T @ y                                                     # the inverse is the transpose

print(W)                                                        # <DCT-IV on 2^12 points, max bond 40>
print(qdct.to_vector(y)[:3])                                    # the first three coefficients
```

## Interface

| Name | Meaning |
|---|---|
| `dct_mpo(n, type=2, tol=1e-12)`, `dst_mpo(...)` | the orthonormal transform of type 2, 3 or 4 on 2<sup>n</sup> points |
| `W @ f`, `W.apply(f, tol=1e-12)` | the transform of a tensor train, compressed to `tol` |
| `W.apply(f, start=s)` | the transform of the *n* bits from position `s` on, in a longer tensor train |
| `W.T` | the transpose, which is also the inverse |
| `W.bonds`, `W.cores`, `W.to_dense()` | bond dimensions, cores `(left, out, in, right)`, the matrix (small *n* only) |
| `from_function(g, n, tol=1e-12)` | tensor train of a smooth `g` at the points (*j* + 1/2)/2<sup>n</sup>; warns if `g` is not resolved |
| `evaluate(f, indices)` | the entries of `f` at an integer or an array of integers, at any *n* |
| `from_vector(x, tol=1e-12)`, `to_vector(f)` | conversion from and to an array of length 2<sup>n</sup> |

The transforms are those of `scipy.fft.dct` and `scipy.fft.dst` with `norm="ortho"`. A tensor train is a
plain list of arrays `(left, 2, right)`, most significant bit first.

### Several variables

A function of several variables is one tensor train, with the bits of one variable after those of the
other. `start` selects the variable to transform, here for a product of two functions on
2<sup>20</sup> × 2<sup>20</sup> points:

```python
W = qdct.dct_mpo(20)
g = qdct.from_function(lambda x: np.exp(-40 * (x - 0.3) ** 2), 20)
h = qdct.from_function(lambda y: np.cos(3 * y), 20)
F = g + h                                                       # two lists joined: the product g(x) h(y)
Y = W.apply(W.apply(F, start=0), start=20)                      # the two-dimensional DCT-II
```

[examples/heat_2d.py](https://github.com/zazabap/qdct/blob/main/examples/heat_2d.py) solves the heat equation this way on 2<sup>14</sup> × 2<sup>14</sup> points.

The entry (*i*, *j*) of such a tensor train is `qdct.evaluate(Y, (i << 20) + j)`. Use Python integers for
indices of 64 bits or more: those of NumPy overflow without an error.

### Boundary conditions

Each transform diagonalizes the second difference with one pair of boundary conditions. On the points
(*j* + 1/2)/N with N = 2<sup>n</sup>, the matrix of −u″ times 1/N² has −1 next to the diagonal and 2 on it, except in
the two corners: 1 at a Neumann end (u′ = 0) and 3 at a Dirichlet end (u = 0). With *k* = 0, …, N − 1:

| Left | Right | Transform | Eigenvalues |
|---|---|---|---|
| Neumann | Neumann | `dct_mpo(n, type=2)` | 4 sin²(π*k* / 2N) |
| Dirichlet | Dirichlet | `dst_mpo(n, type=2)` | 4 sin²(π(*k* + 1) / 2N) |
| Neumann | Dirichlet | `dct_mpo(n, type=4)` | 4 sin²(π(2*k* + 1) / 4N) |
| Dirichlet | Neumann | `dst_mpo(n, type=4)` | 4 sin²(π(2*k* + 1) / 4N) |

### The cores in other code

Core `s` of `W.cores` holds the output bit of weight 2<sup>n−1−s</sup> and the input bit of weight 2<sup>s</sup>: the output
runs from its most significant bit, the input from its least significant one. `W @ f` takes care of this.
To contract the cores yourself, reverse the input tensor train first:

```python
W = qdct.dct_mpo(20)
f = qdct.from_function(lambda x: np.exp(-40 * (x - 0.3) ** 2), 20)
r = [c.transpose(2, 1, 0) for c in reversed(f)]                 # least significant bit first
y = [np.einsum("aoib,cid->acobd", w, c).reshape(w.shape[0] * c.shape[0], 2, -1)
     for w, c in zip(W.cores, r)]                               # W @ f before the compression
```

### Accuracy

`tol` is a relative error in the Frobenius norm. For a transform this is an average over the inputs, not
a bound for each one: for a single input of norm 1 the error can in principle reach 2<sup>n/2</sup> `tol`.
For constant and other smooth inputs it stays of the order of 10<sup>−12</sup> at the default tolerance, for all
six transforms and up to the largest size tested, *n* = 60.

## Modules

Only the interface above, the names that `import qdct` provides, is stable. The modules below are its
implementation and the code behind the paper; they can change or move in any release.

| Module | Content |
|---|---|
| `qdct.transforms` | the public front: `TransformMPO`, `dct_mpo`, `dst_mpo` |
| `qdct.builders.network` | the six transforms as MPOs, contracted from their gate networks |
| `qdct.builders.phase` | an independent construction of the DCT-II and DCT-IV MPOs from the phase kernel |
| `qdct.tt.ops` | tensor trains: compression, sums, products |
| `qdct.tt.interpolate` | functions and vectors as tensor trains |
| `qdct.tt.mpo` | MPOs with four-index cores: compression, dense conversion, action on tensor trains |
| `qdct.tt.sites` | MPOs with three-index cores and a list of sites, and the conversion between the two formats |
| `qdct.circuits.reference` | dense reference matrices of the DCT and DST, types I to IV, and of the DFT |
| `qdct.circuits.gates` | the elementary gates |
| `qdct.circuits.gate_network` | the DCT-IV network as a list of gates |
| `qdct.circuits.contract_orders` | its contraction gate by gate, in several orders |
| `qdct.circuits.flag_cell` | one gate list for DCT-II and DCT-IV, selected by a flag bit |
| `qdct.circuits.dst_circuit` | the DCT-IV and DST-IV cell gate by gate |

`tt` depends on nothing else in the package, `circuits` on `tt`, `builders` on both, and `transforms` on
`builders` and `tt`. `qdct.core`, `qdct.dst_circuit` and `qdct.flag_cell` are former names, kept for the scripts
of the paper.

There are two MPO formats. `qdct.tt.mpo` and the network builder use cores `(left, out, in, right)` of the
operator itself. `qdct.tt.sites` and the phase builder use cores `(left, 2*out + in, right)` of the
operator scaled to unit Frobenius norm, with a list of sites; the shifted pairing of the paper, on *n* + 1
sites, exists only in this one. `to_sites` and `from_sites` in `qdct.tt.sites` convert between the two.

## Tests

```
git clone https://github.com/zazabap/qdct.git
cd qdct
pip install -e ".[dev]"
pytest
```

Changes are listed in [CHANGELOG.md](https://github.com/zazabap/qdct/blob/main/CHANGELOG.md).

## Citation

Until the paper is out, please cite the software, with the metadata in [CITATION.cff](https://github.com/zazabap/qdct/blob/main/CITATION.cff).

## License

MIT, see [LICENSE](https://github.com/zazabap/qdct/blob/main/LICENSE).
