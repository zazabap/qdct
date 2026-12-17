# qdct

Quantum discrete cosine and sine transforms as matrix product operators (MPOs).

The package builds the $2^n$-point DCT and DST of types II, III and IV as radix-2 gate networks on
$n$ wires and contracts them, without ancillas, into MPOs of small bond dimension: for the DCT-IV at
tolerance $10^{-14}$ it is 44 at every size run from $n = 10$ to $n = 64$.
The construction never forms a $2^n \times 2^n$ matrix. Everything runs on NumPy and SciPy.

## Install

From a checkout of this repository:

```
pip install -e .
```

## Example

The DCT-IV of a smooth function on $2^{12}$ points, with both function and transform as tensor trains:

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
| `dct_mpo(n, type=2, tol=1e-12)`, `dst_mpo(...)` | the orthonormal transform of type 2, 3 or 4 on $2^n$ points |
| `W @ f`, `W.apply(f, tol=1e-12)` | the transform of a tensor train, compressed to `tol` |
| `W.apply(f, start=s)` | the transform of the $n$ bits from position `s` on, in a longer tensor train |
| `W.T` | the transpose, which is also the inverse |
| `W.bonds`, `W.cores`, `W.to_dense()` | bond dimensions, cores `(left, out, in, right)`, the matrix (small $n$ only) |
| `from_function(g, n, tol=1e-12)` | tensor train of a smooth `g` at the points $(j+\tfrac12)/2^n$; warns if `g` is not resolved |
| `from_vector(x, tol=1e-12)`, `to_vector(f)` | conversion from and to an array of length $2^n$ |

The transforms are those of `scipy.fft.dct` and `scipy.fft.dst` with `norm="ortho"`. A tensor train is a
plain list of arrays `(left, 2, right)`, most significant bit first.

### Several variables

A function of several variables is one tensor train, with the bits of one variable after those of the
other. `start` selects the variable to transform, here for a product of two functions on
$2^{20} \times 2^{20}$ points:

```python
W = qdct.dct_mpo(20)
g = qdct.from_function(lambda x: np.exp(-40 * (x - 0.3) ** 2), 20)
h = qdct.from_function(lambda y: np.cos(3 * y), 20)
F = g + h                                                       # two lists joined: the product g(x) h(y)
Y = W.apply(W.apply(F, start=0), start=20)                      # the two-dimensional DCT-II
```

[examples/heat_2d.py](examples/heat_2d.py) solves the heat equation this way on $2^{14} \times 2^{14}$ points.

### Accuracy

`tol` is a relative error in the Frobenius norm. For a transform this is an average over the inputs, not
a bound for each one: for a single input of norm 1 the error can in principle reach $\sqrt{2^n}$ `tol`.
For constant and other smooth inputs it stays of the order of $10^{-12}$ at the default tolerance, for all
six transforms and up to the largest size tested, $n = 60$.

## Modules

Only the interface above, the names that `import qdct` provides, is stable. The modules below are its
implementation and the code behind the paper; they can change or move in any release.

| Module | Content |
|---|---|
| `qdct.network_mpo` | the six transforms as MPOs, contracted from their gate networks |
| `qdct.qtt` | tensor-train toolkit: compression, products, functions as tensor trains, and an independent construction of the DCT-II and DCT-IV MPOs from the phase kernel |
| `qdct.mpo` | operations on MPO cores: compression, dense conversion, absorbing gates |
| `qdct.gates` | the elementary gates |
| `qdct.contract_orders` | gate-by-gate contraction orders of the DCT-IV network |
| `qdct.flag_cell` | one gate list for DCT-II and DCT-IV, selected by a flag bit |
| `qdct.dst_circuit` | the DCT-IV and DST-IV cell gate by gate |
| `qdct.core` | dense reference matrices of the DCT and DST, types I to IV |

These modules use two MPO formats. The builders in `qdct.network_mpo` return cores `(left, out, in, right)`
of the operator itself; `qdct.qtt` works with cores `(left, 2*out + in, right)` of the operator scaled
to unit Frobenius norm, together with the list of its sites. `network_mpo.to_qtt` converts the first
into the second.

## Tests

```
pip install -e ".[dev]"
pytest
```

## License

MIT, see [LICENSE](LICENSE).
