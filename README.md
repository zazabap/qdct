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
from qdct.network_mpo import network_base
from qdct.qtt import apply_mpo, as_operator, bonds, compress, func_qtt, reverse

n = 12
f = func_qtt(lambda x: np.exp(-40 * (x - 0.3) ** 2), n)   # samples at (j + 1/2) / 2^n

W, sites = network_base(n)                                # DCT-IV, contracted from the gate network
W = as_operator(W, n)                                     # undo the unit-norm scaling
y, _ = compress(apply_mpo(W, sites, reverse(f)), 1e-12)   # the MPO reads the input bits in reverse

print(max(bonds(W)), max(bonds(y)))                       # 44 9
```

`y` is the transform as a tensor train over the bits of the output index, most significant bit
first. It agrees with `scipy.fft.dct(..., type=4, norm="ortho")` to about 3e-13
(`tests/test_mpo.py`).

## Modules

| Module | Content |
|---|---|
| `qdct.network_mpo` | the six transforms as MPOs, contracted from their gate networks |
| `qdct.qtt` | tensor-train toolkit: compression, products, functions as tensor trains, and an independent construction of the DCT-II and DCT-IV MPOs from the phase kernel |
| `qdct.contract_orders` | the gates of the DCT-IV network and its gate-by-gate contraction orders |
| `qdct.flag_cell` | one gate list for DCT-II and DCT-IV, selected by a flag bit |
| `qdct.dst_circuit` | the DCT-IV and DST-IV cell gate by gate |
| `qdct.core` | dense reference matrices of the DCT and DST, types I to IV |

Two MPO formats are in use. The builders in `qdct.network_mpo` return cores `(left, out, in, right)`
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
