# Changelog

## 0.1.0

The first version.

- The orthonormal DCT and DST of types II, III and IV on $2^n$ points as matrix product operators:
  `dct_mpo`, `dst_mpo`.
- Their action on tensor trains, `W @ f`, and on part of a longer one, `W.apply(f, start=s)`; `W.T` is
  the inverse.
- Tensor trains from functions and vectors: `from_function`, `from_vector`, `to_vector`.
- Single entries of a tensor train at any size: `evaluate`.
