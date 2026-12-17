"""The gate networks against the dense transforms."""
import numpy as np
import pytest

from qdct.circuits import flag_cell as fc
from qdct.circuits.dst_circuit import build_cell, build_cell_dst
from qdct.circuits.gate_network import apply_gates, embed, network
from qdct.circuits.reference import dct2, dct3, dct4, dst4

SIZES = range(2, 7)


@pytest.mark.parametrize("n", SIZES)
def test_type_iv_cell(n):
    np.testing.assert_allclose(build_cell(n), dct4(2**n), atol=1e-13)
    np.testing.assert_allclose(build_cell_dst(n), dst4(2**n), atol=1e-13)


@pytest.mark.parametrize("n, depth", [(4, 1), (4, 2), (6, 2), (8, 2), (4, 3), (8, 7)])
def test_gate_network(n, depth):
    """The product of the gates is C^IV, with one, two or all levels opened."""
    U, gates = np.eye(2**n), network(n, depth)
    for gate in gates:
        U = embed(gate, n) @ U
    np.testing.assert_allclose(U, dct4(2**n), atol=1e-13)
    np.testing.assert_allclose(apply_gates(gates, np.eye(2**n), n), U, atol=1e-13)


@pytest.mark.parametrize("n", SIZES)
def test_flag_cell(n):
    """One gate list gives C^II (flag 0) and C^IV (flag 1), in both realisations."""
    N, gates = 2**n, fc.gate_list(n)
    np.testing.assert_allclose(fc.build_n(gates, n, 0), dct2(N), atol=1e-13)
    np.testing.assert_allclose(fc.build_n(gates, n, 1), dct4(N), atol=1e-13)
    np.testing.assert_allclose(fc.build_n(fc.adjoint(gates), n, 0), dct3(N), atol=1e-13)
    rail0, rail1, leak = fc.build_rail(gates, n)
    np.testing.assert_allclose(rail0, dct2(N), atol=1e-13)
    np.testing.assert_allclose(rail1, dct4(N), atol=1e-13)
    assert leak < 1e-13


@pytest.mark.parametrize("n", SIZES)
def test_flag_cell_gate_counts(n):
    type_iv = 3 * n * (n + 1) // 2 - 1
    assert fc.counts(n)[1] == type_iv + 3 * (n - 1)
    assert fc.count_fixed(n, 1) == type_iv
    assert fc.count_fixed(n, 0) == type_iv + (n - 6)
