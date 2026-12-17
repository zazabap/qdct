"""The matrix product operators against the dense transforms, SciPy and each other."""
from functools import partial

import numpy as np
import pytest
import scipy.fft as sfft

from qdct.builders import network as nm, phase as phase_mpos
from qdct.circuits import reference
from qdct.circuits.contract_orders import gate_by_gate_mpo
from qdct.tt import interpolate as tt_interpolate, ops as tt_ops, sites as tt_sites
from qdct.tt.mpo import to_dense

SIX = [("dct4", nm.cell_recursion_mpo), ("dst4", nm.dst4_recursion_mpo),
       ("dct2", nm.dct2_recursion_mpo), ("dct3", nm.dct3_recursion_mpo),
       ("dst2", nm.dst2_recursion_mpo), ("dst3", nm.dst3_recursion_mpo)]


@pytest.mark.parametrize("name, build", SIX)
@pytest.mark.parametrize("n", [4, 6, 8])
def test_six_transforms(name, build, n):
    np.testing.assert_allclose(to_dense(build(n, 1e-14), "mirror"), getattr(reference, name)(2**n), atol=1e-13)


@pytest.mark.parametrize("build", [partial(nm.cell_recursion_mpo, mode="pap"), partial(nm.cell_recursion_mpo, mode="layers"),
                                   gate_by_gate_mpo], ids=["pap", "layers", "gate by gate"])
def test_contractions_agree(build):
    info = {}
    M = build(8, 1e-12, log=info)
    assert info["final"] == [4, 16, 32, 36, 32, 16, 4]
    np.testing.assert_allclose(to_dense(M, "mirror"), reference.dct4(256), atol=1e-11)


def test_unknown_mode():
    with pytest.raises(ValueError, match="unknown mode"):
        nm.cell_recursion_mpo(4, mode="nope")


@pytest.mark.parametrize("n", [8, 16, 32])
def test_network_against_phase_mpo(n):
    """Two independent constructions of C^IV; n = 32 is far beyond any dense matrix."""
    net, sites = nm.network_base(n, 1e-14)
    phase, phase_sites = phase_mpos.dct4_mpo(n, "cl", 1e-14)
    assert sites == phase_sites
    assert tt_ops.rel_diff(net, phase) < 1e-12
    assert max(tt_ops.bonds(net)) <= 44


def test_apply_to_function():
    """The steps behind `dct_mpo(n, type=4) @ f`, with the functions of qdct.tt."""
    n = 12
    N = 2**n

    def g(x):
        return np.exp(-40 * (x - 0.3) ** 2)

    W, sites = nm.network_base(n)
    y = tt_sites.apply_mpo(tt_sites.as_operator(W, n), sites, tt_ops.reverse(tt_interpolate.func_qtt(g, n)))
    y, _ = tt_ops.compress(y, 1e-12)
    bits = np.array([[(k >> (n - 1 - p)) & 1 for p in range(n)] for k in range(N)])
    expected = sfft.dct(g((np.arange(N) + 0.5) / N), type=4, norm="ortho")
    assert np.linalg.norm(tt_ops.eval_mps(y, bits) - expected) < 1e-11 * np.linalg.norm(expected)


# ------------------------------------------------------------------ the two MPO formats
def test_the_formats_convert_into_each_other():
    M = nm.dct2_recursion_mpo(6, 1e-13)
    W, sites = tt_sites.to_sites(M)
    assert sites == tt_sites.layout(6, "cl")
    assert abs(tt_ops.norm(W) - 1) < 1e-13
    for a, b in zip(M, tt_sites.from_sites(W, sites)):
        np.testing.assert_allclose(a, b, rtol=1e-15)


@pytest.mark.parametrize("build, exact", [(phase_mpos.dct2_mpo, reference.dct2), (phase_mpos.dct4_mpo, reference.dct4)])
def test_phase_mpo_with_four_index_cores(build, exact):
    W, sites = build(6, "cl", 1e-14)
    np.testing.assert_allclose(to_dense(tt_sites.from_sites(W, sites), "mirror"), exact(64), atol=1e-12)


def test_the_shifted_layout_has_no_four_index_form():
    with pytest.raises(ValueError, match="layout 'cl'"):
        tt_sites.from_sites(*phase_mpos.dct4_mpo(4, "shift"))
