"""The matrix product operators against the dense transforms, SciPy and each other."""
import numpy as np
import pytest
import scipy.fft as sfft

from qdct.circuits import reference
from qdct import network_mpo as nm
from qdct import qtt
from qdct.mpo import to_dense

SIX = [("dct4", nm.cell_recursion_mpo), ("dst4", nm.dst4_recursion_mpo),
       ("dct2", nm.dct2_recursion_mpo), ("dct3", nm.dct3_recursion_mpo),
       ("dst2", nm.dst2_recursion_mpo), ("dst3", nm.dst3_recursion_mpo)]


@pytest.mark.parametrize("name, build", SIX)
@pytest.mark.parametrize("n", [4, 6, 8])
def test_six_transforms(name, build, n):
    np.testing.assert_allclose(to_dense(build(n, 1e-14), "mirror"), getattr(reference, name)(2**n), atol=1e-13)


@pytest.mark.parametrize("mode", ["pap", "layers", "gate"])
def test_contraction_modes_agree(mode):
    info = {}
    M = nm.cell_recursion_mpo(8, 1e-12, log=info, mode=mode)
    assert info["final"] == [4, 16, 32, 36, 32, 16, 4]
    np.testing.assert_allclose(to_dense(M, "mirror"), reference.dct4(256), atol=1e-11)


def test_unknown_mode():
    with pytest.raises(ValueError, match="unknown mode"):
        nm.cell_recursion_mpo(4, mode="nope")


@pytest.mark.parametrize("n", [8, 16, 32])
def test_network_against_phase_mpo(n):
    """Two independent constructions of C^IV; n = 32 is far beyond any dense matrix."""
    net, sites = nm.network_base(n, 1e-14)
    phase, phase_sites = qtt.dct4_mpo(n, "cl", 1e-14)
    assert sites == phase_sites
    assert qtt.rel_diff(net, phase) < 1e-12
    assert max(qtt.bonds(net)) <= 44


def test_apply_to_function():
    """The steps behind `dct_mpo(n, type=4) @ f`, with the functions of qdct.qtt."""
    n = 12
    N = 2**n

    def g(x):
        return np.exp(-40 * (x - 0.3) ** 2)

    W, sites = nm.network_base(n)
    y = qtt.apply_mpo(qtt.as_operator(W, n), sites, qtt.reverse(qtt.func_qtt(g, n)))
    y, _ = qtt.compress(y, 1e-12)
    bits = np.array([[(k >> (n - 1 - p)) & 1 for p in range(n)] for k in range(N)])
    expected = sfft.dct(g((np.arange(N) + 0.5) / N), type=4, norm="ortho")
    assert np.linalg.norm(qtt.eval_mps(y, bits) - expected) < 1e-11 * np.linalg.norm(expected)
