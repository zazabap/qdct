"""The dense reference matrices of qdct.circuits.reference against SciPy."""
import numpy as np
import pytest
import scipy.fft as sfft

from qdct.circuits import reference

CASES = [("dct2", sfft.dct, 2), ("dct3", sfft.dct, 3), ("dct4", sfft.dct, 4),
         ("dst2", sfft.dst, 2), ("dst3", sfft.dst, 3), ("dst4", sfft.dst, 4)]


@pytest.mark.parametrize("name, fn, kind", CASES)
@pytest.mark.parametrize("N", [2, 8, 32])
def test_matches_scipy(name, fn, kind, N):
    expected = fn(np.eye(N), type=kind, norm="ortho", axis=0)
    np.testing.assert_allclose(getattr(reference, name)(N), expected, atol=1e-13)
