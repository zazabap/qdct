"""The public interface: qdct.dct_mpo, dst_mpo, from_function, from_vector, to_vector, evaluate."""
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.fft as sfft
from threadpoolctl import threadpool_info, threadpool_limits

import qdct
from qdct.tt import ops

SIX = [(kind, type) for kind in ("dct", "dst") for type in (2, 3, 4)]


def make(kind, n, type, **kw):
    return getattr(qdct, f"{kind}_mpo")(n, type=type, **kw)


def scipy_transform(kind, x, type):
    return getattr(sfft, kind)(x, type=type, norm="ortho")


def gaussian(x):
    return np.exp(-40 * (x - 0.3) ** 2)


# ------------------------------------------------------------------ the transforms
@pytest.mark.parametrize("kind, type", SIX)
@pytest.mark.parametrize("n", [1, 2, 3, 5, 10])
def test_any_vector(kind, type, n):
    x = np.random.default_rng(n).standard_normal(2**n)
    W, f = make(kind, n, type), qdct.from_vector(x)
    size = np.linalg.norm(x)
    assert np.linalg.norm(qdct.to_vector(W @ f) - scipy_transform(kind, x, type)) < 1e-11 * size
    assert np.linalg.norm(qdct.to_vector(W.T @ (W @ f)) - x) < 1e-11 * size


@pytest.mark.parametrize("kind, type", SIX)
def test_transpose(kind, type):
    W = make(kind, 6, type)
    np.testing.assert_allclose(W.T.to_dense(), W.to_dense().T, atol=1e-13)
    assert W.T.type == {2: 3, 3: 2, 4: 4}[type]


def test_complex_vector():
    x = np.random.default_rng(0).standard_normal((2, 256))
    z = x[0] + 1j * x[1]
    expected = scipy_transform("dct", x[0], 2) + 1j * scipy_transform("dct", x[1], 2)
    np.testing.assert_allclose(qdct.to_vector(qdct.dct_mpo(8) @ qdct.from_vector(z)), expected, atol=1e-10)


@pytest.mark.parametrize("type", [2, 4])
@pytest.mark.parametrize("tol", [1e-4, 1e-8, 1e-12])
def test_tolerance(type, tol):
    """tol is a relative Frobenius error, and a looser one gives a smaller bond."""
    W = qdct.dct_mpo(9, type=type, tol=tol)
    exact = scipy_transform("dct", np.eye(512), type).T
    assert np.linalg.norm(W.to_dense() - exact) < 1.1 * tol * np.linalg.norm(exact)
    assert max(W.bonds) <= {1e-4: 20, 1e-8: 30, 1e-12: 42}[tol]


@pytest.mark.parametrize("n, limit", [(20, 1e-12), (32, 1e-12), (48, 1e-12)])
def test_constant_input_type_iv(n, limit):
    k = np.arange(2000)
    exact = (-1.0) ** k / (np.sqrt(2) * 2.0**n * np.sin(np.pi * (2 * k + 1) / (4 * 2.0**n)))
    y = qdct.dct_mpo(n, type=4) @ ([np.full((1, 2, 1), 0.5**0.5)] * n)
    assert np.linalg.norm(qdct.evaluate(y, k) - exact) < limit


@pytest.mark.parametrize("n", [1, 2, 20, 48])
def test_constant_row(n):
    """The row of types II and III with the extra factor 1/sqrt2 has norm 1 in an operator of norm 2^(n/2).
    It has to be accurate by itself: the constant vector and the first unit vector map to each other, and
    for the sine transforms the alternating and the last one."""
    def product(a, b):
        return [np.array([a, b]).reshape(1, 2, 1) / np.hypot(a, b)] * n

    constant, first, last = product(1, 1), product(1, 0), product(0, 1)
    alternating = product(1, 1)[1:] + [np.array([1.0, -1.0]).reshape(1, 2, 1) / np.sqrt(2)]
    for kind, x, y in (("dct", constant, first), ("dst", alternating, last)):
        W = make(kind, n, 2)
        assert ops.rel_diff(W @ x, y) < 5e-12
        assert ops.rel_diff(W.T @ y, x) < 5e-12


@pytest.mark.parametrize("kind, type", SIX)
def test_inverse_at_large_n(kind, type):
    W, f = make(kind, 32, type), qdct.from_function(gaussian, 32)
    assert ops.rel_diff(W.T @ (W @ f), f) < 1e-11


@pytest.mark.parametrize("n", [2, 5, 16])
def test_bonds_of_type_ii(n):
    """One more than the kernel where that fits, and never more than the sites on either side allow."""
    bonds = qdct.dct_mpo(n).bonds
    assert all(b <= min(4 ** (s + 1), 4 ** (n - 1 - s), 41) for s, b in enumerate(bonds))


@pytest.mark.parametrize("kind, type", SIX)
def test_building_uses_one_blas_thread_and_restores_the_setting(kind, type, monkeypatch):
    def threads():
        return [lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"]

    if not threads():
        pytest.skip("threadpoolctl cannot limit the BLAS of this system")
    seen, compress = [], ops.compress
    monkeypatch.setattr(ops, "compress", lambda *a: seen.extend(threads()) or compress(*a))
    with threadpool_limits(2, user_api="blas"):
        before = threads()
        make(kind, 4, type)
        assert threads() == before
    assert seen and set(seen) == {1}


@pytest.mark.parametrize("kind, type, left, right, shift", [("dct", 2, 1, 1, 0), ("dst", 2, 3, 3, 1),
                                                            ("dct", 4, 1, 3, 0.5), ("dst", 4, 3, 1, 0.5)])
def test_boundary_conditions(kind, type, left, right, shift):
    """The table in the README: corner 1 is a Neumann end, corner 3 a Dirichlet end."""
    N = 64
    A = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    A[0, 0], A[-1, -1] = left, right
    W = make(kind, 6, type).to_dense()
    eigenvalues = 4 * np.sin(np.pi * (np.arange(N) + shift) / (2 * N)) ** 2
    np.testing.assert_allclose(W @ A @ W.T, np.diag(eigenvalues), atol=1e-12)


def test_cores_in_other_code():
    """The order of the bits in W.cores, as the README gives it."""
    W, f = qdct.dct_mpo(20), qdct.from_function(gaussian, 20)
    reversed_f = [c.transpose(2, 1, 0) for c in reversed(f)]
    y = [np.einsum("aoib,cid->acobd", w, c).reshape(w.shape[0] * c.shape[0], 2, -1) for w, c in zip(W.cores, reversed_f)]
    assert ops.rel_diff(y, W @ f) < 1e-11


# ------------------------------------------------------------------ part of a longer chain
@pytest.mark.parametrize("kind, type", SIX)
@pytest.mark.parametrize("before, n, after", [(0, 3, 4), (2, 4, 3), (4, 3, 0), (3, 1, 3), (1, 1, 0)])
def test_part_of_a_chain(kind, type, before, n, after):
    x = np.random.default_rng(n).standard_normal((2**before, 2**n, 2**after))
    y = make(kind, n, type).apply(qdct.from_vector(x.reshape(-1)), start=before)
    exact = getattr(sfft, kind)(x, type=type, norm="ortho", axis=1)
    assert np.linalg.norm(qdct.to_vector(y) - exact.reshape(-1)) < 1e-11 * np.linalg.norm(x)


def test_part_of_a_complex_chain():
    x = np.random.default_rng(0).standard_normal((2, 4, 16, 8))
    z = x[0] + 1j * x[1]
    y = qdct.dct_mpo(4).apply(qdct.from_vector(z.reshape(-1)), start=2)
    exact = sfft.dct(x[0], norm="ortho", axis=1) + 1j * sfft.dct(x[1], norm="ortho", axis=1)
    np.testing.assert_allclose(qdct.to_vector(y), exact.reshape(-1), atol=1e-11)


@pytest.mark.parametrize("tol", [1e-3, 1e-6, 1e-9])
def test_part_of_a_chain_keeps_the_tolerance(tol):
    x, y = np.meshgrid(*[(np.arange(256) + 0.5) / 256] * 2, indexing="ij")
    f = np.exp(-30 * (x - y) ** 2 - 5 * x)
    got = qdct.dct_mpo(8).apply(qdct.from_vector(f.reshape(-1), 1e-14), tol, start=0)
    exact = sfft.dct(f, norm="ortho", axis=0).reshape(-1)
    assert np.linalg.norm(qdct.to_vector(got) - exact) < 1.1 * tol * np.linalg.norm(exact)
    tighter = qdct.dct_mpo(8).apply(qdct.from_vector(f.reshape(-1), 1e-14), tol / 1e3, start=0)
    assert max(ops.bonds(got)) < max(ops.bonds(tighter))


def test_two_variables_at_large_n():
    """A product of two functions stays one, and each variable can be transformed on its own."""
    f, g = (qdct.from_function(lambda x, c=c: np.exp(-40 * (x - c) ** 2), 24) for c in (0.3, 0.6))
    W, V = qdct.dct_mpo(24), qdct.dst_mpo(24, type=4)
    y = V.apply(W.apply(f + g, start=0), start=24)
    assert ops.rel_diff(y, (W @ f) + (V @ g)) < 1e-11
    assert y[24].shape[0] == 1


def test_repr_and_defaults():
    W = qdct.dct_mpo(4)
    assert (W.kind, W.type, W.n, len(W.cores), len(W.bonds)) == ("dct", 2, 4, 4, 3)
    assert repr(W).startswith("<DCT-II on 2^4 points, max bond ")
    assert repr(qdct.dst_mpo(1, type=3)) == "<DST-III on 2^1 points, max bond 1>"


# ------------------------------------------------------------------ tensor trains
@pytest.mark.parametrize("n", [1, 4, 10, 11, 14])
def test_from_function(n):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = qdct.from_function(gaussian, n)
    np.testing.assert_allclose(qdct.to_vector(f), gaussian((np.arange(2**n) + 0.5) / 2**n), atol=1e-11)


def test_from_function_constant():
    np.testing.assert_allclose(qdct.to_vector(qdct.from_function(lambda x: 1, 12)), np.ones(4096), atol=1e-11)


@pytest.mark.parametrize("g", [lambda x: np.exp(-1e6 * (x - 0.3) ** 2), lambda x: np.cos(2000 * x),
                               lambda x: (x > 0.3) * 1.0], ids=["narrow", "oscillating", "step"])
def test_from_function_warns_if_not_resolved(g):
    with pytest.warns(UserWarning, match="not resolved"):
        qdct.from_function(g, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        qdct.from_function(g, 10)               # every point is sampled


@pytest.mark.parametrize("n", [20, 40, 60])
def test_from_function_sees_a_peak_near_zero(n):
    """A heat kernel in the frequency k: at large n it is zero at every point of the interpolation."""
    with pytest.warns(UserWarning, match="not resolved"):
        qdct.from_function(lambda x: np.exp(-0.002 * (np.pi * (x * 2.0**n - 0.5)) ** 2), n)


@pytest.mark.parametrize("tol", [1e-2, 1e-6, 1e-12])
@pytest.mark.parametrize("g", [gaussian, np.exp, lambda x: x, lambda x: 1 - x**8, lambda x: np.cos(20 * x)])
def test_from_function_does_not_warn_if_resolved(g, tol):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        qdct.from_function(g, 50, tol)


@pytest.mark.parametrize("first, second", [(0, 0), (0, 1j), (1j, 0)], ids=["real", "complex later", "complex first"])
def test_evaluate(first, second):
    """Against the whole vector, also if only some of the cores are complex."""
    rng = np.random.default_rng(0)
    f = [rng.standard_normal(shape) for shape in ((1, 2, 3), (3, 2, 4), (4, 2, 3), (3, 2, 1))]
    f[0], f[2] = f[0] * (1 + first), f[2] * (1 + second)
    x = qdct.to_vector(f)
    np.testing.assert_allclose(qdct.evaluate(f, range(16)), x, atol=1e-13)
    np.testing.assert_allclose(qdct.evaluate(f, np.arange(16).reshape(2, 8)), x.reshape(2, 8), atol=1e-13)
    assert np.ndim(qdct.evaluate(f, 5)) == 0 and abs(qdct.evaluate(f, np.int64(5)) - x[5]) < 1e-13
    assert qdct.evaluate(f, []).shape == (0,)


def test_evaluate_beyond_64_bits():
    f = [np.array([1.0, 2.0]).reshape(1, 2, 1)] * 80                # the entry at i is 2^(number of ones in i)
    assert qdct.evaluate(f, (1 << 79) + 5) == 8
    np.testing.assert_array_equal(qdct.evaluate(f, [0, 1 << 70, 2**80 - 1]), [1, 2, 2.0**80])


def test_evaluate_two_variables():
    f, g = qdct.from_function(gaussian, 40), qdct.from_function(np.cos, 40)
    i, j = 123_456_789_012, 987_654_321_098
    exact = gaussian((i + 0.5) / 2**40) * np.cos((j + 0.5) / 2**40)
    assert abs(qdct.evaluate(f + g, (i << 40) + j) - exact) < 1e-12


def test_from_vector_compresses():
    x = np.sin(np.arange(1024) / 100)
    f = qdct.from_vector(x)
    assert max(ops.bonds(f)) == 2
    np.testing.assert_allclose(qdct.to_vector(f), x, atol=1e-12)
    assert max(ops.bonds(qdct.from_vector(np.zeros(1024)))) == 1


# ------------------------------------------------------------------ wrong input
@pytest.mark.parametrize("call, error, message", [
    (lambda: qdct.dct_mpo(8, type=1), ValueError, "type must be 2, 3 or 4"),
    (lambda: qdct.dst_mpo(0), ValueError, "n must be at least 1"),
    (lambda: qdct.dct_mpo(2.5), TypeError, "integer"),
    (lambda: qdct.dct_mpo(4, tol=-1), ValueError, "tol must be in"),
    (lambda: qdct.dct_mpo(5) @ qdct.from_function(np.cos, 4), ValueError, "acts on 5 bits, the tensor train has 4"),
    (lambda: qdct.dct_mpo(3).apply(qdct.from_function(np.cos, 5), start=3), ValueError, "not all in a tensor train of 5"),
    (lambda: qdct.dct_mpo(3).apply(qdct.from_function(np.cos, 5), start=-1), ValueError, "not all in a tensor train of 5"),
    (lambda: qdct.dct_mpo(2) @ np.ones(4), TypeError, "from_vector converts"),
    (lambda: qdct.dct_mpo(2) @ [np.ones((1, 2, 3)), np.ones((2, 2, 1))], ValueError, "core 1 of the tensor train"),
    (lambda: qdct.from_vector(np.ones(100)), ValueError, "power of two"),
    (lambda: qdct.from_vector(np.ones((4, 4))), ValueError, "power of two"),
    (lambda: qdct.from_vector([1, np.nan]), ValueError, "not finite"),
    (lambda: qdct.from_function(lambda x: np.where(x < 0.5, np.inf, x), 12), ValueError, "not finite"),
    (lambda: qdct.to_vector([]), ValueError, "at least one core"),
    (lambda: qdct.evaluate(qdct.from_function(np.cos, 4), 16), IndexError, r"index 16 is outside .* 2\^4 entries"),
    (lambda: qdct.evaluate(qdct.from_function(np.cos, 4), [3, -1]), IndexError, "index -1 is outside"),
    (lambda: qdct.evaluate(qdct.from_function(np.cos, 4), 1.5), TypeError, "integer"),
    (lambda: qdct.evaluate(np.ones(16), 3), TypeError, "from_vector converts"),
])
def test_errors(call, error, message):
    with pytest.raises(error, match=message):
        call()


def test_readme_example(capsys):
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    names = {}
    first, second = re.findall(r"```python\n(.*?)```", text, re.S)
    exec(first, names)
    assert "<DCT-IV on 2^12 points, max bond 40>" in capsys.readouterr().out
    points = (np.arange(4096) + 0.5) / 4096
    np.testing.assert_allclose(qdct.to_vector(names["y"]), scipy_transform("dct", gaussian(points), 4), atol=1e-10)
    np.testing.assert_allclose(qdct.to_vector(names["x"]), gaussian(points), atol=1e-10)
    exec(second, names)
    W, Y = names["W"], names["Y"]
    assert ops.rel_diff(Y, (W @ names["g"]) + (W @ names["h"])) < 1e-11
    exact = qdct.evaluate(W @ names["g"], 3) * qdct.evaluate(W @ names["h"], 5)
    assert abs(names["Y_ij"] - exact) < 1e-11 * ops.norm(Y)
