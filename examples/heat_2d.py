"""Heat flow on a square plate with insulated edges, on 2^14 x 2^14 points.

The DCT-II in each variable turns the heat equation u_t = u_xx + u_yy into one factor per frequency,
exp(-t pi^2 (k^2 + l^2)).  The grid has 268 million points; the script stores small tensor cores and
vectors of length 2^14, never the grid.  The result is compared with the exact solution.

    python examples/heat_2d.py
"""
import numpy as np

import qdct

SPOTS = [(1.0, 0.4, 0.6), (0.7, 0.6, 0.45), (-0.5, 0.5, 0.35)]         # height, x, y
WIDTH = 400.0                                                          # exp(-WIDTH r^2) at time 0


def times(f, g):
    """Product of two tensor trains entry by entry; its bonds are the products of the bonds."""
    return [np.einsum("asb,csd->acsbd", a, b).reshape(a.shape[0] * b.shape[0], 2, -1) for a, b in zip(f, g)]


def plus(f, g):
    """Sum of two tensor trains with at least two cores; its bonds are the sums of the bonds."""
    out = [np.concatenate([f[0], g[0]], axis=2)]
    for a, b in zip(f[1:-1], g[1:-1]):
        c = np.zeros((a.shape[0] + b.shape[0], 2, a.shape[2] + b.shape[2]))
        c[:a.shape[0], :, :a.shape[2]] = a
        c[a.shape[0]:, :, a.shape[2]:] = b
        out.append(c)
    return out + [np.concatenate([f[-1], g[-1]], axis=0)]


def entry(f, index):
    """One entry of a tensor train; the bits of the index run from the most significant one."""
    v = np.ones(1)
    for s, c in enumerate(f):
        v = v @ c[:, index >> (len(f) - 1 - s) & 1, :]
    return v[0]


def exact(x, y, t):
    """The spots spread as Gaussians; their mirror images keep the heat inside."""
    spread = 1 + 4 * WIDTH * t

    def line(x, c):
        return sum(np.exp(-WIDTH / spread * (x - image) ** 2) for image in (c, -c, 2 - c))

    return sum(h * line(x, cx) * line(y, cy) for h, cx, cy in SPOTS) / spread


def main(n=14, t=0.002):
    u = None
    for h, cx, cy in SPOTS:
        spot = (qdct.from_function(lambda x: h * np.exp(-WIDTH * (x - cx) ** 2), n)
                + qdct.from_function(lambda y: np.exp(-WIDTH * (y - cy) ** 2), n))
        u = spot if u is None else plus(u, spot)

    W = qdct.dct_mpo(n)
    decay = qdct.from_vector(np.exp(-t * (np.pi * np.arange(2**n)) ** 2))
    coefficients = W.apply(W.apply(u, start=0), start=n)
    coefficients = times(coefficients, decay + decay)                  # the list decay + decay is a product
    u = W.T.apply(W.T.apply(coefficients, start=0), start=n)

    points = np.random.default_rng(0).integers(0, 2**n, (200, 2)).tolist()
    error = max(abs(entry(u, (i << n) + j) - exact((i + 0.5) / 2**n, (j + 0.5) / 2**n, t)) for i, j in points)
    print(f"{4**n} points, {sum(c.size for c in u)} numbers in the result, largest error at 200 points {error:.1e}")
    return error


if __name__ == "__main__":
    main()
