import numpy as np

from src.code.recursion_fit import recursion_fit


def test_recovers_a_planted_recursion():
    """Codes built as c(word) + 0.6 code(head) + v(relation) + noise: the fit picks alpha = 0.6, explains most of the
    variance, and recovers the relation steps (up to the common offset the means absorb)."""
    rng = np.random.default_rng(0); n, d, W, R = 20000, 8, 50, 6
    c, v = rng.normal(size=(W, d)), rng.normal(size=(R, d))
    H = rng.normal(size=(n, d)) * 2; w = rng.integers(W, size=n); r = rng.integers(R, size=n)
    Y = c[w] + 0.6 * H + v[r] + 0.1 * rng.normal(size=(n, d))
    a, r2, comp = recursion_fit(Y, H, {"word": w, "relation": r}, np.arange(n) // 10, alphas=np.linspace(0, 1, 11))
    assert abs(a - 0.6) < 1e-9 and r2 > 0.95
    est = comp["relation"] - comp["relation"].mean(0); true = v - v.mean(0)
    assert np.corrcoef(est.ravel(), true.ravel())[0, 1] > 0.95
