import numpy as np
from sklearn.linear_model import Ridge

from research import linalg as L


def _design(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.uniform(1, 30, n), np.arange(1, n + 1)])
    y = X @ [90.0, 0.05, -0.04] + rng.normal(0, 0.1, n)
    return X, y


def test_cholesky_and_qr_agree():
    X, y = _design()
    assert np.allclose(L.lstsq_cholesky(X, y), L.lstsq_qr(X, y), atol=1e-6)


def test_condition_number_squares():
    X, _ = _design()
    assert np.isclose(np.linalg.cond(X.T @ X), np.linalg.cond(X) ** 2, rtol=1e-6)


def test_ridge_svd_matches_sklearn():
    X, y = _design()
    b, s, shrink = L.ridge_svd(X, y, 10.0)
    ref = Ridge(alpha=10.0, fit_intercept=False, solver="svd").fit(X, y).coef_
    assert np.allclose(b, ref, atol=1e-8)
    assert np.all((shrink > 0) & (shrink < 1))


def test_gradient_descent_matches_sklearn_and_gradient_is_correct():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(150, 4))
    y = (X @ [1, -2, 0.5, 0] + rng.normal(0, 1, 150) > 0).astype(float)
    w = rng.normal(size=4)
    eps, g = 1e-6, L.logistic_grad(w, X, y, 0.1)
    num = [(L.logistic_loss(w + eps * e, X, y, 0.1) - L.logistic_loss(w - eps * e, X, y, 0.1)) / (2 * eps)
           for e in np.eye(4)]
    assert np.allclose(g, num, atol=1e-6)              # kısmi türevler sayısal türevle aynı
    assert L.compare_gd_sklearn(X, y, 0.1)["max_abs_diff"] < 1e-5


def test_pca_eigen_and_svd_paths_agree():
    rng = np.random.default_rng(4)
    r = L.pca_two_ways(rng.normal(size=(100, 5)) @ rng.normal(size=(5, 5)))
    assert r["max_eig_diff"] < 1e-9


def test_lda_axis_matches_sklearn_direction():
    rng = np.random.default_rng(6)
    X = np.vstack([rng.normal(0, 1, (80, 3)), rng.normal(1, 1, (80, 3))])
    y = np.repeat([0, 1], 80)
    assert L.lda_axis(X, y)["cos_with_sklearn"] > 0.9999
