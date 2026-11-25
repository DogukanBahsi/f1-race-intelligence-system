"""
Bölüm 2.5 — Matematiksel yöntemler: en küçük kareler (Cholesky ve QR), koşul sayısı,
Ridge'in SVD ile çözümü, lojistik regresyonun gradyan inişiyle sıfırdan çözümü, PCA ve LDA.
Matrisin tersi hiçbir yerde açıkça hesaplanmaz.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular


def lstsq_cholesky(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Normal denklemler: XᵀX = LLᵀ, Lz = Xᵀy, Lᵀβ = z."""
    L = cholesky(X.T @ X, lower=True)
    z = solve_triangular(L, X.T @ y, lower=True)
    return solve_triangular(L.T, z, lower=False)


def lstsq_qr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """X = QR, Rβ = Qᵀy."""
    Q, R = np.linalg.qr(X, mode="reduced")
    return solve_triangular(R, Q.T @ y, lower=False)


def compare_solvers(X: np.ndarray, y: np.ndarray) -> dict:
    bc, bq = lstsq_cholesky(X, y), lstsq_qr(X, y)
    kx = float(np.linalg.cond(X))
    kxx = float(np.linalg.cond(X.T @ X))
    return dict(kappa_X=kx, kappa_XtX=kxx, kappa_X_sq=kx ** 2,
                rel_err_identity=abs(kxx - kx ** 2) / kx ** 2,
                coef_diff=float(np.linalg.norm(bc - bq)),
                resid_chol=float(np.linalg.norm(y - X @ bc)),
                resid_qr=float(np.linalg.norm(y - X @ bq)),
                beta_chol=bc.tolist(), beta_qr=bq.tolist())


def ridge_svd(X: np.ndarray, y: np.ndarray, lam: float):
    """β = V · diag(s/(s²+λ)) · Uᵀy (Denklem 7). Büzülme oranları s²/(s²+λ) de döner."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    beta = Vt.T @ ((s / (s ** 2 + lam)) * (U.T @ y))
    return beta, s, s ** 2 / (s ** 2 + lam)


# ─────────────── lojistik regresyon: gradyan inişi (Denklem 8) ───────────────
def _sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # sayısal olarak kararlı σ(z)


def logistic_loss(w, X, y, lam):
    p = np.clip(_sigmoid(X @ w), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + lam / 2 * w @ w)


def logistic_grad(w, X, y, lam):
    """∇J = (1/n) Xᵀ(σ(Xw) − y) + λw."""
    return X.T @ (_sigmoid(X @ w) - y) / len(y) + lam * w


def logistic_gd(X, y, lam=0.1, lr=0.5, iters=20000, tol=1e-10):
    w = np.zeros(X.shape[1])
    hist = []
    for it in range(iters):
        g = logistic_grad(w, X, y, lam)
        w -= lr * g
        if it % 50 == 0:
            hist.append(logistic_loss(w, X, y, lam))
        if np.linalg.norm(g) < tol:
            break
    return w, hist, it + 1


def compare_gd_sklearn(X, y, lam=0.1) -> dict:
    from sklearn.linear_model import LogisticRegression
    w, hist, n_it = logistic_gd(X, y, lam)
    sk = LogisticRegression(C=1.0 / (len(y) * lam), fit_intercept=False, tol=1e-12,
                            max_iter=10000).fit(X, y)
    ws = sk.coef_.ravel()
    return dict(w_gd=w.tolist(), w_sklearn=ws.tolist(),
                max_abs_diff=float(np.max(np.abs(w - ws))),
                loss_gd=logistic_loss(w, X, y, lam), loss_sklearn=logistic_loss(ws, X, y, lam),
                iterations=n_it, loss_history=hist)


# ─────────────── PCA: özdeğer ve SVD ───────────────
def pca_two_ways(X: np.ndarray) -> dict:
    Xc = X - X.mean(0)
    n = len(Xc)
    lam, V = np.linalg.eigh(Xc.T @ Xc / (n - 1))
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam_svd = s ** 2 / (n - 1)
    cos = np.abs(np.sum(V * Vt.T, axis=0))  # işaret farkı dışında örtüşme
    return dict(eig=lam.tolist(), svd=lam_svd.tolist(),
                max_eig_diff=float(np.max(np.abs(lam - lam_svd))),
                component_abs_cos=cos.tolist(),
                explained=(lam / lam.sum()).tolist())


# ─────────────── LDA: S_W w = μ1 − μ0 ───────────────
def lda_axis(X: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
    Sw = (X[y == 0] - m0).T @ (X[y == 0] - m0) + (X[y == 1] - m1).T @ (X[y == 1] - m1)
    w = np.linalg.solve(Sw, m1 - m0)
    sk = LinearDiscriminantAnalysis(solver="lsqr").fit(X, y).coef_.ravel()
    cos = float(abs(w @ sk) / (np.linalg.norm(w) * np.linalg.norm(sk)))
    return dict(w=(w / np.linalg.norm(w)).tolist(), cos_with_sklearn=cos)
