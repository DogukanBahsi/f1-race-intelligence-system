"""Açıklanabilirlik (keşifsel): SHAP, Kendall W + permütasyon; PCA/LDA ek deneyi; K-Means."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg


class ShapCollector:
    """race_cv'ye kanca olarak verilir; M2 için LR ve RF SHAP değerlerini toplar."""

    def __init__(self, target_set="M2", classifiers=("lr", "rf")):
        self.target_set, self.classifiers, self.rows = target_set, classifiers, []

    def __call__(self, race, set, clf, model, Xtr, Xte, cols, te):  # noqa: A002
        if set != self.target_set or clf not in self.classifiers:
            return
        import shap
        pre = model[:-1]
        Ztr, Zte = pre.transform(np.vstack([Xtr, -Xtr])), pre.transform(Xte)
        est = model[-1]
        if clf == "lr":
            sv = shap.LinearExplainer(est, Ztr).shap_values(Zte)
        else:
            sv = shap.TreeExplainer(est).shap_values(Zte)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
        sv = np.asarray(sv)
        for j in range(len(Xte)):
            self.rows.append(dict(race=race, clf=clf, pair=te.iloc[j]["pair"],
                                  **{c: float(sv[j, k]) for k, c in enumerate(cols)}))

    def frame(self):
        return pd.DataFrame(self.rows)


def kendall_w(R: np.ndarray) -> float:
    m, n = R.shape
    s = ((R.sum(0) - R.sum(0).mean()) ** 2).sum()
    return float(12 * s / (m ** 2 * (n ** 3 - n)))


def shap_summary(shp: pd.DataFrame, cols: list[str], n_perm=cfg.N_PERM, seed=cfg.RANDOM_STATE) -> dict:
    out = {}
    rng = np.random.default_rng(seed)
    for clf, g in shp.groupby("clf"):
        pooled = g[cols].abs().mean().sort_values(ascending=False)
        per_race = g.groupby("race")[cols].apply(lambda d: d.abs().mean())
        per_race = per_race.loc[:, per_race.std() > 0] if per_race.shape[0] > 1 else per_race
        R = per_race.rank(axis=1, ascending=False).to_numpy()
        if R.shape[0] >= 2 and R.shape[1] >= 2:
            w = kendall_w(R)
            null = np.array([kendall_w(np.array([rng.permutation(r) for r in R])) for _ in range(n_perm)])
            p = float((1 + (null >= w).sum()) / (1 + n_perm))
        else:
            w, p = np.nan, np.nan
        out[clf] = dict(pooled=pooled.round(6).to_dict(), kendall_w=w, perm_p=p,
                        per_race_rank=per_race.rank(axis=1, ascending=False).astype(int).to_dict(orient="index"))
    return out


def pca_lda_experiment(ds, fast=False) -> dict:
    """M2 girdileri üzerinde PCA (k bileşen) ve LDA (1 eksen) + lojistik regresyon, yarış bazlı dış CV."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from .models import augment

    cols = cfg.MODEL_SETS["M2"]
    pairs = ds.pairs[~ds.pairs["excluded"]].reset_index(drop=True)
    res = {"pca3": [], "lda1": [], "full": []}
    for race in sorted(pairs["race"].unique()):
        tr, te = pairs[pairs["race"] != race], pairs[pairs["race"] == race]
        Xa, ya, _ = augment(tr[cols].to_numpy(float), tr["y"].to_numpy(int), tr["race"].to_numpy())
        Xte = te[cols].to_numpy(float)
        for name, red in (("pca3", PCA(n_components=3)), ("lda1", LinearDiscriminantAnalysis(n_components=1)),
                          ("full", "passthrough")):
            pipe = Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                             ("sc", StandardScaler(with_mean=False)), ("red", red),
                             ("clf", LogisticRegression(fit_intercept=False, max_iter=5000))])
            pipe.fit(Xa, ya)
            p = pipe.predict_proba(Xte)[:, 1]
            pn = pipe.predict_proba(-Xte)[:, 1]
            ps = 0.5 * (p + 1 - pn)
            res[name] += list((ps - te["y"].to_numpy()) ** 2)
    return {k: float(np.mean(v)) for k, v in res.items()}


def kmeans_profiles(drivers: pd.DataFrame, k_range=range(2, 7), seed=cfg.RANDOM_STATE) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    cols = ["F3", "F4", "F5", "F6", "F7", "F9", "F10"]
    d = drivers.dropna(subset=cols).copy()
    X = (d[cols] - d[cols].mean()) / d[cols].std().replace(0, 1)
    sil = {}
    for k in k_range:
        if k >= len(X):
            break
        lab = KMeans(k, n_init=10, random_state=seed).fit_predict(X)
        sil[k] = float(silhouette_score(X, lab))
    best = max(sil, key=sil.get)
    km = KMeans(best, n_init=10, random_state=seed).fit(X)
    d["cluster"] = km.labels_
    centers = pd.DataFrame(km.cluster_centers_, columns=cols).round(3)
    return dict(silhouette=sil, best_k=best, centers=centers.to_dict(orient="index"),
                assignments=d[["race", "Driver", "Team", "cluster"]].to_dict(orient="records"))
