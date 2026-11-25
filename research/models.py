"""
Bölüm 2.6 — Sınıflandırma modelleri ve doğrulama.
Dış döngü: yarış bazlı (her katta bir yarışın bütün çiftleri test). İç döngü: eğitim yarışları
içinde yarış bazlı gruplanmış ızgara araması, seçim ölçütü ortalama Brier skoru.
Eğitimde her çift iki yönüyle de kullanılır; testte simetrikleştirilmiş olasılık raporlanır.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config as cfg
from .data import add_f11, tempo_table
from .degradation import estimate_phi

warnings.filterwarnings("ignore")

CLASSIFIERS = ["lr", "dt", "knn", "rf"]
CLF_LABELS = {"lr": "Lojistik regresyon", "dt": "Karar ağacı", "knn": "k-en yakın komşu",
              "rf": "Random Forest"}


def _pipe(clf) -> Pipeline:
    # Merkezleme yok: Δx → −Δx simetrisi korunur (Bölüm 2.5).
    return Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("sc", StandardScaler(with_mean=False)), ("clf", clf)])


def _grid(name: str, n_train: int, fast: bool):
    if name == "lr":
        cs = [1.0 / (lam * n_train) for lam in cfg.LR_LAMBDAS]
        return LogisticRegression(fit_intercept=False, max_iter=5000), {"clf__C": cs}
    if name == "dt":
        return DecisionTreeClassifier(random_state=cfg.RANDOM_STATE), \
            {f"clf__{k}": v for k, v in cfg.DT_GRID.items()}
    if name == "knn":
        return KNeighborsClassifier(), {f"clf__{k}": v for k, v in cfg.KNN_GRID.items()}
    if name == "rf":
        trees = 100 if fast else cfg.RF_TREES
        return RandomForestClassifier(n_estimators=trees, random_state=cfg.RANDOM_STATE, n_jobs=-1), \
            {f"clf__{k}": v for k, v in cfg.RF_GRID.items()}
    raise ValueError(name)


def augment(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """Her çifti iki yönüyle ekler: (Δx, y) ve (−Δx, 1−y). Gruplar aynı kalır."""
    return np.vstack([X, -X]), np.concatenate([y, 1 - y]), np.concatenate([groups, groups])


def fit_tuned(name, X, y, groups, fast=False, inner=cfg.INNER_FOLDS):
    Xa, ya, ga = augment(X, y, groups)
    clf, grid = _grid(name, len(ya), fast)
    n_g = len(np.unique(ga))
    cv = GroupKFold(n_splits=min(inner, n_g))
    gs = GridSearchCV(_pipe(clf), grid, scoring="neg_brier_score", cv=cv, n_jobs=1, refit=True)
    gs.fit(Xa, ya, groups=ga)
    return gs.best_estimator_, gs.best_params_


def predict_sym(model, X):
    p = model.predict_proba(X)[:, 1]
    pn = model.predict_proba(-X)[:, 1]
    return p, 0.5 * (p + 1 - pn), np.abs(p - (1 - pn))


def race_cv(ds, sets=None, classifiers=None, fast=False, explain_hook=None, log=print):
    """Yarış bazlı iç içe çapraz doğrulama. Her test çifti için ham ve simetrik olasılık döner."""
    sets = sets or list(cfg.MODEL_SETS)
    classifiers = classifiers or CLASSIFIERS
    pairs = ds.pairs[~ds.pairs["excluded"]].reset_index(drop=True)
    races = sorted(pairs["race"].unique())
    rows, params, phis = [], [], []
    for i, race in enumerate(races, 1):
        tr_mask = pairs["race"] != race
        phi = estimate_phi(ds.clean[ds.clean["race"] != race])["phi"]  # yalnızca eğitim yarışları
        phis.append(dict(race=race, phi=phi))
        P = add_f11(pairs.drop(columns="F11"), tempo_table(ds.clean, phi))
        tr, te = P[tr_mask], P[~tr_mask]
        y_tr = tr["y"].to_numpy(int)
        for _, r in te.iterrows():
            rows.append(dict(race=race, pair=r["pair"], team=r["team"], A=r["A"], B=r["B"],
                             y=int(r["y"]), set="B0", clf="-", p=0.5, p_sym=0.5, asym=0.0))
        for s in sets:
            cols = cfg.MODEL_SETS[s]
            Xtr, Xte = tr[cols].to_numpy(float), te[cols].to_numpy(float)
            for c in classifiers:
                model, bp = fit_tuned(c, Xtr, y_tr, tr["race"].to_numpy(), fast)
                p, ps, a = predict_sym(model, Xte)
                params.append(dict(race=race, set=s, clf=c, **{k.replace("clf__", ""): v for k, v in bp.items()}))
                for j, (_, r) in enumerate(te.iterrows()):
                    rows.append(dict(race=race, pair=r["pair"], team=r["team"], A=r["A"], B=r["B"],
                                     y=int(r["y"]), set=s, clf=c, p=float(p[j]), p_sym=float(ps[j]),
                                     asym=float(a[j])))
                if explain_hook is not None:
                    explain_hook(race=race, set=s, clf=c, model=model, Xtr=Xtr, Xte=Xte, cols=cols, te=te)
        log(f"  dış kat {i}/{len(races)} ({race}) tamam, φ = {phi:.4f}")
    return pd.DataFrame(rows), pd.DataFrame(params), pd.DataFrame(phis)


def pilot_cv(ds, sets=("M1", "M2"), classifiers=("lr", "rf"), fast=False):
    """Ek genellenebilirlik analizi: her katta bir pilotun yer aldığı bütün çiftler test."""
    pairs = ds.pairs[~ds.pairs["excluded"]].reset_index(drop=True)
    drivers = sorted(set(pairs["A"]) | set(pairs["B"]))
    rows = []
    for d in drivers:
        te_m = (pairs["A"] == d) | (pairs["B"] == d)
        tr, te = pairs[~te_m], pairs[te_m]
        if len(te) == 0 or tr["race"].nunique() < 2:
            continue
        for s in sets:
            cols = cfg.MODEL_SETS[s]
            for c in classifiers:
                m, _ = fit_tuned(c, tr[cols].to_numpy(float), tr["y"].to_numpy(int),
                                 tr["race"].to_numpy(), fast, inner=3)
                _, ps, _ = predict_sym(m, te[cols].to_numpy(float))
                for j, (_, r) in enumerate(te.iterrows()):
                    rows.append(dict(driver=d, pair=r["pair"], race=r["race"], y=int(r["y"]),
                                     set=s, clf=c, p_sym=float(ps[j])))
    return pd.DataFrame(rows)
