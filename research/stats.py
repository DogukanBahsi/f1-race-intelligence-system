"""Bölüm 2.7 — Metrikler, Wilcoxon + Holm, yarış ve pilot çifti kümeli bootstrap, McNemar."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as ss
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, f1_score, log_loss,
                             recall_score, roc_auc_score)

from . import config as cfg

COMPARISONS = [("M2", "M1"), ("M2", "B1"), ("M1", "B1"), ("M2-", "M1"), ("M3", "M2")]  # ilk: H1


def metrics(y, p) -> dict:
    y, p = np.asarray(y, int), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    yh = (p >= 0.5).astype(int)
    out = dict(n=len(y), brier=brier_score_loss(y, p), logloss=log_loss(y, p, labels=[0, 1]),
               bal_acc=balanced_accuracy_score(y, yh), macro_f1=f1_score(y, yh, average="macro"),
               recall_0=recall_score(y, yh, pos_label=0, zero_division=0),
               recall_1=recall_score(y, yh, pos_label=1, zero_division=0),
               accuracy=float((yh == y).mean()))
    out["auc"] = roc_auc_score(y, p) if len(set(y)) > 1 else np.nan
    return {k: float(v) for k, v in out.items()}


def _sel(pred, s, c):
    return pred[(pred["set"] == s) & ((pred["clf"] == c) | (s == "B0"))]


def metric_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, c), g in pred.groupby(["set", "clf"]):
        rows.append(dict(set=s, clf=c, mean_asym=float(g["asym"].mean()), **metrics(g["y"], g["p_sym"])))
    return pd.DataFrame(rows)


def race_brier(pred: pd.DataFrame) -> pd.DataFrame:
    return (pred.assign(se=(pred["p_sym"] - pred["y"]) ** 2)
            .groupby(["set", "clf", "race"])["se"].mean().rename("brier").reset_index())


def confusion(pred: pd.DataFrame) -> dict:
    out = {}
    for (s, c), g in pred.groupby(["set", "clf"]):
        yh = (g["p_sym"] >= 0.5).astype(int)
        out[f"{s}|{c}"] = [[int(((g.y == 0) & (yh == 0)).sum()), int(((g.y == 0) & (yh == 1)).sum())],
                           [int(((g.y == 1) & (yh == 0)).sum()), int(((g.y == 1) & (yh == 1)).sum())]]
    return out


def _cluster_boot(d: pd.DataFrame, key: str, n_boot: int, rng) -> np.ndarray:
    """d: her çift için se_a − se_b; kümeler yerine koyarak örneklenir."""
    groups = [g["diff"].to_numpy() for _, g in d.groupby(key)]
    k = len(groups)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, k, k)
        out[b] = np.concatenate([groups[i] for i in idx]).mean()
    return out


def compare(pred: pd.DataFrame, a: str, b: str, clf: str, n_boot=cfg.N_BOOT, seed=cfg.RANDOM_STATE) -> dict:
    pa, pb = _sel(pred, a, clf), _sel(pred, b, clf)
    m = pa.merge(pb, on=["race", "pair"], suffixes=("_a", "_b"))
    m["diff"] = (m["p_sym_a"] - m["y_a"]) ** 2 - (m["p_sym_b"] - m["y_b"]) ** 2
    per_race = m.groupby("race")["diff"].mean()
    nz = per_race[per_race != 0]
    if len(nz) >= 2:
        w = ss.wilcoxon(per_race, zero_method="wilcox", alternative="two-sided")
        ranks = ss.rankdata(np.abs(nz))
        rbc = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
        wp, wst = float(w.pvalue), float(w.statistic)
    else:
        wp, wst, rbc = 1.0, np.nan, 0.0
    rng = np.random.default_rng(seed)
    br = _cluster_boot(m, "race", n_boot, rng)
    bp = _cluster_boot(m, "pair", n_boot, rng)
    # McNemar (ikincil, kesin binom sürümü)
    ra, rb = (m["p_sym_a"] >= 0.5) == m["y_a"].astype(bool), (m["p_sym_b"] >= 0.5) == m["y_b"].astype(bool)
    b_, c_ = int((ra & ~rb).sum()), int((~ra & rb).sum())
    mcn = float(ss.binomtest(min(b_, c_), b_ + c_, 0.5).pvalue) if b_ + c_ > 0 else 1.0
    return dict(a=a, b=b, clf=clf, n_pairs=len(m), n_races=int(per_race.size),
                mean_diff=float(m["diff"].mean()), median_race_diff=float(per_race.median()),
                wilcoxon_stat=wst, wilcoxon_p=wp, rank_biserial=rbc,
                ci_race=[float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))],
                ci_pair=[float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))],
                mcnemar_b=b_, mcnemar_c=c_, mcnemar_p=mcn, per_race=per_race.round(6).to_dict())


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def all_comparisons(pred: pd.DataFrame, classifiers, n_boot=cfg.N_BOOT) -> pd.DataFrame:
    out = []
    for c in classifiers:
        rows = [compare(pred, a, b, c, n_boot) for a, b in COMPARISONS
                if not _sel(pred, a, c).empty and not _sel(pred, b, c).empty]
        for r, p in zip(rows, holm([r["wilcoxon_p"] for r in rows])):
            r["wilcoxon_p_holm"] = p
            r["primary"] = (r["a"], r["b"]) == COMPARISONS[0]
        out += rows
    return pd.DataFrame(out)


def class_balance(pairs: pd.DataFrame) -> pd.DataFrame:
    v = pairs[~pairs["excluded"]]
    t = v.groupby("race")["y"].agg(["size", "mean"]).rename(columns={"size": "n_pairs", "mean": "share_y1"})
    t["n_excluded"] = pairs[pairs["excluded"]].groupby("race").size().reindex(t.index).fillna(0).astype(int)
    return t.reset_index()


def correlations(pairs: pd.DataFrame, cols: list[str]):
    v = pairs.loc[~pairs["excluded"], cols].astype(float)
    rho = v.corr(method="spearman")
    vif = {}
    X = v.fillna(v.median()).fillna(0.0)
    live = [c for c in cols if X[c].std() > 0]
    for c in cols:
        others = [o for o in live if o != c]
        if X[c].std() == 0:
            vif[c] = np.nan
            continue
        A = np.column_stack([np.ones(len(X)), X[others].to_numpy()])
        coef, *_ = np.linalg.lstsq(A, X[c].to_numpy(), rcond=None)
        r2 = 1 - np.var(X[c] - A @ coef) / np.var(X[c])
        vif[c] = float(1 / max(1 - r2, 1e-9))
    return rho, vif
