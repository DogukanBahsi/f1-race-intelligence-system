"""
Bölüm 2.4 — Lastik degradasyonu ve tur numarasına bağlı zaman eğilimi (φ), H2 modeli.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg
from .linalg import compare_solvers, lstsq_qr, ridge_svd

KAPPA_RIDGE = 1e3  # standartlaştırılmış tasarımda bu değeri aşarsa Ridge kullanılır


def diagnostics(clean: pd.DataFrame) -> pd.DataFrame:
    """Her yarış için: stint içi ve havuzlanmış korelasyon, VIF, κ(X), Cholesky–QR karşılaştırması."""
    rows = []
    for race, g in clean.groupby("race"):
        g = g.dropna(subset=["TyreLife", "LapNumber", "LapTime"])
        within = []
        for _, s in g.groupby(["Driver", "Stint"]):
            if len(s) >= 3 and s["TyreLife"].std() > 0:
                within.append(np.corrcoef(s["TyreLife"], s["LapNumber"])[0, 1])
        r = float(np.corrcoef(g["TyreLife"], g["LapNumber"])[0, 1])
        X = np.column_stack([np.ones(len(g)), g["TyreLife"], g["LapNumber"]]).astype(float)
        cmp = compare_solvers(X, g["LapTime"].to_numpy(float))
        Xs = X.copy()
        Xs[:, 1:] = (Xs[:, 1:] - Xs[:, 1:].mean(0)) / Xs[:, 1:].std(0)
        rows.append(dict(race=race, n=len(g), corr_within_min=float(np.min(within)) if within else np.nan,
                         corr_pooled=r, vif=1 / (1 - r ** 2), kappa_X=cmp["kappa_X"],
                         kappa_XtX=cmp["kappa_XtX"], kappa_X_sq=cmp["kappa_X_sq"],
                         coef_diff=cmp["coef_diff"], resid_chol=cmp["resid_chol"],
                         resid_qr=cmp["resid_qr"], kappa_X_scaled=float(np.linalg.cond(Xs))))
    return pd.DataFrame(rows)


def _design(clean: pd.DataFrame):
    """Pilot-yarış sabit etkili (içsel ortalama çıkarma) tasarım: TyreLife, LapNumber−1, bileşen."""
    g = clean.dropna(subset=["TyreLife", "LapNumber", "LapTime"]).copy()
    g["dr"] = g["race"] + "/" + g["Driver"]
    comp = pd.get_dummies(g["Compound"].astype(str).str.upper(), drop_first=True, dtype=float)
    X = pd.concat([g[["TyreLife"]].astype(float), (g["LapNumber"] - 1).astype(float).rename("lap"), comp], axis=1)
    Xd = X - X.groupby(g["dr"]).transform("mean")
    yd = g["LapTime"] - g.groupby("dr")["LapTime"].transform("mean")
    return Xd.to_numpy(float), yd.to_numpy(float), list(X.columns), g


def estimate_phi(clean: pd.DataFrame) -> dict:
    """φ: stint sabit etkisi içermeyen, stintler arası farklılıktan yararlanan model (φ = −katsayı(tur))."""
    X, y, cols, _ = _design(clean)
    if len(y) < 10:
        return dict(phi=0.0, method="yetersiz veri", kappa=np.nan, beta_tyre=np.nan)
    sd = X.std(0)
    sd[sd == 0] = 1
    Xs = X / sd
    kappa = float(np.linalg.cond(Xs))
    if kappa > KAPPA_RIDGE:
        b, _, _ = ridge_svd(Xs, y, lam=1.0)
        method = "ridge"
    else:
        b = lstsq_qr(Xs, y)
        method = "qr"
    b = b / sd
    return dict(phi=float(-b[cols.index("lap")]), beta_tyre=float(b[cols.index("TyreLife")]),
                kappa=kappa, method=method)


def phi_bootstrap(clean: pd.DataFrame, n_boot: int = 500, seed: int = cfg.RANDOM_STATE) -> dict:
    """Yarış kümeli bootstrap ile φ'nin %95 güven aralığı."""
    rng = np.random.default_rng(seed)
    races = clean["race"].unique()
    by = {r: g for r, g in clean.groupby("race")}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(races, len(races), replace=True)
        parts = [by[r].assign(race=f"{r}#{i}") for i, r in enumerate(pick)]
        vals.append(estimate_phi(pd.concat(parts))["phi"])
    vals = np.array(vals)
    return dict(lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)),
                samples=vals.tolist())


def naive_compound_slopes(clean: pd.DataFrame) -> pd.DataFrame:
    """Ön bulgu: düzeltmesiz, bileşen bazlı OLS eğimi (tur süresi ~ lastik yaşı)."""
    rows = []
    clean = clean.dropna(subset=["TyreLife", "LapTime"])
    for (race, comp), g in clean.groupby(["race", clean["Compound"].astype(str).str.upper()]):
        if comp not in {"SOFT", "MEDIUM", "HARD"} or len(g) < 20:
            continue
        x, t = g["TyreLife"].to_numpy(float), g["LapTime"].to_numpy(float)
        b, a = np.polyfit(x, t, 1)
        r2 = float(np.corrcoef(x, t)[0, 1] ** 2)
        rows.append(dict(race=race, compound=comp, slope=float(b), r2=r2, n=len(g)))
    return pd.DataFrame(rows)


def h2_model(clean: pd.DataFrame, phi: float) -> dict:
    """
    Denklem 5: t̃ = α_{d,r} + γ_c + (β1 + δ_c)·TyreLife + θ·T_pist + ε,
    pilot-yarış düzeyinde kümelenmiş standart hatalar; H0: tüm δ_c = 0 (Wald).
    """
    import statsmodels.formula.api as smf

    g = clean.dropna(subset=["TyreLife", "LapNumber", "LapTime"]).copy()
    g["comp"] = g["Compound"].astype(str).str.upper()
    g = g[g["comp"].isin(["SOFT", "MEDIUM", "HARD"])]
    g["t_adj"] = g["LapTime"] + phi * (g["LapNumber"] - 1)
    g["dr"] = g["race"] + "/" + g["Driver"]
    use_temp = "TrackTemp" in g and g.groupby("dr")["TrackTemp"].std().fillna(0).max() > 0
    f = "t_adj ~ C(dr) + C(comp, Treatment('MEDIUM')) + TyreLife + TyreLife:C(comp, Treatment('MEDIUM'))"
    if use_temp:
        g = g.dropna(subset=["TrackTemp"])
        f += " + TrackTemp"
    m = smf.ols(f, data=g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g["dr"])[0]})
    inter = [n for n in m.params.index if n.startswith("TyreLife:")]
    wald = m.wald_test(", ".join(f"{n} = 0" for n in inter), scalar=True) if inter else None
    base = float(m.params["TyreLife"])
    slopes = {"MEDIUM": base}
    for n in inter:
        c = n.split("[T.")[1].rstrip("]")
        slopes[c] = base + float(m.params[n])
    return dict(n_laps=int(m.nobs), n_clusters=int(g["dr"].nunique()), used_track_temp=bool(use_temp),
                beta1=base, deltas={n: float(m.params[n]) for n in inter},
                delta_se={n: float(m.bse[n]) for n in inter}, slopes=slopes,
                wald_stat=float(wald.statistic) if wald else np.nan,
                wald_df=int(wald.df_denom) if wald is not None and hasattr(wald, "df_denom") else len(inter),
                wald_p=float(wald.pvalue) if wald else np.nan)


def beta_sensitivity(clean: pd.DataFrame, lo: float, hi: float, k: int = 7) -> pd.DataFrame:
    """φ güven aralığı boyunca β̂1'in duyarlılığı."""
    rows = []
    for phi in np.linspace(lo, hi, k):
        r = h2_model(clean, float(phi))
        rows.append(dict(phi=float(phi), beta1=r["beta1"], wald_p=r["wald_p"], **{f"slope_{c}": v for c, v in r["slopes"].items()}))
    return pd.DataFrame(rows)
