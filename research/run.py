"""
Bütün analizi tek komutla yeniden üreten hat (İP5).

    python -m research.run            # data/research/raw altındaki FastF1 verisiyle
    python -m research.run --fast     # hızlı deneme (RF 100 ağaç, daha az bootstrap)
    python -m research.run --legacy   # ön çalışmanın 6 yarışıyla GELİŞTİRME modu (yaklaşık grid, sıralama yok)

Çıktılar research/output/ klasörüne yazılır; pano (research/app.py) buradan okur.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import config as cfg
from . import data as D
from . import degradation as G
from . import explain as E
from . import linalg as L
from . import models as M
from . import stats as S


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)


def _clean_nan(o):
    if isinstance(o, dict):
        return {str(k): _clean_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean_nan(v) for v in o]
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


def load_all(legacy: bool):
    if legacy:
        slugs = sorted(p.name[:-len("_laps_raw.csv")] for p in cfg.LEGACY_RAW_DIR.glob("*_laps_raw.csv"))
        return [D.load_legacy_race(s) for s in slugs]
    rids = D.list_races()
    if not rids:
        raise SystemExit("data/research/raw boş. Önce:  python -m research.fetch")
    return [D.load_race(r) for r in rids]


def mad_model_sensitivity(races, pred_main, fast, sets=("M1", "M2"), clfs=("lr", "rf")):
    """Önerideki duyarlılık analizi: H1 karşılaştırması MAD eşiği 2,5 ve 3,0 ile tekrarlanır.
    Ana eşik (3,5) için ana çalıştırmanın tahminleri kullanılır."""
    rows = []
    for thr in sorted(cfg.MAD_SENSITIVITY):
        if thr == cfg.MAD_THRESHOLD:
            pr, n_valid = pred_main, None
        else:
            ds_t = D.build_dataset(races, thr)
            n_valid = int((~ds_t.pairs["excluded"]).sum())
            pr, _, _ = M.race_cv(ds_t, sets=list(sets), classifiers=list(clfs), fast=fast,
                                 log=lambda *_a, **_k: None)
            print(f"     eşik {thr}: tamam")
        for c in clfs:
            r = S.compare(pr, "M2", "M1", c, n_boot=500)
            b = {s_: float(((g["p_sym"] - g["y"]) ** 2).mean())
                 for s_, g in pr[(pr["clf"] == c) & (pr["set"].isin(sets))].groupby("set")}
            rows.append(dict(threshold=thr, clf=c, brier_M1=b.get("M1"), brier_M2=b.get("M2"),
                             mean_diff=r["mean_diff"], wilcoxon_p=r["wilcoxon_p"], ci_race=r["ci_race"],
                             mcnemar_p=r["mcnemar_p"], n_pairs=r["n_pairs"], main=thr == cfg.MAD_THRESHOLD))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--skip-pilot-cv", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="önce eksik yarışları indir (tek komutla ham veriden sonuca)")
    ap.add_argument("--skip-extra", action="store_true", help="ek analizleri (research.extra) çalıştırma")
    ap.add_argument("--skip-mad-models", action="store_true",
                    help="MAD eşik duyarlılığında modelleri yeniden çalıştırma")
    a = ap.parse_args()
    t0 = time.time()
    n_boot = 500 if a.fast else cfg.N_BOOT
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.fetch and not a.legacy:
        from .fetch import fetch
        print("0/8  Eksik yarışlar indiriliyor (FastF1)...")
        fetch()

    print("1/8  Veri yükleniyor ve ön işleniyor...")
    races = load_all(a.legacy)
    ds = D.build_dataset(races)
    sens = []
    for thr in cfg.MAD_SENSITIVITY:
        for r in races:
            _, c = D.clean_laps(r.laps, thr)
            sens.append(dict(race=r.rid, threshold=thr, mad_excluded=c["mad_aykiri"]))
    valid = ds.pairs[~ds.pairs["excluded"]]
    print(f"     {len(races)} yarış, {len(ds.pairs)} çift ({len(valid)} analizde)")

    print("2/8  Degradasyon, φ ve H2...")
    diag = G.diagnostics(ds.clean)
    phi = G.estimate_phi(ds.clean)
    boot = G.phi_bootstrap(ds.clean, n_boot=200 if a.fast else 500)
    h2 = G.h2_model(ds.clean, phi["phi"])
    sensb = G.beta_sensitivity(ds.clean, boot["lo"], boot["hi"], 5)
    naive = G.naive_compound_slopes(ds.clean)

    print("3/8  Matematiksel kontroller (Ridge-SVD, gradyan inişi, PCA, LDA)...")
    cols = cfg.MODEL_SETS["M2"]
    Xv = valid[cols].astype(float)
    Xv = Xv.fillna(Xv.median()).fillna(0).to_numpy()
    yv = valid["y"].to_numpy(int)
    Xa, ya, _ = M.augment(Xv, yv, valid["race"].to_numpy())
    sd = Xa.std(0)
    sd[sd == 0] = 1
    Xs = Xa / sd
    keep = Xa.std(0) > 0
    from sklearn.linear_model import Ridge
    rb, s_vals, shrink = L.ridge_svd(Xs, ya - 0.5, lam=10.0)
    rsk = Ridge(alpha=10.0, fit_intercept=False).fit(Xs, ya - 0.5).coef_
    math = dict(
        ridge=dict(lam=10.0, singular_values=s_vals.tolist(), shrink=shrink.tolist(),
                   max_diff_vs_sklearn=float(np.max(np.abs(rb - rsk)))),
        gd=L.compare_gd_sklearn(Xs, ya.astype(float), lam=0.1),
        pca=L.pca_two_ways(Xs[:, keep]),
        lda=L.lda_axis(Xs[:, keep], ya),
        features_used=[c for c, k in zip(cols, keep) if k],
    )

    print("4/8  Yarış bazlı iç içe çapraz doğrulama (bu adım uzun sürebilir)...")
    shap_col = E.ShapCollector()
    pred, params, phis = M.race_cv(ds, fast=a.fast, explain_hook=shap_col)

    print("5/8  Metrikler ve istatistiksel testler...")
    mt = S.metric_table(pred)
    rb_ = S.race_brier(pred)
    comps = S.all_comparisons(pred, M.CLASSIFIERS, n_boot=n_boot)
    rho, vif = S.correlations(ds.pairs, cols + ["F11"])

    print("6/8  SHAP, Kendall W, PCA/LDA deneyi, K-Means...")
    shp = shap_col.frame()
    shap_sum = E.shap_summary(shp, cols, n_perm=200 if a.fast else cfg.N_PERM) if not shp.empty else {}
    pcalda = E.pca_lda_experiment(ds)
    km = E.kmeans_profiles(ds.drivers)

    pil = pd.DataFrame()
    if not a.skip_pilot_cv:
        print("7/8  Pilot bazlı ek doğrulama...")
        pil = M.pilot_cv(ds, fast=a.fast)
    pil_metrics = ([dict(set=s, clf=c, **S.metrics(g["y"], g["p_sym"])) for (s, c), g in pil.groupby(["set", "clf"])]
                   if not pil.empty else [])

    mad_models = []
    if not a.skip_mad_models:
        print("8/8  MAD eşik duyarlılığı: M1 ve M2 diğer eşiklerde yeniden...")
        mad_models = mad_model_sensitivity(races, pred, a.fast)

    out = dict(
        meta=dict(mode="legacy" if a.legacy else "fastf1", fast=a.fast, season=cfg.SEASON,
                  n_races=len(races), races=[r.rid for r in races], race_names={r.rid: r.name for r in races},
                  n_pairs=len(ds.pairs), n_valid=len(valid), proxy=ds.proxy,
                  runtime_s=round(time.time() - t0, 1), created=time.strftime("%Y-%m-%d %H:%M")),
        exclusions=ds.exclusions.to_dict(orient="records"), mad_sensitivity=sens,
        class_balance=S.class_balance(ds.pairs).to_dict(orient="records"),
        degradation=dict(phi=phi, phi_ci=[boot["lo"], boot["hi"]], phi_boot=boot["samples"],
                         diagnostics=diag.to_dict(orient="records"), h2=h2,
                         beta_sensitivity=sensb.to_dict(orient="records"),
                         naive_slopes=naive.to_dict(orient="records"), phi_per_fold=phis.to_dict(orient="records")),
        math=math, metrics=mt.to_dict(orient="records"), race_brier=rb_.to_dict(orient="records"),
        comparisons=comps.to_dict(orient="records"), confusion=S.confusion(pred),
        best_params=params.to_dict(orient="records"),
        correlations=dict(rho=rho.round(4).to_dict(), vif=vif),
        shap=shap_sum, pca_lda=pcalda, kmeans=km, pilot_cv=pil_metrics, mad_models=mad_models,
    )
    (cfg.OUT_DIR / "results.json").write_text(json.dumps(_clean_nan(json.loads(json.dumps(out, default=_json))),
                                                          ensure_ascii=False, indent=1), encoding="utf-8")
    pred.to_csv(cfg.OUT_DIR / "predictions.csv", index=False)
    ds.pairs.to_csv(cfg.OUT_DIR / "pairs.csv", index=False)
    ds.drivers.to_csv(cfg.OUT_DIR / "drivers.csv", index=False)
    if not shp.empty:
        shp.to_csv(cfg.OUT_DIR / "shap.csv", index=False)

    h1 = comps[(comps["primary"]) & (comps["clf"] == "lr")]
    print(f"\nBitti ({time.time() - t0:.0f} sn). Çıktılar: {cfg.OUT_DIR}")
    if not h1.empty:
        r = h1.iloc[0]
        print(f"H1 (LR): Brier(M2) − Brier(M1) = {r.mean_diff:+.4f}, Wilcoxon p = {r.wilcoxon_p:.3f}, "
              f"%95 GA [{r.ci_race[0]:+.4f}, {r.ci_race[1]:+.4f}]")
    print(f"H2: Wald p = {h2['wald_p']:.4g}    φ = {phi['phi']:.4f} s/tur")
    for r in mad_models:
        if r["clf"] == "lr":
            print(f"MAD {r['threshold']}: Brier(M2) − Brier(M1) = {r['mean_diff']:+.4f}, p = {r['wilcoxon_p']:.3f}")
    if not a.skip_extra:
        from .extra import run_all
        print("\nEk analizler (güven aralıkları, ablasyon, güç analizi)...")
        run_all(fast=a.fast)
    print("Pano:  streamlit run research/app.py")


if __name__ == "__main__":
    main()
