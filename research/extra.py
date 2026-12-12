"""
Önerinin ana çalıştırmadan sonra kalan maddeleri — ham veri ya da yeniden eğitim gerektirmeyenler
research/output/ içindeki çıktılardan hesaplanır; ablasyon modelleri pairs.csv üzerinden yeniden eğitir.

    python -m research.extra            # tümü (RF ablasyonu 500 ağaçla; çok çekirdekte ~15–30 dk)
    python -m research.extra --fast     # RF ablasyonu 100 ağaçla (daha hızlı)

Kapsanan maddeler (araştırma önerisi):
  * İP4 (b)  tüm metrikler için yarış kümeli bootstrap %95 güven aralıkları
  * Böl. 2.6 her dış kat (yarış) için karmaşıklık matrisleri
  * Böl. 2.3 |ρ| > 0,8 olan özellik çiftleri için ablasyon; Risk 3 bileşen bazlı ablasyon (M2'den tek tek çıkarma)
  * Risk 4   gerekli yarış sayısı için güç analizi (gözlenen yarış bazlı farklardan yeniden örnekleme)
  * Böl. 2.1 dışlanan çiftlerin gerekçeleri (ham sonuç dosyaları varsa)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import scipy.stats as ss

from . import config as cfg
from .models import fit_tuned, predict_sym
from .stats import holm, metrics

OUT = cfg.OUT_DIR
METRICS = ("brier", "logloss", "auc", "bal_acc", "macro_f1", "recall_0", "recall_1")


# ───────────────────────────── 1. metrik güven aralıkları ─────────────────────────────
def _fast_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """stats.metrics ile aynı tanımlar, bootstrap için sklearn'süz (testte karşılaştırılır)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    yh = p >= 0.5
    pos, neg = y == 1, y == 0
    tp, tn = float((yh & pos).sum()), float((~yh & neg).sum())
    fp, fn = float((yh & neg).sum()), float((~yh & pos).sum())
    r1 = tp / (tp + fn) if tp + fn else 0.0
    r0 = tn / (tn + fp) if tn + fp else 0.0
    f1 = lambda t, f_p, f_n: 2 * t / (2 * t + f_p + f_n) if t + f_p + f_n else 0.0  # noqa: E731
    n1, n0 = pos.sum(), neg.sum()
    if n1 and n0:
        ranks = ss.rankdata(p)
        auc = (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    else:
        auc = np.nan
    return dict(brier=float(np.mean((p - y) ** 2)),
                logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                auc=float(auc), bal_acc=(r0 + r1) / 2, macro_f1=(f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
                recall_0=r0, recall_1=r1)


def metric_ci(pred: pd.DataFrame, n_boot=cfg.N_BOOT, seed=cfg.RANDOM_STATE) -> list[dict]:
    """Yarışlar yerine koyarak örneklenir; her örnekte metrik birleştirilmiş tahminlerden yeniden hesaplanır."""
    rng = np.random.default_rng(seed)
    out = []
    for (s, c), g in pred.groupby(["set", "clf"], sort=False):
        by = [(d["y"].to_numpy(int), d["p_sym"].to_numpy(float)) for _, d in g.groupby("race")]
        point = metrics(g["y"], g["p_sym"])
        boots = {m: np.empty(n_boot) for m in METRICS}
        for b in range(n_boot):
            idx = rng.integers(0, len(by), len(by))
            mm = _fast_metrics(np.concatenate([by[i][0] for i in idx]), np.concatenate([by[i][1] for i in idx]))
            for m in METRICS:
                boots[m][b] = mm[m]
        row = dict(set=s, clf=c, n_pairs=len(g))
        for m in METRICS:
            v = boots[m][np.isfinite(boots[m])]
            row[m] = point[m]
            row[f"{m}_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]
        out.append(row)
    return out


# ───────────────────────────── 2. kat bazında karmaşıklık matrisleri ─────────────────────────────
def fold_confusion(pred: pd.DataFrame) -> list[dict]:
    rows = []
    for (r, s, c), g in pred[pred["set"] != "B0"].groupby(["race", "set", "clf"]):
        yh = (g["p_sym"] >= 0.5).astype(int)
        y = g["y"].astype(int)
        rows.append(dict(race=r, set=s, clf=c, tn=int(((y == 0) & (yh == 0)).sum()), fp=int(((y == 0) & (yh == 1)).sum()),
                         fn=int(((y == 1) & (yh == 0)).sum()), tp=int(((y == 1) & (yh == 1)).sum())))
    return rows


# ───────────────────────────── 3. güç analizi ─────────────────────────────
def race_diffs(pred: pd.DataFrame, a="M2", b="M1", clf="lr") -> pd.Series:
    sel = lambda s: pred[(pred["set"] == s) & (pred["clf"] == clf)]  # noqa: E731
    m = sel(a).merge(sel(b), on=["race", "pair"], suffixes=("_a", "_b"))
    m["d"] = (m["p_sym_a"] - m["y_a"]) ** 2 - (m["p_sym_b"] - m["y_b"]) ** 2
    return m.groupby("race")["d"].mean()


def power_curve(diffs: pd.Series, ns=(24, 36, 48, 72, 96, 120, 168, 240), n_sim=2000, alpha=cfg.ALPHA,
                seed=cfg.RANDOM_STATE) -> dict:
    """Gözlenen yarış bazlı farklar gerçek etki kabul edilir; n yarışlık sezonlar yeniden örneklenir.
    Güç = Wilcoxon p < α VE farkın yönü gözlenenle aynı olan örneklerin oranı."""
    rng = np.random.default_rng(seed)
    d = diffs.to_numpy(float)
    sign = np.sign(np.median(d)) or 1.0
    curve = []
    for n in ns:
        hit = 0
        for _ in range(n_sim):
            s = rng.choice(d, n)
            if np.all(s == 0):
                continue
            p = ss.wilcoxon(s, zero_method="wilcox").pvalue
            hit += (p < alpha) and np.sign(np.median(s)) == sign
        curve.append(dict(n_races=int(n), power=hit / n_sim))
    return dict(observed_mean=float(d.mean()), observed_median=float(np.median(d)), n_observed=len(d),
                curve=curve, **_crossing(curve))


def _crossing(curve: list[dict], target=0.8) -> dict:
    """%80 gücün geçildiği yarış sayısı: ızgaradaki ilk nokta ve iki nokta arasında doğrusal tahmin."""
    for lo, hi in zip(curve, curve[1:]):
        if lo["power"] < target <= hi["power"]:
            n = lo["n_races"] + (target - lo["power"]) / (hi["power"] - lo["power"]) * (hi["n_races"] - lo["n_races"])
            return dict(races_for_80=int(round(n)), seasons_for_80=round(n / 24, 1),
                        races_for_80_bracket=[lo["n_races"], hi["n_races"]])
    if curve and curve[0]["power"] >= target:
        return dict(races_for_80=curve[0]["n_races"], seasons_for_80=round(curve[0]["n_races"] / 24, 1),
                    races_for_80_bracket=[curve[0]["n_races"], curve[0]["n_races"]])
    return dict(races_for_80=None, seasons_for_80=None, races_for_80_bracket=None)


# ───────────────────────────── 4. ablasyon ─────────────────────────────
def ablation(pairs: pd.DataFrame, clfs=("lr", "rf"), fast=False, log=print) -> list[dict]:
    """M2'den bir bileşeni çıkarıp aynı yarış bazlı iç içe CV ile yeniden eğitir. F6 ile eksiklik göstergesi birlikte çıkar."""
    p = pairs[~pairs["excluded"]].reset_index(drop=True)
    full = list(cfg.MODEL_SETS["M2"])
    drops = {f: [f] for f in full if f != "F6_missing"}
    drops["F6"] = ["F6", "F6_missing"]
    races = sorted(p["race"].unique())
    out = []
    for c in clfs:
        variants = {"M2": full, **{f"M2 − {f}": [x for x in full if x not in d] for f, d in drops.items()}}
        per_race = {}
        for name, cols in variants.items():
            t0 = time.time()
            sq = []
            for race in races:
                tr, te = p[p["race"] != race], p[p["race"] == race]
                model, _ = fit_tuned(c, tr[cols].to_numpy(float), tr["y"].to_numpy(int), tr["race"].to_numpy(), fast)
                _, ps, _ = predict_sym(model, te[cols].to_numpy(float))
                sq.append(pd.DataFrame(dict(race=race, se=(ps - te["y"].to_numpy(int)) ** 2)))
            per_race[name] = pd.concat(sq).groupby("race")["se"].mean()
            log(f"  ablasyon {c} · {name} ({time.time() - t0:.0f} sn)")
        base = per_race["M2"]
        rows = []
        for name in variants:
            d = per_race[name] - base
            p_w = float(ss.wilcoxon(d).pvalue) if name != "M2" and (d != 0).sum() >= 2 else np.nan
            rows.append(dict(clf=c, variant=name, brier=float(per_race[name].mean()), diff_vs_m2=float(d.mean()),
                             wilcoxon_p=p_w))
        add_holm(rows)
        out += rows
    return out


def add_holm(rows: list[dict]) -> None:
    """Aynı sınıflandırıcıdaki ablasyon karşılaştırmaları için Holm düzeltmesi (yerinde)."""
    idx = [i for i, r in enumerate(rows) if r["variant"] != "M2" and np.isfinite(r["wilcoxon_p"])]
    adj = holm([rows[i]["wilcoxon_p"] for i in idx]) if idx else []
    for i, a in zip(idx, adj):
        rows[i]["wilcoxon_p_holm"] = float(a)


# ───────────────────────────── 5. dışlanan çiftlerin gerekçeleri ─────────────────────────────
def exclusion_reasons(pairs: pd.DataFrame) -> dict:
    files = sorted(cfg.RAW_DIR.glob("*_results.csv")) if cfg.RAW_DIR.exists() else []
    if not files:
        return dict(available=False, n_excluded=int(pairs["excluded"].sum()))
    res = pd.concat([pd.read_csv(f).assign(race=f.name.replace("_results.csv", "")) for f in files])
    res["classified"] = res["ClassifiedPosition"].astype(str).str.fullmatch(r"\d+(\.0)?")
    st = res.set_index(["race", "Driver"])
    reasons = []
    for _, r in pairs[pairs["excluded"]].iterrows():
        for d in (r["A"], r["B"]):
            if (r["race"], d) in st.index and not st.loc[(r["race"], d), "classified"]:
                row = st.loc[(r["race"], d)]
                reasons.append(dict(race=r["race"], team=r["team"], driver=d, status=str(row["Status"]),
                                    classified_position=str(row["ClassifiedPosition"])))
    df = pd.DataFrame(reasons)
    def kind(s, cp):
        s, cp = s.lower(), cp.upper()
        if cp == "D" or "disqualified" in s:
            return "diskalifiye"
        if cp == "W" or "did not start" in s or "withdrew" in s:
            return "start almadı"
        return "yarışı tamamlamadı"
    if not df.empty:
        df["gerekce"] = [kind(s, cp) for s, cp in zip(df["status"], df["classified_position"])]
    return dict(available=True, n_excluded=int(pairs["excluded"].sum()),
                by_reason=df["gerekce"].value_counts().to_dict() if not df.empty else {},
                by_status=df["status"].value_counts().to_dict() if not df.empty else {},
                rows=df.to_dict("records"))


def run_all(fast=False, skip_ablation=False, log=print) -> dict:
    t0 = time.time()
    pred = pd.read_csv(OUT / "predictions.csv")
    pairs = pd.read_csv(OUT / "pairs.csv")
    log("1/5  Metrik güven aralıkları (yarış kümeli bootstrap)...")
    ci = metric_ci(pred, cfg.N_BOOT)
    log("2/5  Kat bazında karmaşıklık matrisleri...")
    fc = fold_confusion(pred)
    log("3/5  Güç analizi...")
    power = {c: power_curve(race_diffs(pred, clf=c)) for c in ("lr", "rf")}
    log("4/5  Ablasyon (M2'den tek tek bileşen çıkarma)...")
    abl = [] if skip_ablation else ablation(pairs, fast=fast, log=log)
    log("5/5  Dışlanan çiftlerin gerekçeleri...")
    exc = exclusion_reasons(pairs)
    rho = json.loads((OUT / "results.json").read_text(encoding="utf-8"))["correlations"]["rho"]
    high = [dict(a=i, b=j, rho=float(v)) for i, r in rho.items() for j, v in r.items()
            if i < j and v is not None and abs(v) > 0.8]
    out = dict(created=time.strftime("%Y-%m-%d %H:%M"), n_boot=cfg.N_BOOT, rf_trees=100 if fast else cfg.RF_TREES,
               metric_ci=ci, fold_confusion=fc, power=power, ablation=abl, exclusion_reasons=exc,
               high_correlation=high, runtime_s=round(time.time() - t0, 1))
    (OUT / "extra.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"Ek analizler bitti ({out['runtime_s']} sn) → {OUT / 'extra.json'}")
    for c, pw in power.items():
        need = (f"≈ {pw['races_for_80']} yarış (≈ {pw['seasons_for_80']} sezon)" if pw["races_for_80"]
                else "240 yarışa kadar ulaşılamıyor")
        log(f"Güç ({c}): gözlenen yarış medyanı {pw['observed_median']:+.4f}; %80 güç için {need}")
    if abl:
        top = sorted([r for r in abl if r["variant"] != "M2" and r["clf"] == "lr"], key=lambda r: -r["diff_vs_m2"])[:3]
        log("En çok katkı veren (LR, çıkarılınca Brier artışı): " +
            ", ".join(f"{r['variant'].split(' − ')[1]} {r['diff_vs_m2']:+.4f}" for r in top))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="RF ablasyonu 100 ağaçla (bootstrap yine 2.000)")
    ap.add_argument("--skip-ablation", action="store_true")
    a = ap.parse_args()
    run_all(a.fast, a.skip_ablation)


if __name__ == "__main__":
    main()
