"""
İP1 — Veri seti: ön işleme (Bölüm 2.2), takım arkadaşı çiftleri (2.1) ve özellikler F1–F11 (2.3).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as cfg

MAD_K = 1.4826


# ───────────────────────────── yükleme ─────────────────────────────
@dataclass
class Race:
    rid: str                 # "04_bahrain_grand_prix"
    name: str
    laps: pd.DataFrame
    results: pd.DataFrame
    quali: pd.DataFrame
    proxy: list = field(default_factory=list)  # çevrimdışı modda yaklaşık alanlar


def list_races() -> list[str]:
    if not cfg.RAW_DIR.exists():
        return []
    return sorted({p.name[: -len("_laps.csv")] for p in cfg.RAW_DIR.glob("*_laps.csv")})


def _event_names() -> dict[int, str]:
    """schedule.csv'den tur numarası → resmî yarış adı (ör. 'São Paulo Grand Prix')."""
    f = cfg.RAW_DIR / "schedule.csv"
    if not f.exists():
        return {}
    sc = pd.read_csv(f)
    return {int(r): str(n) for r, n in zip(sc["RoundNumber"], sc["EventName"])}


def load_race(rid: str) -> Race:
    laps = pd.read_csv(cfg.RAW_DIR / f"{rid}_laps.csv", low_memory=False)
    res = pd.read_csv(cfg.RAW_DIR / f"{rid}_results.csv")
    q = pd.read_csv(cfg.RAW_DIR / f"{rid}_quali.csv")
    m = re.match(r"^(\d+)_", rid)
    name = _event_names().get(int(m.group(1))) if m else None
    name = name or re.sub(r"^\d+_", "", rid).replace("_", " ").title()
    return Race(rid, name, laps, res, q)


def load_legacy_race(slug: str) -> Race:
    """
    Ön çalışmanın data/raw/<slug>_laps_raw.csv dosyalarından GELİŞTİRME amaçlı yarış.
    Bu dosyalarda resmî sonuç, grid ve sıralama turu yoktur; bunlar yaklaşık olarak
    türetilir ve Race.proxy listesinde işaretlenir. Gerçek analiz için research.fetch kullanılmalıdır.
    """
    laps = pd.read_csv(cfg.LEGACY_RAW_DIR / f"{slug}_laps_raw.csv", low_memory=False)
    for c in ["Time", "PitOutTime", "PitInTime", "LapStartTime"]:
        laps[c] = pd.to_timedelta(laps[c], errors="coerce").dt.total_seconds()
    laps["TrackStatus"] = laps["TrackStatus"].astype(str)
    last = laps.sort_values("LapNumber").groupby("Driver").tail(1)
    n_max = laps["LapNumber"].max()
    last = last.sort_values(["LapNumber", "Time"], ascending=[False, True]).reset_index(drop=True)
    res = pd.DataFrame({
        "Driver": last["Driver"], "Team": last["Team"],
        "Position": np.arange(1, len(last) + 1),
    })
    res["ClassifiedPosition"] = np.where(last["LapNumber"] >= 0.9 * n_max,
                                         res["Position"].astype(str), "R")
    lap1 = laps[laps["LapNumber"] == 1].set_index("Driver")["Position"]
    res["GridPosition"] = res["Driver"].map(lap1)          # YAKLAŞIK (tur-1 sırası)
    res["Status"] = "proxy"
    q = pd.DataFrame({"Driver": res["Driver"], "QualiBest": np.nan})
    return Race(f"legacy_{slug}", slug.replace("_", " ").title(), laps, res, q,
                proxy=["Position (son tur sırası)", "GridPosition (tur-1 sırası)", "QualiBest (yok)"])


# ───────────────────────────── ön işleme ─────────────────────────────
def mad(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def _bool(d: pd.DataFrame, col: str, default: bool) -> pd.Series:
    if col not in d:
        return pd.Series(default, index=d.index)
    v = d[col].map({True: True, False: False, "True": True, "False": False})
    return v.astype("boolean").fillna(False if col == "Deleted" else False).astype(bool)


def clean_laps(laps: pd.DataFrame, threshold: float = cfg.MAD_THRESHOLD):
    """Kategorik dışlamalar + pilot-stint içinde değiştirilmiş z-skoru (Denklem 2)."""
    d = laps.copy()
    ts = d["TrackStatus"].astype(str)
    rules = {
        "ilk_tur": d["LapNumber"] <= 1,
        "pit_giris_cikis": d["PitInTime"].notna() | d["PitOutTime"].notna(),
        "sc_vsc_kirmizi": ts.apply(lambda s: any(ch in cfg.NON_GREEN_CODES for ch in s)),
        "silinen": _bool(d, "Deleted", False),
        "dogruluk": ~_bool(d, "IsAccurate", True),
        "sure_yok": d["LapTime"].isna(),
    }
    drop = pd.Series(False, index=d.index)
    counts = {}
    for k, m in rules.items():
        counts[k] = int((m & ~drop).sum())
        drop |= m
    kept = d[~drop].copy()

    def _mz(g):
        t = g["LapTime"].to_numpy(float)
        m = mad(t)
        if not np.isfinite(m) or m == 0 or len(t) < 3:
            return pd.Series(0.0, index=g.index)
        return pd.Series(np.abs(t - np.median(t)) / (MAD_K * m), index=g.index)

    kept["M"] = kept.groupby(["Driver", "Stint"], group_keys=False)[["LapTime"]].apply(_mz)
    out = kept["M"] > threshold
    counts["mad_aykiri"] = int(out.sum())
    return kept[~out].drop(columns="M"), counts


# ───────────────────────────── özellikler ─────────────────────────────
def _within_stint_slope(g: pd.DataFrame):
    """Denklem 4: stint sabit etkili OLS. Eğim (F5) ve artıklar (F3 için)."""
    g = g[g.groupby("Stint")["LapTime"].transform("size") >= 3]
    if len(g) < 4:
        return np.nan, np.array([])
    t = g["LapTime"] - g.groupby("Stint")["LapTime"].transform("mean")
    a = g["TyreLife"] - g.groupby("Stint")["TyreLife"].transform("mean")
    den = float((a * a).sum())
    if den == 0:
        return np.nan, (t - 0).to_numpy()
    b = float((t * a).sum() / den)
    return b, (t - b * a).to_numpy()


def _gaps_ahead(laps: pd.DataFrame) -> pd.Series:
    """Her turun sonunda öndeki araçla zaman farkı (s); lider için NaN."""
    d = laps[["Driver", "LapNumber", "Time", "Position"]].dropna(subset=["Time", "Position"])
    d = d.sort_values(["LapNumber", "Position"])
    d["gap"] = d.groupby("LapNumber")["Time"].diff()
    return d.set_index(["Driver", "LapNumber"])["gap"]


def driver_table(race: Race, clean: pd.DataFrame) -> pd.DataFrame:
    laps = race.laps
    res = race.results.set_index("Driver")
    gaps = _gaps_ahead(laps)
    n_start = int(res["GridPosition"].fillna(0).gt(0).sum()) or len(res)
    rows = []
    for drv, g in clean.groupby("Driver"):
        all_d = laps[laps["Driver"] == drv]
        b, e = _within_stint_slope(g)
        f3 = MAD_K * mad(e) if len(e) else np.nan
        sect = [MAD_K * mad(g[c]) for c in ("Sector1Time", "Sector2Time", "Sector3Time") if c in g]
        f4 = float(np.nanmean(sect)) if sect else np.nan
        med = float(np.median(g["LapTime"]))
        # F6: yeşil bayrak altındaki pit duraklarında kayıp
        green = ~all_d["TrackStatus"].astype(str).apply(lambda s: any(ch in cfg.NON_GREEN_CODES for ch in s))
        losses, n_sc = [], 0
        for _, r in all_d[all_d["PitInTime"].notna()].iterrows():
            nxt = all_d[(all_d["LapNumber"] == r["LapNumber"] + 1) & all_d["PitOutTime"].notna()]
            if nxt.empty or pd.isna(r["LapTime"]) or pd.isna(nxt["LapTime"].iloc[0]):
                continue
            if green.loc[r.name] and green.loc[nxt.index[0]]:
                losses.append(r["LapTime"] + nxt["LapTime"].iloc[0] - 2 * med)
            else:
                n_sc += 1
        f6 = float(np.mean(losses)) if losses else np.nan
        f7 = int(all_d["Stint"].max() - 1) if all_d["Stint"].notna().any() else np.nan
        grid = res["GridPosition"].get(drv, np.nan)
        if grid == 0:
            grid = n_start + 1  # pit yolundan start: grid'den başlayan son pilotun arkası
        lap1 = all_d.loc[all_d["LapNumber"] == 1, "Position"]
        f8 = float(grid - lap1.iloc[0]) if len(lap1) and pd.notna(grid) else np.nan
        gp = gaps.reindex([(drv, int(l)) for l in g["LapNumber"]]).to_numpy(float)
        f9 = float(np.mean(np.nan_to_num(gp, nan=np.inf) < cfg.TRAFFIC_GAP_S)) if len(gp) else np.nan
        comp = all_d["Compound"].astype(str).str.upper()
        f10 = float((comp == "HARD").mean()) if len(all_d) else np.nan
        rows.append(dict(Driver=drv, Team=res["Team"].get(drv, all_d["Team"].iloc[0]),
                         grid=grid, quali=race.quali.set_index("Driver")["QualiBest"].get(drv, np.nan),
                         F3=f3, F4=f4, F5=b, F6=f6, n_pit_sc=n_sc, F7=f7, F8=f8, F9=f9, F10=f10,
                         n_clean=len(g)))
    dt = pd.DataFrame(rows)
    dt["Position"] = dt["Driver"].map(res["Position"])
    cls = dt["Driver"].map(res["ClassifiedPosition"]).astype(str)
    dt["classified"] = cls.str.fullmatch(r"\d+(\.0)?")
    dt["race"] = race.rid
    return dt


def tempo_table(clean: pd.DataFrame, phi: float) -> pd.Series:
    """F11 için m_d = med(t + φ(ℓ−1)) (Denklem 3)."""
    t = clean["LapTime"] + phi * (clean["LapNumber"] - 1)
    return t.groupby([clean["race"], clean["Driver"]]).median()


def _rel(a, b):
    return (a - b) / ((a + b) / 2.0)


def build_pairs(drivers: pd.DataFrame, seed: int = cfg.RANDOM_STATE) -> pd.DataFrame:
    """Gözlem birimi: bir yarıştaki takım arkadaşı çifti; A/B yönü sabit tohumla rastgele."""
    rng = np.random.default_rng(seed)
    out = []
    for (race, team), g in drivers.groupby(["race", "Team"], sort=True):
        if len(g) != 2:
            continue
        g = g.sort_values("Driver")
        excl = not g["classified"].all()
        a, b = (g.iloc[0], g.iloc[1]) if rng.random() < 0.5 else (g.iloc[1], g.iloc[0])
        r = dict(race=race, team=team, A=a.Driver, B=b.Driver,
                 pair="|".join(sorted([a.Driver, b.Driver])), excluded=excl)
        r["y"] = int(a.Position < b.Position) if not excl else np.nan
        r["F1"] = a.grid - b.grid
        r["F2"] = _rel(a.quali, b.quali)
        for f in ("F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"):
            r[f] = a[f] - b[f]
        r["F6_missing"] = float(pd.isna(a.F6)) - float(pd.isna(b.F6))
        out.append(r)
    return pd.DataFrame(out)


def add_f11(pairs: pd.DataFrame, tempo: pd.Series) -> pd.DataFrame:
    p = pairs.copy()
    ma = [tempo.get((r, d), np.nan) for r, d in zip(p["race"], p["A"])]
    mb = [tempo.get((r, d), np.nan) for r, d in zip(p["race"], p["B"])]
    p["F11"] = _rel(np.array(ma, float), np.array(mb, float))
    return p


@dataclass
class Dataset:
    races: list
    clean: pd.DataFrame        # tüm yarışların temiz turları
    drivers: pd.DataFrame      # pilot-yarış tablosu
    pairs: pd.DataFrame        # tüm çiftler (excluded dahil)
    exclusions: pd.DataFrame   # yarış × kural dışlama sayıları
    proxy: dict


def build_dataset(races: list[Race], threshold: float = cfg.MAD_THRESHOLD) -> Dataset:
    cleans, drivers, excl = [], [], []
    for r in races:
        cl, counts = clean_laps(r.laps, threshold)
        cl = cl.assign(race=r.rid)
        cleans.append(cl)
        drivers.append(driver_table(r, cl))
        excl.append(dict(race=r.rid, total=len(r.laps), kept=len(cl), **counts))
    clean = pd.concat(cleans, ignore_index=True)
    dr = pd.concat(drivers, ignore_index=True)
    pairs = build_pairs(dr)
    pairs = add_f11(pairs, tempo_table(clean, 0.0))
    return Dataset([r.rid for r in races], clean, dr, pairs, pd.DataFrame(excl),
                   {r.rid: r.proxy for r in races if r.proxy})
