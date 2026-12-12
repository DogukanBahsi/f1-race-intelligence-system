"""
İP1 — FastF1 ile 2025 sezonu verisinin çekilmesi.

Kullanım (proje kök klasöründe):
    python -m research.fetch                 # 24 yarışın tamamı
    python -m research.fetch --rounds 1 2 3  # yalnızca belirli turlar

Her yarış için üç dosya yazılır (data/research/raw/):
    RR_<slug>_laps.csv     tur verisi (süreler saniye cinsinden, pist sıcaklığı eşlenmiş)
    RR_<slug>_results.csv  resmî sonuç: sıra, sınıflandırma, grid, durum
    RR_<slug>_quali.csv    sıralama seansındaki en iyi tur (s)
Daha önce indirilmiş yarışlar atlanır. Ham FastF1 verisi yeniden dağıtılmaz;
bu betik çalıştırılarak aynı veri tekrar elde edilir.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

from . import config as cfg

warnings.filterwarnings("ignore")

LAP_COLS = ["Time", "Driver", "Team", "LapNumber", "LapTime", "Stint", "PitOutTime",
            "PitInTime", "Sector1Time", "Sector2Time", "Sector3Time", "Compound",
            "TyreLife", "LapStartTime", "TrackStatus", "Position", "Deleted", "IsAccurate"]
TD_COLS = ["Time", "LapTime", "PitOutTime", "PitInTime", "Sector1Time", "Sector2Time",
           "Sector3Time", "LapStartTime"]


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _seconds(s: pd.Series) -> pd.Series:
    return pd.to_timedelta(s, errors="coerce").dt.total_seconds()


def _race_laps(session) -> pd.DataFrame:
    laps = pd.DataFrame(session.laps)
    laps = laps[[c for c in LAP_COLS if c in laps.columns]].copy()
    for c in TD_COLS:
        if c in laps.columns:
            laps[c] = _seconds(laps[c])
    try:
        w = pd.DataFrame(session.weather_data)[["Time", "TrackTemp", "AirTemp"]].copy()
        w["Time"] = _seconds(w["Time"])
        laps = laps.sort_values("Time")
        laps = pd.merge_asof(laps, w.sort_values("Time"), on="Time", direction="nearest")
    except Exception:
        laps["TrackTemp"] = np.nan
        laps["AirTemp"] = np.nan
    laps["TrackStatus"] = laps["TrackStatus"].astype(str)
    return laps.sort_values(["Driver", "LapNumber"])


def _results(session) -> pd.DataFrame:
    r = pd.DataFrame(session.results)
    keep = ["Abbreviation", "TeamName", "Position", "ClassifiedPosition", "GridPosition", "Status"]
    r = r[[c for c in keep if c in r.columns]].rename(columns={"Abbreviation": "Driver",
                                                                 "TeamName": "Team"})
    return r


def results_ok(r: pd.DataFrame) -> bool:
    """Resmî sonuç tam mı? (İspanya GP'de ClassifiedPosition/GridPosition/Status boş gelmişti.)"""
    need = ["Position", "ClassifiedPosition", "GridPosition", "Status"]
    return len(r) >= 10 and all(c in r.columns and r[c].notna().any() for c in need)


def _quali_best(fastf1, rnd: int) -> pd.DataFrame:
    q = fastf1.get_session(cfg.SEASON, rnd, "Q")
    q.load(laps=True, telemetry=False, weather=False, messages=False)
    laps = pd.DataFrame(q.laps)
    if "Deleted" in laps.columns:
        laps = laps[laps["Deleted"] != True]  # noqa: E712
    laps["LapTime"] = _seconds(laps["LapTime"])
    best = laps.groupby("Driver")["LapTime"].min().rename("QualiBest").reset_index()
    return best


def fetch(rounds: list[int] | None = None) -> None:
    import fastf1

    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    cfg.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cfg.CACHE_DIR))

    sched = fastf1.get_event_schedule(cfg.SEASON, include_testing=False)
    sched = sched[sched["RoundNumber"] > 0][["RoundNumber", "EventName", "EventDate"]]
    sched.to_csv(cfg.RAW_DIR / "schedule.csv", index=False)

    todo = sched if not rounds else sched[sched["RoundNumber"].isin(rounds)]
    for _, ev in todo.iterrows():
        rnd, name = int(ev["RoundNumber"]), str(ev["EventName"])
        stem = cfg.RAW_DIR / f"{rnd:02d}_{slugify(name)}"
        files = {k: stem.parent / f"{stem.name}_{k}.csv" for k in ("laps", "results", "quali")}
        if all(f.exists() for f in files.values()):
            if results_ok(pd.read_csv(files["results"])):
                print(f"[{rnd:02d}] {name}: zaten indirilmiş, atlandı.")
                continue
            print(f"[{rnd:02d}] {name}: sonuç dosyası eksik, yeniden indiriliyor.")
        print(f"[{rnd:02d}] {name}: indiriliyor...", flush=True)
        try:
            res = None
            for attempt in range(1, 4):
                s = fastf1.get_session(cfg.SEASON, rnd, "R")
                s.load(laps=True, telemetry=False, weather=True, messages=False)
                res = _results(s)
                if results_ok(res):
                    break
                print(f"[{rnd:02d}] {name}: resmî sonuç eksik geldi (deneme {attempt}/3), tekrar deneniyor...")
                time.sleep(10 * attempt)
            if not results_ok(res):
                print(f"[{rnd:02d}] {name}: UYARI resmî sonuç alınamadı; dosyalar yazılmadı, "
                      f"sonra tekrar çalıştır: python -m research.fetch --rounds {rnd}", file=sys.stderr)
                continue
            _race_laps(s).to_csv(f"{stem}_laps.csv", index=False)
            res.to_csv(f"{stem}_results.csv", index=False)
            _quali_best(fastf1, rnd).to_csv(f"{stem}_quali.csv", index=False)
            print(f"[{rnd:02d}] {name}: tamam.")
        except Exception as e:  # bir yarış hata verirse diğerlerine devam et
            print(f"[{rnd:02d}] {name}: HATA -> {e}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description="FastF1'den 2025 sezonu verisini indir.")
    ap.add_argument("--rounds", type=int, nargs="*", help="Yalnızca bu tur numaraları")
    fetch(ap.parse_args().rounds)


if __name__ == "__main__":
    main()
