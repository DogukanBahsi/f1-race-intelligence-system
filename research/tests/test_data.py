import numpy as np
import pandas as pd

from research import config as cfg
from research.data import (_within_stint_slope, build_pairs, clean_laps, driver_table, mad)


def test_mad_ignores_nan():
    assert mad(np.array([1.0, 2.0, 3.0, np.nan, 100.0])) == 1.0


def test_clean_laps_applies_every_rule(race):
    laps = race.laps.copy()
    laps.loc[5, "TrackStatus"] = "14"      # güvenlik aracı
    laps.loc[6, "Deleted"] = True          # silinen tur
    laps.loc[7, "IsAccurate"] = False      # zamanlaması hatalı
    laps.loc[8, "LapTime"] = 200.0         # bariz aykırı tur
    kept, counts = clean_laps(laps)
    assert counts["ilk_tur"] == 4
    assert counts["pit_giris_cikis"] == 8  # pilot başına giriş + çıkış turu
    assert counts["sc_vsc_kirmizi"] == 1 and counts["silinen"] == 1 and counts["dogruluk"] == 1
    assert counts["mad_aykiri"] >= 1
    assert 200.0 not in kept["LapTime"].values
    assert (kept["LapNumber"] > 1).all()


def test_mad_threshold_is_monotone(race):
    laps = race.laps.copy()
    laps.loc[[10, 40, 70], "LapTime"] += [1.0, 2.0, 3.0]
    n = [clean_laps(laps, t)[1]["mad_aykiri"] for t in sorted(cfg.MAD_SENSITIVITY)]
    assert n == sorted(n, reverse=True)  # eşik büyüdükçe daha az tur atılır


def test_within_stint_slope_recovers_degradation():
    rng = np.random.default_rng(3)
    life = np.tile(np.arange(1, 16), 2)
    stint = np.repeat([1, 2], 15)
    t = 90 + 0.07 * life + np.where(stint == 2, 0.8, 0.0) + rng.normal(0, 0.01, 30)
    b, resid = _within_stint_slope(pd.DataFrame(dict(Stint=stint, TyreLife=life, LapTime=t)))
    assert abs(b - 0.07) < 0.005
    assert abs(resid.mean()) < 1e-9


def test_pit_lane_start_goes_behind_last_grid_slot(race):
    kept, _ = clean_laps(race.laps)
    dt = driver_table(race, kept).set_index("Driver")
    assert dt.loc["DDD", "grid"] == 4  # 3 pilot grid'den başladı → pit yolu = 4. sıra
    assert dt["grid"].is_unique


def test_pairs_are_antisymmetric_and_labelled(race):
    kept, _ = clean_laps(race.laps)
    dt = driver_table(race, kept)
    pairs = build_pairs(dt)
    assert len(pairs) == 2 and not pairs["excluded"].any()
    pos = dt.set_index("Driver")["Position"]
    for _, r in pairs.iterrows():
        assert r["y"] == int(pos[r["A"]] < pos[r["B"]])
        a, b = dt.set_index("Driver").loc[r["A"]], dt.set_index("Driver").loc[r["B"]]
        assert np.isclose(r["F1"], a.grid - b.grid)
        assert np.isclose(r["F5"], a.F5 - b.F5)


def test_unclassified_driver_excludes_pair(race):
    race.results.loc[race.results["Driver"] == "BBB", "ClassifiedPosition"] = "R"
    kept, _ = clean_laps(race.laps)
    pairs = build_pairs(driver_table(race, kept)).set_index("team")
    assert pairs.loc["T1", "excluded"] and np.isnan(pairs.loc["T1", "y"])
    assert not pairs.loc["T2", "excluded"]


def test_pair_orientation_is_reproducible(race):
    kept, _ = clean_laps(race.laps)
    dt = driver_table(race, kept)
    assert build_pairs(dt)[["A", "B"]].equals(build_pairs(dt)[["A", "B"]])
