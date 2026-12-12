"""Ortak sentetik veri: ağ bağlantısı ve indirilmiş veri gerektirmez."""
import numpy as np
import pandas as pd
import pytest

from research.data import Race


def _laps(driver, team, base, deg, n=30, pit_lap=15, pos_offset=0, rng=None):
    rng = rng or np.random.default_rng(0)
    rows = []
    for lap in range(1, n + 1):
        stint = 1 if lap <= pit_lap else 2
        life = lap if stint == 1 else lap - pit_lap
        t = base + deg * life - 0.05 * (lap - 1) + rng.normal(0, 0.05)
        rows.append(dict(
            Driver=driver, Team=team, LapNumber=lap, Stint=stint, TyreLife=life,
            Compound="MEDIUM" if stint == 1 else "HARD", LapTime=t,
            Sector1Time=t * 0.3, Sector2Time=t * 0.4, Sector3Time=t * 0.3,
            PitInTime=1.0 if lap == pit_lap else np.nan,
            PitOutTime=1.0 if lap == pit_lap + 1 else np.nan,
            TrackStatus="1", Deleted=False, IsAccurate=True,
            Time=lap * 90.0 + base + pos_offset, Position=None))
    return rows


@pytest.fixture
def race():
    """İki takım, dört pilot, 30 tur; bir pilot pit yolundan start ediyor."""
    rng = np.random.default_rng(1)
    rows = []
    spec = [("AAA", "T1", 90.0, 0.04), ("BBB", "T1", 90.3, 0.06),
            ("CCC", "T2", 90.6, 0.05), ("DDD", "T2", 90.9, 0.05)]
    for i, (d, t, base, deg) in enumerate(spec):
        rows += _laps(d, t, base, deg, pos_offset=i * 0.5, rng=rng)
    laps = pd.DataFrame(rows)
    laps["Position"] = laps.groupby("LapNumber")["Time"].rank().astype(int)
    results = pd.DataFrame(dict(
        Driver=["AAA", "BBB", "CCC", "DDD"], Team=["T1", "T1", "T2", "T2"],
        Position=[1, 2, 3, 4], ClassifiedPosition=["1", "2", "3", "4"],
        GridPosition=[1, 2, 3, 0], Status=["Finished"] * 4))
    quali = pd.DataFrame(dict(Driver=["AAA", "BBB", "CCC", "DDD"], QualiBest=[88.0, 88.2, 88.5, 88.9]))
    return Race("01_test_grand_prix", "Test Grand Prix", laps, results, quali)
