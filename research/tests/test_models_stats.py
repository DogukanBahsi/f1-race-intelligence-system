import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from research.explain import kendall_w
from research.fetch import results_ok, slugify
from research.models import _pipe, augment, predict_sym
from research.stats import compare, holm, metrics


def _toy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X @ [1.5, -1.0, 0.5] + rng.normal(0, 0.5, n) > 0).astype(int)
    return X, y


def test_augment_doubles_and_flips():
    X, y = _toy(10)
    Xa, ya, ga = augment(X, y, np.arange(10))
    assert Xa.shape == (20, 3) and np.allclose(Xa[10:], -X) and np.array_equal(ya[10:], 1 - y)
    assert np.array_equal(ga[:10], ga[10:])


def test_symmetric_prediction_is_orientation_free():
    X, y = _toy()
    Xa, ya, _ = augment(X, y, np.zeros(len(y)))
    m = _pipe(LogisticRegression(fit_intercept=False)).fit(Xa, ya)
    _, p, _ = predict_sym(m, X)
    _, p_flip, _ = predict_sym(m, -X)
    assert np.allclose(p + p_flip, 1.0)          # A ile B yer değişince olasılık 1 − p
    _, p0, _ = predict_sym(m, np.zeros((1, 3)))
    assert np.isclose(p0[0], 0.5)                # fark yoksa 0,5


def test_holm_matches_definition():
    adj = holm([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])
    assert all(a >= p for a, p in zip(adj, [0.01, 0.04, 0.03, 0.20]))


def test_metrics_perfect_and_chance():
    y = np.array([0, 1, 0, 1])
    assert np.isclose(metrics(y, y.astype(float))["brier"], 0, atol=1e-9)
    assert np.isclose(metrics(y, np.full(4, 0.5))["brier"], 0.25)


def test_compare_detects_clear_improvement():
    rng = np.random.default_rng(5)
    rows = []
    for r in range(12):
        for k in range(8):
            y = int(rng.random() < 0.5)
            good = np.clip(y * 0.8 + 0.1 + rng.normal(0, 0.05), 0.01, 0.99)
            bad = np.clip(0.5 + rng.normal(0, 0.05), 0.01, 0.99)
            for s, p in (("M2", good), ("M1", bad)):
                rows.append(dict(race=f"r{r}", pair=f"p{k}", team="T", A="a", B="b", y=y,
                                 set=s, clf="lr", p=p, p_sym=p, asym=0.0))
    res = compare(pd.DataFrame(rows), "M2", "M1", "lr", n_boot=200)
    assert res["mean_diff"] < 0 and res["wilcoxon_p"] < 0.01
    assert res["ci_race"][1] < 0


def test_kendall_w_bounds():
    same = np.tile(np.arange(1, 6), (4, 1))
    assert np.isclose(kendall_w(same), 1.0)
    opposite = np.vstack([np.arange(1, 6), np.arange(5, 0, -1)])
    assert np.isclose(kendall_w(opposite), 0.0)


def test_results_check_catches_empty_official_results():
    bad = pd.DataFrame(dict(Position=range(1, 20), ClassifiedPosition=[None] * 19,
                            GridPosition=[None] * 19, Status=[None] * 19))
    good = bad.assign(ClassifiedPosition=range(1, 20), GridPosition=range(1, 20), Status="Finished")
    assert not results_ok(bad) and results_ok(good)
    assert not results_ok(good.drop(columns="Status"))


def test_slug_is_stable_for_existing_files():
    assert slugify("São Paulo Grand Prix") == "s_o_paulo_grand_prix"  # mevcut dosya adlarıyla uyumlu


def _toy_pred(effect=-0.05, n_races=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        for k in range(8):
            y = int(rng.random() < 0.5)
            base = np.clip(0.5 + (y - 0.5) * 0.4 + rng.normal(0, 0.1), 0.02, 0.98)
            better = np.clip(base + (y - 0.5) * 2 * -effect, 0.02, 0.98)
            for s, p in (("M1", base), ("M2", better)):
                rows.append(dict(race=f"r{r}", pair=f"p{k}", y=y, set=s, clf="lr", p_sym=p))
    return pd.DataFrame(rows)


def test_metric_ci_brackets_point_estimate():
    from research.extra import metric_ci
    out = metric_ci(_toy_pred(), n_boot=200)
    for row in out:
        lo, hi = row["brier_ci"]
        assert lo <= row["brier"] <= hi
        assert 0 <= row["auc_ci"][0] <= row["auc_ci"][1] <= 1


def test_fold_confusion_counts_every_pair():
    from research.extra import fold_confusion
    pred = _toy_pred()
    fc = pd.DataFrame(fold_confusion(pred))
    assert (fc[["tn", "fp", "fn", "tp"]].sum(1) == 8).all()


def test_power_grows_with_number_of_races():
    from research.extra import power_curve, race_diffs
    d = race_diffs(_toy_pred(effect=-0.02, n_races=24))
    pw = power_curve(d, ns=(12, 48, 192), n_sim=300)
    powers = [c["power"] for c in pw["curve"]]
    assert powers == sorted(powers) and powers[-1] > 0.8


def test_fast_metrics_match_sklearn_definitions():
    from research.extra import _fast_metrics
    rng = np.random.default_rng(9)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.6 + rng.uniform(0, 0.4, 200), 0, 1)
    fast, ref = _fast_metrics(y, p), metrics(y, p)
    for k in fast:
        assert np.isclose(fast[k], ref[k], atol=1e-9), k


def test_power_crossing_interpolates_between_grid_points():
    from research.extra import _crossing
    c = _crossing([dict(n_races=100, power=0.6), dict(n_races=200, power=1.0)])
    assert c["races_for_80"] == 150 and c["races_for_80_bracket"] == [100, 200]
    assert _crossing([dict(n_races=24, power=0.1)])["races_for_80"] is None
