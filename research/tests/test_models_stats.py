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
