# testy elementów models.py, od których zależy uczciwość ewaluacji: podział chronologiczny, bootstrap po stintach,
# persystencja, usuwanie skorelowanych cech
import sys
from pathlib import Path
import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import models as M
from config import N_SPLITS


def race_groups(n_races=21, laps_per_race=10):
    dates = np.array([np.datetime64("2025-03-01") + np.timedelta64(14 * i, "D") for i in range(n_races)])
    return np.repeat(dates, laps_per_race)[np.random.default_rng(0).permutation(n_races * laps_per_race)]


def test_split_is_chronological_and_disjoint():
    g = race_groups()
    splits = M.chronological_split(g, quiet=True)
    assert len(splits) == N_SPLITS
    for tr, te in splits:
        assert not set(g[tr]) & set(g[te])     # żaden wyścig nie jest w treningu i teście naraz
        assert g[tr].max() < g[te].min()       # trening zawsze wcześniejszy niż test


def test_split_growing_window_and_last_fold_takes_rest():
    g = race_groups(21)
    splits = M.chronological_split(g, quiet=True)
    n_train = [len(np.unique(g[tr])) for tr, _ in splits]
    n_test = [len(np.unique(g[te])) for _, te in splits]
    assert n_train == [5, 10, 15] and n_test == [5, 5, 6]
    for (tr1, _), (tr2, _) in zip(splits, splits[1:]):
        assert set(tr1) < set(tr2)             # okno rosnące: trening foldu k zawiera trening foldu k-1
    assert set(np.concatenate([splits[-1][0], splits[-1][1]])) == set(range(len(g)))


def stints_frame(lengths):
    rows = [{"session_key": 1, "driver_number": 10 + s, "stint_number": 1} for s, n in enumerate(lengths) for _ in range(n)]
    return pl.DataFrame(rows)


def test_boot_resamples_whole_stints(monkeypatch):
    monkeypatch.setattr(M, "N_BOOT", 50)
    lengths = [3, 5, 7, 11]
    df = stints_frame(lengths)
    y = np.repeat(np.arange(len(lengths)), lengths).astype(float)  # y = numer stintu
    seen = []
    M.boot(df, y, {"m": np.zeros_like(y)}, {"rec": lambda yt, p: seen.append(yt.copy()) or 0.0})
    assert len(seen) == 50
    for s in seen:
        counts = np.bincount(s.astype(int), minlength=len(lengths))
        assert all(c % n == 0 for c, n in zip(counts, lengths))   # stint trafia do próby w całości albo wcale
        assert len(s) >= min(lengths) * len(lengths)


def test_boot_same_samples_for_all_models_and_reproducible(monkeypatch):
    monkeypatch.setattr(M, "N_BOOT", 30)
    df = stints_frame([4, 6, 8])
    rng = np.random.default_rng(1)
    y, p1, p2 = rng.normal(size=18), rng.normal(size=18), rng.normal(size=18)
    mae = {"mae": lambda a, b: float(np.mean(np.abs(a - b)))}
    r1 = M.boot(df, y, {"a": p1, "b": p2, "a2": p1.copy()}, mae)
    r2 = M.boot(df, y, {"a": p1, "b": p2}, mae)
    assert np.array_equal(r1["a"]["mae"], r1["a2"]["mae"])     # ten sam model = te same próby
    assert np.array_equal(r1["a"]["mae"], r2["a"]["mae"])      # stałe ziarno = ten sam wynik
    assert np.array_equal(r1["b"]["mae"], r2["b"]["mae"])


def test_boot_undefined_metric_gives_nan(monkeypatch):
    monkeypatch.setattr(M, "N_BOOT", 5)
    df = stints_frame([3, 3])

    def needs_positive(yt, p):
        if yt.sum() == 0:
            raise ValueError
        return 1.0

    r = M.boot(df, np.zeros(6), {"m": np.zeros(6)}, {"ap": needs_positive})
    assert np.isnan(r["m"]["ap"]).all()


def test_persistence_uses_train_median_shift():
    ex = np.array([0.0, 0.1, 0.2, 0.3, 0.5, np.nan, 1.0])
    y = ex + 0.2
    y[5] = 0.7
    df = pl.DataFrame({"ex_now": ex})
    tr, te = np.arange(5), np.arange(5, 7)
    pred = M.persistence(df, y, tr, te)
    assert pred[1] == pytest.approx(1.2)                     # ex_now + mediana przyrostu z treningu
    assert pred[0] == pytest.approx(np.median(y[tr]))       # brak ex_now: mediana celu z treningu


def test_persistence_ignores_test_targets():
    df = pl.DataFrame({"ex_now": np.linspace(0, 1, 10)})
    y = df["ex_now"].to_numpy() + 0.1
    tr, te = np.arange(6), np.arange(6, 10)
    y2 = y.copy()
    y2[te] += 100
    assert np.array_equal(M.persistence(df, y, tr, te), M.persistence(df, y2, tr, te))


def test_prune_correlated_keeps_earlier_feature():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    df = pl.DataFrame({"b": 2 * a + rng.normal(0, 0.01, 200), "a": a, "c": rng.normal(size=200)})
    assert M.prune_correlated(df, ["b", "a", "c"]) == ["b", "c"]
    assert M.prune_correlated(df, ["a", "b", "c"]) == ["a", "c"]
