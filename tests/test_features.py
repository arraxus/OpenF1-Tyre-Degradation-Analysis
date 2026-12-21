# testy kluczowych własności features.py na sztucznym stincie: przyczynowość cech, luki po SC, ramki zadań
import sys
from pathlib import Path
import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features as F


def stint(ages, slope=0.05, cliff_at=None, stint_number=1, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for a in ages:
        t = 90 + slope * a + (0.5 * (a - cliff_at) if cliff_at and a > cliff_at else 0) + rng.normal(0, noise)
        r = {"session_key": 1, "driver_number": 44, "stint_number": stint_number, "tyre_life": a, "lap_time_corr": t,
             "compound": "MEDIUM", "fuel_mass_kg": 0.0, "speed_mean": 5000 / t * 3.6, "track_temp": 40.0,
             "gap_ahead": 2.0, "traffic_frac": 0.1}
        rows.append(r | {c: float(a) for c in F.STYLE if c != "speed_mean"})
    return pl.DataFrame(rows)


def test_lags_follow_tyre_age_not_rows():
    out = F.build_feature_matrix(stint([2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16, 17]))
    r = out.filter(pl.col("tyre_life") == 11).row(0, named=True)
    assert r["ex_lag1"] is None and r["ex_lag2"] is None and r["ex_lag3"] is None  # okrążenia 8-10 odrzucone
    r = out.filter(pl.col("tyre_life") == 13).row(0, named=True)
    t = dict(zip(out["tyre_life"], out["lap_time_corr"]))
    assert r["ex_lag1"] == pytest.approx(t[12] - r["base_s"]) and r["ex_lag3"] is None


def test_features_do_not_use_future_laps():
    df = stint(range(2, 25), noise=0.05)
    base = F.build_feature_matrix(df)
    # zmiana czasu okrążenia o wieku 20 nie może zmienić cech okrążeń o wieku < 20
    late = F.build_feature_matrix(df.with_columns(pl.when(pl.col("tyre_life") == 20).then(pl.col("lap_time_corr") + 5)
                                                  .otherwise(pl.col("lap_time_corr")).alias("lap_time_corr")))
    cols = ["ex_now", "ex_lag1", "ex_lag2", "ex_lag3", "speed_mean_roll", "speed_mean_dstart"]
    a = base.filter(pl.col("tyre_life") < 20).select(cols)
    b = late.filter(pl.col("tyre_life") < 20).select(cols)
    assert a.equals(b)


def test_base_and_excess_use_first_three_laps():
    out = F.build_feature_matrix(stint(range(2, 20)))
    t = out.sort("tyre_life")["lap_time_corr"].to_numpy()
    assert out["base_s"][0] == pytest.approx(t[:3].mean())
    assert out.filter(pl.col("tyre_life") < 5)["excess_s"].null_count() == 3


def test_scattered_base_drops_stint():
    out = F.build_feature_matrix(pl.concat([stint(range(2, 20)), stint([2, 3, 9] + list(range(10, 20)), stint_number=2)]))
    assert out["stint_number"].unique().to_list() == [1]


def test_forecast_frame_starts_with_known_excess_and_target_is_t_plus_h():
    out = F.build_feature_matrix(stint(range(2, 20)))
    ff = F.make_forecast_frame(out, 3)
    assert ff["ex_now"].null_count() == 0 and ff["tyre_life"].min() == 5
    ex = dict(zip(out["tyre_life"], out["excess_s"]))
    assert all(r["target_f"] == pytest.approx(ex[r["tyre_life"] + 3]) for r in ff.iter_rows(named=True))


def test_fit_cliff_finds_slope_change():
    x = np.arange(2, 30, dtype=float)
    y = 90 + 0.03 * x + np.where(x > 20, 0.6 * (x - 20), 0)
    f = F.fit_cliff(x, y)
    assert f["event"] and abs(f["k"] - 20) <= 1


def test_cliff_frame_drops_laps_from_cliff_on():
    out = F.build_feature_matrix(stint(range(2, 30), slope=0.03, cliff_at=20))
    cf = F.make_cliff_frame(out, 5)
    age = int(out["cliff_age"][0])
    assert cf["tyre_life"].max() < age
    assert cf.filter(pl.col("target_c") == 1)["tyre_life"].to_list() == list(range(age - 5, age))
