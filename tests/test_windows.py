# testy windows.py na sztucznych danych: paliwo, przedziały SC/VSC, żółte flagi, deszcz, neutralizacja po tempie,
# przypisanie próbek do okrążeń, agregacja telemetrii, wiek opony, pogoda i ruch na okrążenie
import bisect
import sys
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import windows as W
from config import FUEL_START_KG, FUEL_LOSS_S, MIN_LAP_SAMPLES, YELLOW_MAX_S, RAIN_BUFFER_MIN, SC_BUFFER_LAPS
from data_download import TS_FORMAT

T0 = datetime(2025, 3, 16, 4, 0, 0)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f") + "+00:00"


def laps_df(starts, durs, first=1):
    # okrążenia w formacie OpenF1: date_start jako tekst, lap_duration w s
    return pl.DataFrame({"lap_number": list(range(first, first + len(starts))), "date_start": [iso(t) for t in starts],
                         "lap_duration": durs}, schema={"lap_number": pl.Int32, "date_start": pl.Utf8, "lap_duration": pl.Float64})


def rc_df(rows):
    # komunikaty dyrekcji: (sekunda od T0, kategoria, komunikat, okrążenie, flaga, sektor)
    return pl.DataFrame([{"ts": T0 + timedelta(seconds=s), "category": c, "message": m, "lap_number": l, "flag": f, "sector": sec}
                         for s, c, m, l, f, sec in rows],
                        schema={"ts": pl.Datetime("us"), "category": pl.Utf8, "message": pl.Utf8, "lap_number": pl.Int64,
                                "flag": pl.Utf8, "sector": pl.Int64})


# --- korekta paliwa ---

def test_fuel_correction_linear_and_zero_at_finish():
    laps = pl.DataFrame({"lap_number": [1, 25, 50], "lap_duration": [95.0, 94.0, 93.0]})
    out = W.fuel_correction(laps, 50)
    assert out["fuel_mass_kg"].to_list() == pytest.approx([FUEL_START_KG * 49 / 50, FUEL_START_KG / 2, 0.0])
    assert out["lap_time_corr"].to_list() == pytest.approx([95 - 98 * FUEL_LOSS_S, 94 - 50 * FUEL_LOSS_S, 93.0])


def test_fuel_correction_uses_race_length_not_driver_distance():
    # kierowca odpada po 30 z 50 okrążeń: na 30. okrążeniu ma jeszcze 40% paliwa, nie zero
    laps = pl.DataFrame({"lap_number": list(range(1, 31)), "lap_duration": [90.0] * 30})
    out = W.fuel_correction(laps, 50)
    assert out["fuel_mass_kg"][-1] == pytest.approx(0.4 * FUEL_START_KG)


def test_fuel_correction_clipped_after_scheduled_finish():
    # okrążenie poza dystansem (np. zdublowany lider skraca wyścig) nie daje ujemnej masy
    out = W.fuel_correction(pl.DataFrame({"lap_number": [52], "lap_duration": [90.0]}), 50)
    assert out["fuel_mass_kg"][0] == 0.0


# --- SC/VSC z komunikatów ---

def test_sc_intervals_pairs_sc_and_vsc():
    rc = rc_df([(0, "SafetyCar", "SAFETY CAR DEPLOYED", 10, None, None),
                (60, "Flag", "GREEN LIGHT - PIT EXIT OPEN", 11, "GREEN", None),
                (120, "SafetyCar", "SAFETY CAR IN THIS LAP", 13, None, None),
                (600, "SafetyCar", "VIRTUAL SAFETY CAR DEPLOYED", 20, None, None),
                (700, "SafetyCar", "VIRTUAL SAFETY CAR ENDING", 21, None, None)])
    assert W.sc_intervals(rc) == [(10, 13), (20, 21)]


def test_sc_intervals_unclosed_ends_at_last_safety_message():
    rc = rc_df([(0, "SafetyCar", "SAFETY CAR DEPLOYED", 30, None, None),
                (90, "SafetyCar", "SAFETY CAR DEPLOYED", 31, None, None),  # powtórzony komunikat nie otwiera nowego
                (180, "SafetyCar", "SAFETY CAR THROUGH THE PIT LANE", 32, None, None)])
    assert W.sc_intervals(rc) == [(30, 32)]


def test_sc_intervals_ignores_missing_lap_and_missing_column():
    rc = rc_df([(0, "SafetyCar", "SAFETY CAR DEPLOYED", None, None, None)])
    assert W.sc_intervals(rc) == []
    assert W.sc_intervals(pl.DataFrame({"ts": [T0], "message": ["X"]})) == []


# --- neutralizacja po tempie ---

def drivers(n_drivers, slow_laps, n_laps=12):
    # slow_laps: {okrążenie: liczba wolnych kierowców}; wolne okrążenie 120 s > 1,2 x 90 s
    out = []
    for d in range(n_drivers):
        dur = [120.0 if d < slow_laps.get(l, 0) else 90.0 for l in range(1, n_laps + 1)]
        out.append(pl.DataFrame({"lap_number": list(range(1, n_laps + 1)), "lap_duration": dur}))
    return out


def test_neutral_laps_share_threshold():
    # 6 aut: 6/6 i 5/6 (83%) wolnych = neutralizacja, 4/6 (67%) nie
    assert W.neutral_laps(drivers(6, {5: 6, 7: 4, 9: 5})) == [5, 9]


def test_neutral_laps_needs_min_cars():
    assert W.neutral_laps(drivers(4, {5: 4})) == []


def test_neutral_laps_skips_drivers_with_few_laps():
    short = pl.DataFrame({"lap_number": [1, 2, 3], "lap_duration": [90.0, 90.0, 90.0]})
    assert W.neutral_laps(drivers(5, {5: 5}) + [short]) == [5]


def test_lap_runs():
    assert W.lap_runs([3, 4, 5, 9, 11, 12]) == [(3, 5), (9, 9), (11, 12)]


# --- żółte flagi ---

def test_yellow_ends_at_clear_in_same_sector():
    rc = rc_df([(0, "Flag", "YELLOW IN TRACK SECTOR 3", 5, "YELLOW", 3),
                (30, "Flag", "CLEAR IN TRACK SECTOR 5", 5, "CLEAR", 5),  # inny sektor: nie kończy
                (60, "Flag", "CLEAR IN TRACK SECTOR 3", 5, "CLEAR", 3)])
    assert W.yellow_intervals(rc) == [(T0, T0 + timedelta(seconds=60))]


def test_yellow_without_clear_capped():
    rc = rc_df([(0, "Flag", "DOUBLE YELLOW IN TRACK SECTOR 7", 5, "DOUBLE YELLOW", 7),
                (YELLOW_MAX_S + 50, "Flag", "CLEAR IN TRACK SECTOR 7", 9, "CLEAR", 7)])  # za późno
    assert W.yellow_intervals(rc) == [(T0, T0 + timedelta(seconds=YELLOW_MAX_S))]


# --- deszcz ---

def test_rain_intervals_merge_and_buffer():
    mins = [0, 1, 2, 5, 15, 30]
    rain = [1, 1, 1, 1, 0, 1]  # przerwa dokładnie 3 min (2 -> 5) łączy, 5 -> 30 to nowy ciąg
    w = pl.DataFrame({"ts": [T0 + timedelta(minutes=m) for m in mins], "rainfall": rain})
    buf = timedelta(minutes=RAIN_BUFFER_MIN)
    assert W.rain_intervals(w) == [(T0, T0 + timedelta(minutes=5) + buf),
                                   (T0 + timedelta(minutes=30), T0 + timedelta(minutes=30) + buf)]


def test_rain_intervals_dry_or_empty():
    w = pl.DataFrame({"ts": [T0], "rainfall": [0]})
    assert W.rain_intervals(w) == [] and W.rain_intervals(pl.DataFrame()) == []


# --- okna czasowe okrążeń i przypisanie próbek ---

def test_lap_windows_missing_duration_uses_next_start():
    laps = laps_df([T0, T0 + timedelta(seconds=100), T0 + timedelta(seconds=190)], [90.0, None, None])
    win = W.lap_windows(laps)
    assert win[1] == (T0, T0 + timedelta(seconds=90))
    assert win[2] == (T0 + timedelta(seconds=100), T0 + timedelta(seconds=190))
    assert 3 not in win  # ostatnie okrążenie bez czasu i bez następnego: brak końca


def test_assign_lap_boundaries():
    laps = laps_df([T0, T0 + timedelta(seconds=90)], [90.0, 90.0])
    ts = [T0 - timedelta(seconds=1), T0, T0 + timedelta(seconds=89, microseconds=999999),
          T0 + timedelta(seconds=90), T0 + timedelta(seconds=500)]
    out = W.assign_lap(pl.DataFrame({"ts": ts}, schema={"ts": pl.Datetime("us")}), laps)
    # próbka przed startem 1. okrążenia: brak numeru; próbka równa startowi należy do nowego okrążenia (bisect_right)
    assert out["lap_number"].to_list() == [None, 1, 1, 2, 2]


def test_ts_format_parses_openf1_dates():
    s = pl.Series(["2025-03-16T04:03:22.123000+00:00", "2025-03-16T04:03:22+00:00"])
    assert s.str.to_datetime(format=TS_FORMAT, strict=False).null_count() == 0


# --- odrzucanie okrążeń ---

def test_get_bad_laps_reasons():
    laps = laps_df([T0 + timedelta(seconds=90 * i) for i in range(30)], [90.0] * 30)
    stints = pl.DataFrame({"stint_number": [1, 2], "lap_start": [1, 11], "lap_end": [10, 30]})
    pit = pl.DataFrame({"lap_number": [10]})
    rc = rc_df([(90 * 11, "SafetyCar", "SAFETY CAR DEPLOYED", 12, None, None),
                (90 * 13, "SafetyCar", "SAFETY CAR IN THIS LAP", 13, None, None),
                (90 * 24 + 10, "Flag", "YELLOW IN TRACK SECTOR 2", 25, "YELLOW", 2),
                (90 * 24 + 40, "Flag", "CLEAR IN TRACK SECTOR 2", 25, "CLEAR", 2)])
    why = W.get_bad_laps(stints, rc, pit, laps, pl.DataFrame(), slow=[20])
    assert why["out/in-lap"] == {1, 10, 11, 30}
    assert why["pit +-buf"] == {9, 10, 11}
    assert why["SC/VSC"] == set(range(11, 16))   # 12-13, 1 przed i 2 po
    assert why["tempo (SC)"] == set(range(19, 23))
    assert why["żółta flaga"] == {25}
    assert why["deszcz"] == set()


def test_get_bad_laps_unpaired_sc_message_gets_buffer():
    laps = laps_df([T0 + timedelta(seconds=90 * i) for i in range(30)], [90.0] * 30)
    stints = pl.DataFrame({"stint_number": [1], "lap_start": [1], "lap_end": [30]})
    rc = rc_df([(0, "SafetyCar", "SAFETY CAR IN THIS LAP", 15, None, None)])  # koniec bez DEPLOYED
    why = W.get_bad_laps(stints, rc, pl.DataFrame(), laps, pl.DataFrame(), slow=[])
    assert why["SC/VSC"] == set(range(15 - SC_BUFFER_LAPS, 15 + SC_BUFFER_LAPS + 1))


# --- wiek opony ---

def test_stint_info_used_set_and_open_last_stint():
    stints = pl.DataFrame({"stint_number": [1, 2], "compound": ["SOFT", "HARD"], "lap_start": [1, 20],
                           "lap_end": [20, None], "tyre_age_at_start": [3, 0]})
    out = W.stint_info(stints, last_lap=50).sort("lap_number")
    r = {x["lap_number"]: x for x in out.iter_rows(named=True)}
    assert r[1]["tyre_life"] == 4 and r[1]["compound"] == "SOFT"   # używany komplet: wiek 3 na starcie
    assert r[20]["stint_number"] == 2 and r[20]["tyre_life"] == 1   # wspólne okrążenie: wygrywa nowszy stint
    assert out["lap_number"].max() == 50 and r[50]["tyre_life"] == 31


# --- agregacja telemetrii ---

def car_lap(lap, n):
    # okrążenie z n próbkami o znanych udziałach (dla n = 120)
    q = n // 4
    rows = []
    for i in range(n):
        rows.append({"ts": T0 + timedelta(seconds=lap * 100 + i * 0.27), "lap_number": lap,
                     "speed": 100.0 if i < q else 300.0,
                     "throttle": 100.0 if i < 2 * q else (50.0 if i < 3 * q else 0.0),
                     "brake": 100 if (10 <= i < 15 or 40 <= i < 45) else 0,
                     "n_gear": 3 if i < q else 8,
                     "rpm": 10000.0,
                     "drs": 0 if i < 2 * q else (8 if i < 3 * q else 12)})
    return rows


def test_make_laps_aggregates_and_drops_short_laps():
    car = pl.DataFrame(car_lap(1, 120) + car_lap(2, MIN_LAP_SAMPLES - 1))
    out = W.make_laps(car)
    assert out["lap_number"].to_list() == [1]  # okrążenie 2 ma za mało próbek
    r = out.row(0, named=True)
    assert r["n_samples"] == 120
    assert r["corner_frac"] == pytest.approx(0.25) and r["corner_speed"] == pytest.approx(100.0)
    assert r["speed_max"] == 300.0
    assert r["wot_pct"] == pytest.approx(0.5) and r["part_throttle_pct"] == pytest.approx(0.25)
    assert r["brake_pct"] == pytest.approx(10 / 120) and r["brake_zones"] == 2
    assert r["drs_pct"] == pytest.approx(0.25)  # DRS liczy się od wartości 10; 8 = dostępny, nieotwarty
    assert r["gear_changes"] == 1


def test_make_laps_does_not_mix_laps():
    # strefa hamowania na granicy okrążeń: hamowanie od początku okrążenia 2 to nowa strefa
    a, b = car_lap(1, 120), car_lap(2, 120)
    for r in a[-5:] + b[:5]:
        r["brake"] = 100
    out = W.make_laps(pl.DataFrame(a + b)).sort("lap_number")
    assert out["brake_zones"].to_list() == [3, 3]


# --- otoczenie: temperatura toru i ruch ---

def test_lap_environment_asof_and_traffic(monkeypatch):
    laps = laps_df([T0, T0 + timedelta(seconds=90), T0 + timedelta(minutes=20)], [90.0, 90.0, 90.0])
    weather = pl.DataFrame({"ts": [T0 - timedelta(minutes=1), T0 + timedelta(seconds=60), T0 + timedelta(seconds=100)],
                            "track_temperature": [35.0, 40.0, 50.0]})
    iv = pl.DataFrame({"ts": [T0 + timedelta(seconds=s) for s in (10, 40, 70, 100, 130, 160)],
                       "interval": [0.5, 0.8, 3.0, 15.0, 20.0, 25.0]})
    monkeypatch.setattr(W, "get_intervals", lambda sk, dn: iv)
    out = {r["lap_number"]: r for r in W.lap_environment(1, 44, laps, weather).iter_rows(named=True)}
    assert out[1]["track_temp"] == 40.0   # ostatnia próbka przed końcem okrążenia, nie późniejsza (50)
    assert out[2]["track_temp"] == 50.0
    assert out[3]["track_temp"] is None   # najnowsza próbka starsza niż WEATHER_TOL_MIN
    assert out[1]["gap_ahead"] == 0.8 and out[1]["traffic_frac"] == pytest.approx(2 / 3)
    assert out[2]["gap_ahead"] == 10.0 and out[2]["traffic_frac"] == 0.0  # mediana 20 s obcięta do GAP_CLIP_S
    assert out[3]["gap_ahead"] is None


def test_lap_environment_without_weather_or_intervals(monkeypatch):
    laps = laps_df([T0, T0 + timedelta(seconds=90)], [90.0, 90.0])
    monkeypatch.setattr(W, "get_intervals", lambda sk, dn: pl.DataFrame())
    out = W.lap_environment(1, 44, laps, pl.DataFrame())
    assert out.height == 2 and out["track_temp"].null_count() == 2 and out["gap_ahead"].null_count() == 2


def test_assign_lap_matches_bisect_reference():
    # wersja odniesienia: wyszukiwanie binarne próbka po próbce; losowe próbki, granice okrążeń, braki, powtórzony start
    rng = np.random.default_rng(0)
    starts = [T0 + timedelta(seconds=90 * i) for i in range(20)]
    laps = laps_df(starts, [90.0] * 20).with_columns(
        pl.when(pl.col("lap_number") == 7).then(None).when(pl.col("lap_number") == 12).then(pl.lit(iso(starts[10])))
        .otherwise(pl.col("date_start")).alias("date_start"))
    ts = [T0 + timedelta(microseconds=int(u)) for u in rng.integers(-60e6, 1900e6, 5000)] + starts
    ts += [t - timedelta(microseconds=1) for t in starts] + [None] * 5
    ts = [ts[i] for i in rng.permutation(len(ts))]
    ok = sorted((datetime.fromisoformat(d).replace(tzinfo=None), n) for n, d in zip(laps["lap_number"], laps["date_start"]) if d)
    find = lambda t: (lambda i: ok[i][1] if i >= 0 else None)(bisect.bisect_right([s for s, _ in ok], t) - 1) if t else None
    out = W.assign_lap(pl.DataFrame({"ts": ts}, schema={"ts": pl.Datetime("us")}).with_row_index(), laps)
    assert out.height == len(ts) and out.schema["lap_number"] == pl.Int32
    assert out.sort("index")["lap_number"].to_list() == [find(t) for t in ts]
