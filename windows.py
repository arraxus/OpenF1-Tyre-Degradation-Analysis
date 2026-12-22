from datetime import timedelta
import polars as pl
from config import (FUEL_START_KG, FUEL_LOSS_S, SC_PRE_LAPS, SC_BUFFER_LAPS, PIT_BUFFER_LAPS, YELLOW_MAX_S,
                    RAIN_BUFFER_MIN, SLOW_FACTOR, SLOW_SHARE, SLOW_MIN_CARS, MIN_LAP_SAMPLES, CORNER_SPEED_KMH,
                    GAP_CLIP_S, TRAFFIC_GAP_S, WEATHER_TOL_MIN)
from data_download import get_car_data, get_laps, get_stints, get_pit, get_weather, get_intervals, TS_FORMAT

DIAG = []  # wiersz na kierowcę i wyścig: ile okrążeń odpadło i dlaczego


def fuel_correction(laps, total_race_laps):
    # liniowe spalanie przez cały wyścig (nie przez dystans kierowcy, przy DNF byłby za krótki)
    burn = FUEL_START_KG / total_race_laps
    return laps.with_columns(
        (FUEL_START_KG - pl.col("lap_number") * burn).clip(0, FUEL_START_KG).alias("fuel_mass_kg")
    ).with_columns((pl.col("lap_duration") - pl.col("fuel_mass_kg") * FUEL_LOSS_S).alias("lap_time_corr"))


def sc_intervals(rc):
    # SC/VSC jako przedziały okrążeń: od "DEPLOYED" do "IN THIS LAP" (SC) / "ENDING" (VSC)
    if "category" not in rc.columns:
        return []
    out, start, last = [], None, None
    for r in rc.filter(pl.col("category").str.contains("(?i)safety")).sort("ts").iter_rows(named=True):
        msg, lap = (r.get("message") or "").upper(), r.get("lap_number")
        if lap is None:
            continue
        last = lap
        if "DEPLOYED" in msg and start is None:
            start = lap
        elif ("IN THIS LAP" in msg or "ENDING" in msg) and start is not None:
            out.append((start, lap))
            start = None
    if start is not None:
        out.append((start, last))
    return out


def neutral_laps(laps_list):
    # okrążenia, na których >= SLOW_SHARE kierowców jedzie > SLOW_FACTOR x własna mediana
    rows = []
    for laps in laps_list:
        d = laps.filter(pl.col("lap_duration").is_not_null())
        if d.height < 5:
            continue
        med = d["lap_duration"].median()
        rows += [(n, x > SLOW_FACTOR * med) for n, x in zip(d["lap_number"], d["lap_duration"])]
    if not rows:
        return []
    g = pl.DataFrame(rows, schema=["lap_number", "slow"], orient="row").group_by("lap_number").agg(
        pl.col("slow").mean().alias("share"), pl.len().alias("n"))
    return sorted(g.filter((pl.col("n") >= SLOW_MIN_CARS) & (pl.col("share") >= SLOW_SHARE))["lap_number"].to_list())


def lap_runs(laps):
    # kolejne numery okrążeń -> przedziały (start, koniec)
    out = []
    for n in laps:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return [tuple(r) for r in out]


def yellow_intervals(rc):
    # żółta flaga trwa do CLEAR/GREEN w tym samym sektorze, najdłużej YELLOW_MAX_S
    if "flag" not in rc.columns:
        return []
    ev = rc.sort("ts").select("ts", "flag", *[c for c in ("sector",) if c in rc.columns]).to_dicts()
    out = []
    for i, r in enumerate(ev):
        if r["flag"] not in ("YELLOW", "DOUBLE YELLOW") or r["ts"] is None:
            continue
        end = r["ts"] + timedelta(seconds=YELLOW_MAX_S)
        for q in ev[i + 1:]:
            if q["ts"] is not None and q["ts"] >= end:
                break
            if q["flag"] in ("CLEAR", "GREEN") and q.get("sector") == r.get("sector"):
                end = q["ts"]
                break
        out.append((r["ts"], end))
    return out


def rain_intervals(weather):
    # ciągi próbek z deszczem (przerwa > 3 min = nowy ciąg), przedłużone o RAIN_BUFFER_MIN
    if weather.is_empty() or "rainfall" not in weather.columns:
        return []
    ts = weather.filter(pl.col("rainfall").cast(pl.Float64, strict=False) > 0).sort("ts")["ts"].drop_nulls().to_list()
    out = []
    for t in ts:
        if out and t - out[-1][1] <= timedelta(minutes=3):
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b + timedelta(minutes=RAIN_BUFFER_MIN)) for a, b in out]


def lap_windows(laps):
    # {okrążenie: (start, koniec)}; bez lap_duration koniec = start następnego
    d = laps.sort("lap_number").with_columns(pl.col("date_start").str.to_datetime(format=TS_FORMAT, strict=False).alias("t0"))
    t0, dur, nums = d["t0"].to_list(), d["lap_duration"].to_list(), d["lap_number"].to_list()
    res = {}
    for i, n in enumerate(nums):
        if t0[i] is None:
            continue
        end = t0[i] + timedelta(seconds=dur[i]) if dur[i] is not None else (t0[i + 1] if i + 1 < len(nums) else None)
        if end is not None:
            res[n] = (t0[i], end)
    return res


def get_bad_laps(stints, rc, pit, laps, weather, slow):
    # okrążenia do odrzucenia wg powodu; kolejność kluczy = priorytet w diagnostyce
    why = {k: set() for k in ("out/in-lap", "pit +-buf", "SC/VSC", "tempo (SC)", "żółta flaga", "deszcz")}
    win = lap_windows(laps)
    overlap = lambda t0, t1: (n for n, (a, b) in win.items() if a < t1 and b > t0)
    for r in stints.iter_rows(named=True):
        why["out/in-lap"].update([r["lap_start"], r["lap_end"]])
    if not pit.is_empty():
        for lap in pit["lap_number"].drop_nulls().to_list():
            why["pit +-buf"].update(range(lap - PIT_BUFFER_LAPS, lap + PIT_BUFFER_LAPS + 1))
    if not rc.is_empty():
        iv = sc_intervals(rc)
        for s, e in iv:
            why["SC/VSC"].update(range(s - SC_PRE_LAPS, e + SC_BUFFER_LAPS + 1))
        if not iv and "category" in rc.columns:  # komunikaty SC bez pary: bufor wokół każdego
            for lap in rc.filter(pl.col("category").str.contains("(?i)safety"))["lap_number"].drop_nulls().to_list():
                why["SC/VSC"].update(range(lap - SC_BUFFER_LAPS, lap + SC_BUFFER_LAPS + 1))
        for t0, t1 in yellow_intervals(rc):
            why["żółta flaga"].update(overlap(t0, t1))
    for s, e in lap_runs(slow):
        why["tempo (SC)"].update(range(s - SC_PRE_LAPS, e + SC_BUFFER_LAPS + 1))
    for t0, t1 in rain_intervals(weather):
        why["deszcz"].update(overlap(t0, t1))
    for v in why.values():
        v.discard(None)
    return why


def assign_lap(samples, laps):
    # numer okrążenia każdej próbki: ostatni start okrążenia <= czas próbki (próbka równa startowi = nowe okrążenie);
    # próbka sprzed pierwszego startu lub bez czasu = brak numeru; wynik posortowany po ts
    starts = (laps.select(pl.col("lap_number").cast(pl.Int32), pl.col("date_start").str.to_datetime(format=TS_FORMAT, strict=False).alias("t"))
              .drop_nulls().sort("t", maintain_order=True))
    return samples.sort("ts", maintain_order=True).join_asof(starts, left_on="ts", right_on="t", strategy="backward").drop("t")


def stint_info(stints, last_lap):
    # mieszanka, numer stintu i wiek opony (z używanymi kompletami) dla każdego okrążenia
    rows = []
    for r in stints.iter_rows(named=True):
        age0 = r.get("tyre_age_at_start") or 0
        for lap in range(r["lap_start"], (r["lap_end"] or last_lap) + 1):
            rows.append((lap, r["stint_number"], r["compound"], lap - r["lap_start"] + 1 + age0))
    return pl.DataFrame(rows, orient="row", schema={"lap_number": pl.Int32, "stint_number": pl.Int32,
                                                    "compound": pl.Utf8, "tyre_life": pl.Int32}).unique("lap_number", keep="last")


def make_laps(car):
    # 16 cech telemetrii na okrążenie
    spd, thr, br, gear = pl.col("speed"), pl.col("throttle"), pl.col("brake"), pl.col("n_gear")
    corner = spd < CORNER_SPEED_KMH
    return (car.sort("ts").group_by("lap_number", maintain_order=True).agg(
        pl.len().alias("n_samples"),
        spd.mean().alias("speed_mean"), spd.std().alias("speed_std"), spd.max().alias("speed_max"),
        spd.quantile(0.1).alias("speed_p10"), corner.mean().alias("corner_frac"),
        spd.filter(corner).mean().alias("corner_speed"),
        pl.col("rpm").mean().alias("rpm_mean"), pl.col("rpm").std().alias("rpm_std"),
        thr.mean().alias("throttle_mean"), thr.std().alias("throttle_std"),
        (thr > 98).mean().alias("wot_pct"), ((thr > 5) & (thr <= 98)).mean().alias("part_throttle_pct"),
        (br > 0).mean().alias("brake_pct"), ((br > 0) & (br.shift(1, fill_value=0) <= 0)).sum().alias("brake_zones"),
        (pl.col("drs") >= 10).mean().alias("drs_pct"), (gear != gear.shift(1)).sum().alias("gear_changes"),
    ).filter(pl.col("n_samples") >= MIN_LAP_SAMPLES))


def lap_environment(sk, dn, laps, weather):
    # temperatura toru: ostatnia próbka przed końcem okrążenia; ruch: mediana odstępu i udział < TRAFFIC_GAP_S
    win = lap_windows(laps)
    base = pl.DataFrame({"lap_number": list(win), "t1": [v[1] for v in win.values()]},
                        schema={"lap_number": pl.Int32, "t1": pl.Datetime("us")}).sort("t1")
    if not weather.is_empty() and "track_temperature" in weather.columns:
        wt = weather.select("ts", pl.col("track_temperature").cast(pl.Float64, strict=False).alias("track_temp")).drop_nulls("ts").sort("ts")
        base = base.join_asof(wt, left_on="t1", right_on="ts", strategy="backward", tolerance=timedelta(minutes=WEATHER_TOL_MIN))
    else:
        base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("track_temp"))
    iv = get_intervals(sk, dn)
    if iv.is_empty():
        gap = pl.DataFrame(schema={"lap_number": pl.Int32, "gap_ahead": pl.Float64, "traffic_frac": pl.Float64})
    else:
        gap = assign_lap(iv, laps).drop_nulls("lap_number").group_by("lap_number").agg(
            pl.col("interval").median().clip(upper_bound=GAP_CLIP_S).alias("gap_ahead"),
            (pl.col("interval") < TRAFFIC_GAP_S).mean().alias("traffic_frac"))
    return base.select("lap_number", "track_temp").join(gap, on="lap_number", how="left")


def process_driver(sk, dn, rc, total_race_laps, slow):
    d = dict(session_key=sk, driver_number=dn, laps_api=0, status="ok")
    DIAG.append(d)
    car, laps, stints, pit = get_car_data(sk, dn), get_laps(sk, dn), get_stints(sk, dn), get_pit(sk, dn)
    for name, x in [("car_data", car), ("laps", laps), ("stints", stints)]:
        if x.is_empty():
            d["status"] = f"brak {name}"
            return pl.DataFrame()
    laps = fuel_correction(laps, total_race_laps).with_columns(pl.col("lap_number").cast(pl.Int32))
    weather = get_weather(sk)
    why = get_bad_laps(stints, rc, pit, laps, weather, slow)
    env = lap_environment(sk, dn, laps, weather)
    left = set(laps["lap_number"].to_list())
    d["laps_api"] = len(left)
    for k, v in why.items():
        d[k] = len(left & v)
        left -= v
    car = assign_lap(car, laps).filter(~pl.col("lap_number").is_in(list(set().union(*why.values()))))
    if car.is_empty():
        d["status"] = "po filtrach brak telemetrii"
        return pl.DataFrame()
    tel = make_laps(car)
    d["telemetria < min"] = len(left - set(tel["lap_number"].to_list()))
    out = (tel.join(stint_info(stints, laps["lap_number"].max()), on="lap_number", how="inner")
              .join(laps.select("lap_number", "lap_time_corr", "fuel_mass_kg"), on="lap_number", how="inner")
              .join(env, on="lap_number", how="left")
              .drop_nulls("lap_time_corr"))
    d["bez stintu/czasu"] = len(left & set(tel["lap_number"].to_list())) - out.height
    d["zostało"] = out.height
    if out.is_empty():
        d["status"] = "po filtrach brak okrążeń"
        return pl.DataFrame()
    return out.with_columns(pl.lit(sk).alias("session_key"), pl.lit(dn).alias("driver_number"))
