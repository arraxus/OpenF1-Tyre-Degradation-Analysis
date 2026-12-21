import numpy as np
import polars as pl
from config import (ROLL_LAPS, START_LAPS, MIN_STINT_LAPS, CLIFF_SLOPE_JUMP, CLIFF_MIN_PRE_SLOPE, CLIFF_CONFIRM_LAPS,
                    CLIFF_MIN_SSE_GAIN, CLIFF_WARMUP_LAPS, DIST_TOL, FUEL_LOSS_S, BASE_MAX_SPAN, BASE_FIRST, BASE_AGG,
                    CLIFF_MIN_LEVEL)

G = ["session_key", "driver_number", "stint_number"]
COMPOUNDS = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
STYLE = ["speed_mean", "speed_std", "speed_max", "speed_p10", "corner_frac", "corner_speed",
         "rpm_mean", "rpm_std", "throttle_mean", "throttle_std", "wot_pct", "part_throttle_pct",
         "brake_pct", "brake_zones", "drs_pct", "gear_changes"]
LAGS = ["ex_lag1", "ex_lag2", "ex_lag3"]
ENV = ["track_temp_dstart", "gap_ahead", "gap_ahead_roll", "traffic_frac", "traffic_roll"]

# wszystkie cechy okrążenia t liczone tylko z okrążeń <= t tego samego stintu
# okna i opóźnienia po wieku opony, nie po wierszach: luka po SC/żółtej fladze nie skleja okrążeń sprzed i po niej
idx = pl.int_range(pl.len()).over(G)
roll = lambda c: pl.col(c).rolling_mean_by("tyre_life", window_size=f"{ROLL_LAPS}i").over(G)
# baza stintu: okrążenia BASE_FIRST..START_LAPS-1 (domyślnie 3 pierwsze zachowane), średnia/mediana/minimum;
# zmienne modułu, żeby sensitivity.py mogło podmienić wariant bazy bez kopiowania funkcji
BASE = dict(first=BASE_FIRST, last=START_LAPS, agg=BASE_AGG)
# mediana/minimum tylko dla czasu okrążenia; telemetria i temperatura zawsze ze średniej z tych samych okrążeń
start_mean = lambda c: getattr(pl.when(idx.is_between(BASE["first"], BASE["last"] - 1)).then(pl.col(c)).otherwise(None),
                               BASE["agg"] if c == "lap_time_corr" else "mean")().over(G)
base_np = lambda y: float(getattr(np, BASE["agg"])(y[BASE["first"]:BASE["last"]]))


def add_style_features(df):
    # *_roll: średnia z 3 okrążeń; *_dstart: *_roll minus średnia z bazy stintu (od 3. okrążenia)
    df = df.with_columns([roll(c).alias(f"{c}_roll") for c in STYLE])
    return df.with_columns([pl.when(idx >= BASE["last"] - 1).then(pl.col(f"{c}_roll") - start_mean(c)).otherwise(None)
                            .alias(f"{c}_dstart") for c in STYLE])


def add_lag_features(df):
    # ex_now, ex_lag1-3: czas okrążenia t, t-1..t-3 (po wieku opony; odrzucone okrążenie = brak) minus baza stintu;
    # od 4. okrążenia, żeby baza nie zawierała t
    ref = pl.when(idx >= BASE["last"]).then(start_mean("lap_time_corr")).otherwise(None)
    for k in (1, 2, 3):
        prev = df.select(*G, pl.col("tyre_life") + k, pl.col("lap_time_corr").alias(f"_t{k}"))
        df = df.join(prev, on=G + ["tyre_life"], how="left", maintain_order="left")
    return df.with_columns([(pl.col(f"_t{k}") - ref).alias(f"ex_lag{k}") for k in (1, 2, 3)]
                           + [(pl.col("lap_time_corr") - ref).alias("ex_now")]).drop([f"_t{k}" for k in (1, 2, 3)])


def add_env_features(df):
    return df.with_columns(
        pl.when(idx >= BASE["last"] - 1).then(pl.col("track_temp") - start_mean("track_temp")).otherwise(None).alias("track_temp_dstart"),
        roll("gap_ahead").alias("gap_ahead_roll"), roll("traffic_frac").alias("traffic_roll"))


def fit_cliff(x, y, slope_jump=CLIFF_SLOPE_JUMP, confirm=CLIFF_CONFIRM_LAPS, min_gain=CLIFF_MIN_SSE_GAIN,
              min_level=CLIFF_MIN_LEVEL, base=None):
    # regresja kawałkami: y = a + b1*x + b2*max(x-k, 0); y po medianie z 3 okrążeń, bez okrążeń rozgrzewania
    ys = np.array([np.median(y[max(0, i - 1):i + 2]) for i in range(len(x))])[CLIFF_WARMUP_LAPS:]
    x = x[CLIFF_WARMUP_LAPS:]
    n = len(x)
    if n < 3 + confirm + 1:
        return dict(event=False, k=float("nan"), a=0.0, b1=0.0, b2=0.0, gain=0.0, ys=ys)
    sse = lambda A: (lambda b: (float(((ys - A @ b) ** 2).sum()), b))(np.linalg.lstsq(A, ys, rcond=None)[0])
    sse0 = sse(np.c_[np.ones(n), x])[0]
    best = min(((*sse(np.c_[np.ones(n), x, np.maximum(x - x[j], 0)]), j) for j in range(3, n - confirm)), key=lambda t: t[0])
    s, (a, b1, b2), j = best
    gain = (sse0 - s) / sse0 if sse0 > 1e-12 else 0.0
    event = bool(b2 >= slope_jump and b1 >= CLIFF_MIN_PRE_SLOPE and b1 + b2 > 0 and gain >= min_gain)
    if event and min_level is not None:
        # po klifie opona ma być wyraźnie wolniejsza od bazy stintu i od tempa sprzed klifu (odsiewa powrót do tempa)
        post = float(ys[j:].mean())
        event = post - base >= min_level and post > float(np.median(ys[:j]))
    return dict(event=event, k=float(x[j]), a=float(a), b1=float(b1), b2=float(b2), gain=gain, ys=ys)


def label_stints(df, **kw):
    # klif na poziomie stintu (bez klifu = cenzurowany) i baza stintu (domyślnie średnia z START_LAPS pierwszych okrążeń)
    rows = []
    for g in df.sort(G + ["tyre_life"]).partition_by(G, maintain_order=True):
        x, y = g["tyre_life"].to_numpy().astype(float), g["lap_time_corr"].to_numpy().astype(float)
        # baza z okrążeń rozrzuconych przez neutralizację nie jest tempem świeżej opony
        if len(x) < MIN_STINT_LAPS or x[START_LAPS - 1] - x[0] > BASE_MAX_SPAN:
            continue
        base = base_np(y)
        f = fit_cliff(x, y, base=base, **kw)
        rows.append({**{k: g[k][0] for k in G}, "stint_laps": len(x), "stint_last_age": int(x[-1]),
                     "event": f["event"], "cliff_age": int(f["k"]) if f["event"] else None,
                     "cliff_slope_jump": f["b2"], "base_s": base})
    return pl.DataFrame(rows, schema_overrides={"cliff_age": pl.Int64})


def add_labels(df, **kw):
    # excess_s (okrążenia bazy bez celu), okrążenia do klifu, znacznik okrążeń w klifie i po nim
    lab = label_stints(df, **kw)
    print(f"stinty z etykietą: {lab.height}, z klifem: {lab['event'].sum()} ({100 * lab['event'].mean():.0f}%)")
    return (df.sort(G + ["tyre_life"]).join(lab, on=G, how="inner", maintain_order="left")
              .with_columns(pl.when(idx >= BASE["last"]).then(pl.col("lap_time_corr") - pl.col("base_s")).otherwise(None).alias("excess_s"),
                            (pl.col("cliff_age") - pl.col("tyre_life")).alias("laps_to_cliff"),
                            (pl.col("event") & (pl.col("tyre_life") >= pl.col("cliff_age"))).alias("in_cliff")))


def make_forecast_frame(df, h):
    # wiersz = okrążenie t z gotową bazą (ex_now), cel = excess_s okrążenia t+h tego samego stintu (brak t+h = wiersz odpada)
    nxt = (df.select(G + ["tyre_life", "excess_s"]).with_columns(pl.col("tyre_life") - h)
             .rename({"excess_s": "target_f"}).drop_nulls("target_f"))
    return df.drop_nulls("ex_now").join(nxt, on=G + ["tyre_life"], how="inner")


def make_cliff_frame(df, h):
    # cel = 1, jeśli klif w okrążeniach t+1..t+h; okrążenia bez bazy, w klifie i po nim odpadają
    return df.drop_nulls("ex_now").filter(~pl.col("in_cliff")).with_columns(
        pl.col("laps_to_cliff").is_between(1, h).fill_null(False).cast(pl.Int8).alias("target_c"))


def drop_misaligned(df):
    # speed_mean * czas = długość toru; odchylenie > DIST_TOL od mediany toru = telemetria z innego okrążenia
    x = pl.col("speed_mean") * (pl.col("lap_time_corr") + pl.col("fuel_mass_kg") * FUEL_LOSS_S)
    ok = (x / x.median().over("session_key") - 1).abs() <= DIST_TOL
    print(f"odrzucono okrążeń z niedopasowaną telemetrią: {df.height - df.filter(ok).height}")
    return df.filter(ok)


def build_feature_matrix(df):
    df = drop_misaligned(df).filter(pl.col("compound").is_in(list(COMPOUNDS))).sort(G + ["tyre_life"])
    df = df.with_columns(pl.col("compound").replace_strict(COMPOUNDS, return_dtype=pl.Int8).alias("compound_code"))
    return add_labels(add_env_features(add_lag_features(add_style_features(df))))
