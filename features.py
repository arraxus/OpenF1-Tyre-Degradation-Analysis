import numpy as np
import polars as pl
from config import (ROLL_LAPS, START_LAPS, MIN_STINT_LAPS, CLIFF_SLOPE_JUMP, CLIFF_CONFIRM_LAPS,
                    CLIFF_MIN_SSE_GAIN, CLIFF_WARMUP_LAPS, DIST_TOL, FUEL_LOSS_S, CLIFF_MIN_PRE_SLOPE, METADATA_EXCLUDE)

G = ["session_key", "driver_number", "stint_number"]
COMPOUNDS = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
STYLE = ["speed_mean", "speed_std", "speed_max", "speed_p10", "corner_frac", "corner_speed",
         "rpm_mean", "rpm_std", "throttle_mean", "throttle_std", "wot_pct", "part_throttle_pct",
         "brake_pct", "brake_zones", "drs_pct", "gear_changes"]


def add_style_features(df):
    # tylko przyczynowe: średnia krocząca z bieżącego i poprzednich okrążeń oraz odchylenie od pierwszych okrążeń stintu
    idx = pl.int_range(pl.len()).over(G)
    roll = [pl.col(c).rolling_mean(ROLL_LAPS, min_samples=1).over(G).alias(f"{c}_roll") for c in STYLE]
    df = df.with_columns(roll)
    delta = []
    for c in STYLE:
        start = pl.when(idx < START_LAPS).then(pl.col(c)).otherwise(None).mean().over(G)
        delta.append(pl.when(idx >= START_LAPS - 1).then(pl.col(f"{c}_roll") - start)
                     .otherwise(None).alias(f"{c}_dstart"))
    return df.with_columns(delta)


LAGS = ["ex_lag1", "ex_lag2", "ex_lag3"]


def add_lag_features(df):
    # przyczynowe opóźnione nadwyżki: czas okrążenia t-k minus średnia z pierwszych START_LAPS okrążeń stintu
    # (ten sam punkt odniesienia co excess_s; punkt odniesienia
    # dostępny dopiero od okrążenia START_LAPS, żeby nie zawierał czasu bieżącego okrążenia = celu)
    idx = pl.int_range(pl.len()).over(G)
    ref = pl.when(idx < START_LAPS).then(pl.col("lap_time_corr")).otherwise(None).mean().over(G)
    ref = pl.when(idx >= START_LAPS).then(ref).otherwise(None)
    return df.with_columns([(pl.col("lap_time_corr").shift(k).over(G) - ref).alias(f"ex_lag{k}") for k in (1, 2, 3)]
                           + [(pl.col("lap_time_corr") - ref).alias("ex_now")])  # ex_now: tylko do diagnostyki Bres


ENV = ["track_temp_dstart", "gap_ahead", "gap_ahead_roll", "traffic_frac", "traffic_roll"]


def add_env_features(df):
    # przyczynowe: zmiana temperatury toru od początku stintu oraz bieżący i uśredniony (3 okr.) ruch
    idx = pl.int_range(pl.len()).over(G)
    start = pl.when(idx < START_LAPS).then(pl.col("track_temp")).otherwise(None).mean().over(G)
    roll = lambda c: pl.col(c).rolling_mean(ROLL_LAPS, min_samples=1).over(G)
    return df.with_columns(
        pl.when(idx >= START_LAPS - 1).then(pl.col("track_temp") - start).otherwise(None).alias("track_temp_dstart"),
        roll("gap_ahead").alias("gap_ahead_roll"), roll("traffic_frac").alias("traffic_roll"))


def make_cliff_frame(df, h):
    # ostrzeganie: wiersz = okrążenie t przed cliffem; cel = 1, jeśli cliff przypada w okrążeniach t+1..t+h
    # (okrążenia w cliffie i po nim odpadają; stinty cenzurowane i okrążenia daleko przed cliffem = 0)
    return (df.filter(~pl.col("in_cliff"))
              .with_columns(pl.col("laps_to_cliff").is_between(1, h).fill_null(False).cast(pl.Int8).alias("target_c")))


def make_forecast_frame(df, h):
    # prognoza: wiersz = okrążenie t (cechy znane po jego zakończeniu), cel = excess_s tego samego stintu w okrążeniu t+h
    # (dokładnie h okrążeń wieku opony dalej; brak okrążenia t+h po filtrach = wiersz odpada)
    nxt = df.select(G + ["tyre_life", "excess_s"]).with_columns((pl.col("tyre_life") - h).alias("tyre_life")) \
            .rename({"excess_s": "target_f"}).drop_nulls("target_f")
    return df.join(nxt, on=G + ["tyre_life"], how="inner")


def fit_cliff(x, y, slope_jump=CLIFF_SLOPE_JUMP, confirm=CLIFF_CONFIRM_LAPS, min_gain=CLIFF_MIN_SSE_GAIN):
    # regresja kawałkami (ciągła, jedno załamanie): y = a + b1*x + b2*max(x-k, 0), k = wiek opony przy załamaniu
    # y wygładzone medianą z 3 okrążeń; pierwsze CLIFF_WARMUP_LAPS okrążeń stintu (rozgrzanie) poza dopasowaniem;
    # cliff = przyspieszenie degradacji, więc przed załamaniem czas nie może wyraźnie maleć (b1 >= CLIFF_MIN_PRE_SLOPE)
    ys = np.array([np.median(y[max(0, i - 1):i + 2]) for i in range(len(x))])[CLIFF_WARMUP_LAPS:]
    x = x[CLIFF_WARMUP_LAPS:]
    n = len(x)
    if n < 3 + confirm + 1:
        return dict(event=False, k=float("nan"), a=0.0, b1=0.0, b2=0.0, gain=0.0, ys=ys)
    A = np.c_[np.ones(n), x]
    sse0 = float(((ys - A @ np.linalg.lstsq(A, ys, rcond=None)[0]) ** 2).sum())
    best = None
    for j in range(3, n - confirm):
        A = np.c_[np.ones(n), x, np.maximum(x - x[j], 0)]
        beta = np.linalg.lstsq(A, ys, rcond=None)[0]
        sse = float(((ys - A @ beta) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, j, beta)
    sse, j, (a, b1, b2) = best
    gain = (sse0 - sse) / sse0 if sse0 > 1e-12 else 0.0
    event = bool(b2 >= slope_jump and b1 >= CLIFF_MIN_PRE_SLOPE and b1 + b2 > 0 and gain >= min_gain)
    return dict(event=event, k=float(x[j]), a=float(a), b1=float(b1), b2=float(b2), gain=gain, ys=ys)


def label_stints(df, **kw):
    # etykieta cliffa na poziomie stintu; stinty bez załamania są cenzurowane (event=False)
    rows = []
    for g in df.sort(G + ["tyre_life"]).partition_by(G, maintain_order=True):
        x = g["tyre_life"].to_numpy().astype(float)
        y = g["lap_time_corr"].to_numpy().astype(float)
        if len(x) < MIN_STINT_LAPS:
            continue
        f = fit_cliff(x, y, **kw)
        # tempo bazowe = średnia z pierwszych START_LAPS zachowanych okrążeń stintu (przyczynowe, jak ex_*)
        base = float(np.mean(y[:START_LAPS]))
        rows.append({**{k: g[k][0] for k in G}, "stint_laps": len(x), "stint_last_age": int(x[-1]),
                     "event": f["event"], "cliff_age": int(f["k"]) if f["event"] else None,
                     "cliff_slope_jump": f["b2"], "base_s": base})
    return pl.DataFrame(rows, schema_overrides={"cliff_age": pl.Int64})


def add_labels(df, **kw):
    # do każdego okrążenia: nadwyżka nad bazą stintu (zadanie a) i liczba okrążeń do cliffa (zadanie b)
    lab = label_stints(df, **kw)
    short = df.select(G).unique().height - lab.height
    print(f"stinty z etykietą: {lab.height} (pominięto {short} za krótkich, < {MIN_STINT_LAPS} okrążeń), "
          f"z cliffem: {lab['event'].sum()} ({100 * lab['event'].mean():.0f}%), reszta cenzurowana")
    idx = pl.int_range(pl.len()).over(G)
    return (df.sort(G + ["tyre_life"]).join(lab, on=G, how="inner", maintain_order="left")
              .with_columns(pl.when(idx >= START_LAPS).then(pl.col("lap_time_corr") - pl.col("base_s"))
                            .otherwise(None).alias("excess_s"),  # okrążenia bazy nie mają celu
                            (pl.col("cliff_age") - pl.col("tyre_life")).alias("laps_to_cliff"),
                            (pl.col("event") & (pl.col("tyre_life") >= pl.col("cliff_age"))).alias("in_cliff")))


def cliff_sensitivity(df, jumps=(0.05, 0.10, 0.15, 0.20, 0.30)):
    # ile stintów dostaje cliff i w jakim wieku przy różnych progach nachylenia
    for s in jumps:
        lab = label_stints(df, slope_jump=s)
        ages = lab.filter(pl.col("event"))["cliff_age"]
        print(f"próg {s:.2f} s/okr.: cliff w {lab['event'].sum()}/{lab.height} stintów, "
              f"mediana wieku {ages.median() if len(ages) else None}")
    confirm_sensitivity(df)


def confirm_sensitivity(df, confirms=(3, 4, 5, 6)):
    # efekt brzegowy etykiety: najbliższe dozwolone położenie załamania to confirm okrążeń przed końcem stintu,
    # więc "ogon" = dystans do końca <= confirm + 1 (dwa najbliższe dozwolone położenia)
    for c in confirms:
        ev = label_stints(df, confirm=c).filter(pl.col("event"))
        d = ev["stint_last_age"] - ev["cliff_age"]
        if not ev.height:
            print(f"confirm={c}: brak cliffów")
            continue
        print(f"confirm={c}: cliff w {ev.height} stintach, w ogonie (<= {c + 1} okr. do końca) {int((d <= c + 1).sum())} "
              f"({100 * float((d <= c + 1).mean()):.0f}%), mediana dystansu do końca {d.median()}, mediana wieku {ev['cliff_age'].median()}")


def drop_misaligned(df):
    # speed_mean * czas okrążenia = długość toru; odchylenie > DIST_TOL od mediany toru = telemetria nie pasuje do okrążenia
    x = pl.col("speed_mean") * (pl.col("lap_time_corr") + pl.col("fuel_mass_kg") * FUEL_LOSS_S)
    dev = (x / x.median().over("session_key") - 1).abs()
    d = df.with_columns(dev.alias("_dev"))
    bad = d.filter(pl.col("_dev") > DIST_TOL)
    if bad.height:
        print(f"odrzucono okrążeń z niedopasowaną telemetrią (dystans > {DIST_TOL:.0%} od mediany toru): {bad.height}, "
              f"{bad.group_by('gp_name').len().sort('gp_name').rows()}")
    return d.filter(pl.col("_dev") <= DIST_TOL).drop("_dev")


def build_feature_matrix(df):
    df = drop_misaligned(df)
    wet = df.filter(~pl.col("compound").is_in(list(COMPOUNDS)))
    if wet.height:
        print(f"odrzucono okrążeń na oponach innych niż SOFT/MEDIUM/HARD: {wet.height} "
              f"({wet.group_by('compound').len().sort('compound').rows()}; GP: {sorted(wet['gp_name'].unique().to_list()) if 'gp_name' in wet.columns else '?'})")
    df = df.filter(pl.col("compound").is_in(list(COMPOUNDS))).sort(G + ["tyre_life"])
    df = df.with_columns(pl.col("compound").replace_strict(COMPOUNDS, return_dtype=pl.Int8).alias("compound_code"))
    df = add_lag_features(add_style_features(df))
    if "track_temp" in df.columns:
        df = add_env_features(df)
    return add_labels(df)


def get_feature_columns(df):
    return [c for c in df.columns if c not in METADATA_EXCLUDE]