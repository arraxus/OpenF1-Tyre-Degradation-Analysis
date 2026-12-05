import numpy as np
import ruptures as rpt
import polars as pl
from scipy.signal import medfilt
from config import (CLIFF_THRESHOLD_PCT, RISK_THRESHOLD_PCT, BRAKE_ENERGY_WINDOW,
                    LAG_STEPS, METADATA_EXCLUDE)

G = ["session_key", "driver_number", "stint_number"]


def add_lap_time_norm(df):
    # mediana tylko z dotychczasowych okien stintu, bez danych z przyszłości
    med = pl.col("lap_time_corr").rolling_median(window_size=10_000, min_samples=1).over(G)
    return df.with_columns(((pl.col("lap_time_corr") - med) / med * 100).alias("lap_time_norm_pct"))


def add_quali_delta(df):
    if "quali_best_lap_s" not in df.columns:
        df = df.with_columns(pl.lit(None, pl.Float64).alias("quali_best_lap_s"))
    return df.with_columns(
        ((pl.col("lap_time_corr") - pl.col("quali_best_lap_s"))
         / pl.col("quali_best_lap_s") * 100).alias("lap_time_quali_delta_pct")
    )


def add_proxy_temperature(df):
    # brake_mean^2 uśrednione z ostatnich 6 okien (60 s)
    return df.with_columns(
        (pl.col("brake_mean") ** 2).rolling_mean(BRAKE_ENERGY_WINDOW).over(G)
        .alias("brake_energy_proxy")
    )


def add_lag_features(df):
    lag_cols = ["speed_mean", "speed_std", "brake_max", "wot_pct", "rpm_std",
                "throttle_mean", "lap_time_norm_pct", "lap_time_quali_delta_pct"]
    return df.with_columns([
        pl.col(c).shift(lag).over(G).alias(f"{c}_lag{lag}")
        for c in lag_cols for lag in range(1, LAG_STEPS + 1)
    ])


def add_rolling_stats(df):
    norm = pl.col("lap_time_norm_pct")
    quali = pl.col("lap_time_quali_delta_pct")
    return df.with_columns([
        (norm.rolling_mean(3) - norm.rolling_mean(6)).over(G).alias("degradation_rate"),
        pl.col("brake_max").rolling_max(5).over(G).alias("brake_max_rolling"),
        (quali.rolling_mean(3) - quali.rolling_mean(6)).over(G).alias("quali_delta_degradation_rate"),
    ])


def assign_labels(df):
    # pierwsza wersja etykiet, sztywne progi (wyciek danych, patrz 3.5)
    return df.with_columns(
        pl.when(pl.col("lap_time_norm_pct") > CLIFF_THRESHOLD_PCT).then(2)
        .when(
            (pl.col("lap_time_norm_pct") > RISK_THRESHOLD_PCT)
            | (pl.col("degradation_rate") > 0.3)
            | (pl.col("brake_energy_proxy")
               > pl.col("brake_energy_proxy").mean().over(G) * 1.5)
        ).then(1)
        .otherwise(0)
        .cast(pl.Int8)
        .alias("target")
    )


def assign_labels_pelt(df, signal_col="degradation_rate", n_bkps=2, model="rbf",
                       min_size=3, smooth_window=3, min_mean_diff=0.35,
                       min_relative_diff=1.3, max_cliff_frac=0.4, jump_threshold=0.5):
    df = df.sort(G + ["ts"])
    parts = []

    for g in df.partition_by(G, maintain_order=True):
        x = g[signal_col].cast(pl.Float64).to_numpy().copy()
        n = len(x)

        # braki z rolling window uzupełniam interpolacją
        ok = np.isfinite(x)
        x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok]) if ok.any() else 0.0
        xs = medfilt(x, smooth_window)

        # za krótki albo płaski stint, dzielę po równo na trzy części
        if n < max(8, (n_bkps + 1) * min_size) or xs.std() < 1e-9:
            pos = np.arange(n)
            q1, q2 = np.quantile(pos, [1 / 3, 2 / 3]) if n > 2 else (0, 1)
            parts.append(np.where(pos <= q1, 0, np.where(pos <= q2, 1, 2)))
            continue

        algo = rpt.Pelt(model=model, min_size=min_size).fit(xs.reshape(-1, 1))

        # szukam kary, która daje najbliżej n_bkps punktów zmiany
        best, best_diff = [n], 10**9
        for pen in np.logspace(-3, 2, 30) * max(xs.var(), 1e-6):
            bkps = algo.predict(pen=float(pen))
            diff = abs(len(bkps) - 1 - n_bkps)
            if diff < best_diff:
                best, best_diff = bkps, diff
            if diff == 0:
                break

        seg_id = np.repeat(np.arange(len(best)), np.diff([0] + best))
        means = np.array([xs[seg_id == s].mean() for s in range(len(best))])

        # segmenty rangowane po średniej: najniższy -> 0, najwyższy -> 2
        if len(best) == 1:
            target = np.zeros(n, dtype=int)
        else:
            ranks = np.argsort(np.argsort(means))
            target = (ranks / ranks.max() * 2).round().astype(int)[seg_id]

        # segment z najwyższą średnią zostaje Stanem 2 tylko przy wyraźnym załamaniu
        top = int(np.argmax(means))
        if top > 0:
            prev = means[top - 1]
            big = (means[top] - prev >= min_mean_diff) or (prev == 0 and means[top] > 0) \
                or (prev > 0 and means[top] / prev >= min_relative_diff)
        else:
            big = means[top] >= min_mean_diff
        jump = np.abs(np.diff(xs)).max() >= jump_threshold
        short = (seg_id == top).mean() <= max_cliff_frac

        if not (big and (jump or short)):
            target[(seg_id == top) & (target == 2)] = 1
        parts.append(target)

    return df.with_columns(pl.Series("target", np.concatenate(parts), dtype=pl.Int8))


def build_feature_matrix(df):
    df = df.sort(G + ["ts"])
    df = add_lap_time_norm(df)
    df = add_quali_delta(df)
    df = add_proxy_temperature(df)
    df = add_rolling_stats(df)
    df = add_lag_features(df)
    # df = assign_labels(df)
    df = assign_labels_pelt(df)

    # pierwsze okna stintu mają braki przez rolling i lagi
    df = df.drop_nulls(subset=["lap_time_norm_pct", "brake_energy_proxy",
                               "speed_mean_lag1", "brake_max_lag1", "target"])

    filled = df["lap_time_quali_delta_pct"].drop_nulls().len()
    print(f"quali_delta: {filled}/{df.height} okien ({100 * filled / df.height:.1f}%)")
    return df


def get_feature_columns(df):
    # lagi brake_energy_proxy odpadają (to już okno kroczące, lagi są prawie identyczne)
    return [c for c in df.columns
            if c not in METADATA_EXCLUDE and not c.startswith("brake_energy_proxy_lag")]