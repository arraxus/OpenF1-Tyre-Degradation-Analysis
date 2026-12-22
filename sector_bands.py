# Podrozdział 4.4: cechy sektorowe i pasma prędkości / przyspieszenia z OpenF1.
# 1) cechy: dołączane do laps_features.parquet po (session_key, driver_number, lap_number), bez zmiany zbioru okrążeń;
# 2) ocena: zestawy PS, PB, PTS, PT2 na tym samym podziale, strojeniu i bootstrapie co models.py.
# Uruchomienie: python sector_bands.py [--seed N]
#   cechy liczone tylko, gdy nie ma data/processed/laps_features_c.parquet albo jest starszy niż laps_features.parquet (potrzebny cache data/raw lub API),
#   wyniki do data/processed/results_c/
import json
import sys
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, average_precision_score, roc_auc_score

import data_download as dd
import models as M
from config import PROC, FEATURES_FILE, FUEL_LOSS_S, START_LAPS, FORECAST_HORIZONS, CLIFF_HORIZON
from features import G, idx, roll, start_mean, make_forecast_frame, make_cliff_frame
from windows import assign_lap

C_FILE = PROC / "laps_features_c.parquet"
OUT = PROC / "results_c"

# --- cechy ---
BANDS = (150, 250)          # km/h: < 150 wolne zakręty i nawroty, 150-250 łuki średnie, > 250 szybkie łuki i proste
MAX_DT_S = 1.0              # dv/dt tylko z sąsiednich próbek bliżej niż 1 s
SECT = ["s1", "s2", "s3"]
SECT_SHARE = [f"{s}_share" for s in SECT]
BAND = ["band_lo_frac", "band_mid_frac", "band_hi_frac", "band_mid_speed", "band_hi_speed",
        "acc_mean", "acc_p90", "dec_mean", "dec_p10"]


def sector_laps(sk):
    # endpoint laps bez driver_number: jeden plik na wyścig
    data = dd.get("laps", {"session_key": sk})
    df = pl.DataFrame(data, infer_schema_length=None)
    return df.select("driver_number", "lap_number", "date_start", "lap_duration",
                     *[pl.col(f"duration_sector_{i}").cast(pl.Float64).alias(f"s{i}_raw") for i in (1, 2, 3)])


def band_laps(car):
    # car: próbki z lap_number; pasma prędkości i przyspieszenia wzdłużne [m/s^2] z różnic kolejnych próbek
    spd = pl.col("speed")
    car = car.sort("ts").with_columns(
        (spd.diff() / 3.6 / (pl.col("ts").diff().dt.total_microseconds() / 1e6)).over("lap_number").alias("acc"),
        (pl.col("ts").diff().dt.total_microseconds() / 1e6).over("lap_number").alias("dt"))
    acc = pl.col("acc").filter((pl.col("dt") > 0) & (pl.col("dt") <= MAX_DT_S))
    lo, mid, hi = spd < BANDS[0], (spd >= BANDS[0]) & (spd < BANDS[1]), spd >= BANDS[1]
    return car.group_by("lap_number").agg(
        lo.mean().alias("band_lo_frac"), mid.mean().alias("band_mid_frac"), hi.mean().alias("band_hi_frac"),
        spd.filter(mid).mean().alias("band_mid_speed"), spd.filter(hi).mean().alias("band_hi_speed"),
        acc.filter(acc > 0.5).mean().alias("acc_mean"), acc.quantile(0.9).alias("acc_p90"),
        acc.filter(acc < -0.5).mean().alias("dec_mean"), acc.quantile(0.1).alias("dec_p10"))


def raw_features(keys, with_car=True):
    out = []
    for sk in keys["session_key"].unique().sort().to_list():
        L = sector_laps(sk)
        dns = keys.filter(pl.col("session_key") == sk)["driver_number"].unique().sort().to_list()
        print(f"sesja {sk}: {len(dns)} kierowców", flush=True)
        for dn in dns:
            ld = L.filter(pl.col("driver_number") == dn).drop("driver_number").with_columns(pl.col("lap_number").cast(pl.Int32))
            f = ld.select("lap_number", "lap_duration", *[f"s{i}_raw" for i in (1, 2, 3)])
            if with_car:
                car = dd.get_car_data(sk, dn)
                if not car.is_empty():
                    car = assign_lap(car, ld).drop_nulls("lap_number")
                    f = f.join(band_laps(car), on="lap_number", how="left")
            out.append(f.with_columns(pl.lit(sk, pl.Int32).alias("session_key"), pl.lit(dn, pl.Int64).alias("driver_number")))
    return pl.concat(out, how="diagonal")


def add_c_features(df, raw):
    # df: laps_features (posortowany po G + tyre_life); sektory po korekcie paliwa rozłożonej proporcjonalnie do długości sektora
    df = df.join(raw.drop("lap_duration"), on=["session_key", "driver_number", "lap_number"], how="left", maintain_order="left")
    lap_raw = pl.col("lap_time_corr") + pl.col("fuel_mass_kg") * FUEL_LOSS_S
    ssum = pl.col("s1_raw") + pl.col("s2_raw") + pl.col("s3_raw")
    ok = (ssum / lap_raw - 1).abs() < 0.01  # sektory niezgodne z czasem okrążenia = brak
    df = df.with_columns([pl.when(ok).then(pl.col(f"s{i}_raw") * pl.col("lap_time_corr") / lap_raw).alias(f"s{i}") for i in (1, 2, 3)])
    df = df.with_columns([(pl.col(s) / pl.col("lap_time_corr")).alias(f"{s}_share") for s in SECT])
    cols = SECT + SECT_SHARE + [c for c in BAND if c in df.columns]
    df = df.sort(G + ["tyre_life"]).with_columns([roll(c).alias(f"{c}_roll") for c in cols])
    return df.with_columns([pl.when(idx >= START_LAPS - 1).then(pl.col(f"{c}_roll") - start_mean(c)).otherwise(None)
                            .alias(f"{c}_dstart") for c in cols])


# --- ocena ---
S_COLS = [f"{c}_dstart" for c in SECT + SECT_SHARE]
B_COLS = [f"{c}_dstart" for c in BAND]


def sets_c(df):
    base = M.feature_sets(df)
    tr = M.chronological_split(df["race_date"].to_numpy(), quiet=True)[0][0]
    S = M.prune_correlated(df[tr], S_COLS)
    B = M.prune_correlated(df[tr], B_COLS)
    P, T = base["P"], base["PT"][len(base["P"]):]
    return {"P": P, "PT": base["PT"], "PS": P + S, "PB": P + B, "PTS": P + T + S, "PT2": P + T + B}


def fit_forecast(df, sets):
    splits = M.chronological_split(df["race_date"].to_numpy(), quiet=True)
    tr, te = splits[-1]
    y = df["target_f"].to_numpy().astype(np.float32)
    preds = {"persystencja": M.persistence(df, y, tr, te)}
    for name, cols in sets.items():
        X = df.select(cols).to_numpy().astype(np.float32)
        hp, tuned = M.tune(lambda t: float(np.mean([mean_absolute_error(y[b], xgb.XGBRegressor(**M.space(t, 5), **M.REG).fit(X[a], y[a]).predict(X[b]))
                                                    for a, b in splits[:-1]])), "minimize")
        preds[name] = xgb.XGBRegressor(**hp, **M.REG).fit(X[tr], y[tr]).predict(X[te])
        print(f"  {name}: {len(cols)} cech, MAE strojenia {tuned:.3f}, test {mean_absolute_error(y[te], preds[name]):.3f}", flush=True)
    return te, y[te], preds


def fit_cliff(df, sets):
    splits = M.chronological_split(df["race_date"].to_numpy(), quiet=True)
    tr, te = splits[-1]
    y = df["target_c"].to_numpy().astype(int)
    folds = [(a, b) for a, b in splits[:-1] if y[a].sum() > 0 and y[b].sum() >= M.CLIFF_MIN_POS]
    preds = {"częstość (trening)": np.full(len(te), y[tr].mean())}
    for name, cols in sets.items():
        X = df.select(cols).to_numpy().astype(np.float32)
        fit = lambda p, a: xgb.XGBClassifier(**p, **M.CLS).fit(X[a], y[a])
        hp, tuned = M.tune(lambda t: float(np.mean([average_precision_score(y[b], fit(M.space(t, 4), a).predict_proba(X[b])[:, 1])
                                                    for a, b in folds])), "maximize")
        preds[name] = fit(hp, tr).predict_proba(X[te])[:, 1]
        print(f"  {name}: AP strojenia {tuned:.3f}, test {average_precision_score(y[te], preds[name]):.3f}", flush=True)
    return te, y[te], preds


def seeded_tune(seed):
    # to samo strojenie co models.tune, inne ziarno samplera TPE (bootstrap bez zmian)
    import optuna

    def tune(score, direction):
        study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(score, n_trials=M.OPTUNA_TRIALS)
        return study.best_params, study.best_value
    return tune


def evaluate(src, out, seed=None):
    out.mkdir(parents=True, exist_ok=True)
    sfx = "" if seed is None else f"_seed{seed}"
    if seed is not None:
        M.tune = seeded_tune(seed)
    df = pl.read_parquet(src).sort(M.SORT)
    res, diffs, sets_all = [], [], {}
    pairs = [("P", "PT"), ("P", "PS"), ("P", "PB"), ("P", "PTS"), ("P", "PT2"), ("PT", "PTS"), ("PT", "PT2")]
    for h in FORECAST_HORIZONS:
        dh, tag = make_forecast_frame(df, h).sort(M.SORT), f"forecast_h{h}"
        print(f"\n{tag}", flush=True)
        sets_all[tag] = sets = sets_c(dh)
        te, y_te, preds = fit_forecast(dh, sets)
        bs = M.boot(dh[te], y_te, preds, {"mae": mean_absolute_error})
        for k, p in preds.items():
            lo, hi = M.ci(bs[k]["mae"])
            res.append(dict(zadanie=tag, model=k, n_cech=len(sets.get(k, [])), mae=mean_absolute_error(y_te, p), mae_lo=lo, mae_hi=hi, n_okr=len(te)))
        for a, c in pairs:
            d = bs[c]["mae"] - bs[a]["mae"]
            lo, hi = M.ci(d)
            point = mean_absolute_error(y_te, preds[c]) - mean_absolute_error(y_te, preds[a])
            diffs.append(dict(zadanie=tag, roznica=f"{c}-{a}", metryka="MAE", punktowo=point, sr_boot=d.mean(), lo=lo, hi=hi))

    dc, tag = make_cliff_frame(df, CLIFF_HORIZON).sort(M.SORT), f"cliff_h{CLIFF_HORIZON}"
    print(f"\n{tag}", flush=True)
    sets_all[tag] = sc = {k: v for k, v in sets_c(dc).items() if k in ("P", "PT", "PS", "PT2")}
    te, y_te, preds = fit_cliff(dc, sc)
    bs = M.boot(dc[te], y_te, preds, {"ap": average_precision_score, "auc": roc_auc_score})
    for k, p in preds.items():
        (al, ah), (ul, uh) = M.ci(bs[k]["ap"]), M.ci(bs[k]["auc"])
        res.append(dict(zadanie=tag, model=k, n_cech=len(sc.get(k, [])), ap=average_precision_score(y_te, p), ap_lo=al, ap_hi=ah,
                        auc=roc_auc_score(y_te, p), auc_lo=ul, auc_hi=uh, n_okr=len(te), n_poz=int(y_te.sum())))
    for a, c in [("P", "PT"), ("P", "PS"), ("P", "PT2")]:
        for m, fn in [("AP", average_precision_score), ("AUC", roc_auc_score)]:
            d = bs[c][m.lower()] - bs[a][m.lower()]
            lo, hi = M.ci(d)
            diffs.append(dict(zadanie=tag, roznica=f"{c}-{a}", metryka=m, punktowo=fn(y_te, preds[c]) - fn(y_te, preds[a]),
                              sr_boot=np.nanmean(d), lo=lo, hi=hi))

    pl.DataFrame(res, infer_schema_length=None).write_csv(out / f"c_results{sfx}.csv")
    pl.DataFrame(diffs).write_csv(out / f"c_diffs{sfx}.csv")
    (out / f"c_feature_sets{sfx}.json").write_text(json.dumps(sets_all, ensure_ascii=False, indent=1), encoding="utf-8")
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=200, float_precision=3):
        print(pl.DataFrame(diffs))


def build_features(src=FEATURES_FILE, dst=C_FILE):
    df = pl.read_parquet(src)
    raw = raw_features(df.select("session_key", "driver_number").unique())
    raw.write_parquet(dst.with_name("c_raw_per_lap.parquet"))
    out = add_c_features(df, raw)
    out.write_parquet(dst)
    new = [c for c in out.columns if c.endswith("_dstart") and c not in df.columns]
    print(f"zapisano {dst}: {out.height} okrążeń (było {df.height})")
    print(out.select([(100 * pl.col(c).is_null().mean()).round(1).alias(c) for c in new]))


if __name__ == "__main__":
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else None
    # po ponownym zbudowaniu laps_features.parquet stare cechy sektorowe są nieaktualne
    if not C_FILE.exists() or C_FILE.stat().st_mtime < FEATURES_FILE.stat().st_mtime:
        build_features()
    evaluate(C_FILE, OUT, seed)
