import json
import warnings
import numpy as np
import polars as pl
import xgboost as xgb
import optuna
from sklearn.metrics import mean_absolute_error, r2_score
from config import PROC, FEATURES_FILE, N_SPLITS, OPTUNA_TRIALS, RANDOM_STATE
from features import STYLE, LAGS, G, add_lag_features

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

TARGET = "excess_s"
CORR_LIMIT = 0.95
N_BOOT = 1000
XGB_FIXED = dict(objective="reg:absoluteerror", eval_metric="mae", random_state=RANDOM_STATE,
                 tree_method="hist", verbosity=0)
# średnia prędkość z próbek równomiernych w czasie = dystans okrążenia / czas okrążenia, czyli cel w przebraniu;
# poza B, C i Babs, osobno tylko w zestawie diagnostycznym Bspeed (dowód w eda.py: stały dystans = speed_mean * czas)
PACE_PROXY = ["speed_mean"]
SETS = {"A": "wiek + mieszanka", "B": "A + telemetria względem startu stintu (dstart)",
        "Bres": "A + telemetria z usuniętą informacją o tempie (diagnostyka: reszty względem ex_now)",
        "Babs": "A + telemetria absolutna (diagnostyka: identyfikuje tor)",
        "Bspeed": "B + speed_mean_dstart (diagnostyka: średnia prędkość = czas okrążenia)", "C": "B + opóźnione nadwyżki (t-1..t-3)"}


def prepare(df):
    df = df.sort(["race_date", "driver_number", "stint_number", "tyre_life"])
    if "ex_now" not in df.columns:  # parquet sprzed dodania ex_now: lagi i ex_now liczone ponownie (te same wzory)
        print("laps_features.parquet bez ex_now: liczę lagi od nowa (można też powtórzyć pipeline_full.py)")
        df = add_lag_features(df)
    return df, df["race_date"].to_numpy()


def chronological_split(groups, n_splits=N_SPLITS):
    # rosnące okno po całych wyścigach; ostatni fold testuje na wszystkich pozostałych GP
    races = np.unique(groups)
    step = max(1, len(races) // (n_splits + 1))
    splits = []
    for i in range(1, n_splits + 1):
        train_r = races[:i * step]
        test_r = races[i * step:] if i == n_splits else races[i * step:(i + 1) * step]
        if len(test_r) == 0:
            continue
        splits.append((np.where(np.isin(groups, train_r))[0], np.where(np.isin(groups, test_r))[0]))
        print(f"Fold {i}: train {len(train_r)} GP ({len(splits[-1][0])} okr.), "
              f"test {len(test_r)} GP ({len(splits[-1][1])} okr.): {', '.join(test_r)}")
    return splits


def prune_correlated(df_train, cols):
    # |r| > CORR_LIMIT liczone TYLKO na zbiorze treningowym; z pary zostaje cecha wcześniejsza w kolejności `cols`
    # (surowa > krocząca > odchylenie od startu stintu), reszta odpada. Lista idzie do dropped_features.csv
    corr = df_train.select(cols).to_pandas().corr().abs()
    kept, dropped = [], []
    for c in cols:
        hit = next((k for k in kept if corr.loc[c, k] > CORR_LIMIT), None)
        if hit is None:
            kept.append(c)
        else:
            dropped.append((c, hit, float(corr.loc[c, hit])))
    pl.DataFrame(dropped, schema=["cecha", "skorelowana_z", "r"], orient="row").write_csv(PROC / "dropped_features.csv")
    print(f"Telemetria: {len(cols)} cech kandydatów, odpada {len(dropped)} (|r| > {CORR_LIMIT}, tylko trening): "
          f"{PROC / 'dropped_features.csv'}")
    return kept


def build_sets(df, train_idx):
    # B: tylko cechy względne (zmiana stylu względem pierwszych okrążeń stintu), bo wartości absolutne (prędkość, rpm)
    # zależą od toru; Babs je zawiera i służy do sprawdzenia, ile model "uczy się toru"
    ok = [c for c in STYLE if c not in PACE_PROXY]
    rel = prune_correlated(df[train_idx], [f"{c}_dstart" for c in ok])
    absol = [f"{c}{s}" for s in ("", "_roll") for c in ok]
    A = ["tyre_life", "compound_code"]
    return {"A": A, "B": A + rel, "Bspeed": A + rel + [f"{c}_dstart" for c in PACE_PROXY],
            "Babs": A + absol + rel, "C": A + rel + LAGS}


def residualize(df, cols, train_idx):
    # reszty regresji liniowej cecha ~ ex_now (tempo okrążenia względem startu stintu); współczynniki tylko z treningu.
    # Bres = A + reszty: ile telemetria niesie ponad tempo (nie do prognozy, bo ex_now zależy od celu)
    ex = df["ex_now"].to_numpy().astype(float)
    out = []
    for c in cols:
        v = df[c].to_numpy().astype(float)
        m = train_idx[np.isfinite(ex[train_idx]) & np.isfinite(v[train_idx])]
        b, a = np.polyfit(ex[m], v[m], 1)
        out.append(pl.Series(c + "_res", v - (a + b * ex)))
    return df.with_columns(out)


def objective(trial, X, y, splits):
    p = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 400),
        "max_depth":        trial.suggest_int("max_depth", 2, 5),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 5, 50),
        "gamma":            trial.suggest_float("gamma", 0, 5),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1, 50, log=True),
    }
    maes = []
    for tr, te in splits:
        m = xgb.XGBRegressor(**p, **XGB_FIXED).fit(X[tr], y[tr])
        maes.append(mean_absolute_error(y[te], m.predict(X[te])))
    return float(np.mean(maes))


def fit_set(name, X, y, splits):
    # hiperparametry tylko na foldach przed ostatnim; ostatni fold = czysty test
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(lambda t: objective(t, X, y, splits[:-1]), n_trials=OPTUNA_TRIALS)
    tr, te = splits[-1]
    model = xgb.XGBRegressor(**study.best_params, **XGB_FIXED).fit(X[tr], y[tr])
    print(f"Zestaw {name} ({SETS[name]}): MAE strojenia {study.best_value:.3f} s, {X.shape[1]} cech")
    return model, model.predict(X[te])


def boot_ci(df_te, y_te, preds, base_pred):
    # bootstrap po stintach (okrążenia jednego stintu są zależne); różnice liczone na tych samych próbach
    codes = df_te.select(pl.struct(G).rank("dense")).to_series().to_numpy() - 1
    order = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes))]
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(bounds) - 1
    all_p = {"stała": base_pred, **preds}
    res = {k: {"mae": [], "r2": []} for k in all_p}
    for _ in range(N_BOOT):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([order[bounds[i]:bounds[i + 1]] for i in pick])
        for k, p in all_p.items():
            res[k]["mae"].append(mean_absolute_error(y_te[idx], p[idx]))
            res[k]["r2"].append(r2_score(y_te[idx], p[idx]))
    return {k: {m: np.array(v) for m, v in d.items()} for k, d in res.items()}


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return f"[{lo:+.3f}; {hi:+.3f}]"


def run(df):
    df, groups = prepare(df)
    splits = chronological_split(groups)
    train_idx, test_idx = splits[-1]
    y = df[TARGET].to_numpy().astype(np.float32)
    sets = build_sets(df, train_idx)
    rel = [c for c in sets["B"] if c.endswith("_dstart")]
    df = residualize(df, rel, train_idx)
    sets["Bres"] = sets["A"] + [c + "_res" for c in rel]
    base_pred = np.full(len(test_idx), np.median(y[train_idx]))

    preds, models = {}, {}
    for name, cols in sets.items():
        X = df.select(cols).to_numpy().astype(np.float32)
        models[name], preds[name] = fit_set(name, X, y, splits)

    y_te = y[test_idx]
    boot = boot_ci(df[test_idx], y_te, preds, base_pred)
    print(f"\nTEST (ostatni fold, {len(test_idx)} okr., {df[test_idx].select(G).unique().height} stintów); "
          f"przedziały 95% z bootstrapu po stintach ({N_BOOT}x)")
    print(f"{'model':<8}{'MAE [s]':>9}{'95% CI':>20}{'R2':>9}{'95% CI':>20}")
    for k, p in {"stała": base_pred, **preds}.items():
        print(f"{k:<8}{mean_absolute_error(y_te, p):>9.3f}{ci(boot[k]['mae']):>20}"
              f"{r2_score(y_te, p):>9.3f}{ci(boot[k]['r2']):>20}")
    print("\nRÓŻNICE (MAE: ujemna = lepszy drugi zestaw; R2: dodatnia = lepszy drugi zestaw)")
    for a, b, what in [("stała", "B", "B ponad stałą (B-stała)"), ("stała", "C", "C ponad stałą (C-stała)"),
                       ("stała", "Bres", "Bres ponad stałą (Bres-stała)"),
                       ("A", "Bres", "telemetria bez informacji o tempie ponad A (Bres-A)"),
                       ("B", "Bres", "usunięcie informacji o tempie z B (Bres-B)"),
                       ("A", "B", "telemetria względna ponad wiek i mieszankę (B-A)"),
                       ("B", "Bspeed", "dodanie speed_mean_dstart do B (Bspeed-B)"),
                       ("A", "Babs", "telemetria absolutna ponad A (Babs-A)"),
                       ("B", "C", "opóźnione nadwyżki ponad telemetrię (C-B)"),
                       ("stała", "A", "wiek i mieszanka ponad stałą (A-stała)")]:
        dm = boot[b]["mae"] - boot[a]["mae"]
        dr = boot[b]["r2"] - boot[a]["r2"]
        print(f"{what:<48} dMAE {dm.mean():+.3f} {ci(dm)}   dR2 {dr.mean():+.3f} {ci(dr)}")

    print("\nTEST per GP: n okr., odch. std. celu, MAE [s]")
    gp = df[test_idx]["gp_name"].to_numpy()
    allp = {"stała": base_pred, **preds}
    print(f"{'GP':<20}{'n':>6}{'std y':>7}" + "".join(f"{k:>8}" for k in allp))
    for g in np.unique(gp):
        m = gp == g
        print(f"{g:<20}{m.sum():>6}{y_te[m].std():>7.2f}" + "".join(f"{mean_absolute_error(y_te[m], p[m]):>8.3f}" for p in allp.values()))
    print("Stała na foldach strojenia (MAE): " + ", ".join(
        f"{mean_absolute_error(y[te], np.full(len(te), np.median(y[tr]))):.3f}" for tr, te in splits[:-1]))

    json.dump({k: sets[k] for k in sets}, open(PROC / "feature_sets.json", "w"), ensure_ascii=False, indent=1)
    for k, m in models.items():
        m.get_booster().save_model(PROC / f"xgb_{k}.json")
    return df, sets, models, splits


if __name__ == "__main__":
    run(pl.read_parquet(FEATURES_FILE))