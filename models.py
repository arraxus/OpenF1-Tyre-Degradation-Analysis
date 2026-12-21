import json
import warnings
import numpy as np
import optuna
import polars as pl
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, precision_recall_curve, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from config import (PROC, MODELS_DIR, FEATURES_FILE, N_SPLITS, OPTUNA_TRIALS, RANDOM_STATE, FORECAST_HORIZONS,
                    FORECAST_H_MAIN, CLIFF_HORIZON, CLIFF_MIN_POS)
from features import STYLE, ENV, LAGS, G, make_forecast_frame, make_cliff_frame

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

CORR_LIMIT = 0.95
N_BOOT = 1000
SORT = ["race_date", "driver_number", "stint_number", "tyre_life"]
REG = dict(objective="reg:absoluteerror", eval_metric="mae", random_state=RANDOM_STATE, tree_method="hist", verbosity=0)
CLS = dict(objective="binary:logistic", eval_metric="logloss", random_state=RANDOM_STATE, tree_method="hist", verbosity=0)
SETS_CLIFF = ("A", "P", "PT", "PTWI")
RESULTS, DIFFS, RES_C, DIFF_C, HYPER = [], [], [], [], []
imp = lambda: SimpleImputer(strategy="median")


def chronological_split(groups, quiet=False):
    # rosnące okno po całych wyścigach; ostatni fold = test na wszystkich pozostałych GP
    races = np.unique(groups)
    step = len(races) // (N_SPLITS + 1)
    splits = []
    for i in range(1, N_SPLITS + 1):
        train_r, test_r = races[:i * step], races[i * step:] if i == N_SPLITS else races[i * step:(i + 1) * step]
        splits.append((np.where(np.isin(groups, train_r))[0], np.where(np.isin(groups, test_r))[0]))
        if not quiet:
            print(f"Fold {i}: train {len(train_r)} GP ({len(splits[-1][0])} okr.), test {len(test_r)} GP ({len(splits[-1][1])} okr.)")
    return splits


def prune_correlated(df_train, cols):
    # |r| > CORR_LIMIT tylko na treningu; z pary zostaje cecha wcześniejsza na liście
    corr = df_train.select(cols).to_pandas().corr().abs()
    kept = []
    for c in cols:
        if not any(corr.loc[c, k] > CORR_LIMIT for k in kept):
            kept.append(c)
    print(f"odpadają (|r| > {CORR_LIMIT}): {[c for c in cols if c not in kept]}")
    return kept


def feature_sets(df):
    # korelacje na treningu foldu 1: te wyścigi nie są zbiorem walidacyjnym ani testowym żadnego foldu
    tr = chronological_split(df["race_date"].to_numpy(), quiet=True)[0][0]
    T = prune_correlated(df[tr], [f"{c}_dstart" for c in STYLE])
    I = prune_correlated(df[tr], ENV[1:])
    A, W = ["tyre_life", "compound_code"], ["track_temp_dstart"]
    P = A + ["ex_now"] + LAGS
    return {"A": A, "T": A + T, "P": P, "PT": P + T, "PTW": P + T + W, "PTI": P + T + I, "PTWI": P + T + W + I}


def space(t, max_depth):
    return {"n_estimators": t.suggest_int("n_estimators", 100, 400), "max_depth": t.suggest_int("max_depth", 2, max_depth),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "subsample": t.suggest_float("subsample", 0.6, 1.0), "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": t.suggest_int("min_child_weight", 5, 50), "gamma": t.suggest_float("gamma", 0, 5),
            "reg_alpha": t.suggest_float("reg_alpha", 1e-4, 10, log=True), "reg_lambda": t.suggest_float("reg_lambda", 1, 50, log=True)}


def tune(score, direction):
    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(score, n_trials=OPTUNA_TRIALS)
    return study.best_params, study.best_value


def boot(df_te, y_te, preds, metrics):
    # bootstrap po stintach (okrążenia stintu są zależne); wszystkie modele na tych samych próbach
    codes = df_te.select(pl.struct(G).rank("dense")).to_series().to_numpy() - 1
    order, bounds = np.argsort(codes, kind="stable"), np.r_[0, np.cumsum(np.bincount(codes))]
    rng, n = np.random.default_rng(RANDOM_STATE), len(bounds) - 1
    res = {k: {m: [] for m in metrics} for k in preds}
    for _ in range(N_BOOT):
        idx = np.concatenate([order[bounds[i]:bounds[i + 1]] for i in rng.integers(0, n, n)])
        for k, p in preds.items():
            for m, fn in metrics.items():
                try:
                    res[k][m].append(fn(y_te[idx], p[idx]))
                except ValueError:  # próba bez pozytywnych: metryka nieokreślona
                    res[k][m].append(np.nan)
    return {k: {m: np.array(v) for m, v in d.items()} for k, d in res.items()}


def ci(a):
    return tuple(np.nanpercentile(a, [2.5, 97.5]))


def persistence(df, y, tr, te):
    # ex_now + mediana przyrostu (cel - ex_now) z treningu
    ex = df["ex_now"].to_numpy().astype(float)
    ok = np.isfinite(ex[tr])
    shift = np.median(y[tr][ok] - ex[tr][ok])
    return np.where(np.isfinite(ex[te]), ex[te] + shift, np.median(y[tr]))


def evaluate_forecast(df, sets, tag, diffs):
    print(f"\n{'=' * 100}\nPROGNOZA {tag}\n{'=' * 100}")
    splits = chronological_split(df["race_date"].to_numpy())
    tr, te = splits[-1]
    y = df["target_f"].to_numpy().astype(np.float32)
    y_te = y[te]
    preds = {"stała": np.full(len(te), np.median(y[tr])), "persystencja": persistence(df, y, tr, te)}
    for name, cols in sets.items():
        X = df.select(cols).to_numpy().astype(np.float32)
        hp, tuned = tune(lambda t: float(np.mean([mean_absolute_error(y[b], xgb.XGBRegressor(**space(t, 5), **REG).fit(X[a], y[a]).predict(X[b]))
                                                  for a, b in splits[:-1]])), "minimize")
        m = xgb.XGBRegressor(**hp, **REG).fit(X[tr], y[tr])
        m.get_booster().save_model(MODELS_DIR / f"xgb_{tag}_{name}.json")
        preds[name] = m.predict(X[te])
        HYPER.append(dict(zadanie=tag, zestaw=name, kryterium=tuned, **hp))
        print(f"Zestaw {name}: MAE strojenia {tuned:.3f} s, {len(cols)} cech")

    # modele pomocnicze na PT, stałe hiperparametry: MAE po foldach, predykcja z ostatniego
    Xb = df.select(sets["PT"]).to_numpy().astype(np.float32)
    aux = {"Ridge": lambda: make_pipeline(imp(), StandardScaler(), Ridge(alpha=10.0)),
           "MLP (64-32)": lambda: make_pipeline(imp(), StandardScaler(), MLPRegressor(
               hidden_layer_sizes=(64, 32), alpha=0.01, batch_size=256, max_iter=200, early_stopping=True, random_state=RANDOM_STATE)),
           "Drzewo (gł. 4)": lambda: make_pipeline(imp(), DecisionTreeRegressor(max_depth=4, min_samples_leaf=50, random_state=RANDOM_STATE))}
    print("\nModele pomocnicze (PT), MAE po foldach: średnia ± odch. (ostatni)")
    for name, make in aux.items():
        maes = []
        for a, b in splits:
            preds[name] = make().fit(Xb[a], y[a]).predict(Xb[b])
            maes.append(mean_absolute_error(y[b], preds[name]))
        print(f"  {name:<16}{np.mean(maes):.3f} ± {np.std(maes):.3f} ({maes[-1]:.3f})")

    bs = boot(df[te], y_te, preds, {"mae": mean_absolute_error})
    print(f"\nTEST ({len(te)} okr., {df[te].select(G).unique().height} stintów), 95% CI z bootstrapu po stintach")
    for k, p in preds.items():
        m, (lo, hi) = mean_absolute_error(y_te, p), ci(bs[k]["mae"])
        print(f"{k:<16}{m:>7.3f}  [{lo:.3f}; {hi:.3f}]")
        RESULTS.append(dict(zadanie=tag, model=k, mae=m, mae_lo=lo, mae_hi=hi, n_okr=len(te)))
    print("\nRÓŻNICE MAE (ujemna = lepszy pierwszy)")
    for a, c, what in diffs:
        d = bs[c]["mae"] - bs[a]["mae"]
        lo, hi = ci(d)
        print(f"{what:<45}{d.mean():+.3f} [{lo:+.3f}; {hi:+.3f}]")
        DIFFS.append(dict(zadanie=tag, opis=what, dmae=d.mean(), dmae_lo=lo, dmae_hi=hi))

    show = ["stała", "persystencja", "P", "PT", "PTWI", "Ridge"]
    gp = df[te]["gp_name"].to_numpy()
    print(f"\nTEST per GP, MAE [s]\n{'GP':<14}{'n':>6}{'std y':>7}" + "".join(f"{k:>14}" for k in show))
    for g in np.unique(gp):
        m = gp == g
        print(f"{g:<14}{m.sum():>6}{y_te[m].std():>7.2f}" + "".join(f"{mean_absolute_error(y_te[m], preds[k][m]):>14.3f}" for k in show))
    print("Stała na foldach strojenia: " + ", ".join(f"{mean_absolute_error(y[b], np.full(len(b), np.median(y[a]))):.3f}" for a, b in splits[:-1]))
    return te, preds


def platt(oos, p_te):
    # kalibracja logistyczna na predykcjach poza próbą z foldów strojenia
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    return LogisticRegression(C=1e6).fit(lg(oos[1]), oos[0]).predict_proba(lg(p_te))[:, 1]


def evaluate_cliff(df, sets, tag, diffs):
    print(f"\n{'=' * 100}\nOSTRZEGANIE PRZED KLIFEM {tag}\n{'=' * 100}")
    splits = chronological_split(df["race_date"].to_numpy())
    tr, te = splits[-1]
    y = df["target_c"].to_numpy().astype(int)
    y_te, stint = y[te], df[te].select(pl.struct(G).rank("dense")).to_series().to_numpy()
    folds = [(a, b) for a, b in splits[:-1] if y[a].sum() > 0 and y[b].sum() >= CLIFF_MIN_POS]
    print(f"okrążeń {df.height}, pozytywnych {y.sum()} ({100 * y.mean():.1f}%); trening {y[tr].sum()} ({100 * y[tr].mean():.1f}%), "
          f"test {y_te.sum()} z {df[te].filter('event').select(G).unique().height} stintów z klifem; foldy strojenia: {len(folds)}")
    preds, cal, thr = {"częstość (trening)": np.full(len(te), y[tr].mean())}, {}, {}
    for name, cols in sets.items():
        X = df.select(cols).to_numpy().astype(np.float32)
        fit = lambda p, a: xgb.XGBClassifier(**p, **CLS).fit(X[a], y[a])
        hp, tuned = tune(lambda t: float(np.mean([average_precision_score(y[b], fit(space(t, 4), a).predict_proba(X[b])[:, 1])
                                                  for a, b in folds])), "maximize")
        m = fit(hp, tr)
        m.get_booster().save_model(MODELS_DIR / f"xgb_{tag}_{name}.json")
        preds[name] = m.predict_proba(X[te])[:, 1]
        HYPER.append(dict(zadanie=tag, zestaw=name, kryterium=tuned, **hp))
        # predykcje poza próbą z foldów strojenia: kalibracja i próg alarmu (max F1), bez dotykania testu
        oos = [np.concatenate(v) for v in zip(*[(y[b], fit(hp, a).predict_proba(X[b])[:, 1]) for a, b in folds])]
        cal[name] = platt(oos, preds[name])
        pr, rc, th = precision_recall_curve(*oos)
        thr[name] = float(th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9))])
        print(f"Zestaw {name}: AP strojenia {tuned:.3f}, {len(cols)} cech")
    Xb = df.select(sets["PT"]).to_numpy().astype(np.float32)
    for name, m in {"Regresja logistyczna": make_pipeline(imp(), StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
                    "Drzewo (gł. 4)": make_pipeline(imp(), DecisionTreeClassifier(max_depth=4, min_samples_leaf=50, random_state=RANDOM_STATE))}.items():
        preds[name] = m.fit(Xb[tr], y[tr]).predict_proba(Xb[te])[:, 1]

    bs = boot(df[te], y_te, preds, {"ap": average_precision_score, "auc": roc_auc_score})
    print(f"\nTEST ({len(te)} okr., pozytywnych {100 * y_te.mean():.1f}%)\n{'model':<22}{'AP':>7}{'95% CI':>18}{'AUC':>7}{'95% CI':>18}{'Brier':>8}{'Platt':>8}")
    for k, p in preds.items():
        ap, auc, br = average_precision_score(y_te, p), roc_auc_score(y_te, p), brier_score_loss(y_te, p)
        (al, ah), (ul, uh) = ci(bs[k]["ap"]), ci(bs[k]["auc"])
        bp = f"{brier_score_loss(y_te, cal[k]):.4f}" if k in cal else "-"
        print(f"{k:<22}{ap:>7.3f}{f'[{al:.3f}; {ah:.3f}]':>18}{auc:>7.3f}{f'[{ul:.3f}; {uh:.3f}]':>18}{br:>8.4f}{bp:>8}")
        RES_C.append(dict(zadanie=tag, model=k, ap=ap, ap_lo=al, ap_hi=ah, auc=auc, auc_lo=ul, auc_hi=uh, brier=br,
                          n_okr=len(te), n_poz=int(y_te.sum())))
    print("\nRÓŻNICE (dodatnia = lepszy pierwszy)")
    for a, c, what in diffs:
        da, du = bs[c]["ap"] - bs[a]["ap"], bs[c]["auc"] - bs[a]["auc"]
        (al, ah), (ul, uh) = ci(da), ci(du)
        print(f"{what:<45} dAP {np.nanmean(da):+.3f} [{al:+.3f}; {ah:+.3f}]   dAUC {np.nanmean(du):+.3f} [{ul:+.3f}; {uh:+.3f}]")
        DIFF_C.append(dict(zadanie=tag, opis=what, dap=np.nanmean(da), dap_lo=al, dap_hi=ah, dauc=np.nanmean(du), dauc_lo=ul, dauc_hi=uh))

    print(f"\nALARM (próg = max F1 na foldach strojenia)\n{'zestaw':<8}{'próg':>7}{'precyzja':>10}{'czułość':>9}{'wykryte':>10}{'FA/100 okr.':>13}")
    ev = np.unique(stint[y_te == 1])
    for name in sets:
        al = preds[name] >= thr[name]
        tp = int((al & (y_te == 1)).sum())
        hit = sum(bool((al & (y_te == 1) & (stint == s)).any()) for s in ev)
        print(f"{name:<8}{thr[name]:>7.2f}{tp / max(al.sum(), 1):>10.2f}{tp / y_te.sum():>9.2f}{f'{hit}/{len(ev)}':>10}"
              f"{100 * (al & (y_te == 0)).sum() / (y_te == 0).sum():>13.1f}")
    return te, preds, cal, y_te


def main():
    df = pl.read_parquet(FEATURES_FILE).sort(SORT)
    print(f"Dane: {df.height} okrążeń, {df.select(G).unique().height} stintów, {df['race_date'].n_unique()} wyścigów")
    allsets = {}
    for h in FORECAST_HORIZONS:
        dh, tag = make_forecast_frame(df, h).sort(SORT), f"forecast_h{h}"
        allsets[tag] = sets = feature_sets(dh)
        te, preds = evaluate_forecast(dh, sets, tag, [
            ("stała", "A", "wiek i mieszanka ponad stałą (A-stała)"), ("stała", "persystencja", "persystencja ponad stałą"),
            ("A", "P", "ostatnie tempo ponad A (P-A)"), ("A", "T", "telemetria ponad A (T-A)"),
            ("persystencja", "P", "P ponad persystencją"), ("P", "PT", "telemetria ponad ostatnie tempo (PT-P)"),
            ("PT", "PTW", "temperatura toru ponad PT (PTW-PT)"), ("PT", "PTI", "ruch ponad PT (PTI-PT)"),
            ("PT", "PTWI", "temperatura i ruch ponad PT (PTWI-PT)")])
        if h == FORECAST_H_MAIN:  # do rysunku reszt w plots.py
            pl.DataFrame({"tyre_life": dh[te]["tyre_life"], "compound": dh[te]["compound"], "y": dh[te]["target_f"], "pred_PT": preds["PT"]}
                         ).write_parquet(MODELS_DIR / "test_preds_forecast.parquet")

    dc, tag = make_cliff_frame(df, CLIFF_HORIZON).sort(SORT), f"cliff_h{CLIFF_HORIZON}"
    allsets[tag] = sc = {k: v for k, v in feature_sets(dc).items() if k in SETS_CLIFF}
    te, preds, cal, y_te = evaluate_cliff(dc, sc, tag, [
        ("częstość (trening)", "A", "wiek i mieszanka ponad częstość (A-częstość)"), ("A", "P", "ostatnie tempo ponad A (P-A)"),
        ("P", "PT", "telemetria ponad ostatnie tempo (PT-P)"), ("PT", "PTWI", "temperatura i ruch ponad PT (PTWI-PT)")])
    pl.DataFrame({"y": y_te, **{f"pred_{k}": preds[k] for k in sc}, **{f"cal_{k}": cal[k] for k in sc}}
                 ).write_parquet(MODELS_DIR / "test_preds_cliff.parquet")

    with open(MODELS_DIR / "feature_sets.json", "w") as f:
        json.dump(allsets, f, ensure_ascii=False, indent=1)
    for rows, name in [(RESULTS, "results_all"), (DIFFS, "results_diffs"), (RES_C, "results_cliff"),
                       (DIFF_C, "results_cliff_diffs"), (HYPER, "hyperparams")]:
        pl.DataFrame(rows).write_csv(PROC / f"{name}.csv")
    print(f"Zapisano wyniki w {PROC}")


if __name__ == "__main__":
    main()
