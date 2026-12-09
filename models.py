import json
import warnings
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import xgboost as xgb
import optuna
from scipy.stats import kruskal
from sklearn.cluster import AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error, precision_recall_curve,
                             r2_score, roc_auc_score, silhouette_score)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree
from config import (PROC, MODELS_DIR, FEATURES_FILE, N_SPLITS, OPTUNA_TRIALS, RANDOM_STATE, FORECAST_HORIZONS,
                    FORECAST_H_MAIN, CLIFF_WARMUP_LAPS, CLIFF_HORIZON, CLIFF_MIN_POS)
from features import STYLE, ENV, LAGS, G, add_lag_features, make_forecast_frame, make_cliff_frame

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

CORR_LIMIT = 0.95
N_BOOT = 1000
SORT = ["race_date", "driver_number", "stint_number", "tyre_life"]
XGB_FIXED = dict(objective="reg:absoluteerror", eval_metric="mae", random_state=RANDOM_STATE,
                 tree_method="hist", verbosity=0)
# średnia prędkość z próbek równomiernych w czasie = dystans okrążenia / czas okrążenia (dowód w eda.py),
# więc w zadaniu bieżącym (cel = czas tego samego okrążenia) jest poza B i C; w prognozie nie ma tego problemu
PACE_PROXY = ["speed_mean"]
SETS_NOW = {
    "A": "wiek + mieszanka",
    "B": "A + telemetria względem startu stintu (dstart)",
    "C": "B + opóźnione nadwyżki (t-1..t-3)",
    "Bspeed": "B + speed_mean_dstart (diagnostyka: średnia prędkość = czas okrążenia)",
    "Babs": "A + telemetria absolutna (diagnostyka: identyfikuje tor)",
    "Bres": "A + telemetria bez informacji o tempie (diagnostyka: reszty względem ex_now)",
    "CW": "C + temperatura toru (zmiana od startu stintu)",
    "CI": "C + ruch (odstęp do poprzedzającego)",
    "CWI": "C + temperatura toru + ruch",
}
SETS_FC = {
    "A": "wiek + mieszanka",
    "T": "A + telemetria okrążenia t (dstart)",
    "P": "A + nadwyżki okrążeń t, t-1..t-3 (ostatnie tempo)",
    "PT": "P + telemetria okrążenia t (dstart)",
    "PTW": "PT + temperatura toru (zmiana od startu stintu)",
    "PTI": "PT + ruch (odstęp do poprzedzającego)",
    "PTWI": "PT + temperatura toru + ruch",
}
SETS_CLIFF = ("A", "P", "PT", "PTWI")
RESULTS, DIFFS = [], []


def prepare(df):
    df = df.sort(SORT)
    if "track_temp_dstart" not in df.columns:
        raise SystemExit("laps_features.parquet bez cech otoczenia (track_temp, intervals): uruchom ponownie pipeline_full.py")
    if "ex_now" not in df.columns:  # parquet sprzed dodania ex_now: lagi i ex_now liczone ponownie (te same wzory)
        print("laps_features.parquet bez ex_now: liczę lagi od nowa (można też powtórzyć pipeline_full.py)")
        df = add_lag_features(df)
    return df, df["race_date"].to_numpy()


def chronological_split(groups, n_splits=N_SPLITS, quiet=False):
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
        if not quiet:
            print(f"Fold {i}: train {len(train_r)} GP ({len(splits[-1][0])} okr.), "
                  f"test {len(test_r)} GP ({len(splits[-1][1])} okr.): {', '.join(test_r)}")
    return splits


def prune_correlated(df_train, cols, fname, what="Telemetria"):
    # |r| > CORR_LIMIT liczone tylko na zbiorze treningowym; z pary zostaje cecha wcześniejsza w kolejności `cols`
    corr = df_train.select(cols).to_pandas().corr().abs()
    kept, dropped = [], []
    for c in cols:
        hit = next((k for k in kept if corr.loc[c, k] > CORR_LIMIT), None)
        if hit is None:
            kept.append(c)
        else:
            dropped.append((c, hit, float(corr.loc[c, hit])))
    pl.DataFrame(dropped, schema=["cecha", "skorelowana_z", "r"], orient="row").write_csv(PROC / fname)
    print(f"{what}: {len(cols)} cech kandydatów, odpada {len(dropped)} (|r| > {CORR_LIMIT}, tylko trening): "
          f"{[d[0] for d in dropped]} -> {PROC / fname}")
    return kept


def residualize(df, cols, train_idx):
    # reszty regresji liniowej cecha ~ ex_now (tempo okrążenia względem startu stintu); współczynniki tylko z treningu.
    # Bres = A + reszty: ile telemetria niesie ponad tempo (diagnostyka, nie do prognozy: ex_now zależy od celu)
    ex = df["ex_now"].to_numpy().astype(float)
    out = []
    for c in cols:
        v = df[c].to_numpy().astype(float)
        m = train_idx[np.isfinite(ex[train_idx]) & np.isfinite(v[train_idx])]
        b, a = np.polyfit(ex[m], v[m], 1)
        out.append(pl.Series(c + "_res", v - (a + b * ex)))
    return df.with_columns(out)


def env_sets(df, train_idx, tag):
    # temperatura toru (1 cecha) i ruch (cechy odstępu; skorelowane odpadają, liczone tylko na treningu)
    return ["track_temp_dstart"], prune_correlated(df[train_idx], ENV[1:], f"dropped_features_env_{tag}.csv", "Ruch")


def sets_nowcast(df, train_idx):
    ok = [c for c in STYLE if c not in PACE_PROXY]
    rel = prune_correlated(df[train_idx], [f"{c}_dstart" for c in ok], "dropped_features_nowcast.csv")
    absol = [f"{c}{s}" for s in ("", "_roll") for c in ok]
    A = ["tyre_life", "compound_code"]
    df = residualize(df, rel, train_idx)
    W, I = env_sets(df, train_idx, "nowcast")
    C = A + rel + LAGS
    return df, {"A": A, "B": A + rel, "C": C, "Bspeed": A + rel + ["speed_mean_dstart"],
                "Babs": A + absol + rel, "Bres": A + [c + "_res" for c in rel],
                "CW": C + W, "CI": C + I, "CWI": C + W + I}


def sets_forecast(df, train_idx, tag):
    rel = prune_correlated(df[train_idx], [f"{c}_dstart" for c in STYLE], f"dropped_features_{tag}.csv")
    A = ["tyre_life", "compound_code"]
    P = A + ["ex_now"] + LAGS
    W, I = env_sets(df, train_idx, tag)
    PT = P + rel
    return {"A": A, "T": A + rel, "P": P, "PT": PT, "PTW": PT + W, "PTI": PT + I, "PTWI": PT + W + I}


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


def fit_xgb(X, y, splits):
    # hiperparametry tylko na foldach przed ostatnim; ostatni fold = czysty test
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(lambda t: objective(t, X, y, splits[:-1]), n_trials=OPTUNA_TRIALS)
    tr, te = splits[-1]
    model = xgb.XGBRegressor(**study.best_params, **XGB_FIXED).fit(X[tr], y[tr])
    return model, model.predict(X[te]), study.best_value


def fixed_models():
    # modele pomocnicze: regresja liniowa (Ridge), MLP, drzewo
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "Ridge": lambda: make_pipeline(imp(), StandardScaler(), Ridge(alpha=10.0)),
        "MLP (64-32)": lambda: make_pipeline(imp(), StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=0.01, batch_size=256, max_iter=200, early_stopping=True,
            random_state=RANDOM_STATE)),
        "Drzewo (gł. 4)": lambda: make_pipeline(imp(), DecisionTreeRegressor(
            max_depth=4, min_samples_leaf=50, random_state=RANDOM_STATE)),
    }


def export_tree(X_tr, y_tr, cols, tag):
    X_tr = SimpleImputer(strategy="median").fit_transform(X_tr)
    dt = DecisionTreeRegressor(max_depth=4, min_samples_leaf=50, random_state=RANDOM_STATE).fit(X_tr, y_tr)
    (PROC / f"dt_rules_{tag}.txt").write_text(export_text(dt, feature_names=cols, max_depth=3))
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(dt, feature_names=cols, filled=True, max_depth=3, ax=ax, fontsize=7, impurity=False)
    ax.set_title(f"Drzewo regresyjne ({tag}), pierwsze 3 poziomy; wartość = przewidywana nadwyżka [s]")
    plt.tight_layout()
    plt.savefig(PROC / f"dt_tree_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close()


def boot(df_te, y_te, preds, metrics=None):
    # bootstrap po stintach (okrążenia jednego stintu są zależne); różnice liczone na tych samych próbach
    codes = df_te.select(pl.struct(G).rank("dense")).to_series().to_numpy() - 1
    order = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes))]
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(bounds) - 1
    metrics = metrics or {"mae": mean_absolute_error, "r2": r2_score}
    res = {k: {m: [] for m in metrics} for k in preds}
    for _ in range(N_BOOT):
        idx = np.concatenate([order[bounds[i]:bounds[i + 1]] for i in rng.integers(0, n, n)])
        for k, p in preds.items():
            for m, fn in metrics.items():
                try:
                    res[k][m].append(fn(y_te[idx], p[idx]))
                except ValueError:  # próba bez pozytywnych okrążeń: metryka nieokreślona
                    res[k][m].append(np.nan)
    return {k: {m: np.array(v) for m, v in d.items()} for k, d in res.items()}


def ci(a):
    lo, hi = np.nanpercentile(a, [2.5, 97.5])
    return lo, hi


def evaluate(df, y_col, sets, tag, label, diffs, base_set, descr, naive=None, show=None):
    # strojenie XGBoost per zestaw (foldy przed ostatnim), test na ostatnim foldzie + bootstrap po stintach
    print(f"\n{'=' * 100}\n{label}\n{'=' * 100}")
    splits = chronological_split(df["race_date"].to_numpy())
    tr, te = splits[-1]
    y = df[y_col].to_numpy().astype(np.float32)
    y_te = y[te]
    preds = {"stała": np.full(len(te), np.median(y[tr]))}
    if naive is not None:
        preds["persystencja"] = naive(df, y, tr, te)
    models = {}
    for name, cols in sets.items():
        X = df.select(cols).to_numpy().astype(np.float32)
        models[name], preds[name], tuned = fit_xgb(X, y, splits)
        models[name].get_booster().save_model(MODELS_DIR / f"xgb_{tag}_{name}.json")
        print(f"Zestaw {name} ({descr[name]}): MAE strojenia {tuned:.3f} s, {len(cols)} cech")

    # modele pomocnicze na zestawie bazowym: średnia i odchylenie po foldach, ostatni fold do tabeli
    Xb = df.select(sets[base_set]).to_numpy().astype(np.float32)
    print(f"\nModele pomocnicze na zestawie {base_set} (stałe hiperparametry), MAE po foldach: średnia ± odch. (ostatni)")
    for name, make in fixed_models().items():
        maes = []
        for a, b in splits:
            p = make().fit(Xb[a], y[a]).predict(Xb[b])
            maes.append(mean_absolute_error(y[b], p))
        preds[name] = p
        print(f"  {name:<16}{np.mean(maes):.3f} ± {np.std(maes):.3f} ({maes[-1]:.3f})")
    export_tree(Xb[tr], y[tr], sets[base_set], tag)

    b = boot(df[te], y_te, preds)
    print(f"\nTEST (ostatni fold, {len(te)} okr., {df[te].select(G).unique().height} stintów); "
          f"przedziały 95% z bootstrapu po stintach ({N_BOOT}x)")
    print(f"{'model':<16}{'MAE [s]':>9}{'95% CI':>18}{'R2':>9}{'95% CI':>18}")
    for k, p in preds.items():
        m, r = mean_absolute_error(y_te, p), r2_score(y_te, p)
        (ml, mh), (rl, rh) = ci(b[k]["mae"]), ci(b[k]["r2"])
        print(f"{k:<16}{m:>9.3f}{f'[{ml:+.3f}; {mh:+.3f}]':>18}{r:>9.3f}{f'[{rl:+.3f}; {rh:+.3f}]':>18}")
        RESULTS.append(dict(zadanie=tag, model=k, mae=m, mae_lo=ml, mae_hi=mh, r2=r, r2_lo=rl, r2_hi=rh,
                            n_okr=len(te)))
    print("\nRÓŻNICE (MAE: ujemna = lepszy drugi model; R2: dodatnia = lepszy drugi model; sparowany bootstrap)")
    for a, c, what in diffs:
        dm, dr = b[c]["mae"] - b[a]["mae"], b[c]["r2"] - b[a]["r2"]
        (ml, mh), (rl, rh) = ci(dm), ci(dr)
        print(f"{what:<52} dMAE {dm.mean():+.3f} [{ml:+.3f}; {mh:+.3f}]   dR2 {dr.mean():+.3f} [{rl:+.3f}; {rh:+.3f}]")
        DIFFS.append(dict(zadanie=tag, opis=what, dmae=dm.mean(), dmae_lo=ml, dmae_hi=mh, dr2=dr.mean(),
                          dr2_lo=rl, dr2_hi=rh))

    print("\nTEST per GP: n okr., odch. std. celu, MAE [s]")
    gp = df[te]["gp_name"].to_numpy()
    show = show or [k for k in preds if k in ("stała", "persystencja", "Ridge") or k in sets]
    print(f"{'GP':<26}{'n':>6}{'std y':>7}" + "".join(f"{k:>14}" for k in show))
    for g in np.unique(gp):
        m = gp == g
        print(f"{g:<26}{m.sum():>6}{y_te[m].std():>7.2f}" + "".join(
            f"{mean_absolute_error(y_te[m], preds[k][m]):>14.3f}" for k in show))
    print("Stała na foldach strojenia (MAE): " + ", ".join(
        f"{mean_absolute_error(y[b2], np.full(len(b2), np.median(y[a2]))):.3f}" for a2, b2 in splits[:-1]))
    return dict(df=df, tr=tr, te=te, preds=preds, models=models, sets=sets)


def persistence(df, y, tr, te):
    # najprostsza prognoza: ostatnia nadwyżka okrążenia t plus typowy przyrost z treningu
    ex = df["ex_now"].to_numpy().astype(float)
    ok = np.isfinite(ex[tr])
    shift = np.median(y[tr][ok] - ex[tr][ok])
    return np.where(np.isfinite(ex[te]), ex[te] + shift, np.median(y[tr]))


def run_driver_analysis(df, main):
    # czy profile różnią się tempem degradacji (nachylenie stintu względem mediany toru i mieszanki)
    # oraz błędem prognozy na teście
    print(f"\n{'=' * 100}\nSEGMENTACJA KIEROWCÓW (profil z wyścigów treningowych, prognoza h={FORECAST_H_MAIN})\n{'=' * 100}")
    dfh, tr, te = main["df"], main["tr"], main["te"]
    train_races = list(np.unique(dfh["race_date"].to_numpy()[tr]))
    cols = ["brake_pct", "wot_pct", "speed_std"]
    t = df.filter(pl.col("race_date").is_in(train_races)).with_columns([
        ((pl.col(c) - pl.col(c).mean().over("session_key")) / (pl.col(c).std().over("session_key") + 1e-6)).alias(c + "_z")
        for c in cols])
    prof = (t.group_by("driver").agg([pl.col(c + "_z").mean() for c in cols] + [pl.len().alias("n")])
             .filter(pl.col("n") >= 100).sort("driver"))
    if prof.height < 6:
        print("za mało kierowców z profilem, pomijam")
        return
    feats = StandardScaler().fit_transform(prof.select([c + "_z" for c in cols]).to_numpy())
    lab = {}
    for k in (2, 3):
        lab[k] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(feats)
        print(f"Ward k={k}: silhouette = {silhouette_score(feats, lab[k]):.3f}, liczności = {np.bincount(lab[k]).tolist()}")
    raw = lab[3]
    order = np.argsort([feats[raw == c, 0].mean() for c in range(3)])  # numeracja rosnąco po intensywności hamowania
    prof = prof.with_columns(pl.Series("profil", np.argsort(order)[raw]))

    # nachylenie nadwyżki w stincie względem mediany toru i mieszanki (s/okr., po odrzuceniu rozgrzewania)
    rows = []
    for g in df.sort(G + ["tyre_life"]).partition_by(G, maintain_order=True):
        if g.height < 10 + CLIFF_WARMUP_LAPS:
            continue
        x, y = g["tyre_life"].to_numpy()[CLIFF_WARMUP_LAPS:].astype(float), g["lap_time_corr"].to_numpy()[CLIFF_WARMUP_LAPS:]
        rows.append(dict(session_key=g["session_key"][0], compound=g["compound"][0], driver=g["driver"][0],
                         slope=float(np.polyfit(x, y, 1)[0])))
    sl = pl.DataFrame(rows).with_columns(
        (pl.col("slope") - pl.col("slope").median().over("session_key", "compound")).alias("rel_slope"))
    drv = sl.group_by("driver").agg(pl.col("rel_slope").mean().alias("rel_slope"), pl.len().alias("stinty"))
    err = (dfh[te].with_columns(pl.Series("err", np.abs(main["preds"]["PT"] - dfh["target_f"].to_numpy()[te])))
                  .group_by("driver").agg(pl.col("err").mean().alias("mae_test"), pl.len().alias("n_test")))
    res = prof.join(drv, on="driver", how="left").join(err, on="driver", how="left").sort("profil", "driver")
    print(f"\n{'Kierowca':<9}{'profil':>7}{'stinty':>8}{'nachyl. wzgl. [s/okr.]':>24}{'MAE test [s]':>14}{'n test':>8}")
    for r in res.iter_rows(named=True):
        f = lambda v, fmt: "-" if v is None else format(v, fmt)
        print(f"{r['driver']:<9}{r['profil']:>7}{f(r['stinty'], 'd'):>8}{f(r['rel_slope'], '+.4f'):>24}"
              f"{f(r['mae_test'], '.3f'):>14}{f(r['n_test'], 'd'):>8}")
    for col, name in [("rel_slope", "nachylenie względne"), ("mae_test", "MAE prognozy na teście")]:
        groups = [res.filter((pl.col("profil") == c) & pl.col(col).is_not_null())[col].to_numpy() for c in range(3)]
        for c, g in enumerate(groups):
            print(f"  {name}, profil {c}: n={len(g)}, średnia {g.mean():+.4f}" if len(g) else f"  profil {c}: brak")
        g2 = [g for g in groups if len(g) >= 2]
        if len(g2) >= 2:
            h, p = kruskal(*g2)
            print(f"  Kruskal-Wallis ({name}): H = {h:.3f}, p = {p:.4f}")

    colors = ["#2ecc71", "#3498db", "#e74c3c"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    pf = res["profil"].to_numpy()
    for c in range(3):
        m = pf == c
        ax1.scatter(res["brake_pct_z"].to_numpy()[m], res["wot_pct_z"].to_numpy()[m], c=colors[c], s=80,
                    edgecolors="black", label=f"Profil {c}", zorder=3)
    for r in res.iter_rows(named=True):
        ax1.annotate(r["driver"], (r["brake_pct_z"], r["wot_pct_z"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax1.set(xlabel="brake_pct (z-score per wyścig)", ylabel="wot_pct (z-score per wyścig)",
            title="A. Profile telemetryczne kierowców (Ward, k=3)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    box = [res.filter((pl.col("profil") == c) & pl.col("rel_slope").is_not_null())["rel_slope"].to_numpy() for c in range(3)]
    ax2.boxplot(box, patch_artist=True, showfliers=False)
    ax2.set_xticklabels([f"Profil {c}" for c in range(3)])
    ax2.set(ylabel="nachylenie nadwyżki względem toru i mieszanki [s/okr.]", title="B. Tempo degradacji wg profilu")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROC / "driver_segmentation.png", dpi=200, bbox_inches="tight")
    plt.close()


CLS_FIXED = dict(objective="binary:logistic", eval_metric="logloss", random_state=RANDOM_STATE, tree_method="hist", verbosity=0)
CLS_DEFAULT = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                   min_child_weight=10, reg_lambda=5.0)
CLIFF_METRICS = {"ap": average_precision_score, "auc": roc_auc_score, "brier": brier_score_loss}
RES_C, DIFF_C = [], []


def usable_folds(y, splits):
    # fold strojenia nadaje się, gdy trening ma pozytywne okrążenia, a test co najmniej CLIFF_MIN_POS
    return [(a, b) for a, b in splits if y[a].sum() > 0 and y[b].sum() >= CLIFF_MIN_POS]


def fit_xgb_cls(X, y, splits):
    # Optuna maksymalizuje średnie AP na użytecznych foldach przed ostatnim; zwraca też predykcje poza próbą z tych foldów
    folds = usable_folds(y, splits[:-1])
    best, tuned = CLS_DEFAULT, float("nan")
    if folds:
        def obj(t):
            p = {"n_estimators": t.suggest_int("n_estimators", 100, 400), "max_depth": t.suggest_int("max_depth", 2, 4),
                 "learning_rate": t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                 "subsample": t.suggest_float("subsample", 0.6, 1.0), "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
                 "min_child_weight": t.suggest_int("min_child_weight", 5, 50), "gamma": t.suggest_float("gamma", 0, 5),
                 "reg_alpha": t.suggest_float("reg_alpha", 1e-4, 10, log=True), "reg_lambda": t.suggest_float("reg_lambda", 1, 50, log=True)}
            return float(np.mean([average_precision_score(y[b], xgb.XGBClassifier(**p, **CLS_FIXED).fit(X[a], y[a]).predict_proba(X[b])[:, 1])
                                  for a, b in folds]))
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(obj, n_trials=OPTUNA_TRIALS)
        best, tuned = study.best_params, study.best_value
    oos = [(y[b], xgb.XGBClassifier(**best, **CLS_FIXED).fit(X[a], y[a]).predict_proba(X[b])[:, 1]) for a, b in folds]
    oos = (np.concatenate([o[0] for o in oos]), np.concatenate([o[1] for o in oos])) if oos else (np.array([]), np.array([]))
    tr, te = splits[-1]
    model = xgb.XGBClassifier(**best, **CLS_FIXED).fit(X[tr], y[tr])
    return model, model.predict_proba(X[te])[:, 1], tuned, oos


def platt(oos, p_te):
    # kalibracja logistyczna na predykcjach poza próbą z foldów strojenia (model uczony na wcześniejszych wyścigach)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    if oos[0].sum() < CLIFF_MIN_POS:
        return None
    return LogisticRegression(C=1e6).fit(lg(oos[1]), oos[0]).predict_proba(lg(p_te))[:, 1]


def evaluate_cliff(df, sets, tag, label, base_set, diffs):
    print(f"\n{'=' * 100}\n{label}\n{'=' * 100}")
    splits = chronological_split(df["race_date"].to_numpy())
    tr, te = splits[-1]
    y = df["target_c"].to_numpy().astype(int)
    stint = df[te].select(pl.struct(G).rank("dense")).to_series().to_numpy()
    print(f"okrążeń: {df.height}, pozytywnych: {y.sum()} ({100 * y.mean():.1f}%); trening: {y[tr].sum()}, "
          f"test: {y[te].sum()} okr. z {df[te].filter(pl.col('event')).select(G).unique().height} stintów z cliffem "
          f"(na {df[te].select(G).unique().height} stintów testowych)")
    print("Foldy strojenia użyteczne (>= %d pozytywnych w teście): %d z %d" % (
        CLIFF_MIN_POS, len(usable_folds(y, splits[:-1])), len(splits) - 1))
    preds, cal, thr, models = {"stała": np.full(len(te), y[tr].mean())}, {}, {}, {}
    for name, cols in sets.items():
        X = df.select(cols).to_numpy().astype(np.float32)
        models[name], preds[name], tuned, oos = fit_xgb_cls(X, y, splits)
        models[name].get_booster().save_model(MODELS_DIR / f"xgb_{tag}_{name}.json")
        cal[name] = platt(oos, preds[name])
        if len(oos[0]) and oos[0].sum() > 0:
            pr, rc, th = precision_recall_curve(*oos)
            thr[name] = float(th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9))])
        print(f"Zestaw {name} ({SETS_FC[name]}): AP strojenia {tuned:.3f}, {len(cols)} cech, "
              f"OOS pozytywnych: {int(oos[0].sum())}")
    Xb = df.select(sets[base_set]).to_numpy().astype(np.float32)
    for name, mk in {"Regresja logistyczna": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
                     "Drzewo (gł. 4)": lambda: make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(
                         max_depth=4, min_samples_leaf=50, random_state=RANDOM_STATE))}.items():
        preds[name] = mk().fit(Xb[tr], y[tr]).predict_proba(Xb[te])[:, 1]
    y_te = y[te]
    b = boot(df[te], y_te, preds, CLIFF_METRICS)
    print(f"\nTEST (ostatni fold, {len(te)} okr., częstość pozytywnych {100 * y_te.mean():.1f}%); przedziały 95% z bootstrapu po stintach ({N_BOOT}x)")
    print(f"{'model':<22}{'AP':>7}{'95% CI':>18}{'AUC':>7}{'95% CI':>18}{'Brier':>8}{'Brier+Platt':>12}")
    for k, p in preds.items():
        ap, auc, br = average_precision_score(y_te, p), roc_auc_score(y_te, p), brier_score_loss(y_te, p)
        (al, ah), (cl, ch) = ci(b[k]["ap"]), ci(b[k]["auc"])
        bp = f"{brier_score_loss(y_te, cal[k]):.4f}" if cal.get(k) is not None else "-"
        print(f"{k:<22}{ap:>7.3f}{f'[{al:.3f}; {ah:.3f}]':>18}{auc:>7.3f}{f'[{cl:.3f}; {ch:.3f}]':>18}{br:>8.4f}{bp:>12}")
        RES_C.append(dict(zadanie=tag, model=k, ap=ap, ap_lo=al, ap_hi=ah, auc=auc, auc_lo=cl, auc_hi=ch, brier=br,
                          n_okr=len(te), n_poz=int(y_te.sum())))
    print("\nRÓŻNICE (AP i AUC: dodatnia = lepszy drugi model; sparowany bootstrap)")
    for a, c, what in diffs:
        da, du = b[c]["ap"] - b[a]["ap"], b[c]["auc"] - b[a]["auc"]
        (al, ah), (ul, uh) = ci(da), ci(du)
        print(f"{what:<52} dAP {np.nanmean(da):+.3f} [{al:+.3f}; {ah:+.3f}]   dAUC {np.nanmean(du):+.3f} [{ul:+.3f}; {uh:+.3f}]")
        DIFF_C.append(dict(zadanie=tag, opis=what, dap=np.nanmean(da), dap_lo=al, dap_hi=ah, dauc=np.nanmean(du), dauc_lo=ul, dauc_hi=uh))
    print("\nALARM (próg = maksimum F1 na predykcjach poza próbą z foldów strojenia, nie na teście)")
    print(f"{'zestaw':<8}{'próg':>7}{'precyzja':>10}{'czułość':>9}{'wykryte cliffy':>16}{'fałszywe alarmy /100 okr.':>27}")
    for name in sets:
        if name not in thr:
            continue
        al = preds[name] >= thr[name]
        tp = int((al & (y_te == 1)).sum())
        ev = np.unique(stint[y_te == 1])
        hit = sum(bool((al & (y_te == 1) & (stint == s)).any()) for s in ev)
        print(f"{name:<8}{thr[name]:>7.2f}{tp / max(al.sum(), 1):>10.2f}{tp / max(y_te.sum(), 1):>9.2f}"
              f"{f'{hit}/{len(ev)}':>16}{100 * (al & (y_te == 0)).sum() / max((y_te == 0).sum(), 1):>27.1f}")
    return dict(df=df, te=te, models=models, preds=preds, cal=cal, y_te=y_te)


def main():
    df, groups = prepare(pl.read_parquet(FEATURES_FILE))
    n_st = df.select(G).unique().height
    print(f"Dane: {df.height} okrążeń, {n_st} stintów, {df['race_date'].n_unique()} wyścigów; cel: excess_s = czas okrążenia "
          f"po korekcie paliwa minus mediana 3 najszybszych okrążeń stintu")

    # ZADANIE 1: bieżąca nadwyżka (cechy tego samego okrążenia)
    tr_i = chronological_split(groups, quiet=True)[-1][0]
    d1, sets1 = sets_nowcast(df, tr_i)
    evaluate(d1, "excess_s", sets1, "nowcast", "ZADANIE 1: bieżąca nadwyżka czasu okrążenia (cechy tego samego okrążenia)",
             [("stała", "A", "wiek i mieszanka ponad stałą (A-stała)"), ("stała", "B", "B ponad stałą (B-stała)"),
              ("stała", "C", "C ponad stałą (C-stała)"), ("A", "B", "telemetria względna ponad A (B-A)"),
              ("B", "C", "opóźnione nadwyżki ponad B (C-B)"), ("B", "Bspeed", "speed_mean_dstart ponad B (Bspeed-B)"),
              ("A", "Babs", "telemetria absolutna ponad A (Babs-A)"), ("stała", "Bres", "Bres ponad stałą (Bres-stała)"),
              ("B", "Bres", "usunięcie informacji o tempie z B (Bres-B)"),
              ("C", "CW", "temperatura toru ponad C (CW-C)"), ("C", "CI", "ruch ponad C (CI-C)"),
              ("C", "CWI", "temperatura i ruch ponad C (CWI-C)")],
             "B", SETS_NOW, show=["stała", "A", "B", "C", "CWI", "Ridge"])
    json.dump({"nowcast": sets1}, open(MODELS_DIR / "feature_sets.json", "w"), ensure_ascii=False, indent=1)

    # ZADANIE 2: prognoza nadwyżki h okrążeń do przodu
    allsets, main = {"nowcast": sets1}, None
    for h in FORECAST_HORIZONS:
        dh = make_forecast_frame(df, h).sort(SORT)
        tag = f"forecast_h{h}"
        sets = sets_forecast(dh, chronological_split(dh["race_date"].to_numpy(), quiet=True)[-1][0], tag)
        out = evaluate(dh, "target_f", sets, tag,
                       f"ZADANIE 2: prognoza nadwyżki czasu okrążenia za h={h} okr. (cechy do okrążenia t włącznie)",
                       [("stała", "A", "wiek i mieszanka ponad stałą (A-stała)"),
                        ("stała", "persystencja", "persystencja ponad stałą"),
                        ("A", "P", "ostatnie tempo ponad A (P-A)"), ("A", "T", "telemetria ponad A (T-A)"),
                        ("persystencja", "P", "P ponad persystencją"),
                        ("P", "PT", "telemetria ponad ostatnie tempo (PT-P)  <- główny wynik"),
                        ("stała", "PT", "PT ponad stałą (PT-stała)"),
                        ("PT", "PTW", "temperatura toru ponad PT (PTW-PT)"), ("PT", "PTI", "ruch ponad PT (PTI-PT)"),
                        ("PT", "PTWI", "temperatura i ruch ponad PT (PTWI-PT)")],
                       "PT", SETS_FC, naive=persistence, show=["stała", "persystencja", "P", "PT", "PTWI", "Ridge"])
        allsets[tag] = sets
        if h == FORECAST_H_MAIN:
            main = out
            pl.DataFrame({"tyre_life": dh[out["te"]]["tyre_life"], "compound": dh[out["te"]]["compound"], "y": dh[out["te"]]["target_f"],
                          **{f"pred_{k}": v for k, v in out["preds"].items() if k in ("stała", "persystencja", "P", "PT")}}
                         ).write_parquet(MODELS_DIR / "test_preds_forecast.parquet")

    # ZADANIE 3: ostrzeganie przed cliffem (klasyfikacja: cliff w ciągu najbliższych CLIFF_HORIZON okrążeń)
    dc = make_cliff_frame(df, CLIFF_HORIZON).sort(SORT)
    tag = f"cliff_h{CLIFF_HORIZON}"
    sc = sets_forecast(dc, chronological_split(dc["race_date"].to_numpy(), quiet=True)[-1][0], tag)
    sc = {k: sc[k] for k in SETS_CLIFF}
    oc = evaluate_cliff(dc, sc, tag, f"ZADANIE 3: ostrzeganie przed cliffem (cliff w okrążeniach t+1..t+{CLIFF_HORIZON}, cechy do t włącznie)",
                   "PT", [("stała", "A", "wiek i mieszanka ponad stałą (A-stała)"), ("A", "P", "ostatnie tempo ponad A (P-A)"),
                          ("P", "PT", "telemetria ponad ostatnie tempo (PT-P)"), ("PT", "PTWI", "temperatura i ruch ponad PT (PTWI-PT)")])
    allsets[tag] = sc
    pl.DataFrame({"y": oc["y_te"], **{f"pred_{k}": oc["preds"][k] for k in SETS_CLIFF}, **{f"cal_{k}": oc["cal"][k] for k in SETS_CLIFF if oc["cal"].get(k) is not None}}
                 ).write_parquet(MODELS_DIR / "test_preds_cliff.parquet")
    json.dump(allsets, open(MODELS_DIR / "feature_sets.json", "w"), ensure_ascii=False, indent=1)

    if main is not None:
        run_driver_analysis(df, main)

    pl.DataFrame(RESULTS).write_csv(PROC / "results_all.csv")
    pl.DataFrame(DIFFS).write_csv(PROC / "results_diffs.csv")
    pl.DataFrame(RES_C).write_csv(PROC / "results_cliff.csv")
    pl.DataFrame(DIFF_C).write_csv(PROC / "results_cliff_diffs.csv")
    print(f"\nZapisano: results_all.csv, results_diffs.csv, results_cliff.csv, results_cliff_diffs.csv w {PROC}")
    if len(FORECAST_HORIZONS) > 1:
        print("\nPODSUMOWANIE PROGNOZY wg horyzontu (MAE [s] na teście)")
        res = pl.DataFrame(RESULTS).filter(pl.col("zadanie").str.starts_with("forecast"))
        print(res.pivot(on="zadanie", index="model", values="mae").select(
            ["model"] + [f"forecast_h{h}" for h in FORECAST_HORIZONS]))
        d = pl.DataFrame(DIFFS).filter(pl.col("opis").str.contains("PT-P"))
        print(d.select("zadanie", "dmae", "dmae_lo", "dmae_hi"))


if __name__ == "__main__":
    main()