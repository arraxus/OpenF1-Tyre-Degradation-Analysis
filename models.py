import pickle
import warnings
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import xgboost as xgb
import optuna
from scipy.stats import kruskal, spearmanr
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.cluster import AgglomerativeClustering
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             f1_score, silhouette_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.utils.class_weight import compute_sample_weight
from config import PROC, N_SPLITS, OPTUNA_TRIALS, RANDOM_STATE
from features import get_feature_columns

warnings.filterwarnings("ignore")

NAMES = ["Stan 0", "Stan 1", "Stan 2"]
XGB_FIXED = dict(objective="multi:softprob", num_class=3, eval_metric="mlogloss",
                 random_state=RANDOM_STATE, tree_method="hist", verbosity=0)


def sort_df(df):
    return df.sort(["race_date", "driver_number", "stint_number", "tyre_life", "ts"])


def prepare_data(df):
    df = sort_df(df)
    feature_cols = get_feature_columns(df)
    X = df.select(feature_cols).to_numpy().astype(np.float32)
    y = df["target"].to_numpy().astype(np.int32)
    groups = df["race_date"].to_numpy()
    print(f"Cechy: {len(feature_cols)}, próbki: {len(X)}, klasy: {np.bincount(y)}")
    return X, y, groups, feature_cols


def chronological_split(groups, n_splits=N_SPLITS, quiet=False):
    # rosnące okno po całych wyścigach: trening na wcześniejszych GP, test na kolejnych
    # (ostatni fold testuje na wszystkich pozostałych GP, żeby żaden wyścig nie przepadł)
    races = np.unique(groups)
    step = max(1, len(races) // (n_splits + 1))
    splits = []
    for i in range(1, n_splits + 1):
        train_r = races[:i * step]
        test_r = races[i * step:] if i == n_splits else races[i * step:(i + 1) * step]
        if len(test_r) == 0:
            continue
        train_idx = np.where(np.isin(groups, train_r))[0]
        test_idx = np.where(np.isin(groups, test_r))[0]
        splits.append((train_idx, test_idx))
        if not quiet:
            print(f"Fold {i}: train {len(train_r)} GP ({len(train_idx)}), "
                  f"test {len(test_r)} GP ({len(test_idx)}): {', '.join(test_r)}")
    return splits


def impute(X_tr, X_te):
    # NaN i inf zastępuję medianą z treningu (LR i MLP nie radzą sobie z brakami)
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0
                    for c in X_tr.T], dtype=np.float32)
    return np.where(np.isfinite(X_tr), X_tr, med), np.where(np.isfinite(X_te), X_te, med)


def train_baselines(X, y, splits):
    models = {
        "Regresja logistyczna": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]),
        "MLP (64-32)": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, batch_size=256,
                                  max_iter=50, early_stopping=True, random_state=RANDOM_STATE))]),
    }
    for name, make in models.items():
        f1s = []
        for train_idx, test_idx in splits:
            X_tr, X_te = impute(X[train_idx], X[test_idx])
            y_tr, y_te = y[train_idx], y[test_idx]
            pipe = make()
            pipe.fit(X_tr, y_tr, clf__sample_weight=compute_sample_weight("balanced", y_tr))
            y_pred = pipe.predict(X_te)
            f1s.append(f1_score(y_te, y_pred, average="macro", zero_division=0))
        print(f"\n{name}: F1 = {np.mean(f1s):.3f} ± {np.std(f1s):.3f} (ostatni fold: {f1s[-1]:.3f})")
        print(classification_report(y_te, y_pred, target_names=NAMES, zero_division=0))


def train_reference(X, y, splits, feature_cols):
    # dolna granica: losowy klasyfikator oraz drzewo tylko na degradation_rate (z niego powstają etykiety PELT)
    j = feature_cols.index("degradation_rate")
    refs = {
        "Losowy (uniform)": (lambda: DummyClassifier(strategy="uniform", random_state=RANDOM_STATE), None),
        "Drzewo: tylko degradation_rate": (lambda: DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=50, class_weight="balanced", random_state=RANDOM_STATE), [j]),
    }
    for name, (make, cols) in refs.items():
        f1s = []
        for train_idx, test_idx in splits:
            Xa = X if cols is None else X[:, cols]
            Xa = np.nan_to_num(Xa, nan=0.0, posinf=0.0, neginf=0.0)
            m = make().fit(Xa[train_idx], y[train_idx])
            f1s.append(f1_score(y[test_idx], m.predict(Xa[test_idx]), average="macro", zero_division=0))
        print(f"\n{name}: F1 = {np.mean(f1s):.3f} ± {np.std(f1s):.3f} (ostatni fold: {f1s[-1]:.3f})")


def train_decision_tree(X, y, splits, feature_cols):
    f1s = []
    for train_idx, test_idx in splits:
        dt = DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                    class_weight="balanced", random_state=RANDOM_STATE)
        dt.fit(X[train_idx], y[train_idx])
        y_pred = dt.predict(X[test_idx])
        f1s.append(f1_score(y[test_idx], y_pred, average="macro", zero_division=0))
    print(f"\nDecision Tree: F1 = {np.mean(f1s):.3f} ± {np.std(f1s):.3f} (ostatni fold: {f1s[-1]:.3f})")

    # po pętli dt, y_pred i test_idx pochodzą z ostatniego foldu
    (PROC / "dt_rules.txt").write_text(export_text(dt, feature_names=feature_cols, max_depth=3))
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(dt, feature_names=feature_cols, class_names=NAMES, filled=True,
              max_depth=3, ax=ax, fontsize=7, impurity=False, proportion=True)
    ax.set_title("Drzewo decyzyjne (Decision Tree) — pierwsze 3 poziomy podziału", fontsize=13)
    plt.tight_layout()
    plt.savefig(PROC / "dt_tree.png", dpi=300, bbox_inches="tight")
    plt.close()
    plot_confusion_matrix(y[test_idx], y_pred, "Decision Tree", "dt_cm.png")
    return dt


def objective_xgb(trial, X, y, splits):
    params = {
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
    f1s = []
    for train_idx, test_idx in splits:
        y_tr = y[train_idx]
        model = xgb.XGBClassifier(**params, **XGB_FIXED)
        model.fit(X[train_idx], y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
        y_pred = model.predict(X[test_idx])
        f1s.append(f1_score(y[test_idx], y_pred, average="macro", zero_division=0))
    trial.set_user_attr("std", float(np.std(f1s)))
    return np.mean(f1s)


def train_xgboost(X, y, groups, splits, feature_cols):
    # hiperparametry dobieram tylko na wcześniejszych foldach, ostatni fold zostaje czystym testem
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
    )
    study.optimize(lambda t: objective_xgb(t, X, y, splits[:-1]),
                   n_trials=OPTUNA_TRIALS, show_progress_bar=True)
    params = {**study.best_params, **XGB_FIXED}
    print(f"\nXGBoost (Optuna, foldy do strojenia): F1 = {study.best_value:.3f} "
          f"± {study.best_trial.user_attrs['std']:.3f}")
    print(study.best_params)

    train_idx, test_idx = splits[-1]
    X_tr, y_tr, X_te, y_te = X[train_idx], y[train_idx], X[test_idx], y[test_idx]
    w = compute_sample_weight("balanced", y_tr)

    model = xgb.XGBClassifier(**params)
    model.fit(X_tr, y_tr, sample_weight=w)
    y_pred = model.predict(X_te)
    print(f"Ostatni fold (test): F1 = {f1_score(y_te, y_pred, average='macro', zero_division=0):.4f}")
    print(classification_report(y_te, y_pred, target_names=NAMES, zero_division=0))

    # kalibracja Platta uczona tylko na treningu: wewnętrzne foldy chronologiczne po wyścigach
    inner = chronological_split(groups[train_idx], n_splits=2, quiet=True)
    calibrated = CalibratedClassifierCV(xgb.XGBClassifier(**params), method="sigmoid", cv=inner)
    calibrated.fit(X_tr, y_tr, sample_weight=w)
    y_pred_cal = calibrated.predict(X_te)
    print(f"Po kalibracji (test): F1 = {f1_score(y_te, y_pred_cal, average='macro', zero_division=0):.4f}")

    plot_calibration_curve(y_te, model.predict_proba(X_te), calibrated.predict_proba(X_te))
    plot_confusion_matrix(y_te, y_pred, "XGBoost", "xgb_cm.png")

    for name, m in [("xgb_model", model), ("xgb_calibrated_model", calibrated)]:
        with open(PROC / f"{name}.pkl", "wb") as f:
            pickle.dump(m, f)
    return model, calibrated


def run_ablation(df, model, feature_cols, splits, drop):
    # te same hiperparametry co w głównym modelu, ale bez cech z `drop` w nazwie
    cols = [c for c in feature_cols if not any(d in c for d in drop)]
    d = sort_df(df)
    X = d.select(cols).to_numpy().astype(np.float32)
    y = d["target"].to_numpy().astype(np.int32)
    train_idx, test_idx = splits[-1]

    m = clone(model)
    m.fit(X[train_idx], y[train_idx], sample_weight=compute_sample_weight("balanced", y[train_idx]))
    y_pred = m.predict(X[test_idx])
    f1 = f1_score(y[test_idx], y_pred, average="macro", zero_division=0)
    print(f"\nAblacja, usunięte: {drop or 'nic'} -> {len(cols)} cech, F1-macro = {f1:.4f}")
    print(classification_report(y[test_idx], y_pred, target_names=NAMES, zero_division=0))
    return f1


def run_driver_segmentation(df, model, X, y, groups, splits):
    d = sort_df(df)
    train_idx, test_idx = splits[-1]
    tr, te = d[train_idx], d[test_idx]
    y_te, g_te = y[test_idx], groups[test_idx]
    y_pred = model.predict(X[test_idx])

    # profil kierowcy z treningu, z-score liczony osobno dla każdego wyścigu
    cols = ["brake_max", "wot_pct", "speed_std"]
    tr = tr.with_columns([
        ((pl.col(c) - pl.col(c).mean().over("session_key"))
         / (pl.col(c).std().over("session_key") + 1e-6)).alias(c + "_z") for c in cols
    ])
    prof = (tr.group_by("driver")
              .agg([pl.col(c + "_z").mean() for c in cols]
                   + [pl.col("brake_max").mean().alias("brake_raw"),
                      pl.col("wot_pct").mean().alias("wot_raw"),
                      pl.len().alias("n")])
              .filter(pl.col("n") >= 300).sort("driver"))
    feats = StandardScaler().fit_transform(prof.select([c + "_z" for c in cols]).to_numpy())

    labels = {}
    for k in (2, 3):
        labels[k] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(feats)
        print(f"Ward k={k}: silhouette = {silhouette_score(feats, labels[k]):.3f}, "
              f"liczności = {np.bincount(labels[k]).tolist()}")

    # numeruję klastry rosnąco po intensywności hamowania
    raw = labels[3]
    order = np.argsort([feats[raw == c, 0].mean() for c in range(3)])
    clusters = np.argsort(order)[raw]

    drivers_te = te["driver"].to_numpy()
    rows = []
    for drv in np.unique(drivers_te):
        m = drivers_te == drv
        if m.sum() < 50:
            continue
        yt, yp, g = y_te[m], y_pred[m], g_te[m]
        races = np.unique(g)
        switches = sum((yp[g == r][1:] != yp[g == r][:-1]).sum() for r in races)
        steps = sum(max((g == r).sum() - 1, 0) for r in races)
        rows.append({
            "driver": drv, "n": int(m.sum()),
            "acc": (yt == yp).mean() * 100,
            "f1": f1_score(yt, yp, average="macro", zero_division=0),
            "dist": "/".join(f"{(yt == k).mean() * 100:.0f}" for k in range(3)),
            "switch": switches / max(steps, 1) * 100,
        })

    res = (prof.with_columns(pl.Series("cluster", clusters))
               .join(pl.DataFrame(rows), on="driver", how="inner")
               .sort("f1", descending=True))

    print(f"\n{'Kierowca':<8} | {'Profil':<6} | {'n':>5} | {'Acc [%]':>7} | {'F1':>6} | {'S0/S1/S2':>9} | {'Przeł. [%]':>10}")
    for r in res.iter_rows(named=True):
        print(f"{r['driver']:<8} | {r['cluster']:<6} | {r['n']:>5} | {r['acc']:>7.1f} | "
              f"{r['f1']:>6.3f} | {r['dist']:>9} | {r['switch']:>10.1f}")

    groups_f1 = [res.filter(pl.col("cluster") == c)["f1"].to_numpy() for c in range(3)]
    for c, g in enumerate(groups_f1):
        if len(g):
            print(f"Profil {c}: n={len(g)}, F1 = {g.mean():.3f}")
    groups_f1 = [g for g in groups_f1 if len(g) > 0]
    if len(groups_f1) >= 2:
        h, p = kruskal(*groups_f1)
        print(f"Kruskal-Wallis (F1 między profilami): H = {h:.3f}, p = {p:.4f}")
    rho, p = spearmanr(res["switch"].to_numpy(), res["acc"].to_numpy())
    print(f"Spearman (przełączenia stanów vs accuracy): rho = {rho:.3f}, p = {p:.4f}")

    colors = ["#2ecc71", "#3498db", "#e74c3c"]
    cl = res["cluster"].to_numpy()
    x, yv = res["brake_raw"].to_numpy(), res["wot_raw"].to_numpy() * 100
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    for c in range(3):
        ax1.scatter(x[cl == c], yv[cl == c], c=colors[c], s=90, edgecolors="black",
                    label=f"Profil {c}", zorder=3)
    for name, xi, yi in zip(res["driver"], x, yv):
        ax1.annotate(name, (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax1.set_xlabel("Średnie brake_max w oknie")
    ax1.set_ylabel("Udział pełnego gazu WOT [%]")
    ax1.set_title("A. Profile telemetryczne kierowców (Ward)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    box = [res.filter(pl.col("cluster") == c)["f1"].to_numpy() for c in range(3)]
    bp = ax2.boxplot(box, patch_artist=True, showfliers=False)
    ax2.set_xticklabels([f"Profil {c}" for c in range(3)])
    rng = np.random.default_rng(RANDOM_STATE)
    for c in range(3):
        bp["boxes"][c].set_facecolor(colors[c])
        bp["boxes"][c].set_alpha(0.55)
        ax2.scatter(rng.normal(c + 1, 0.05, len(box[c])), box[c], color=colors[c],
                    edgecolors="black", zorder=4)
    ax2.set_ylabel("F1-macro na zbiorze testowym")
    ax2.set_title("B. F1-macro wewnątrz profili")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROC / "driver_segmentation.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, title, fname):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=NAMES,
                                            ax=ax, colorbar=False, cmap="Blues")
    ax.set_xlabel("Klasa przewidywana (Predicted label)")
    ax.set_ylabel("Klasa rzeczywista (True label)")
    ax.set_title(f"Macierz pomyłek — {title}", fontsize=11)
    plt.tight_layout()
    plt.savefig(PROC / fname, dpi=300, bbox_inches="tight")
    plt.close()


def plot_calibration_curve(y_true, p_before, p_after, k=2, fname="calibration_curve_stan2.png"):
    y_bin = (y_true == k).astype(int)
    fig, ax = plt.subplots(figsize=(7, 6))
    for p, label, color in [(p_before, "XGBoost przed kalibracją", "#d62728"),
                            (p_after, "Po kalibracji sigmoidalnej", "#1f77b4")]:
        frac, mean_pred = calibration_curve(y_bin, p[:, k], n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac, "o-", label=label, color=color)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Idealna kalibracja")
    ax.set_xlabel("Średnie przewidywane prawdopodobieństwo")
    ax.set_ylabel("Rzeczywisty odsetek klasy pozytywnej")
    ax.set_title(f"Krzywa kalibracji — klasa Stan {k}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROC / fname, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    df = pl.read_parquet(PROC / "features_all.parquet")
    X, y, groups, feature_cols = prepare_data(df)
    splits = chronological_split(groups)

    train_baselines(X, y, splits)
    train_reference(X, y, splits, feature_cols)
    train_decision_tree(X, y, splits, feature_cols)
    xgb_model, xgb_cal = train_xgboost(X, y, groups, splits, feature_cols)
    run_driver_segmentation(df, xgb_model, X, y, groups, splits)