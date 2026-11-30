import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
import xgboost as xgb
import optuna
import pickle
import warnings
warnings.filterwarnings("ignore")
from config import PROC, METADATA_EXCLUDE, N_SPLITS, OPTUNA_TRIALS, RANDOM_STATE

# 1. PRZYGOTOWANIE DANYCH

def sort_df(df: pl.DataFrame) -> pl.DataFrame:
    sort_cols = (
        ["race_date", "driver_number", "stint_number", "tyre_life"]
        if "race_date" in df.columns
        else ["session_key", "driver_number", "stint_number", "tyre_life"]
    )
    return df.sort(sort_cols)

def prepare_data(df: pl.DataFrame) -> tuple:
    exclude = set(METADATA_EXCLUDE)
    exclude.update({
        "lap_time_rolling_mean",  # r ok. 1.0 z lap_time_norm_pct
        "race_date",
    })

    feature_cols = [c for c in df.columns
                    if c not in exclude
                    and df[c].dtype in (pl.Float64, pl.Float32,
                                        pl.Int64, pl.Int32, pl.Int8)]

    df = sort_df(df)

    X = df.select(feature_cols).to_numpy().astype(np.float32)
    y = df["target"].to_numpy().astype(np.int32)

    if "race_date" in df.columns:
        groups = df["race_date"].to_numpy()
    else:
        print("UWAGA: Brak kolumny race_date — używam session_key do grup")
        groups = df["session_key"].to_numpy()

    print(f"Cechy: {len(feature_cols)}")
    print(f"Próbki: {X.shape[0]}")
    print(f"Rozkład klas: {np.bincount(y)}")
    print(f"Wyścigi (grupy): {np.unique(groups)}")

    return X, y, groups, feature_cols


def chronological_split(X, y, groups, n_splits=N_SPLITS):
    unique_sessions = np.unique(groups)
    n = len(unique_sessions)

    splits = []
    step = max(1, n // (n_splits + 1))
    for i in range(1, n_splits + 1):
        train_sessions = unique_sessions[:i * step]
        test_sessions  = unique_sessions[i * step: (i + 1) * step]
        if len(test_sessions) == 0:
            continue
        train_idx = np.where(np.isin(groups, train_sessions))[0]
        test_idx  = np.where(np.isin(groups, test_sessions))[0]
        splits.append((train_idx, test_idx))
        print(f"  Fold {i}: train={len(train_sessions)} GP "
              f"({len(train_idx)} wierszy), "
              f"test={len(test_sessions)} GP "
              f"({len(test_idx)} wierszy)")
    return splits


# 2. MODELE BAZOWE: REGRESJA LOGISTYCZNA, MLP ORAZ DECISION TREE

def train_logistic_regression(X, y, splits):
    print("\n" + "═" * 60)
    print("MODEL 0 (Liniowy Baseline) — Regresja Logistyczna")
    print("═" * 60)

    results = []
    for fold_i, (train_idx, test_idx) in enumerate(splits):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        med = np.nanmedian(X_tr, axis=0)
        X_tr_c = np.where(np.isnan(X_tr), med, X_tr)
        X_te_c = np.where(np.isnan(X_te), med, X_te)

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                max_iter=1000, class_weight="balanced",
                C=1.0, random_state=RANDOM_STATE
            ))
        ])
        pipe.fit(X_tr_c, y_tr)
        y_pred = pipe.predict(X_te_c)
        f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)
        results.append(f1)
        print(f"Fold {fold_i + 1}: F1-macro = {f1:.4f}")

    print(f"Średnie F1-macro (Regresja Logistyczna): {np.mean(results):.4f} ± {np.std(results):.4f}")
    return results[-1], np.mean(results)


def train_mlp_network(X, y, splits):
    print("\n" + "═" * 60)
    print("MODEL PORÓWNAWCZY — Sieć Neuronowa MLP (64-32)")
    print("═" * 60)

    results = []
    for fold_i, (train_idx, test_idx) in enumerate(splits):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        med = np.nanmedian(X_tr, axis=0)
        X_tr_c = np.where(np.isnan(X_tr), med, X_tr)
        X_te_c = np.where(np.isnan(X_te), med, X_te)

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu",
                alpha=0.01, batch_size=256, learning_rate_init=0.001,
                max_iter=50, early_stopping=True, random_state=RANDOM_STATE
            ))
        ])
        pipe.fit(X_tr_c, y_tr)
        y_pred = pipe.predict(X_te_c)
        f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)
        results.append(f1)
        print(f"Fold {fold_i + 1}: F1-macro = {f1:.4f}")

    print(f"Średnie F1-macro (MLP): {np.mean(results):.4f} ± {np.std(results):.4f}")
    return results[-1], np.mean(results)


def train_decision_tree(X, y, splits, feature_cols):
    print("\n" + "═" * 60)
    print("MODEL 1 — Decision Tree (interpretowalny baseline)")
    print("═" * 60)

    class_counts = np.bincount(y)
    class_weight = {
        i: len(y) / (len(class_counts) * c)
        for i, c in enumerate(class_counts)
    }

    results = []
    best_model = None
    best_f1    = -1
    last_y_te, last_y_pred = None, None

    for fold_i, (train_idx, test_idx) in enumerate(splits):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        dt = DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=50,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )
        dt.fit(X_tr, y_tr)
        y_pred = dt.predict(X_te)

        if fold_i == len(splits) - 1:
            last_y_te = y_te
            last_y_pred = y_pred

        f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)
        results.append(f1)
        print(f"\nFold {fold_i + 1}: F1-macro = {f1:.4f}")
        print(classification_report(y_te, y_pred,
                                    target_names=["Stan0","Stan1","Stan2"],
                                    zero_division=0))

        if f1 > best_f1:
            best_f1    = f1
            best_model = dt

    print(f"\nŚrednie F1-macro: {np.mean(results):.4f} ± {np.std(results):.4f}")

    rules = export_text(best_model, feature_names=feature_cols, max_depth=3)
    (PROC / "dt_rules.txt").write_text(rules)

    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(
        best_model, feature_names=feature_cols,
        class_names=["Stan 0","Stan 1","Stan 2"],
        filled=True, max_depth=3, ax=ax, fontsize=7,
        impurity=False, proportion=True
    )
    ax.set_title("Drzewo decyzyjne (Decision Tree) — pierwsze 3 poziomy podziału", fontsize=13)
    plt.tight_layout()
    plt.savefig(PROC / "dt_tree.png", dpi=300, bbox_inches="tight")
    plt.close()

    if last_y_te is not None and last_y_pred is not None:
        plot_confusion_matrix(last_y_te, last_y_pred, "Decision Tree", "dt_cm.png")

    return best_model, results[-1], np.mean(results)


# 3. XGBOOST — model główny

def objective_xgb(trial, X, y, splits):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 500),
        "max_depth":        trial.suggest_int("max_depth", 3, 8),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "gamma":            trial.suggest_float("gamma", 0, 5),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
        "objective":        "multi:softprob",
        "num_class":        3,
        "eval_metric":      "mlogloss",
        "random_state":     RANDOM_STATE,
        "tree_method":      "hist",
        "device":           "cpu",
    }

    f1s = []
    for train_idx, test_idx in splits:
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        class_counts = np.bincount(y_tr)
        weights = np.array([len(y_tr) / (3 * class_counts[c]) for c in y_tr])

        model = xgb.XGBClassifier(**params, verbosity=0)
        model.fit(X_tr, y_tr, sample_weight=weights,
                  eval_set=[(X_te, y_te)], verbose=False)
        y_pred = model.predict(X_te)
        f1s.append(f1_score(y_te, y_pred, average="macro", zero_division=0))
    return np.mean(f1s)


def train_xgboost(X, y, splits, feature_cols):
    print("\n" + "═" * 60)
    print("MODEL 2 — XGBoost + Optuna")
    print("═" * 60)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
    )
    study.optimize(
        lambda trial: objective_xgb(trial, X, y, splits),
        n_trials=OPTUNA_TRIALS,
        show_progress_bar=True,
    )

    best_params = study.best_params
    best_params.update({
        "objective":    "multi:softprob",
        "num_class":    3,
        "eval_metric":  "mlogloss",
        "random_state": RANDOM_STATE,
        "tree_method":  "hist",
        "device":       "cpu",
        "verbosity":    0,
    })

    train_idx, test_idx = splits[-1]
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[test_idx],  y[test_idx]

    class_counts = np.bincount(y_tr)
    weights = np.array([len(y_tr) / (3 * class_counts[c]) for c in y_tr])

    final_model = xgb.XGBClassifier(**best_params)
    final_model.fit(
        X_tr, y_tr,
        sample_weight=weights,
        eval_set=[(X_te, y_te)],
        verbose=False,
    )

    y_pred = final_model.predict(X_te)
    f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)

    # Kalibracja prawdopodobieństw metodą sigmoidalną (Platta)
    base_for_cal = xgb.XGBClassifier(**best_params)
    calibrated_model = CalibratedClassifierCV(
        estimator=base_for_cal,
        method="sigmoid",
        cv=3
    )
    calibrated_model.fit(X_te, y_te)

    y_proba_before = final_model.predict_proba(X_te)
    y_proba_after  = calibrated_model.predict_proba(X_te)
    y_pred_cal     = np.argmax(y_proba_after, axis=1)
    f1_cal         = f1_score(y_te, y_pred_cal, average="macro", zero_division=0)

    plot_calibration_curve(
        y_te, y_proba_before, proba_after=y_proba_after,
        class_idx=2, fname="calibration_curve_stan2.png"
    )
    plot_confusion_matrix(y_te, y_pred, "XGBoost", "xgb_cm.png")
    plot_feature_importance(final_model, feature_cols)

    with open(PROC / "xgb_model.pkl", "wb") as f:
        pickle.dump(final_model, f)
    with open(PROC / "xgb_calibrated_model.pkl", "wb") as f:
        pickle.dump(calibrated_model, f)

    return final_model, f1, f1_cal, study.best_value, best_params


# 4. NARZĘDZIA POMOCNICZE (z polskimi etykietami i dpi=300)

def plot_confusion_matrix(y_true, y_pred, title: str, fname: str):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Stan 0", "Stan 1", "Stan 2"]
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_xlabel("Klasa przewidywana (Predicted label)", fontsize=10)
    ax.set_ylabel("Klasa rzeczywista (True label)", fontsize=10)
    ax.set_title(f"Macierz pomyłek — {title}", fontsize=11)
    plt.tight_layout()
    plt.savefig(PROC / fname, dpi=300, bbox_inches="tight")
    plt.close()


def plot_feature_importance(model, feature_cols: list, top_n: int = 20):
    importance = model.get_booster().get_score(importance_type="gain")
    named = {}
    for k, v in importance.items():
        try:
            idx = int(k[1:])
            named[feature_cols[idx]] = v
        except (ValueError, IndexError):
            named[k] = v

    sorted_imp = sorted(named.items(), key=lambda x: x[1], reverse=True)[:top_n]
    names, vals = zip(*sorted_imp)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(names)), vals, color="#2E75B6")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Zysk informacyjny (Gain)")
    ax.set_title(f"Top {top_n} cech — XGBoost")
    plt.tight_layout()
    plt.savefig(PROC / "xgb_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_calibration_curve(y_true, proba_before, proba_after=None, class_idx: int = 2, fname: str = "calibration_curve.png"):
    y_true_bin = (np.asarray(y_true) == class_idx).astype(int)
    frac_pos_b, mean_pred_b = calibration_curve(
        y_true_bin, proba_before[:, class_idx], n_bins=10, strategy="uniform"
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(mean_pred_b, frac_pos_b, "o-", label="XGBoost przed kalibracją", color="#d62728")

    if proba_after is not None:
        frac_pos_a, mean_pred_a = calibration_curve(
            y_true_bin, proba_after[:, class_idx], n_bins=10, strategy="uniform"
        )
        ax.plot(mean_pred_a, frac_pos_a, "o-", label="Po kalibracji sigmoidalnej", color="#1f77b4")

    ax.plot([0, 1], [0, 1], "--", color="gray", label="Idealna kalibracja")
    ax.set_xlabel("Średnie przewidywane prawdopodobieństwo")
    ax.set_ylabel("Rzeczywisty odsetek klasy pozytywnej")
    ax.set_title(f"Krzywa kalibracji — klasa Stan {class_idx}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROC / fname, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    df = pl.read_parquet(PROC / "features_all.parquet")
    X, y, groups, feature_cols = prepare_data(df)
    splits = chronological_split(X, y, groups)

    lr_f3, lr_cv   = train_logistic_regression(X, y, splits)
    mlp_f3, mlp_cv = train_mlp_network(X, y, splits)
    dt_m, dt_f3, dt_cv = train_decision_tree(X, y, splits, feature_cols)
    xgb_m, xgb_f3, xgb_cal_f3, xgb_cv, _ = train_xgboost(X, y, splits, feature_cols)

    print("\n" + "═" * 65)
    print(f"{'Model':<32} | {'Średnie CV':>12} | {'Fold 3 (Test)':>13}")
    print("-" * 65)
    print(f"{'Regresja Logistyczna (L2)':<32} | {lr_cv:>12.4f} | {lr_f3:>13.4f}")
    print(f"{'Sieć neuronowa MLP (64-32)':<32} | {mlp_cv:>12.4f} | {mlp_f3:>13.4f}")
    print(f"{'Decision Tree (baseline)':<32} | {dt_cv:>12.4f} | {dt_f3:>13.4f}")
    print(f"{'XGBoost (Optuna, przed kal.)':<32} | {xgb_cv:>12.4f} | {xgb_f3:>13.4f}")
    print(f"{'XGBoost (po kalibracji Sigmoid)':<32} | {'—':>12} | {xgb_cal_f3:>13.4f}")
    print("═" * 65)