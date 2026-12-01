import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, classification_report, brier_score_loss
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import pickle
from config import PROC, RANDOM_STATE
from models import prepare_data, chronological_split, sort_df
from scipy.stats import spearmanr, kruskal
from sklearn.metrics import silhouette_score, balanced_accuracy_score
from sklearn.cluster import AgglomerativeClustering

def run_additional_baselines(X, y, splits):
    print("\n" + "═" * 65)
    print("1. DODATKOWE MODELE: Logistic Regression (Baseline) & Sieć MLP")
    print("═" * 65)

    lr_f1s, mlp_f1s = [], []

    for fold_i, (train_idx, test_idx) in enumerate(splits):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        # Uzupełnienie ewentualnych NaN medianą (ważne dla LR i MLP)
        finite_tr = np.isfinite(X_tr)
        med = np.zeros(X_tr.shape[1], dtype=np.float32)
        for col in range(X_tr.shape[1]):
            values = X_tr[finite_tr[:, col], col]
            if values.size:
                med[col] = np.median(values)

        X_tr_clean = np.where(finite_tr, X_tr, med)
        X_te_clean = np.where(np.isfinite(X_te), X_te, med)

        # A. Wieloklasowa Regresja Logistyczna (zupełny baseline liniowy)
        lr_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=1.0,
                random_state=RANDOM_STATE
            ))
        ])
        lr_pipe.fit(X_tr_clean, y_tr)
        y_pred_lr = lr_pipe.predict(X_te_clean)
        f1_lr = f1_score(y_te, y_pred_lr, average="macro", zero_division=0)
        lr_f1s.append(f1_lr)

        # B. Sieć neuronowa MLP (Multilayer Perceptron)
        # Ważenie próbek dla MLP przez balansowanie lub architekturę 64-32
        mlp_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=0.01,
                batch_size=256,
                learning_rate_init=0.001,
                max_iter=50,
                early_stopping=True,
                random_state=RANDOM_STATE
            ))
        ])
        mlp_pipe.fit(
            X_tr_clean,
            y_tr,
            mlp__sample_weight = compute_sample_weight("balanced", y_tr),
        )
        y_pred_mlp = mlp_pipe.predict(X_te_clean)
        f1_mlp = f1_score(y_te, y_pred_mlp, average="macro", zero_division=0)
        mlp_f1s.append(f1_mlp)

        print(f"Fold {fold_i+1}: Logistic Regression F1 = {f1_lr:.4f} | MLP (64x32) F1 = {f1_mlp:.4f}")
        if fold_i == len(splits) - 1:
            print(f"\n--- Raport dla Fold {fold_i + 1}: Regresja Logistyczna ---")
            print(classification_report(
                y_te, y_pred_lr, labels=[0, 1, 2],
                target_names = ["Stan0", "Stan1", "Stan2"], zero_division = 0
            ))
            print(f"\n--- Raport dla Fold {fold_i + 1}: Sieć neuronowa MLP ---")
            print(classification_report(
                y_te, y_pred_mlp, labels=[0, 1, 2],
                target_names = ["Stan0", "Stan1", "Stan2"], zero_division = 0
            ))

    print(f"\nPODSUMOWANIE DO TABELI W PRACY INŻYNIERSKIEJ:")
    print(f"Logistic Regression: średnie F1-macro = {np.mean(lr_f1s):.3f} ± {np.std(lr_f1s):.3f} (Fold {fold_i + 1}: {lr_f1s[-1]:.3f})")
    print(f"MLP Neural Network:  średnie F1-macro = {np.mean(mlp_f1s):.3f} ± {np.std(mlp_f1s):.3f} (Fold {fold_i + 1}: {mlp_f1s[-1]:.3f})")
    return lr_f1s, mlp_f1s


def _repel_labels(x_vals, y_vals, x_pad=0.055, y_pad=0.038, n_iter=40):
    """Proste rozsuwanie etykiet w znormalizowanej przestrzeni osi wykresu."""
    x_span = np.ptp(x_vals) + 1e-9
    y_span = np.ptp(y_vals) + 1e-9
    xn = (x_vals - x_vals.min()) / x_span
    yn = (y_vals - y_vals.min()) / y_span

    lx = np.clip(xn + 0.012, 0.02, 0.93)
    ly = np.clip(yn + 0.012, 0.03, 0.95)

    n = len(xn)
    for _ in range(n_iter):
        for i in range(n):
            for j in range(i + 1, n):
                dx = lx[i] - lx[j]
                dy = ly[i] - ly[j]
                if abs(dx) < x_pad and abs(dy) < y_pad:
                    push_y = (y_pad - abs(dy)) * 0.55 + 0.004
                    sign_y = 1.0 if dy >= 0 else -1.0
                    ly[i] = np.clip(ly[i] + sign_y * push_y, 0.03, 0.96)
                    ly[j] = np.clip(ly[j] - sign_y * push_y, 0.03, 0.96)

                    push_x = (x_pad - abs(dx)) * 0.25
                    sign_x = 1.0 if dx >= 0 else -1.0
                    lx[i] = np.clip(lx[i] + sign_x * push_x, 0.02, 0.93)
                    lx[j] = np.clip(lx[j] - sign_x * push_x, 0.02, 0.93)

    return x_vals.min() + lx * x_span, y_vals.min() + ly * y_span


def run_driver_segmentation(df: pl.DataFrame, model, X, y, groups, splits):
    print("\n" + "═" * 82)
    print("2. SEGMENTACJA KIEROWCÓW (Out-of-sample Ward Clustering + analiza stabilności)")
    print("═" * 82)

    df_sorted = sort_df(df)
    if len(df_sorted) != len(X):
        raise ValueError(f"Niezgodność wymiarów: len(df_sorted)={len(df_sorted)} != len(X)={len(X)}.")

    train_idx, test_idx = splits[-1]
    df_train = df_sorted[train_idx]
    df_test = df_sorted[test_idx]
    X_te, y_te = X[test_idx], y[test_idx]
    groups_te = groups[test_idx]

    y_pred = model.predict(X_te)

    # 1. Profile telemetryczne wyłącznie na zbiorze treningowym (normalizacja wewnątrz sesji)
    race_candidates = ["session_key", "meeting_key", "circuit_short_name", "race", "event", "gp", "round"]
    race_col = next((c for c in race_candidates if c in df_train.columns), None)
    telemetry_cols = ["brake_max", "wot_pct", "speed_std"]

    if race_col is not None:
        print(f"Normalizacja wewnątrz wyścigu (Z-score) względem kolumny: '{race_col}'")
        df_prof_src = df_train.with_columns([
            (
                (pl.col(c) - pl.col(c).mean().over(race_col)) /
                (pl.col(c).std().over(race_col).fill_null(0.0) + 1e-6)
            ).alias(f"{c}_norm")
            for c in telemetry_cols
        ])
        agg_exprs = [
            pl.col("brake_max_norm").mean().alias("agresja_hamowania"),
            pl.col("wot_pct_norm").mean().alias("pelny_gaz_wot"),
            pl.col("speed_std_norm").mean().alias("zmiennosc_predkosci"),
            pl.col("wot_pct").mean().alias("wot_raw"),
            pl.col("brake_max").mean().alias("brake_raw"),
            pl.col("speed_std").mean().alias("speed_std_raw"),
            pl.len().alias("n_okien_train"),
        ]
    else:
        df_prof_src = df_train
        agg_exprs = [
            pl.col("brake_max").mean().alias("agresja_hamowania"),
            pl.col("wot_pct").mean().alias("pelny_gaz_wot"),
            pl.col("speed_std").mean().alias("zmiennosc_predkosci"),
            pl.col("wot_pct").mean().alias("wot_raw"),
            pl.col("brake_max").mean().alias("brake_raw"),
            pl.col("speed_std").mean().alias("speed_std_raw"),
            pl.len().alias("n_okien_train"),
        ]

    drv_profiles = (
        df_prof_src.group_by("driver")
        .agg(agg_exprs)
        .filter(pl.col("n_okien_train") >= 300)
        .sort("driver")
    )

    feat_clust = drv_profiles.select([
        "agresja_hamowania", "pelny_gaz_wot", "zmiennosc_predkosci"
    ]).to_numpy()

    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(feat_clust)

    # Porównanie Silhouette Score dla k=2 i k=3 (metoda Warda unika klastrów n=1)
    for k_test in [2, 3]:
        lbl_tmp = AgglomerativeClustering(n_clusters=k_test, linkage="ward").fit_predict(feat_scaled)
        counts_tmp = np.bincount(lbl_tmp)
        print(f"Ward Clustering (k={k_test}): Silhouette = {silhouette_score(feat_scaled, lbl_tmp):.3f}, liczności = {counts_tmp.tolist()}")

    ward = AgglomerativeClustering(n_clusters=3, linkage="ward")
    raw_clusters = ward.fit_predict(feat_scaled)
    sil_score = silhouette_score(feat_scaled, raw_clusters)

    # Deterministyczne sortowanie i nazewnictwo klastrów zgodne z ich rzeczywistą charakterystyką fizyczną
    cluster_stats_raw = []
    for c in range(3):
        m = raw_clusters == c
        centroid = feat_scaled[m].mean(axis=0)  # [brake_norm, wot_norm, speed_std_norm]
        cluster_stats_raw.append((c, int(m.sum()), centroid))

    # Sortujemy po znormalizowanej intensywności hamowania (centroid[0])
    cluster_stats_raw.sort(key=lambda x: x[2][0])
    remap = {old_id: new_id for new_id, (old_id, _, _) in enumerate(cluster_stats_raw)}
    clusters = np.array([remap[c] for c in raw_clusters])

    cluster_names = {}
    short_labels = []
    for new_id, (_, count, centroid) in enumerate(cluster_stats_raw):
        if count == 1 or centroid[2] < -1.5:
            cluster_names[new_id] = f"Profil {new_id}: Niska wariancja prędkości (outlier)"
            short_labels.append(f"Profil {new_id}\n(Niska war. V)")
        elif centroid[0] < -0.3:
            cluster_names[new_id] = f"Profil {new_id}: Niższa intensywność hamowania"
            short_labels.append(f"Profil {new_id}\n(Niższe ham.)")
        else:
            cluster_names[new_id] = f"Profil {new_id}: Wyższa energia hamowania"
            short_labels.append(f"Profil {new_id}\n(Wyższe ham.)")

    drv_profiles = drv_profiles.with_columns([
        pl.Series("cluster_id", clusters),
        pl.Series("cluster_name", [cluster_names[c] for c in clusters]),
    ])

    # 2. Metryki ewaluacji na zbiorze testowym + rozkład klas S0/S1/S2
    drivers_te = df_test["driver"].to_numpy()
    driver_eval_rows = []

    for drv in np.unique(drivers_te):
        mask = drivers_te == drv
        if mask.sum() < 50:
            continue

        y_t = y_te[mask]
        y_p = y_pred[mask]
        g_t = groups_te[mask]

        acc = np.mean(y_p == y_t) * 100.0
        bal_acc = balanced_accuracy_score(y_t, y_p) * 100.0
        f1_m = f1_score(y_t, y_p, average="macro", zero_division=0)
        s0_pct = np.mean(y_t == 0) * 100.0
        s1_pct = np.mean(y_t == 1) * 100.0
        s2_pct = np.mean(y_t == 2) * 100.0

        switches = 0
        transitions = 0
        for grp in np.unique(g_t):
            grp_pred = y_p[g_t == grp]
            if len(grp_pred) > 1:
                switches += np.sum(grp_pred[1:] != grp_pred[:-1])
                transitions += len(grp_pred) - 1
        switch_rate = (switches / transitions * 100.0) if transitions > 0 else 0.0

        driver_eval_rows.append({
            "driver": drv,
            "n_win_test": int(mask.sum()),
            "accuracy": acc,
            "bal_accuracy": bal_acc,
            "f1_macro": f1_m,
            "s0_pct": s0_pct,
            "s1_pct": s1_pct,
            "s2_pct": s2_pct,
            "switch_rate": switch_rate,
        })

    df_eval = pl.DataFrame(driver_eval_rows)
    df_merged = drv_profiles.join(df_eval, on="driver", how="inner").sort("f1_macro", descending=True)

    print(f"\n{'Kierowca':<8} | {'Profil':<8} | {'Test n':>6} | {'Acc [%]':>8} | {'F1-macro':>8} | {'S0/S1/S2 [%]':>15} | {'Przeł. [%]':>10}")
    print("-" * 82)
    for row in df_merged.iter_rows(named=True):
        dist_str = f"{row['s0_pct']:.0f}/{row['s1_pct']:.0f}/{row['s2_pct']:.0f}"
        print(
            f"{row['driver']:<8} | Profil {row['cluster_id']} | {row['n_win_test']:>6} | "
            f"{row['accuracy']:>7.1f}% | {row['f1_macro']:>8.3f} | {dist_str:>15} | {row['switch_rate']:>9.1f}%"
        )

    # 3. Podsumowanie per klaster + test Kruskala-Wallisa
    print("\n--- PODSUMOWANIE PER PROFIL (Zbiór testowy) ---")
    cluster_summary = (
        df_merged.group_by(["cluster_id", "cluster_name"])
        .agg([
            pl.len().alias("n_kierowcow"),
            pl.col("accuracy").mean().alias("acc_mean"),
            pl.col("accuracy").std().alias("acc_std"),
            pl.col("f1_macro").mean().alias("f1_mean"),
            pl.col("f1_macro").std().alias("f1_std"),
            pl.col("switch_rate").mean().alias("switch_mean"),
        ])
        .sort("cluster_id")
    )
    for r in cluster_summary.iter_rows(named=True):
        print(
            f"{r['cluster_name']:<40} (n={r['n_kierowcow']}): "
            f"Acc = {r['acc_mean']:.1f}% ± {r['acc_std'] or 0:.1f}% | "
            f"F1-macro = {r['f1_mean']:.3f} ± {r['f1_std'] or 0:.3f} | "
            f"Przełączenia = {r['switch_mean']:.1f}%"
        )

    groups_f1 = [
        df_merged.filter(pl.col("cluster_id") == c)["f1_macro"].to_numpy()
        for c in range(3)
        if len(df_merged.filter(pl.col("cluster_id") == c)) > 0
    ]
    if len(groups_f1) >= 2:
        kw_stat, kw_p = kruskal(*groups_f1)
        print(f"Test Kruskala-Wallisa dla F1-macro między profilami: H = {kw_stat:.3f} (p = {kw_p:.4f})")

    rho, p_val = spearmanr(df_merged["switch_rate"].to_numpy(), df_merged["accuracy"].to_numpy())
    print(f"Korelacja Spearmana (częstość przełączeń stanów vs Accuracy): rho = {rho:.3f} (p = {p_val:.4f})")

    # 4. Wykres 2-panelowy bez nachodzących etykiet + punkty na boxplocie
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    colors = ["#2ecc71", "#3498db", "#e74c3c"]

    x_val = df_merged["brake_raw"].to_numpy()
    wot_raw = df_merged["wot_raw"].to_numpy()
    y_val = wot_raw * 100.0 if wot_raw.max() <= 1.0 else wot_raw
    s_raw = df_merged["speed_std_raw"].to_numpy()
    sizes = 85 + 210 * (s_raw - s_raw.min()) / (np.ptp(s_raw) + 1e-6)

    c_ids = df_merged["cluster_id"].to_numpy()
    drv_names = df_merged["driver"].to_list()

    for c in range(3):
        m = c_ids == c
        if np.any(m):
            ax1.scatter(
                x_val[m], y_val[m], c=colors[c], s=sizes[m],
                label=cluster_names[c], alpha=0.85, edgecolors="black", zorder=3
            )

    lx, ly = _repel_labels(x_val, y_val)
    for i, txt in enumerate(drv_names):
        ax1.annotate(
            txt, xy=(x_val[i], y_val[i]), xytext=(lx[i], ly[i]),
            textcoords="data", fontsize=8.5, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.7)
        )

    ax1.set_xlabel("Średni wskaźnik intensywności hamowania w oknie (brake_max)")
    ax1.set_ylabel("Udział jazdy z pełnym otwarciem przepustnicy WOT [%]")
    ax1.set_title(f"A. Grupowanie profili telemetrycznych (Ward, Silhouette = {sil_score:.2f})\n(wielkość punktu proporcjonalna do speed_std)")
    ax1.legend(loc="best", fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    box_data = [df_merged.filter(pl.col("cluster_id") == c)["f1_macro"].to_numpy() for c in range(3)]
    bp = ax2.boxplot(
        box_data,
        tick_labels=short_labels,
        patch_artist=True,
        showfliers=False
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)

    rng = np.random.default_rng(RANDOM_STATE)
    for c in range(3):
        vals = box_data[c]
        if len(vals) > 0:
            jitter = rng.normal(loc=c + 1, scale=0.05, size=len(vals))
            ax2.scatter(jitter, vals, color=colors[c], edgecolors="black", s=55, zorder=4)

    ax2.set_ylabel("F1-macro na zbiorze testowym")
    ax2.set_title("B. Rozkład F1-macro wewnątrz profili (z punktami kierowców)")
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PROC / "driver_segmentation.png", dpi=200, bbox_inches="tight")
    print(f"Zapisano wykres segmentacji kierowców: {PROC / 'driver_segmentation.png'}")


def run_strict_ablation(df: pl.DataFrame, feature_cols: list, splits):
    print("\n" + "═" * 65)
    print("3. ŚCISŁY EKSPERYMENT ABLACYJNY (Czyste czujniki bez pochodnych czasu)")
    print("═" * 65)

    # Usuwamy WSZYSTKIE cechy powiązane z czasem okrążenia i tempem degradacji
    time_related = [c for c in feature_cols if ("lap_time" in c) or ("degradation_rate" in c)]
    pure_sensor_cols = [c for c in feature_cols if c not in time_related]

    print(f"Usunięto ({len(time_related)} cech): {time_related}")
    print(f"Pozostało ({len(pure_sensor_cols)} czystych cech z czujników): {pure_sensor_cols[:8]}...")

    df_sorted = sort_df(df)
    X_pure = df_sorted.select(pure_sensor_cols).to_numpy().astype(np.float32)
    y = df_sorted["target"].to_numpy().astype(np.int32)

    train_idx, test_idx = splits[-1]
    X_tr, y_tr = X_pure[train_idx], y[train_idx]
    X_te, y_te = X_pure[test_idx],  y[test_idx]

    class_counts = np.bincount(y_tr)
    weights = np.array([len(y_tr) / (3 * class_counts[c]) for c in y_tr])

    model_pure = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        objective="multi:softprob", num_class=3,
        random_state=RANDOM_STATE, tree_method="hist", verbosity=0
    )
    model_pure.fit(X_tr, y_tr, sample_weight=weights)
    y_pred = model_pure.predict(X_te)
    f1_pure = f1_score(y_te, y_pred, average="macro", zero_division=0)
    print(f"\nF1-macro (wyłącznie surowe czujniki + tyre_life, bez degradation_rate): {f1_pure:.4f}")


if __name__ == "__main__":
    df = pl.read_parquet(PROC / "features_all.parquet")
    X, y, groups, feature_cols = prepare_data(df)
    splits = chronological_split(X, y, groups)

    run_additional_baselines(X, y, splits)

    with open(PROC / "xgb_model.pkl", "rb") as f:
        xgb_model = pickle.load(f)

    run_driver_segmentation(df, xgb_model, X, y, groups, splits)
    run_strict_ablation(df, feature_cols, splits)