import pickle
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import brier_score_loss, f1_score, log_loss
from config import PROC, RANDOM_STATE
from eda import stint_x
from models import NAMES, prepare_data, chronological_split, run_ablation

COLORS = ["#2ecc71", "#f39c12", "#e74c3c"]


def run_shap_analysis(model, X, y, sample_n=3000):
    # zbalansowana próbka, po sample_n/3 okien z każdej klasy
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.concatenate([
        rng.choice(np.where(y == c)[0], min((y == c).sum(), sample_n // 3), replace=False)
        for c in range(3)
    ])
    rng.shuffle(idx)

    raw = shap.TreeExplainer(model).shap_values(X[idx])
    if isinstance(raw, list):  # starsze wersje shap zwracają listę per klasa
        raw = np.stack(raw, axis=2)
    return [raw[:, :, k] for k in range(3)], X[idx]


def plot_shap_beeswarm(sv, X_sample, feature_cols, name):
    plt.figure(figsize=(10, 8))
    shap.summary_plot(sv, X_sample, feature_names=feature_cols, show=False, max_display=15)
    plt.title(f"SHAP — {name}", fontsize=12)
    plt.tight_layout()
    plt.savefig(PROC / f"shap_beeswarm_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_shap_bar(shap_values, feature_cols):
    means = [np.abs(sv).mean(axis=0) for sv in shap_values]
    top = np.argsort(sum(means))[-15:][::-1]
    x = np.arange(len(top))

    fig, ax = plt.subplots(figsize=(12, 6))
    for k, m in enumerate(means):
        ax.bar(x + k * 0.25, m[top], 0.25, label=NAMES[k], color=COLORS[k], alpha=0.85)
    ax.set_xticks(x + 0.25)
    ax.set_xticklabels([feature_cols[i] for i in top], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean |SHAP value|")
    ax.set_title("Ważność cech per klasa — SHAP")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PROC / "shap_bar_all_classes.png", dpi=150, bbox_inches="tight")
    plt.close()


def compare_calibration(model, model_cal, X_te, y_te):
    p0, p1 = model.predict_proba(X_te), model_cal.predict_proba(X_te)

    def brier(p):
        return [brier_score_loss((y_te == k).astype(int), p[:, k]) for k in range(3)]

    def sure(p):  # odsetek pewnych predykcji dla Stanu 2
        return np.mean((p[:, 2] > 0.9) | (p[:, 2] < 0.1)) * 100

    b0, b1 = brier(p0), brier(p1)
    rows = [
        ("F1-macro", f1_score(y_te, p0.argmax(1), average="macro"),
                     f1_score(y_te, p1.argmax(1), average="macro")),
        ("Log loss", log_loss(y_te, p0), log_loss(y_te, p1)),
        ("Brier (średni)", np.mean(b0), np.mean(b1)),
        ("Brier Stan 2", b0[2], b1[2]),
        ("Pewne predykcje [%]", sure(p0), sure(p1)),
    ]
    print(f"{'':<22}{'przed':>10}{'po':>10}{'zmiana':>10}")
    for name, a, b in rows:
        print(f"{name:<22}{a:>10.4f}{b:>10.4f}{b - a:>+10.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, p, title, color in zip(axes, (p0[:, 2], p1[:, 2]),
                                   ("Przed kalibracją", "Po kalibracji"),
                                   ("#d62728", "#1f77b4")):
        ax.hist(p, bins=30, alpha=0.7, color=color, edgecolor="black")
        ax.set(xlabel="P(Stan 2)", ylabel="Liczba próbek", title=f"Rozkład — {title}")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROC / "calibration_comparison_hist.png", dpi=150, bbox_inches="tight")
    plt.close()


def live_feed_simulation(model, df, feature_cols, session_key, driver, stint_number):
    # predykcja okno po oknie dla jednego stintu, tak jakby dane przychodziły na żywo
    s = df.filter(
        (pl.col("session_key") == session_key)
        & (pl.col("driver") == driver)
        & (pl.col("stint_number") == stint_number)
    ).sort("ts")
    if s.is_empty():
        print("brak danych dla tego stintu")
        return

    y_true = s["target"].to_numpy()
    age = s["tyre_life"].to_numpy()
    x = stint_x(s)
    gp, compound = s["gp_name"][0], s["compound"][0]
    proba = model.predict_proba(s.select(feature_cols).to_numpy().astype(np.float32))
    pred = proba.argmax(1)

    print(f"\nLIVE FEED: {driver} | {gp} | session {session_key} | stint {stint_number}")
    print(f"{'Wiek':>5} | {'Pred':>4} | {'Prawdopodobieństwa':>22} | Prawda")
    for a, p, pr, t in zip(age, pred, proba, y_true):
        print(f"{a:>5} | {p:>4} | [{pr[0]:.2f}, {pr[1]:.2f}, {pr[2]:.2f}] | {t} {'ok' if p == t else 'x'}")
    print(f"Dokładność: {(pred == y_true).mean() * 100:.1f}%")

    first = lambda a: next((i for i, v in enumerate(a) if v == 2), None)
    p2, t2 = first(pred), first(y_true)
    if t2 is None:
        print("Brak Stanu 2 w tym stincie")
    elif p2 is None:
        print("Model nie wykrył Stanu 2")
    else:
        lead = t2 - p2
        print(f"Pierwszy Stan 2: model okr. {age[p2]}, etykieta okr. {age[t2]} "
              f"(wyprzedzenie {lead} okien, ok. {lead * 10} s)")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1], "hspace": 0.05})
    for k, label in enumerate(["P(Stan 0)", "P(Stan 1)", "P(Stan 2 — cliff)"]):
        ax1.plot(x, proba[:, k], color=COLORS[k], linewidth=2, label=label)
    ax1.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel("Prawdopodobieństwo")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_title(f"Live Feed | {driver} | {gp} | stint {stint_number} | "
                  f"{compound} | session {session_key}", fontsize=11)

    w = 1 / max(np.bincount(age.astype(int)).max(), 1)  # szerokość jednego okna na osi okrążeń
    for xi, p, t in zip(x, pred, y_true):
        ax2.barh(0.3, w, left=xi, color=COLORS[p], alpha=0.7, height=0.4)
        ax2.barh(-0.3, w, left=xi, color=COLORS[t], alpha=0.7, height=0.4)
    ax2.set_yticks([0.3, -0.3])
    ax2.set_yticklabels(["Predykcja", "Prawda"], fontsize=8)
    ax2.set_ylim(-0.7, 0.7)
    ax2.set_xlabel("Wiek opony [okrążenia]")

    out = PROC / f"livefeed_{session_key}_{gp.replace(' ', '_')}_{driver}_stint{stint_number}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Zapisano: {out}")


if __name__ == "__main__":
    df = pl.read_parquet(PROC / "features_all.parquet")
    X, y, groups, feature_cols = prepare_data(df)
    splits = chronological_split(groups)
    train_idx, test_idx = splits[-1]
    X_te, y_te = X[test_idx], y[test_idx]

    with open(PROC / "xgb_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(PROC / "xgb_calibrated_model.pkl", "rb") as f:
        model_cal = pickle.load(f)

    # SHAP na foldzie testowym
    shap_values, X_sample = run_shap_analysis(model, X_te, y_te)
    for k, name in enumerate(["Stan_0", "Stan_1", "Stan_2_cliff"]):
        plot_shap_beeswarm(shap_values[k], X_sample, feature_cols, name)
    plot_shap_bar(shap_values, feature_cols)

    compare_calibration(model, model_cal, X_te, y_te)

    # ablacja: degradation_rate jest liczone z lap_time_norm_pct, więc usuwam oba
    for drop in [(), ("lap_time",), ("lap_time", "degradation_rate")]:
        run_ablation(df, model, feature_cols, splits, drop)

    # live feed tylko na wyścigach, których model nie widział w treningu
    unseen = df.filter(~pl.col("race_date").is_in(list(np.unique(groups[train_idx]))))
    top = (unseen.filter(pl.col("target") == 2)
                 .group_by("session_key", "driver", "stint_number").len()
                 .sort("len", descending=True).head(5))
    print(top)
    for r in top.iter_rows(named=True):
        live_feed_simulation(model, unseen, feature_cols, r["session_key"], r["driver"], r["stint_number"])