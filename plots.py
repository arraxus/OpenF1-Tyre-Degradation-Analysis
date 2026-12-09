import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from config import PROC, MODELS_DIR, FEATURES_FILE, FORECAST_H_MAIN, CLIFF_HORIZON
from models import prepare

COL = {"SOFT": "#e74c3c", "MEDIUM": "#f39c12", "HARD": "#7f8c8d"}


def save(name):
    plt.tight_layout()
    plt.savefig(PROC / name, dpi=150)
    plt.close()
    print(f"Zapisano: {PROC / name}")


def degradation(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c, col in COL.items():
        g = (df.filter((pl.col("compound") == c) & pl.col("excess_s").is_not_null()).group_by("tyre_life")
               .agg(pl.col("excess_s").median().alias("m"), pl.col("excess_s").quantile(.25).alias("q1"),
                    pl.col("excess_s").quantile(.75).alias("q3"), pl.len().alias("n")).filter(pl.col("n") >= 30).sort("tyre_life"))
        if g.height:
            ax.plot(g["tyre_life"], g["m"], color=col, label=f"{c} (mediana, IQR)")
            ax.fill_between(g["tyre_life"], g["q1"], g["q3"], color=col, alpha=0.15)
    ax.set(xlabel="Wiek opony [okrążenia]", ylabel="Nadwyżka czasu okrążenia [s]", title="Degradacja wg mieszanki (grupy >= 30 okrążeń)")
    ax.legend()
    ax.grid(alpha=0.3)
    save("degradation_by_compound.png")


def corr(df):
    cols = ["excess_s", "tyre_life", "speed_mean", "speed_max", "corner_speed", "rpm_mean", "throttle_mean", "wot_pct", "brake_pct",
            "drs_pct", "track_temp", "gap_ahead", "traffic_frac", "ex_lag1"]
    cols = [c for c in cols if c in df.columns]
    m = df.select(cols).to_pandas().corr().to_numpy()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6)
    plt.colorbar(im)
    ax.set_title("Korelacja Pearsona (okrążenia)")
    save("correlation_matrix.png")


def forest():
    d = pl.read_csv(PROC / "results_diffs.csv").with_columns(pl.col("zadanie").str.extract(r"(\d+)$").alias("h"))
    d = d.filter(pl.col("zadanie").str.starts_with("forecast") | (pl.col("zadanie") == "nowcast"))
    lab = [f"{r['zadanie']}: {r['opis']}" for r in d.to_dicts()]
    y = np.arange(len(lab))[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(lab) + 1.5))
    better, worse = (d["dmae_hi"] < 0).to_numpy(), (d["dmae_lo"] > 0).to_numpy()
    colr = np.where(better, "#2ca02c", np.where(worse, "#d62728", "0.4"))
    ax.errorbar(d["dmae"], y, xerr=[d["dmae"] - d["dmae_lo"], d["dmae_hi"] - d["dmae"]], fmt="none", ecolor="0.5")
    ax.scatter(d["dmae"], y, c=colr, zorder=3, s=14)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, lab, fontsize=6)
    ax.set_xlabel("Zmiana MAE [s] (ujemna = lepszy drugi model), 95% CI\nzielone: istotna poprawa, czerwone: istotne pogorszenie")
    ax.set_ylim(-0.7, len(lab) - 0.3)
    ax.grid(alpha=0.3)
    save("forest_dmae.png")


def mae_horizon():
    r = pl.read_csv(PROC / "results_all.csv").filter(pl.col("zadanie").str.starts_with("forecast_h"))
    hs = sorted(r["zadanie"].unique().to_list(), key=lambda s: int(s.split("_h")[1]))
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in ("stała", "persystencja", "A", "P", "PT", "PTWI"):
        g = r.filter(pl.col("model") == m)
        if g.height == len(hs):
            g = g.with_columns(pl.col("zadanie").map_elements(hs.index, return_dtype=pl.Int64).alias("i")).sort("i")
            ax.errorbar([int(s.split("_h")[1]) for s in g["zadanie"]], g["mae"], yerr=[g["mae"] - g["mae_lo"], g["mae_hi"] - g["mae"]],
                        marker="o", capsize=2, label=m)
    ax.set(xlabel="Horyzont h [okrążenia]", ylabel="MAE na teście [s]", title="Błąd prognozy wg horyzontu")
    ax.set_xticks([int(s.split("_h")[1]) for s in hs])
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.grid(alpha=0.3)
    save("mae_vs_horizon.png")


def forecast_fit():
    p = pl.read_parquet(MODELS_DIR / "test_preds_forecast.parquet")
    r = p["y"] - p["pred_PT"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(p["y"], p["pred_PT"], s=3, alpha=0.2)
    lim = np.nanpercentile(p["y"].to_numpy(), [0.5, 99.5])
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set(xlim=lim, ylim=lim, xlabel="Rzeczywista nadwyżka [s]", ylabel="Prognoza PT [s]", title=f"Prognoza h={FORECAST_H_MAIN}: rzeczywista vs prognoza")
    for c, col in COL.items():
        g = p.with_columns(r.alias("r")).filter(pl.col("compound") == c).group_by("tyre_life").agg(pl.col("r").mean().alias("m"), pl.len().alias("n")).filter(pl.col("n") >= 30).sort("tyre_life")
        ax[1].plot(g["tyre_life"], g["m"], color=col, label=c)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="Wiek opony [okrążenia]", ylabel="Średnie residuum [s]", title="Residua wg wieku opony")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    save("forecast_fit_residuals.png")


def cliff_curves():
    p = pl.read_parquet(MODELS_DIR / "test_preds_cliff.parquet")
    y = p["y"].to_numpy()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    top = 0.0
    for k in ("A", "P", "PT", "PTWI"):
        s = p[f"pred_{k}"].to_numpy()
        pr, rc, _ = precision_recall_curve(y, s)
        ax[0].plot(rc, pr, label=f"{k} (AP {average_precision_score(y, s):.3f})")
        if f"cal_{k}" in p.columns:
            q = p[f"cal_{k}"].to_numpy()
            bins = np.quantile(q, np.linspace(0, 1, 9))
            idx = np.clip(np.digitize(q, bins[1:-1]), 0, 7)
            xs, ys = [q[idx == b].mean() for b in range(8)], [y[idx == b].mean() for b in range(8)]
            top = max(top, max(xs), max(ys))
            ax[1].plot(xs, ys, "o-", label=k)
    ax[0].axhline(y.mean(), color="k", ls=":", label="losowy")
    ax[0].set(xlabel="Czułość", ylabel="Precyzja", title="Krzywe precyzja-czułość (test)")
    m = top * 1.1
    ax[1].plot([0, m], [0, m], "k--", lw=0.8)
    ax[1].set(xlim=(0, m), ylim=(0, m))
    ax[1].set(xlabel="Prognozowane P (po Platt)", ylabel="Obserwowana częstość", title="Kalibracja (decyle)")
    s = p["pred_PTWI"].to_numpy()
    ax[2].hist(s[y == 0], bins=30, alpha=0.6, density=True, label="brak cliffa", color="#7f8c8d")
    ax[2].hist(s[y == 1], bins=30, alpha=0.6, density=True, label=f"cliff <= {CLIFF_HORIZON} okr.", color="#d62728")
    ax[2].set(xlabel="P (PTWI)", title="Rozkład predykcji wg klasy")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    save("cliff_pr_calibration.png")


if __name__ == "__main__":
    df, _ = prepare(pl.read_parquet(FEATURES_FILE))
    degradation(df)
    corr(df)
    forest()
    mae_horizon()
    forecast_fit()
    cliff_curves()