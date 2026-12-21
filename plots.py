import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from config import PROC, MODELS_DIR, FORECAST_H_MAIN, CLIFF_HORIZON
from eda import COL, save


def mae_horizon():
    r = pl.read_csv(PROC / "results_all.csv").with_columns(pl.col("zadanie").str.extract(r"h(\d+)$").cast(pl.Int64).alias("h"))
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in ("stała", "persystencja", "A", "P", "PT", "PTWI"):
        g = r.filter(pl.col("model") == m).sort("h")
        ax.errorbar(g["h"], g["mae"], yerr=[g["mae"] - g["mae_lo"], g["mae_hi"] - g["mae"]], marker="o", capsize=2, label=m)
    ax.set(xlabel="Horyzont h [okrążenia]", ylabel="MAE na teście [s]", xticks=sorted(r["h"].unique()))
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.grid(alpha=0.3)
    save("mae_vs_horizon.png")


def forecast_fit():
    # lewy panel: rzeczywista vs prognoza PT; prawy: średnia reszta wg wieku opony (grupy >= 30 okrążeń)
    p = pl.read_parquet(MODELS_DIR / "test_preds_forecast.parquet").with_columns((pl.col("y") - pl.col("pred_PT")).alias("r"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(p["y"], p["pred_PT"], s=3, alpha=0.2)
    lim = np.nanpercentile(p["y"].to_numpy(), [0.5, 99.5])
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set(xlim=lim, ylim=lim, xlabel="Rzeczywista nadwyżka [s]", ylabel="Prognoza PT [s]", title=f"h = {FORECAST_H_MAIN}")
    for c, col in COL.items():
        g = (p.filter(pl.col("compound") == c).group_by("tyre_life").agg(pl.col("r").mean(), pl.len().alias("n"))
              .filter(pl.col("n") >= 30).sort("tyre_life"))
        ax[1].plot(g["tyre_life"], g["r"], color=col, label=c)
        print(f"średnia reszta PT ({c}), wiek 10-20: {g.filter(pl.col('tyre_life').is_between(10, 20))['r'].mean():+.3f} s, "
              f"min {g['r'].min():+.2f}, max {g['r'].max():+.2f} s")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="Wiek opony [okrążenia]", ylabel="Średnia reszta [s]")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    save("forecast_fit_residuals.png")


def cliff_curves():
    # krzywe PR, kalibracja po Platcie (8 przedziałów kwantylowych) i rozkład predykcji PTWI wg klasy
    p = pl.read_parquet(MODELS_DIR / "test_preds_cliff.parquet")
    y = p["y"].to_numpy()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    top = 0.0
    for k in ("A", "P", "PT", "PTWI"):
        s, q = p[f"pred_{k}"].to_numpy(), p[f"cal_{k}"].to_numpy()
        pr, rc, _ = precision_recall_curve(y, s)
        ax[0].plot(rc, pr, label=f"{k} (AP {average_precision_score(y, s):.3f})")
        # przedziały kwantylowe; powtórzone krawędzie (mało różnych predykcji, np. A) scalone, puste pominięte
        idx = np.digitize(q, np.unique(np.quantile(q, np.linspace(0, 1, 9))[1:-1]))
        xs, ys = zip(*[(q[idx == b].mean(), y[idx == b].mean()) for b in np.unique(idx)])
        print(f"kalibracja {k}: prognozy w przedziałach {min(xs):.3f}-{max(xs):.3f}, obserwowana częstość {min(ys):.3f}-{max(ys):.3f}")
        top = max(top, *xs, *ys)
        ax[1].plot(xs, ys, "o-", label=k)
    ax[0].axhline(y.mean(), color="k", ls=":", label="losowy")
    ax[0].set(xlabel="Czułość", ylabel="Precyzja")
    ax[1].plot([0, top * 1.1], [0, top * 1.1], "k--", lw=0.8)
    ax[1].set(xlim=(0, top * 1.1), ylim=(0, top * 1.1), xlabel="Prognozowane P (po Platcie)", ylabel="Obserwowana częstość")
    s = p["pred_PTWI"].to_numpy()
    ax[2].hist(s[y == 0], bins=30, alpha=0.6, density=True, label="brak klifu", color="#7f8c8d")
    ax[2].hist(s[y == 1], bins=30, alpha=0.6, density=True, label=f"klif <= {CLIFF_HORIZON} okr.", color="#d62728")
    ax[2].set(xlabel="P (PTWI)", ylabel="Gęstość (histogram unormowany)")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    save("cliff_pr_calibration.png")


if __name__ == "__main__":
    mae_horizon()
    forecast_fit()
    cliff_curves()
