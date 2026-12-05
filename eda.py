import re
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from config import PROC

COLORS = ["#d4edda", "#fff3cd", "#f8d7da"]
PANELS = [
    ("lap_time_norm_pct", "Znorm. czas okrążenia [%]"),
    ("brake_energy_proxy", "Proxy energii hamowania"),
    ("speed_std", "Odch. std prędkości [km/h]"),
]


def stint_x(s):
    # kilka okien na jednym okrążeniu: x = wiek opony + pozycja okna w okrążeniu (s posortowane po ts)
    return (s["tyre_life"] + pl.Series(
        s.select(pl.int_range(pl.len()).over("tyre_life") / pl.len().over("tyre_life")).to_series())
    ).to_numpy()


def plot_stint(df, session_key, driver, stint):
    # przebieg jednego stintu, tło wg stanu (0 zielony, 1 żółty, 2 czerwony)
    s = df.filter(
        (pl.col("session_key") == session_key)
        & (pl.col("driver") == driver)
        & (pl.col("stint_number") == stint)
    ).sort("ts")
    if s.is_empty():
        print("brak danych dla tego stintu")
        return

    x = stint_x(s)
    labels = s["target"].to_numpy()
    gp, compound = s["gp_name"][0], s["compound"][0]

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, (col, title) in zip(axes, PANELS):
        ax.plot(x, s[col].to_numpy(), "k-", linewidth=1.5, zorder=3)
        for i in range(len(x) - 1):
            ax.axvspan(x[i], x[i + 1], color=COLORS[labels[i]], alpha=0.6, zorder=1)
        ax.set_ylabel(title, fontsize=9)
        ax.grid(True, alpha=0.3, zorder=2)

    axes[-1].set_xlabel("Wiek opony [okrążenia]")
    axes[0].legend(handles=[mpatches.Patch(color=c, label=f"Stan {i}") for i, c in enumerate(COLORS)],
                   loc="upper left", fontsize=8)
    axes[0].set_title(f"Stint {stint} | {driver} | {gp} | {compound} | session {session_key}", fontsize=11)
    plt.tight_layout()

    name = "_".join(re.sub(r"[^\w-]", "_", str(v)) for v in (session_key, gp, driver, compound))
    fname = PROC / f"stint_{name}_stint{stint}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Zapisano: {fname}")


def plot_class_distribution(df):
    counts = df.group_by("compound", "target").len()
    compounds = df["compound"].drop_nulls().unique().sort().to_list()
    x = np.arange(len(compounds))

    fig, ax = plt.subplots(figsize=(10, 5))
    for t, color in enumerate(["#2ecc71", "#f39c12", "#e74c3c"]):
        vals = [counts.filter((pl.col("compound") == c) & (pl.col("target") == t))["len"].sum()
                for c in compounds]
        ax.bar(x + t * 0.25, vals, 0.25, label=f"Stan {t}", color=color)

    ax.set_xticks(x + 0.25)
    ax.set_xticklabels(compounds)
    ax.set_xlabel("Mieszanka")
    ax.set_ylabel("Liczba okien")
    ax.set_title("Rozkład klas per mieszanka")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PROC / "class_distribution.png", dpi=150)
    plt.close()


def plot_correlation_matrix(df, feature_cols):
    # tylko pierwsze 20 cech, żeby wykres był czytelny
    corr = df.select(feature_cols[:20]).to_pandas().corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(corr.columns, fontsize=7)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Macierz korelacji cech")
    plt.tight_layout()
    plt.savefig(PROC / "correlation_matrix.png", dpi=150)
    plt.close()


def plot_degradation_by_compound(df):
    fig, ax = plt.subplots(figsize=(10, 5))
    for compound, color in [("SOFT", "#e74c3c"), ("MEDIUM", "#f39c12"), ("HARD", "#95a5a6")]:
        g = (df.filter(pl.col("compound") == compound)
               .group_by("tyre_life").agg(pl.col("lap_time_norm_pct").mean()).sort("tyre_life"))
        ax.plot(g["tyre_life"], g["lap_time_norm_pct"], label=compound, color=color, linewidth=2)
    # ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5, label="próg Stan 1")
    # ax.axhline(1.5, linestyle="--", color="red", alpha=0.5, label="próg Stan 2")
    ax.set_xlabel("Wiek opony [okrążenia]")
    ax.set_ylabel("Znorm. czas okrążenia [%]")
    ax.set_title("Degradacja per mieszanka")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PROC / "degradation_by_compound.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    from features import get_feature_columns

    df = pl.read_parquet(PROC / "features_all.parquet")
    print(df.shape)
    print(df["target"].value_counts().sort("target"))

    cols = get_feature_columns(df)

    # pary cech z |korelacją| > 0.95
    corr = df.select(cols).to_pandas().corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    print("Do usunięcia:", [c for c in upper if (upper[c] > 0.95).any()])

    # stinty z rozdziału 3.6
    # VER w Abu Zabi i najdłuższy stint z Austrii (pojedyncze stinty po filtrowaniu bywają za krótkie)
    plot_stint(df, 9839, "VER", 1)
    top = (df.filter(pl.col("session_key") == 9955).group_by("driver", "stint_number").len()
             .sort("len", descending=True).row(0, named=True))
    plot_stint(df, 9955, top["driver"], top["stint_number"])
    plot_class_distribution(df)
    plot_correlation_matrix(df, cols)
    plot_degradation_by_compound(df)