import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from config import PROC, FEATURES_FILE, CLIFF_WARMUP_LAPS, FUEL_LOSS_S
from features import G, STYLE, fit_cliff, cliff_sensitivity, get_feature_columns


def pick_stints(df, n_event=4):
    # tylko stinty z wykrytym cliffem: najdłuższy na każdej mieszance + najdłuższe pozostałe (rysunek ilustruje etykietę)
    st = (df.group_by(G).agg(pl.col("compound").first(), pl.col("gp_name").first(), pl.col("driver").first(),
                             pl.col("event").first(), pl.col("cliff_age").first(),
                             pl.col("cliff_slope_jump").first(), pl.col("stint_laps").first())
            .sort("stint_laps", descending=True))
    ev = st.filter(pl.col("event"))
    picks = []
    for c in ev["compound"].unique().sort().to_list():
        picks.append(ev.filter(pl.col("compound") == c).row(0, named=True))
    picks += ev.sort("stint_laps", descending=True).head(n_event).to_dicts()
    seen, out = set(), []
    for p in picks:
        k = tuple(p[g] for g in G)
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out[:6]


def plot_stint_labels(df, picks, fname="stint_labels.png"):
    # czas okrążenia po korekcie paliwowej vs wiek opony, dopasowanie kawałkami i wykryty cliff
    cols = 2
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 3.6 * rows), squeeze=False)
    for ax, p in zip(axes.ravel(), picks):
        s = df.filter((pl.col("session_key") == p["session_key"]) & (pl.col("driver_number") == p["driver_number"])
                      & (pl.col("stint_number") == p["stint_number"])).sort("tyre_life")
        x, y = s["tyre_life"].to_numpy().astype(float), s["lap_time_corr"].to_numpy()
        f = fit_cliff(x, y)
        ax.plot(x, y, "o", ms=4, color="0.6", label="okrążenie")
        xf = x[CLIFF_WARMUP_LAPS:]
        ax.axvspan(x[0] - 0.5, x[min(CLIFF_WARMUP_LAPS, len(x)) - 1] + 0.5, color="0.9", label="rozgrzanie (poza fitem)")
        ax.plot(xf, f["ys"], "-", color="0.3", lw=1, label="po medianie 3")
        ax.plot(xf, f["a"] + f["b1"] * xf + f["b2"] * np.maximum(xf - f["k"], 0), "-", color="#1f77b4", lw=2, label="dopasowanie")
        if f["event"]:
            ax.axvline(f["k"], color="#d62728", ls="--", label=f"cliff, wiek {int(f['k'])}")
        ax.set_title(f"{p['driver']} {p['gp_name']} {p['compound']}\nnachylenie przed {f['b1']:+.2f}, skok {f['b2']:+.2f} s/okr., zysk SSE {f['gain']:.0%}", fontsize=10)
        ax.set_xlabel("Wiek opony [okrążenia]", fontsize=9)
        ax.set_ylabel("Czas po korekcie paliwa [s]", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(PROC / fname, dpi=150)
    plt.close()
    print(f"Zapisano: {PROC / fname}")


def plot_cliff_age(df, fname="cliff_age_by_compound.png"):
    st = df.group_by(G).agg(pl.col("compound").first(), pl.col("event").first(), pl.col("cliff_age").first(),
                            pl.col("stint_last_age").first())
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (c, col) in enumerate([("SOFT", "#e74c3c"), ("MEDIUM", "#f39c12"), ("HARD", "#95a5a6")]):
        g = st.filter(pl.col("compound") == c)
        ev, ce = g.filter(pl.col("event")), g.filter(~pl.col("event"))
        ax.scatter(np.full(ev.height, i) + np.random.default_rng(0).normal(0, .06, ev.height), ev["cliff_age"], color=col, label=f"{c}: cliff ({ev.height})")
        ax.scatter(np.full(ce.height, i + .25) + np.random.default_rng(1).normal(0, .06, ce.height), ce["stint_last_age"],
                   facecolors="none", edgecolors=col, label=f"{c}: cenzurowany ({ce.height})")
    ax.set_xticks([0.12, 1.12, 2.12])
    ax.set_xticklabels(["SOFT", "MEDIUM", "HARD"])
    ax.set_ylabel("Wiek opony [okrążenia]")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROC / fname, dpi=150)
    plt.close()
    print(f"Zapisano: {PROC / fname}")


def kaplan_meier(df, fname="cliff_km.png"):
    # krzywa przeżycia "brak cliffa" w funkcji wieku opony, per mieszanka; stint bez cliffa = cenzurowany
    # w wieku ostatniego okrążenia stintu (zjazd przed ujawnieniem się załamania)
    st = df.group_by(G).agg(pl.col("compound").first(), pl.col("event").first(), pl.col("cliff_age").first(),
                            pl.col("stint_last_age").first())
    fig, ax = plt.subplots(figsize=(7, 4))
    print("\nKaplan-Meier (brak cliffa vs wiek opony); stinty cenzurowane = bez wykrytego cliffa")
    for c, col in [("SOFT", "#e74c3c"), ("MEDIUM", "#f39c12"), ("HARD", "#7f8c8d")]:
        g = st.filter(pl.col("compound") == c)
        t = np.where(g["event"].to_numpy(), g["cliff_age"].fill_null(0).to_numpy(), g["stint_last_age"].to_numpy()).astype(float)
        e = g["event"].to_numpy().astype(bool)
        ts, s, surv = np.unique(t[e]), 1.0, []
        for u in ts:
            s *= 1 - ((t == u) & e).sum() / (t >= u).sum()
            surv.append(s)
        xs = np.r_[0, ts, t.max()]
        ys = np.r_[1, surv, surv[-1] if surv else 1]
        ax.step(xs, ys, where="post", color=col, lw=2, label=f"{c} ({e.sum()} z {len(e)} stintów z cliffem)")
        for a in (20, 25, 30):
            v = ys[np.searchsorted(xs, a, side="right") - 1]
            print(f"  {c:<7} S({a}) = {v:.2f}")
    ax.set(xlabel="Wiek opony [okrążenia]", ylabel="P(brak cliffa do danego wieku)", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROC / fname, dpi=150)
    plt.close()
    print(f"Zapisano: {PROC / fname}")


if __name__ == "__main__":
    df = pl.read_parquet(FEATURES_FILE)
    print(df.shape, "cech:", len(get_feature_columns(df)))
    st = df.group_by(G).agg(pl.col("compound").first(), pl.col("event").first(), pl.col("cliff_age").first(),
                            pl.col("stint_laps").first())
    print(st.group_by("compound").agg(pl.len().alias("stinty"), pl.col("event").sum().alias("z_cliffem"),
                                      pl.col("cliff_age").median().alias("mediana_wieku_cliffa"),
                                      pl.col("stint_laps").median().alias("mediana_dlugosci")).sort("compound"))
    ev = df.group_by(G).agg(pl.col("event").first(), pl.col("cliff_age").first(), pl.col("stint_last_age").first()).filter("event")
    tail = ev.filter(pl.col("stint_last_age") - pl.col("cliff_age") <= 4).height
    print(f"cliffy w ostatnich 4 okrążeniach stintu: {tail}/{ev.height}")
    cliff_sensitivity(df)
    plot_stint_labels(df, pick_stints(df))
    plot_cliff_age(df)
    kaplan_meier(df)

    # czy speed_mean to czas okrążenia w przebraniu: dystans = speed_mean * czas powinien być stały na torze
    dist = df.with_columns((pl.col("speed_mean") / 3.6 * (pl.col("lap_time_corr") + pl.col("fuel_mass_kg") * FUEL_LOSS_S) / 1000).alias("dist_km"))
    print(dist.group_by("gp_name", maintain_order=True).agg(
        pl.col("dist_km").median().round(2).alias("dystans_mediana_km"),
        (100 * pl.col("dist_km").std() / pl.col("dist_km").mean()).round(2).alias("CV_%")))
    # korelacja cech surowych z czasem okrążenia wewnątrz stintu (po odjęciu średniej stintu i toru), tylko opis
    dm = df.with_columns([(pl.col(c) - pl.col(c).mean().over(G)).alias(c) for c in STYLE + ["lap_time_corr"]])
    print("korelacja z czasem okrążenia wewnątrz stintu:",
          {c: round(float(dm.select(pl.corr(c, "lap_time_corr")).item()), 2) for c in STYLE})
    env = ["track_temp", "gap_ahead", "traffic_frac"]
    de = df.select(G + env + ["lap_time_corr"]).drop_nulls().with_columns(
        [(pl.col(c) - pl.col(c).mean().over(G)).alias(c) for c in env + ["lap_time_corr"]])
    print(f"korelacja cech otoczenia z czasem okrążenia wewnątrz stintu (n={de.height}):",
          {c: round(float(de.select(pl.corr(c, "lap_time_corr")).item()), 2) for c in env})
    print("Korelacje cech: prune_correlated w models.py (tylko zbiór treningowy), lista w dropped_features.csv")
