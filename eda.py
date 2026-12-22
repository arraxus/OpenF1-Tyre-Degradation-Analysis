import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from config import PROC, FEATURES_FILE, CLIFF_WARMUP_LAPS, FUEL_LOSS_S, FORECAST_HORIZONS, CLIFF_HORIZON
from features import G, STYLE, LAGS, ENV, fit_cliff, label_stints, make_forecast_frame, make_cliff_frame

COL = {"SOFT": "#e74c3c", "MEDIUM": "#f39c12", "HARD": "#7f8c8d"}


def save(name):
    plt.tight_layout()
    plt.savefig(PROC / name, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Zapisano: {PROC / name}")


def stints(df):
    return df.group_by(G).agg(pl.col("compound", "gp_name", "driver", "event", "cliff_age", "stint_laps",
                                     "stint_last_age").first())


def sensitivity(df):
    # wrażliwość etykiety na próg wzrostu nachylenia i liczbę okrążeń potwierdzenia
    for s in (0.05, 0.10, 0.15, 0.20, 0.30):
        lab = label_stints(df, slope_jump=s)
        print(f"próg {s:.2f} s/okr.: klif w {lab['event'].sum()}/{lab.height} stintów, "
              f"mediana wieku {lab.filter('event')['cliff_age'].median()}")
    for c in (3, 4, 5, 6):
        # ogon = klif najwyżej c+1 okrążeń przed końcem stintu (najbliższe dozwolone położenia)
        ev = label_stints(df, confirm=c).filter("event")
        d = ev["stint_last_age"] - ev["cliff_age"]
        print(f"confirm={c}: klif w {ev.height} stintach, w ogonie {int((d <= c + 1).sum())} "
              f"({100 * float((d <= c + 1).mean()):.0f}%), mediana wieku {ev['cliff_age'].median()}, "
              f"mediana odległości od końca stintu {d.median()}")


def plot_stint_labels(df, st):
    # 6 stintów z klifem (pełna siatka 3x2): najdłuższy na każdej mieszance, potem najdłuższe pozostałe
    ev = st.filter("event").sort("stint_laps", descending=True)
    cand = [ev.filter(pl.col("compound") == c).row(0, named=True) for c in sorted(ev["compound"].unique())] + ev.head(6).to_dicts()
    seen, picks = set(), []
    for p in cand:
        if (key := tuple(p[k] for k in G)) not in seen:
            seen.add(key)
            picks.append(p)
    picks = picks[:6]
    rows = (len(picks) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 3.6 * rows), squeeze=False)
    for ax, p in zip(axes.ravel(), picks):
        s = df.filter(pl.all_horizontal(pl.col(k) == p[k] for k in G)).sort("tyre_life")
        x, y = s["tyre_life"].to_numpy().astype(float), s["lap_time_corr"].to_numpy()
        f, xf = fit_cliff(x, y), x[CLIFF_WARMUP_LAPS:]
        ax.plot(x, y, "o", ms=4, color="0.6", label="okrążenie")
        ax.axvspan(x[0] - 0.5, x[CLIFF_WARMUP_LAPS - 1] + 0.5, color="0.9", label="rozgrzewanie (poza fitem)")
        ax.plot(xf, f["ys"], "-", color="0.3", lw=1, label="po medianie 3")
        ax.plot(xf, f["a"] + f["b1"] * xf + f["b2"] * np.maximum(xf - f["k"], 0), "-", color="#1f77b4", lw=2, label="dopasowanie")
        ax.axvline(f["k"], color="#d62728", ls="--", label=f"klif, wiek {int(f['k'])}")
        ax.set_title(f"{p['driver']} {p['gp_name']} {p['compound']}\nnachylenie przed {f['b1']:+.2f}, "
                     f"skok {f['b2']:+.2f} s/okr., zysk SSE {f['gain']:.0%}", fontsize=10)
        ax.set_xlabel("Wiek opony [okrążenia]", fontsize=9)
        ax.set_ylabel("Czas po korekcie paliwa [s]", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    save("stint_labels.png")


def kaplan_meier(st):
    # S(t) = P(brak klifu do wieku t); stint bez klifu cenzurowany w wieku ostatniego okrążenia
    fig, ax = plt.subplots(figsize=(7, 4))
    print("\nKaplan-Meier, brak klifu vs wiek opony:")
    for c, col in COL.items():
        g = st.filter(pl.col("compound") == c)
        e = g["event"].to_numpy().astype(bool)
        t = np.where(e, g["cliff_age"].fill_null(0).to_numpy(), g["stint_last_age"].to_numpy()).astype(float)
        ts, s, surv = np.unique(t[e]), 1.0, []
        for u in ts:
            s *= 1 - ((t == u) & e).sum() / (t >= u).sum()
            surv.append(s)
        xs, ys = np.r_[0, ts, t.max()], np.r_[1, surv, surv[-1] if surv else 1]
        ax.step(xs, ys, where="post", color=col, lw=2, label=f"{c} ({e.sum()} z {len(e)} stintów z klifem)")
        print("  " + c + " " + ", ".join(f"S({a}) = {ys[np.searchsorted(xs, a, side='right') - 1]:.2f}" for a in (20, 25, 30)))
    ax.set(xlabel="Wiek opony [okrążenia]", ylabel="P(brak klifu do danego wieku)", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save("cliff_km.png")


def degradation(df):
    # mediana i IQR excess_s wg wieku opony, tylko wieki z >= 30 okrążeniami
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c, col in COL.items():
        e = pl.col("excess_s")
        g = (df.filter((pl.col("compound") == c) & e.is_not_null()).group_by("tyre_life")
               .agg(e.median().alias("m"), e.quantile(.25).alias("q1"), e.quantile(.75).alias("q3"), pl.len().alias("n"))
               .filter(pl.col("n") >= 30).sort("tyre_life"))
        ax.plot(g["tyre_life"], g["m"], color=col, label=f"{c} (mediana, IQR)")
        ax.fill_between(g["tyre_life"], g["q1"], g["q3"], color=col, alpha=0.15)
    ax.set(xlabel="Wiek opony [okrążenia]", ylabel="Nadwyżka czasu okrążenia [s]")
    ax.legend()
    ax.grid(alpha=0.3)
    save("degradation_by_compound.png")


def negative_excess(df):
    # stinty z ujemną medianą nadwyżki: baza z 3 pierwszych okrążeń wolniejsza niż reszta stintu (dogrzewanie, ruch)
    e = df.filter(pl.col("excess_s").is_not_null())
    st = e.group_by(G).agg(pl.col("excess_s").median().alias("m"), pl.col("compound").first())
    print(f"\nokrążenia z excess_s < 0: {100 * float((e['excess_s'] < 0).mean()):.0f}%; "
          f"stinty z medianą excess_s < 0: {int((st['m'] < 0).sum())}/{st.height} ({100 * float((st['m'] < 0).mean()):.0f}%)")
    print(st.group_by("compound").agg((100 * (pl.col("m") < 0).mean()).round(0).alias("%_stintow_ujemnych")).sort("compound"))
    # czy pierwsze okrążenie bazy jest najwolniejsze z trzech (opona jeszcze się nagrzewa)
    b = df.sort(G + ["tyre_life"]).group_by(G, maintain_order=True).agg(pl.col("lap_time_corr").head(3))
    b = b.filter(pl.col("lap_time_corr").list.len() == 3)
    slow1 = b.select(pl.col("lap_time_corr").list.arg_max() == 0).to_series()
    print(f"pierwsze okrążenie bazy najwolniejsze z trzech: {100 * float(slow1.mean()):.0f}% stintów")


def within_stint_corr(df, cols, dropna=False):
    # korelacja z czasem okrążenia po odjęciu średnich stintu
    d = df.select(G + cols + ["lap_time_corr"])
    d = (d.drop_nulls() if dropna else d).with_columns(
        [pl.col(c) - pl.col(c).mean().over(G) for c in cols + ["lap_time_corr"]])
    return {"n": d.height} | {c: round(float(d.select(pl.corr(c, "lap_time_corr")).item()), 2) for c in cols}


def missing_rates(df):
    # odsetek braków w macierzy cech na wierszach, które trafiają do modeli (zadanie 1 i 2) -> diag_missing.csv
    frames = {f"prognoza h={h}": make_forecast_frame(df, h) for h in FORECAST_HORIZONS} | {"klif": make_cliff_frame(df, CLIFF_HORIZON)}
    cols, rows = ["ex_now"] + LAGS + [f"{c}_dstart" for c in STYLE] + ENV, []
    for name, d in frames.items():
        gp = d.group_by("gp_name").agg(pl.col(cols).is_null().mean() * 100)
        for c in cols:
            top = gp.sort(c, "gp_name", descending=[True, False]).row(0, named=True)
            rows.append({"ramka": name, "wiersze": d.height, "cecha": c, "braki_%": round(100 * d[c].is_null().mean(), 2),
                         "max_GP_%": round(top[c], 2), "GP": top["gp_name"] if top[c] > 0 else None})
        any_lag = d.select(pl.any_horizontal(pl.col(LAGS).is_null()).mean()).item()
        print(f"{name}: wiersze z brakiem co najmniej jednego opóźnienia ex_lag1-3: {100 * any_lag:.1f}%")
    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(PROC / "diag_missing.csv")
    with pl.Config(tbl_rows=200, tbl_width_chars=120):
        print("braki w macierzy cech (tylko cechy z brakami):", t.filter(pl.col("braki_%") > 0))


if __name__ == "__main__":
    df = pl.read_parquet(FEATURES_FILE)
    st = stints(df)
    print(st.group_by("compound").agg(pl.len().alias("stinty"), pl.col("event").sum().alias("z_klifem"),
                                      pl.col("cliff_age").median().alias("mediana_wieku_klifu"),
                                      pl.col("stint_laps").median().alias("mediana_dlugosci")).sort("compound"))
    ev = st.filter("event")
    print(f"klify w ostatnich 4 okrążeniach stintu: {ev.filter(pl.col('stint_last_age') - pl.col('cliff_age') <= 4).height}/{ev.height}")
    sensitivity(df)
    plot_stint_labels(df, st)
    kaplan_meier(st)
    degradation(df)
    negative_excess(df)
    missing_rates(df)
    # speed_mean * czas = długość toru: jeśli stała, speed_mean to przekształcony czas okrążenia
    dist = df.with_columns((pl.col("speed_mean") / 3.6 * (pl.col("lap_time_corr") + pl.col("fuel_mass_kg") * FUEL_LOSS_S)).alias("d"))
    print(dist.group_by("gp_name", maintain_order=True).agg((100 * pl.col("d").std() / pl.col("d").mean()).round(2).alias("CV_dystansu_%")))
    print("korelacja cech telemetrii z czasem okrążenia w stincie:", within_stint_corr(df, STYLE))
    print("korelacja cech otoczenia:", within_stint_corr(df, ["track_temp", "gap_ahead", "traffic_frac"], dropna=True))
