import json
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from config import PROC, MODELS_DIR, FEATURES_FILE, FORECAST_H_MAIN, CLIFF_HORIZON
from features import G, make_forecast_frame, make_cliff_frame
from models import prepare, chronological_split, SORT


def load_booster(tag, name):
    b = xgb.Booster()
    b.load_model(MODELS_DIR / f"xgb_{tag}_{name}.json")
    return b


def run_shap(df, tag, name, cols, te, title, unit="s"):
    X = df[te].select(cols).to_numpy().astype(np.float32)
    sv = shap.TreeExplainer(load_booster(tag, name)).shap_values(X)
    imp = np.abs(sv).mean(axis=0)
    print(f"\nSHAP, {title}, zestaw {name}, test; średnie |SHAP| [{unit}] (top 12):")
    for i in np.argsort(imp)[::-1][:12]:
        print(f"  {cols[i]:<28}{imp[i]:.3f}")
    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv, X, feature_names=cols, show=False, max_display=15)
    plt.title(f"SHAP, {title}, zestaw {name}")
    plt.tight_layout()
    plt.savefig(PROC / f"shap_{tag}_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()
    plt.figure(figsize=(8, 5))
    shap.summary_plot(sv, X, feature_names=cols, show=False, max_display=15, plot_type="bar")
    plt.title(f"Globalna ważność cech (średnie |SHAP| [{unit}]), {title}, zestaw {name}")
    plt.tight_layout()
    plt.savefig(PROC / f"shapbar_{tag}_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def median_pick(st, col, n_per=1):
    # deterministycznie: w każdej mieszance stint o medianie `col` (przy remisie większy n), kolejność SOFT, MEDIUM, HARD
    out = []
    for c in ("SOFT", "MEDIUM", "HARD"):
        g = st.filter(pl.col("compound") == c)
        if g.height:
            med = g[col].median()
            out += g.with_columns((pl.col(col) - med).abs().alias("_d")).sort(["_d", "n"], descending=[False, True]).head(n_per).drop("_d").to_dicts()
    return out


def cliff_feed(df, tag, cols, te):
    # alarm okrążenie po okrążeniu: dla każdej mieszanki stint z medianą wieku cliffa w teście; linia = rzeczywisty cliff
    model, test = load_booster(tag, "PTWI"), df[te]
    st = (test.filter(pl.col("event")).group_by(G).agg(pl.len().alias("n"), pl.col("driver").first(), pl.col("gp_name").first(),
                                                       pl.col("compound").first(), pl.col("cliff_age").first())
              )
    st = median_pick(st, "cliff_age")
    if not st:
        print("brak stintów z cliffem w teście")
        return
    fig, axes = plt.subplots(len(st), 1, figsize=(10, 2.6 * len(st)), squeeze=False)
    for ax, p in zip(axes[:, 0], st):
        s = test.filter((pl.col("session_key") == p["session_key"]) & (pl.col("driver_number") == p["driver_number"])
                        & (pl.col("stint_number") == p["stint_number"])).sort("tyre_life")
        pr = model.predict(xgb.DMatrix(s.select(cols).to_numpy().astype(np.float32)))
        ax.plot(s["tyre_life"].to_numpy(), pr, "o-", ms=3, color="#1f77b4")
        ax.axvline(p["cliff_age"], color="#d62728", ls="--")
        ax.axvspan(p["cliff_age"] - CLIFF_HORIZON, p["cliff_age"], color="#d62728", alpha=0.1)
        ax.set(ylim=(0, 1), ylabel="P(cliff za <= %d okr.)" % CLIFF_HORIZON,
               title=f"{p['driver']} | {p['gp_name']} | {p['compound']} | stint {p['stint_number']} | cliff w wieku {p['cliff_age']}")
        ax.grid(alpha=0.3)
        print(f"CLIFF FEED {p['driver']} {p['gp_name']} stint {p['stint_number']}: cliff {p['cliff_age']}, "
              f"max P w oknie ostrzeżenia {pr[(s['tyre_life'].to_numpy() >= p['cliff_age'] - CLIFF_HORIZON)].max():.2f}, "
              f"max P wcześniej {pr[(s['tyre_life'].to_numpy() < p['cliff_age'] - CLIFF_HORIZON)].max() if (s['tyre_life'].to_numpy() < p['cliff_age'] - CLIFF_HORIZON).any() else float('nan'):.2f}")
    axes[-1, 0].set_xlabel("Wiek opony [okrążenia]")
    plt.tight_layout()
    plt.savefig(PROC / f"cliff_feed_{tag}.png", dpi=150)
    plt.close()
    print(f"Zapisano: {PROC / f'cliff_feed_{tag}.png'}")


def live_feed(df, tag, cols, te):
    # prognoza okrążenie po okrążeniu dla stintów z wyścigów spoza treningu, jakby dane przychodziły na żywo
    model = load_booster(tag, "PT")
    test = df[te]
    st = (test.group_by(G).agg(pl.len().alias("n"), pl.col("event").first(), pl.col("cliff_age").first(),
                               pl.col("driver").first(), pl.col("gp_name").first(), pl.col("compound").first())
              )
    picks = median_pick(st.filter(pl.col("event")), "n") + median_pick(st.filter(~pl.col("event")), "n")
    h = int(tag.split("_h")[1])
    for p in picks:
        s = test.filter((pl.col("session_key") == p["session_key"]) & (pl.col("driver_number") == p["driver_number"])
                        & (pl.col("stint_number") == p["stint_number"])).sort("tyre_life")
        pred = model.predict(xgb.DMatrix(s.select(cols).to_numpy().astype(np.float32)))
        age, y_f = s["tyre_life"].to_numpy(), s["target_f"].to_numpy()
        err = np.abs(pred - y_f)
        print(f"\nLIVE FEED: {p['driver']} | {p['gp_name']} | {p['compound']} | stint {p['stint_number']} | "
              f"cliff: {p['cliff_age'] if p['event'] else 'brak (cenzurowany)'} | prognoza o {h} okr.")
        print(f"{'wiek t':>7} | {'cel t+h':>8} | {'prognoza':>9} | {'błąd':>6}")
        for a, t, q, e in zip(age, y_f, pred, err):
            print(f"{a:>7} | {t:>8.2f} | {q:>9.2f} | {e:>6.2f}")
        print(f"MAE stintu: {err.mean():.3f} s")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(age + h, y_f, "o-", ms=3, color="0.4", label=f"rzeczywista nadwyżka (wiek {h} okr. później)")
        ax.plot(age + h, pred, "-", color="#1f77b4", lw=2, label=f"prognoza z okrążenia t (h={h})")
        if p["event"]:
            ax.axvline(p["cliff_age"], color="#d62728", ls="--", label=f"cliff, wiek {p['cliff_age']}")
        ax.set(xlabel="Wiek opony [okrążenia]", ylabel="Nadwyżka czasu okrążenia [s]",
               title=f"Live feed | {p['driver']} | {p['gp_name']} | {p['compound']} | stint {p['stint_number']}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        out = PROC / f"livefeed_{p['gp_name'].replace(' ', '_')}_{p['driver']}_stint{p['stint_number']}.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"Zapisano: {out}")


if __name__ == "__main__":
    sets = json.load(open(MODELS_DIR / "feature_sets.json"))
    df, _ = prepare(pl.read_parquet(FEATURES_FILE))
    te = chronological_split(df["race_date"].to_numpy())[-1][1]
    for name in ("B", "C", "CWI"):
        run_shap(df, "nowcast", name, sets["nowcast"][name], te, "zadanie bieżące")

    tag = f"forecast_h{FORECAST_H_MAIN}"
    dh = make_forecast_frame(df, FORECAST_H_MAIN).sort(SORT)
    te_f = chronological_split(dh["race_date"].to_numpy(), quiet=True)[-1][1]
    for name in ("T", "PT", "PTWI"):
        run_shap(dh, tag, name, sets[tag][name], te_f, f"prognoza h={FORECAST_H_MAIN}")
    live_feed(dh, tag, sets[tag]["PT"], te_f)

    ctag = f"cliff_h{CLIFF_HORIZON}"
    dc = make_cliff_frame(df, CLIFF_HORIZON).sort(SORT)
    te_c = chronological_split(dc["race_date"].to_numpy(), quiet=True)[-1][1]
    run_shap(dc, ctag, "PTWI", sets[ctag]["PTWI"], te_c, f"ostrzeganie przed cliffem (<= {CLIFF_HORIZON} okr.)", unit="log-odds")
    cliff_feed(dc, ctag, sets[ctag]["PTWI"], te_c)