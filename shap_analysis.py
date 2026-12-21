import json
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from config import MODELS_DIR, FEATURES_FILE, FORECAST_H_MAIN, CLIFF_HORIZON
from eda import save
from features import G, make_forecast_frame, make_cliff_frame
from models import chronological_split, SORT


def booster(tag, name):
    b = xgb.Booster()
    b.load_model(MODELS_DIR / f"xgb_{tag}_{name}.json")
    return b


def predict(b, df, cols):
    return b.predict(xgb.DMatrix(df.select(cols).to_numpy().astype(np.float32)))


def stint_of(df, p):
    return df.filter(pl.all_horizontal(pl.col(k) == p[k] for k in G)).sort("tyre_life")


def run_shap(df, tag, name, cols, title, unit="s", plot=False):
    X = df.select(cols).to_numpy().astype(np.float32)
    sv = shap.TreeExplainer(booster(tag, name)).shap_values(X)
    imp = np.abs(sv).mean(axis=0)
    print(f"\nSHAP, {title}, zestaw {name}; średnie |SHAP| [{unit}], top 12 (r = korelacja wartości cechy z jej SHAP, kierunek wpływu):")
    for i in np.argsort(imp)[::-1][:12]:
        ok = np.isfinite(X[:, i])
        r = np.corrcoef(X[ok, i], sv[ok, i])[0, 1] if X[ok, i].std() > 0 else float("nan")
        print(f"  {cols[i]:<28}{imp[i]:.3f}   r = {r:+.2f}")
    if plot:
        plt.figure(figsize=(9, 6))
        shap.summary_plot(sv, X, feature_names=cols, show=False, max_display=15)
        plt.title(f"SHAP, {title}, zestaw {name}")
        save(f"shap_{tag}_{name}.png")
    return sv, X


def ex_now_dependence(sv, X, cols, tag, name):
    # zależność SHAP(ex_now) od ex_now: jeśli prawie liniowa, model liniowy (Ridge) wystarcza
    i = cols.index("ex_now")
    x, y = X[:, i], sv[:, i]
    ok = np.isfinite(x)
    a, b = np.polyfit(x[ok], y[ok], 1)
    r2 = 1 - ((y[ok] - (a * x[ok] + b)) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
    lo, hi = np.percentile(x[ok], [1, 99])
    mid = (x >= lo) & (x <= hi)
    a2, b2 = np.polyfit(x[mid], y[mid], 1)
    r2m = 1 - ((y[mid] - (a2 * x[mid] + b2)) ** 2).sum() / ((y[mid] - y[mid].mean()) ** 2).sum()
    print(f"\nSHAP(ex_now) vs ex_now, zestaw {name}: nachylenie {a:.3f}, R^2 prostej {r2:.3f}; "
          f"w przedziale 1-99 perc. [{lo:.2f}; {hi:.2f}] s: nachylenie {a2:.3f}, R^2 {r2m:.3f}")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(x, y, s=3, alpha=0.3)
    xs = np.linspace(lo, hi, 2)
    ax.plot(xs, a2 * xs + b2, "r--", lw=1, label=f"prosta, R² = {r2m:.2f}")
    ax.set(xlim=(lo, hi), xlabel="ex_now [s]", ylabel="SHAP(ex_now) [s]", title=f"Zależność od ex_now, zestaw {name}, h={FORECAST_H_MAIN}")
    ax.legend()
    ax.grid(alpha=0.3)
    save(f"shap_dep_ex_now_{tag}_{name}.png")


def median_pick(st, col):
    # w każdej mieszance stint o medianie `col`; remis: dłuższy, potem najwcześniejszy klucz stintu
    out = []
    for c in ("SOFT", "MEDIUM", "HARD"):
        g = st.filter(pl.col("compound") == c)
        if g.height:
            out += g.with_columns((pl.col(col) - g[col].median()).abs().alias("_d")).sort(["_d", "n", *G], descending=[False, True, False, False, False]).head(1).to_dicts()
    return out


def stints(test):
    return test.group_by(G).agg(pl.len().alias("n"), pl.col("event", "cliff_age", "driver", "gp_name", "compound").first())


def replay_stint(df, tag, cols, h):
    # prognoza okrążenie po okrążeniu na stintach z wyścigów testowych: o medianie długości, z klifem i bez
    b, st = booster(tag, "PT"), stints(df)
    for p in median_pick(st.filter("event"), "n") + median_pick(st.filter(~pl.col("event")), "n"):
        s = stint_of(df, p)
        pred, age, y = predict(b, s, cols), s["tyre_life"].to_numpy(), s["target_f"].to_numpy()
        err = np.abs(pred - y)
        name = f"{p['driver']} | {p['gp_name']} | {p['compound']} | stint {p['stint_number']}"
        print(f"\nREPLAY: {name} | klif: {p['cliff_age'] if p['event'] else 'brak'}\n{'wiek t':>7}{'cel t+h':>9}{'prognoza':>10}{'błąd':>7}")
        for row in zip(age, y, pred, err):
            print(f"{row[0]:>7}{row[1]:>9.2f}{row[2]:>10.2f}{row[3]:>7.2f}")
        print(f"MAE stintu: {err.mean():.3f} s")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(age + h, y, "o-", ms=3, color="0.4", label=f"rzeczywista nadwyżka (wiek {h} okr. później)")
        ax.plot(age + h, pred, "-", color="#1f77b4", lw=2, label=f"prognoza z okrążenia t (h={h})")
        if p["event"]:
            ax.axvline(p["cliff_age"], color="#d62728", ls="--", label=f"klif, wiek {p['cliff_age']}")
        ax.set(xlabel="Wiek opony [okrążenia]", ylabel="Nadwyżka czasu okrążenia [s]", title=name)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        save(f"replay_{p['gp_name'].replace(' ', '_')}_{p['driver']}_stint{p['stint_number']}.png")


def replay_cliff(df, tag, cols):
    # P(klif w ciągu CLIFF_HORIZON okr.) na stintach z klifem o medianie wieku klifu
    b, picks = booster(tag, "PTWI"), median_pick(stints(df).filter("event"), "cliff_age")
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.6 * len(picks)), squeeze=False)
    for ax, p in zip(axes[:, 0], picks):
        s = stint_of(df, p)
        pr, age = predict(b, s, cols), s["tyre_life"].to_numpy()
        win = age >= p["cliff_age"] - CLIFF_HORIZON
        print(f"REPLAY CLIFF {p['driver']} {p['gp_name']} stint {p['stint_number']}: klif {p['cliff_age']}, "
              f"max P w oknie {pr[win].max():.2f}, wcześniej {pr[~win].max() if (~win).any() else float('nan'):.2f}")
        ax.plot(age, pr, "o-", ms=3, color="#1f77b4")
        ax.axvline(p["cliff_age"], color="#d62728", ls="--")
        ax.axvspan(p["cliff_age"] - CLIFF_HORIZON, p["cliff_age"], color="#d62728", alpha=0.1)
        ax.set(ylim=(0, 1), ylabel=f"P(klif za <= {CLIFF_HORIZON} okr.)",
               title=f"{p['driver']} | {p['gp_name']} | {p['compound']} | stint {p['stint_number']} | klif w wieku {p['cliff_age']}")
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("Wiek opony [okrążenia]")
    save(f"replay_{tag}.png")


if __name__ == "__main__":
    sets = json.load(open(MODELS_DIR / "feature_sets.json", encoding="utf-8"))
    df = pl.read_parquet(FEATURES_FILE).sort(SORT)
    test = lambda d: d[chronological_split(d["race_date"].to_numpy(), quiet=True)[-1][1]]

    tag = f"forecast_h{FORECAST_H_MAIN}"
    dh = test(make_forecast_frame(df, FORECAST_H_MAIN).sort(SORT))
    for name in ("T", "PT", "PTWI"):
        sv, X = run_shap(dh, tag, name, sets[tag][name], f"prognoza h={FORECAST_H_MAIN}", plot=name == "PTWI")
        if name == "PT":
            ex_now_dependence(sv, X, sets[tag][name], tag, name)
    replay_stint(dh, tag, sets[tag]["PT"], FORECAST_H_MAIN)

    ctag = f"cliff_h{CLIFF_HORIZON}"
    dc = test(make_cliff_frame(df, CLIFF_HORIZON).sort(SORT))
    run_shap(dc, ctag, "PTWI", sets[ctag]["PTWI"], "ostrzeganie przed klifem", unit="log-odds")
    replay_cliff(dc, ctag, sets[ctag]["PTWI"])
