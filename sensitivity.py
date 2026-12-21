# wrażliwość wniosków na założenia (podrozdział 4.4): baza stintu, korekta paliwa, etykieta klifu, cecha kontrolna w T
# każdy wariant: przebudowa cech i etykiet z tego samego zbioru okrążeń, strojenie i ocena jak w models.py
import numpy as np
import polars as pl
import features as F
import models as M
from config import PROC, FEATURES_FILE, FUEL_START_KG, FUEL_LOSS_S, START_LAPS, BASE_FIRST, BASE_AGG, FORECAST_H_MAIN, CLIFF_HORIZON
from features import G, make_forecast_frame, make_cliff_frame

# zaplanowany dystans wyścigu 2025 [km] (oficjalne dane FIA/F1, zaokrąglone); ładunek paliwa skalowany dystansem do 305 km
DIST_KM = {"Shanghai": 305.1, "Suzuka": 307.5, "Sakhir": 308.2, "Jeddah": 308.5, "Imola": 309.0, "Monaco": 260.3,
           "Barcelona": 307.2, "Montréal": 305.3, "Spielberg": 306.5, "Spa-Francorchamps": 308.1, "Budapest": 306.6,
           "Zandvoort": 306.6, "Monza": 306.7, "Baku": 306.0, "Marina Bay": 306.1, "Austin": 308.4, "Mexico City": 305.4,
           "São Paulo": 305.9, "Las Vegas": 310.0, "Lusail": 308.6, "Yas Island": 306.2}
DEFAULT_BASE = dict(first=BASE_FIRST, last=START_LAPS, agg=BASE_AGG)
COMMON_POS = 4          # najpóźniej zaczynająca się baza (2-4 i 1-4) daje ex_now od 5. zachowanego okrążenia
ROWS, STINTS = [], []


def load_raw():
    # kolumny sprzed features.py + czas surowy (lap_time_corr wraca do czasu z API: + 0,03 s/kg * paliwo)
    df = pl.read_parquet(FEATURES_FILE)
    raw = df.select(df.columns[:df.columns.index("compound_code")])
    return raw.with_columns((pl.col("lap_time_corr") + FUEL_LOSS_S * pl.col("fuel_mass_kg")).alias("lap_time_raw"))


def rebuild(raw, gamma=FUEL_LOSS_S, fuel_scaled=False, base=None, **cliff_kw):
    F.BASE.clear()
    F.BASE.update(base or DEFAULT_BASE)
    r = raw
    if fuel_scaled:
        assert set(r["gp_name"].unique()) <= set(DIST_KM), "brak dystansu dla któregoś GP"
        r = r.with_columns(pl.col("fuel_mass_kg") * pl.col("gp_name").replace_strict(DIST_KM, return_dtype=pl.Float64) / 305.0)
    r = r.with_columns((pl.col("lap_time_raw") - gamma * pl.col("fuel_mass_kg")).alias("lap_time_corr")).drop("lap_time_raw")
    r = r.sort(G + ["tyre_life"]).with_columns(
        pl.col("compound").replace_strict(F.COMPOUNDS, return_dtype=pl.Int8).alias("compound_code"), F.idx.alias("pos"))
    out = F.add_labels(F.add_env_features(F.add_lag_features(F.add_style_features(r))), **cliff_kw)
    F.BASE.clear()
    F.BASE.update(DEFAULT_BASE)
    return out.sort(M.SORT)


def stint_stats(df, name):
    # % stintów z ujemną medianą nadwyżki, liczba klifów, % klifów w ostatnich 4 okrążeniach stintu, STR Austin stint 1
    st = df.group_by(G).agg(pl.col("excess_s").median().alias("med"), pl.col("event", "cliff_age", "stint_last_age",
                                                                               "gp_name", "driver").first())
    ev = st.filter("event")
    tail = ev.filter(pl.col("stint_last_age") - pl.col("cliff_age") <= 4).height
    str_aus = st.filter((pl.col("gp_name") == "Austin") & (pl.col("driver") == "STR") & (pl.col("stint_number") == 1))
    d = dict(wariant=name, stinty=st.height, pct_ujemnych=100 * float((st["med"] < 0).mean()), klify=ev.height,
             pct_klif_ogon=100 * tail / max(ev.height, 1), str_austin_klif=bool(str_aus["event"][0]) if str_aus.height else None)
    STINTS.append(d)
    print(f"[{name}] stinty {d['stinty']}, ujemna mediana {d['pct_ujemnych']:.1f}%, klify {d['klify']} "
          f"(w ostatnich 4 okr. {d['pct_klif_ogon']:.0f}%), STR Austin st.1 klif: {d['str_austin_klif']}")
    return d


def last(rows, **kw):
    return next(r for r in reversed(rows) if all(r[k] == v for k, v in kw.items()))


def forecast(df, name, sets=("P", "PT"), extra_diffs=(), common=False, h=FORECAST_H_MAIN):
    dh = make_forecast_frame(df, h)
    if common:
        dh = dh.filter(pl.col("pos") >= COMMON_POS)
    dh = dh.sort(M.SORT)
    fs = M.feature_sets(dh)
    fs["T-"] = [c for c in fs["T"] if c != "speed_mean_dstart"]
    fs["PT-"] = [c for c in fs["PT"] if c != "speed_mean_dstart"]
    tag = f"sens_{name}_h{h}"
    diffs = [("persystencja", "P", "P-persystencja")] + ([("P", "PT", "PT-P")] if "PT" in sets else []) + list(extra_diffs)
    M.evaluate_forecast(dh, {k: fs[k] for k in sets}, tag, diffs, aux=False)
    res = {r["model"]: r for r in M.RESULTS if r["zadanie"] == tag}
    dif = {r["opis"]: r for r in M.DIFFS if r["zadanie"] == tag}
    return dh.height, res, dif


def cliff(df, name, sets=("P",), spw=False, common=False):
    dc = make_cliff_frame(df, CLIFF_HORIZON)
    if common:
        dc = dc.filter(pl.col("pos") >= COMMON_POS)
    dc = dc.sort(M.SORT)
    fs = M.feature_sets(dc)
    tag = f"sens_{name}_cliff"
    diffs = [("częstość (trening)", "P", "P-częstość")] + ([("P", "PT", "PT-P")] if "PT" in sets else [])
    M.evaluate_cliff(dc, {k: fs[k] for k in sets}, tag, diffs, aux=False, spw=spw)
    res = {r["model"]: r for r in M.RES_C if r["zadanie"] == tag}
    alarm = [r for r in M.ALARM if r["zadanie"] == tag]
    return res, alarm


def row(name, grupa, opis, st, n_f=None, rf=None, df_=None, rc=None, alarm=None):
    r = dict(grupa=grupa, wariant=name, opis=opis, pct_ujemnych=st["pct_ujemnych"], klify=st["klify"], pct_klif_ogon=st["pct_klif_ogon"])
    if rf:
        p, d = df_["P-persystencja"], df_.get("PT-P")
        r |= dict(n_okr_h3=n_f, mae_pers=rf["persystencja"]["mae"], mae_P=rf["P"]["mae"], mae_PT=rf.get("PT", {}).get("mae"),
                  dP_pers=p["dmae"], dP_pers_lo=p["dmae_lo"], dP_pers_hi=p["dmae_hi"],
                  dPT_P=d and d["dmae"], dPT_P_lo=d and d["dmae_lo"], dPT_P_hi=d and d["dmae_hi"])
    if rc:
        r |= dict(ap_los=rc["częstość (trening)"]["ap"], ap_P=rc["P"]["ap"], ap_P_lo=rc["P"]["ap_lo"], ap_P_hi=rc["P"]["ap_hi"],
                  auc_P=rc["P"]["auc"], n_poz_test=rc["P"]["n_poz"])
        if "PT" in rc:
            r |= dict(ap_PT=rc["PT"]["ap"], ap_PT_lo=rc["PT"]["ap_lo"], ap_PT_hi=rc["PT"]["ap_hi"])
        if "A" in rc:
            r |= dict(ap_A=rc["A"]["ap"], ap_A_lo=rc["A"]["ap_lo"], ap_A_hi=rc["A"]["ap_hi"])
    if alarm:
        for a in alarm:
            if a["zestaw"] == "P":
                key = "f1" if a["regula"] == "max F1" else "fa5"
                r |= {f"alarm_{key}_wykryte": f"{a['wykryte']}/{a['stinty_z_klifem']}", f"alarm_{key}_fa100": a["fa_100"]}
    ROWS.append(r)
    pl.DataFrame(ROWS, infer_schema_length=None).write_csv(PROC / "sensitivity.csv")
    pl.DataFrame(STINTS).write_csv(PROC / "sensitivity_stints.csv")


def main():
    raw = load_raw()
    print(f"Okrążeń: {raw.height}")

    # B2: baza stintu, porównanie na wspólnych wierszach (ex_now znane we wszystkich wariantach)
    for name, base, opis in [("baza 1-3 (obecna)", None, "średnia z okrążeń 1-3 stintu"),
                             ("baza 2-4", dict(first=1, last=4, agg="mean"), "średnia z okrążeń 2-4"),
                             ("baza mediana 1-4", dict(first=0, last=4, agg="median"), "mediana z okrążeń 1-4"),
                             ("baza min 1-4", dict(first=0, last=4, agg="min"), "minimum z okrążeń 1-4 (kontrola)")]:
        df = rebuild(raw, base=base)
        st = stint_stats(df, name)
        n, rf, dif = forecast(df, name, common=True)
        rc, al = cliff(df, name, common=True)
        row(name, "B2 baza", opis + "; wspólne wiersze od 5. okrążenia", st, n, rf, dif, rc, al)

    # B3: korekta paliwa
    for name, kw, opis in [("paliwo 0,03 (obecna)", dict(), "γ = 0,03 s/kg, 100 kg"),
                           ("paliwo 0,02", dict(gamma=0.02), "γ = 0,02 s/kg"),
                           ("paliwo 0,04", dict(gamma=0.04), "γ = 0,04 s/kg"),
                           ("paliwo wg dystansu", dict(fuel_scaled=True), "ładunek 100 kg · dystans/305 km (Monako 85 kg)")]:
        df = rebuild(raw, **kw)
        st = stint_stats(df, name)
        n, rf, dif = forecast(df, name)
        rc, al = cliff(df, name)
        row(name, "B3 paliwo", opis, st, n, rf, dif, rc, al)

    # B5: T bez speed_mean_dstart (cecha kontrolna = przekształcony czas okrążenia)
    df = rebuild(raw)
    st = stint_stats(df, "T bez speed_mean")
    n, rf, dif = forecast(df, "T bez speed_mean", sets=("P", "T", "T-", "PT", "PT-"),
                          extra_diffs=[("T", "T-", "T bez speed_mean - T"), ("PT", "PT-", "PT bez speed_mean - PT"),
                                       ("P", "PT-", "PT bez speed_mean - P")])
    r = dict(grupa="B5 cecha kontrolna", wariant="T bez speed_mean_dstart", opis="zestawy T i PT bez speed_mean_dstart",
             n_okr_h3=n, **{f"mae_{k}": rf[k]["mae"] for k in ("persystencja", "P", "T", "T-", "PT", "PT-")},
             **{f"d[{k}]{s}": dif[k][f"dmae{s}"] for k in ("T bez speed_mean - T", "PT bez speed_mean - PT", "PT bez speed_mean - P", "PT-P")
                for s in ("", "_lo", "_hi")})
    ROWS.append(r)

    # B4: etykieta klifu z warunkiem poziomu, waga klasy pozytywnej, próg pod limit fałszywych alarmów
    for name, kw, spw, opis in [("klif obecny + spw", dict(), True, "obecna etykieta, scale_pos_weight = neg/poz"),
                                ("klif z poziomem", dict(min_level=0.3), False, "po klifie >= baza + 0,3 s i > mediana sprzed klifu"),
                                ("klif z poziomem + spw", dict(min_level=0.3), True, "jw. + scale_pos_weight")]:
        df = rebuild(raw, **kw)
        st = stint_stats(df, name)
        rc, al = cliff(df, name, sets=("A", "P", "PT"), spw=spw)
        row(name, "B4 klif", opis, st, rc=rc, alarm=al)

    pl.DataFrame(ROWS, infer_schema_length=None).write_csv(PROC / "sensitivity.csv")
    pl.DataFrame(STINTS).write_csv(PROC / "sensitivity_stints.csv")
    for rows, nm in [(M.RESULTS, "sensitivity_forecast"), (M.DIFFS, "sensitivity_forecast_diffs"), (M.RES_C, "sensitivity_cliff"),
                     (M.DIFF_C, "sensitivity_cliff_diffs"), (M.ALARM, "sensitivity_cliff_alarm"), (M.HYPER, "sensitivity_hyperparams")]:
        pl.DataFrame(rows).write_csv(PROC / f"{nm}.csv")
    print(f"Zapisano: {PROC / 'sensitivity.csv'}")


if __name__ == "__main__":
    main()
