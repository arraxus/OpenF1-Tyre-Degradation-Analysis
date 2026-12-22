import sys
import polars as pl
from config import PROC, FEATURES_FILE, YEAR, MIN_LAP_COVERAGE, MAX_NONSLICK_SHARE
from data_download import ApiError, get_race_sessions, get_drivers, get_laps, get_race_control
from features import G, COMPOUNDS, build_feature_matrix
from windows import process_driver, sc_intervals, neutral_laps, lap_runs, DIAG

REASONS = ["out/in-lap", "pit +-buf", "SC/VSC", "tempo (SC)", "żółta flaga", "deszcz", "telemetria < min",
           "bez stintu/czasu", "zostało"]
TBL = dict(tbl_rows=30, tbl_cols=20, tbl_width_chars=200)


def rejection_table(sessions):
    # udział każdego powodu odrzucenia per GP (powody rozłączne, w kolejności priorytetu) -> diag_rejections.csv
    d = pl.DataFrame(DIAG, infer_schema_length=None).join(sessions.select("session_key", "gp_name"), on="session_key")
    reasons = [c for c in REASONS if c in d.columns]
    d = d.with_columns(pl.col(reasons).fill_null(0))
    d.write_csv(PROC / "diag_rejections.csv")
    g = d.group_by("gp_name", maintain_order=True).agg(pl.col("laps_api").sum().alias("okr_API"), pl.col(reasons).sum())
    with pl.Config(**TBL):
        print("\nDIAGNOSTYKA ODRZUCEŃ (% okrążeń z API):")
        print(g.with_columns((pl.col(reasons) * 100 / pl.col("okr_API")).round(1)))
        print(d.filter(pl.col("status") != "ok").select("gp_name", "driver_number", "laps_api", "status"))
    return d


def final_table(d, sessions, features):
    # okrążenia i stinty per GP po windows.py i po features.py -> diag_features.csv
    left = d.group_by("gp_name").agg(pl.col("laps_api").sum().alias("okr_API"), pl.col("zostało").sum().alias("po_windows"))
    st = features.group_by(G + ["gp_name"]).agg(pl.len().alias("n"), pl.col("event").first())
    fin = st.group_by("gp_name").agg(pl.col("n").sum().alias("okr_koncowe"), pl.len().alias("stinty"),
                                     pl.col("event").sum().alias("stinty_z_cliffem"))
    num = ["okr_API", "po_windows", "okr_koncowe", "stinty", "stinty_z_cliffem"]
    t = (sessions.select("gp_name", "race_date").join(left, on="gp_name", how="left").join(fin, on="gp_name", how="left")
         .with_columns(pl.col(num).fill_null(0))
         .with_columns((pl.col("po_windows") - pl.col("okr_koncowe")).alias("odpadło_w_features"),
                       (100 * pl.col("okr_koncowe") / pl.col("okr_API").clip(lower_bound=1)).round(1).alias("okr_koncowe_%_API")))
    t.write_csv(PROC / "diag_features.csv")
    with pl.Config(**TBL):
        print("\nDANE KOŃCOWE per GP:")
        print(t)
        print(t.select(pl.col(num).sum()))


def run_pipeline():
    skipped, all_laps, failed = [], [], []
    sessions = (get_race_sessions(YEAR).filter(~pl.col("is_cancelled"))
                .with_columns(pl.col("location").alias("gp_name"), pl.col("date_start").str.slice(0, 10).alias("race_date")))
    for s in sessions.iter_rows(named=True):
        sk = s["session_key"]
        print(f"\n{s['gp_name']} (session_key={sk})")
        rc, drivers = get_race_control(sk), get_drivers(sk)
        laps_by = {dn: get_laps(sk, dn) for dn in drivers["driver_number"]}
        laps_by = {dn: l for dn, l in laps_by.items() if not l.is_empty()}
        n_laps = max((l["lap_number"].max() for l in laps_by.values()), default=0)
        if n_laps == 0:
            print("  brak okrążeń, pomijam")
            continue
        cover = float(pl.Series([l["lap_number"].n_unique() / n_laps for l in laps_by.values()]).median())
        if cover < MIN_LAP_COVERAGE:
            print(f"  POMINIĘTA: luki w API (pokrycie {cover:.2f})")
            skipped.append(dict(session_key=sk, gp_name=s["gp_name"], powod="luki w API", wartosc=round(cover, 2)))
            continue
        slow = neutral_laps(laps_by.values())
        covered = {n for a, b in sc_intervals(rc) for n in range(a, b + 1)}
        print(f"  okrążeń: {n_laps}; neutralizacja po tempie: {lap_runs(slow) or 'brak'}, "
              f"bez komunikatu race_control: {lap_runs([n for n in slow if n not in covered]) or 'brak'}")
        for d in drivers.iter_rows(named=True):
            dn, name = d["driver_number"], d["name_acronym"]
            try:
                w = process_driver(sk, dn, rc, n_laps, slow)
            except ApiError as e:
                DIAG[-1]["status"] = "awaria API"
                failed.append(f"{s['gp_name']} {name}: {e}")
                print(f"  {name}: awaria API: {e}")
                continue
            except Exception as e:
                DIAG[-1]["status"] = f"błąd {type(e).__name__}"
                print(f"  {name}: błąd {e}")
                continue
            if w.is_empty():
                print(f"  {name}: brak danych")
                continue
            all_laps.append(w.with_columns(pl.lit(s["location"]).alias("location"), pl.lit(s["gp_name"]).alias("gp_name"),
                                           pl.lit(name).alias("driver"), pl.lit(s["race_date"]).alias("race_date")))
            print(f"  {name}: {w.height} okrążeń")

    d = rejection_table(sessions)
    if failed:  # niepełne dane nie nadpisują parquet; pobrane pliki są w cache, więc kolejny przebieg dociąga tylko braki
        sys.exit("\nAWARIE API, zbiór niepełny, nie zapisuję parquet. Uruchom ponownie:\n  " + "\n  ".join(failed))
    raw = pl.concat(all_laps, how="diagonal")
    # mokry wyścig: za dużo okrążeń na oponach nie-slick
    wet = (raw.group_by("session_key", "gp_name").agg((~pl.col("compound").is_in(list(COMPOUNDS))).mean().alias("udzial"))
              .filter(pl.col("udzial") > MAX_NONSLICK_SHARE))
    for r in wet.iter_rows(named=True):
        print(f"{r['gp_name']}: POMINIĘTA (opony nie-slick {r['udzial']:.0%})")
        skipped.append(dict(session_key=r["session_key"], gp_name=r["gp_name"], powod="opony nie-slickowe", wartosc=round(r["udzial"], 2)))
    raw = raw.filter(~pl.col("session_key").is_in(wet["session_key"].to_list()))
    if skipped:
        print(pl.DataFrame(skipped))
        pl.DataFrame(skipped).write_csv(PROC / "diag_sessions_skipped.csv")
    print(f"\nOkrążenia surowe: {raw.height}")
    print(raw.group_by("gp_name", maintain_order=True).agg(
        (100 * pl.col("track_temp").is_null().mean()).round(1).alias("brak_temp_toru_%"),
        (100 * pl.col("gap_ahead").is_null().mean()).round(1).alias("brak_odstepu_%")))

    features = build_feature_matrix(raw)
    final_table(d, sessions, features)
    features.write_parquet(FEATURES_FILE)
    print(f"Zapisano: {FEATURES_FILE} ({features.height} okrążeń)")


if __name__ == "__main__":
    run_pipeline()
