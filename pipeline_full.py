import polars as pl
from data_download import get_race_sessions, get_drivers, get_laps, get_race_control
from windows import process_driver, sc_intervals, neutral_laps, lap_runs, DIAG
from features import G, COMPOUNDS, build_feature_matrix, get_feature_columns
from config import PROC, FEATURES_FILE, YEAR, MIN_LAP_COVERAGE, MAX_NONSLICK_SHARE, SLOW_FACTOR, SLOW_SHARE

SKIPPED = []
REASONS = ["out/in-lap", "pit +-buf", "SC/VSC", "tempo (SC)", "żółta flaga", "deszcz", "telemetria < min", "bez stintu/czasu", "zostało"]


def print_diagnostics(sessions):
    # gdzie giną okrążenia: udział każdego powodu per GP (powody rozłączne, w kolejności priorytetu) + kierowcy bez danych
    d = pl.DataFrame(DIAG, infer_schema_length=None).join(sessions.select("session_key", "gp_name"), on="session_key")
    d = d.with_columns([pl.col(c).fill_null(0) for c in REASONS if c in d.columns])
    d.write_csv(PROC / "diag_rejections.csv")
    g = d.group_by("gp_name", maintain_order=True).agg(
        pl.col("laps_api").sum().alias("okr_API"), *[pl.col(c).sum() for c in REASONS if c in d.columns])
    g = g.with_columns([(100 * pl.col(c) / pl.col("okr_API")).round(1).alias(c) for c in REASONS if c in g.columns])
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=200):
        print("\nDIAGNOSTYKA ODRZUCEŃ (% okrążeń z API):")
        print(g)
        print(d.filter(pl.col("status") != "ok").select("gp_name", "driver_number", "laps_api", "status"))
    print(f"Zapisano: {PROC / 'diag_rejections.csv'}")
    return d


def print_feature_diagnostics(d, sessions, features):
    # ile okrążeń i stintów faktycznie trafia do modeli, per GP (po windows.py i po features.py)
    left = d.group_by("gp_name").agg(pl.col("laps_api").sum().alias("okr_API"), pl.col("zostało").sum().alias("po_windows"))
    st = features.group_by(G + ["gp_name"]).agg(pl.len().alias("n"), pl.col("event").first())
    fin = st.group_by("gp_name").agg(pl.col("n").sum().alias("okr_koncowe"), pl.len().alias("stinty"), pl.col("event").sum().alias("stinty_z_cliffem"))
    t = (sessions.select("gp_name", "race_date").join(left, on="gp_name", how="left").join(fin, on="gp_name", how="left")
         .with_columns(pl.col(["okr_API", "po_windows", "okr_koncowe", "stinty", "stinty_z_cliffem"]).fill_null(0))
         .with_columns((pl.col("po_windows") - pl.col("okr_koncowe")).alias("odpadło_w_features"),
                       (100 * pl.col("okr_koncowe") / pl.col("okr_API").clip(lower_bound=1)).round(1).alias("okr_koncowe_%_API")))
    t.write_csv(PROC / "diag_features.csv")
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=200):
        print("\nDANE KOŃCOWE per GP (po windows.py i po features.py: niedopasowana telemetria, opony nie-slickowe, stinty < 8 okr.):")
        print(t)
    print(t.select(pl.col(["okr_API", "po_windows", "okr_koncowe", "stinty", "stinty_z_cliffem"]).sum()))
    print(f"Zapisano: {PROC / 'diag_features.csv'}")


def run_pipeline():
    SKIPPED.clear()
    s = get_race_sessions(YEAR)
    if "is_cancelled" in s.columns:
        s = s.filter(~pl.col("is_cancelled"))
    sessions = s.with_columns(
        pl.col("location").alias("gp_name"),
        pl.col("date_start").str.slice(0, 10).alias("race_date"),  # klucz do chronological_split
    ).sort("date_start")
    print(sessions.select("session_key", "location", "gp_name", "race_date"))

    all_laps = []
    for s in sessions.iter_rows(named=True):
        sk = s["session_key"]
        print(f"\n{s['gp_name']} (session_key={sk})")

        rc = get_race_control(sk)
        drivers = get_drivers(sk)
        laps_by = {dn: get_laps(sk, dn) for dn in drivers["driver_number"]}
        laps_by = {dn: l for dn, l in laps_by.items() if not l.is_empty()}
        n_laps = max((l["lap_number"].max() for l in laps_by.values()), default=0)
        if n_laps == 0:
            print("  brak okrążeń, pomijam")
            continue
        cover = float(pl.Series([l["lap_number"].n_unique() / n_laps for l in laps_by.values()]).median())
        if cover < MIN_LAP_COVERAGE:
            print(f"  POMINIĘTA: luki w okrążeniach z API (mediana pokrycia {cover:.2f} < {MIN_LAP_COVERAGE}; okrążeń w wyścigu {n_laps})")
            SKIPPED.append(dict(session_key=sk, gp_name=s["gp_name"], powod="luki w API", wartosc=round(cover, 2)))
            continue
        print(f"  okrążeń: {n_laps}")
        slow = neutral_laps(laps_by.values())
        covered = {n for a, b in sc_intervals(rc) for n in range(a, b + 1)}
        print(f"  neutralizacja po tempie (>{SLOW_FACTOR}x mediany u >= {SLOW_SHARE:.0%} kierowców): okrążenia {lap_runs(slow) or 'brak'}; "
              f"poza komunikatami race_control: {lap_runs([n for n in slow if n not in covered]) or 'brak'}")
        if not rc.is_empty() and "category" in rc.columns:
            sc = rc.filter(pl.col("category").str.contains("(?i)safety"))
            print(f"  SC/VSC: komunikaty {[(r['lap_number'], r.get('message')) for r in sc.iter_rows(named=True)][:10]}, "
                  f"przedziały okrążeń {sc_intervals(rc)}")

        for d in drivers.iter_rows(named=True):
            dn, name = d["driver_number"], d["name_acronym"]
            try:
                w = process_driver(sk, dn, rc, n_laps, slow)
                if w.is_empty():
                    print(f"  {name}: brak danych")
                    continue
                all_laps.append(w.with_columns(
                    pl.lit(s["location"]).alias("location"),
                    pl.lit(s["gp_name"]).alias("gp_name"),
                    pl.lit(name).alias("driver"),
                    pl.lit(s["race_date"]).alias("race_date"),
                ))
                print(f"  {name}: {w.height} okrążeń")
            except Exception as e:
                print(f"  {name}: błąd {e}")

    d = print_diagnostics(sessions)

    if not all_laps:
        print("brak danych")
        return None

    raw = pl.concat(all_laps, how="diagonal")
    # mokry wyścig: za duży udział okrążeń na oponach nie-slickowych (reszta torów dalej na slickach po wysychaniu = zanieczyszczona etykieta)
    wet = (raw.group_by("session_key", "gp_name")
           .agg((~pl.col("compound").is_in(list(COMPOUNDS))).mean().alias("udzial"))
           .filter(pl.col("udzial") > MAX_NONSLICK_SHARE))
    for r in wet.iter_rows(named=True):
        print(f"\n{r['gp_name']}: POMINIĘTA (okrążenia na oponach nie-slickowych {r['udzial']:.0%} > {MAX_NONSLICK_SHARE:.0%})")
        SKIPPED.append(dict(session_key=r["session_key"], gp_name=r["gp_name"], powod="opony nie-slickowe", wartosc=round(r["udzial"], 2)))
    raw = raw.filter(~pl.col("session_key").is_in(wet["session_key"].to_list()))

    f = PROC / "diag_sessions_skipped.csv"
    if SKIPPED:
        print("\nSESJE POMINIĘTE (luki w API lub opony nie-slickowe):")
        print(pl.DataFrame(SKIPPED))
        pl.DataFrame(SKIPPED).write_csv(f)
    else:
        f.unlink(missing_ok=True)
    if raw.is_empty():
        print("brak danych")
        return None
    print(f"\nOkrążenia surowe: {raw.height}")

    cov = raw.group_by("gp_name", maintain_order=True).agg(
        (100 * pl.col("track_temp").is_null().mean()).round(1).alias("brak_temp_toru_%"),
        (100 * pl.col("gap_ahead").is_null().mean()).round(1).alias("brak_odstepu_%"))
    print("\nBRAKI cech otoczenia (% okrążeń po filtrach):")
    with pl.Config(tbl_rows=30, tbl_width_chars=200):
        print(cov)

    features = build_feature_matrix(raw)
    print_feature_diagnostics(d, sessions, features)
    print(f"Po inżynierii cech: {features.height} okrążeń, {len(get_feature_columns(features))} cech")
    print(features.group_by("compound").agg(
        pl.len().alias("okrążeń"), pl.col("event").mean().alias("odsetek_okr_ze_stintów_z_cliffem")).sort("compound"))

    features.write_parquet(FEATURES_FILE)
    print(f"Zapisano: {FEATURES_FILE}")
    return features


if __name__ == "__main__":
    run_pipeline()