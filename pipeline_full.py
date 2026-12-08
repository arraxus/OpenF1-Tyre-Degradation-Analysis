import polars as pl
from data_download import get_race_sessions, get_drivers, get_laps, get_race_control
from windows import process_driver, sc_intervals, DIAG
from features import build_feature_matrix, get_feature_columns
from config import PROC, FEATURES_FILE, TRACK_MAP, TARGET_GPS


def race_length(session_key, driver_numbers):
    # tyle okrążeń, ile zrobił kierowca z najdłuższym dystansem
    n = 0
    for dn in driver_numbers:
        laps = get_laps(session_key, dn)
        if not laps.is_empty():
            n = max(n, laps["lap_number"].max())
    return n


REASONS = ["out/in-lap", "pit +-buf", "SC/VSC", "żółta flaga", "deszcz", "telemetria < min", "bez stintu/czasu", "zostało"]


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


def run_pipeline(year=2025):
    sessions = (
        get_race_sessions(year)
        .filter(pl.col("location").is_in(list(TRACK_MAP)))
        .with_columns(
            pl.col("location").replace(TRACK_MAP).alias("gp_name"),
            pl.col("date_start").str.slice(0, 10).alias("race_date"),  # klucz do chronological_split
        )
    )
    print(sessions.select("session_key", "location", "gp_name", "race_date"))

    missing = TARGET_GPS - set(sessions["gp_name"])
    if missing:
        print(f"brakuje GP: {missing}")

    all_laps = []
    for s in sessions.iter_rows(named=True):
        sk = s["session_key"]
        print(f"\n{s['gp_name']} (session_key={sk})")

        rc = get_race_control(sk)
        drivers = get_drivers(sk)
        n_laps = race_length(sk, drivers["driver_number"])
        if n_laps == 0:
            print("  brak okrążeń, pomijam")
            continue
        print(f"  okrążeń: {n_laps}")
        if not rc.is_empty() and "category" in rc.columns:
            sc = rc.filter(pl.col("category").str.contains("(?i)safety"))
            print(f"  SC/VSC: komunikaty {[(r['lap_number'], r.get('message')) for r in sc.iter_rows(named=True)][:10]}, "
                  f"przedziały okrążeń {sc_intervals(rc)}")

        for d in drivers.iter_rows(named=True):
            dn, name = d["driver_number"], d["name_acronym"]
            try:
                w = process_driver(sk, dn, rc, n_laps)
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

    print_diagnostics(sessions)

    if not all_laps:
        print("brak danych")
        return None

    raw = pl.concat(all_laps, how="diagonal")
    print(f"\nOkrążenia surowe: {raw.height}")

    cov = raw.group_by("gp_name", maintain_order=True).agg(
        (100 * pl.col("track_temp").is_null().mean()).round(1).alias("brak_temp_toru_%"),
        (100 * pl.col("gap_ahead").is_null().mean()).round(1).alias("brak_odstepu_%"))
    print("\nBRAKI cech otoczenia (% okrążeń po filtrach):")
    with pl.Config(tbl_rows=30, tbl_width_chars=200):
        print(cov)

    features = build_feature_matrix(raw)
    print(f"Po inżynierii cech: {features.height} okrążeń, {len(get_feature_columns(features))} cech")
    print(features.group_by("compound").agg(
        pl.len().alias("okrążeń"), pl.col("event").mean().alias("odsetek_okr_ze_stintów_z_cliffem")).sort("compound"))

    features.write_parquet(FEATURES_FILE)
    print(f"Zapisano: {FEATURES_FILE}")
    return features


if __name__ == "__main__":
    run_pipeline(2025)