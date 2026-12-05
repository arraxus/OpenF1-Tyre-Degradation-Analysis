import polars as pl
from data_download import get_race_sessions, get_drivers, get_laps, get_race_control, get_quali_fastest_laps
from windows import process_driver
from features import build_feature_matrix, get_feature_columns
from config import PROC, TRACK_MAP, TARGET_GPS


def race_length(session_key, driver_numbers):
    # tyle okrążeń, ile zrobił kierowca z najdłuższym dystansem
    n = 0
    for dn in driver_numbers:
        laps = get_laps(session_key, dn)
        if not laps.is_empty():
            n = max(n, laps["lap_number"].max())
    return n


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

    all_windows = []
    for s in sessions.iter_rows(named=True):
        sk = s["session_key"]
        print(f"\n{s['gp_name']} (session_key={sk})")

        quali = get_quali_fastest_laps(s["location"], year)
        rc = get_race_control(sk)

        drivers = get_drivers(sk)
        n_laps = race_length(sk, drivers["driver_number"])
        if n_laps == 0:
            print("  brak okrążeń, pomijam")
            continue
        print(f"  okrążeń: {n_laps}")

        for d in drivers.iter_rows(named=True):
            dn, name = d["driver_number"], d["name_acronym"]
            try:
                w = process_driver(sk, dn, rc, n_laps)
                if w.is_empty():
                    print(f"  {name}: brak danych")
                    continue
                w = w.with_columns(
                    pl.lit(s["location"]).alias("location"),
                    pl.lit(s["gp_name"]).alias("gp_name"),
                    pl.lit(name).alias("driver"),
                    pl.lit(s["race_date"]).alias("race_date"),
                ).join(quali, on="driver_number", how="left")
                all_windows.append(w)
                print(f"  {name}: {w.height} okien")
            except Exception as e:
                print(f"  {name}: błąd {e}")

    if not all_windows:
        print("brak danych")
        return None

    raw = pl.concat(all_windows, how="diagonal")
    print(f"\nOkna surowe: {raw.height}")

    features = build_feature_matrix(raw)
    print(f"Po inżynierii cech: {features.height} okien, {len(get_feature_columns(features))} cech")
    print(features.group_by("target").len().sort("target"))

    out = PROC / "features_all.parquet"
    features.write_parquet(out)
    print(f"Zapisano: {out}")
    return features


if __name__ == "__main__":
    run_pipeline(2025)