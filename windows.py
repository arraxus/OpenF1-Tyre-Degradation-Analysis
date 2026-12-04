import bisect
import polars as pl
from config import WINDOW_SEC, FUEL_START_KG, FUEL_LOSS_S, SC_BUFFER_LAPS, PIT_BUFFER_LAPS
from data_download import get_car_data, get_laps, get_stints, get_pit, TS_FORMAT


def build_fuel_correction(laps, total_race_laps=None):
    # przy DNF liczba okrążeń kierowcy zaniżałaby długość wyścigu, stąd minimum 50
    n_laps = total_race_laps or max(laps["lap_number"].max(), 50)
    burn = FUEL_START_KG / n_laps
    return laps.with_columns(
        (FUEL_START_KG - pl.col("lap_number") * burn).clip(0, FUEL_START_KG).alias("fuel_mass_kg")
    ).with_columns(
        (pl.col("lap_duration") - pl.col("fuel_mass_kg") * FUEL_LOSS_S).alias("lap_time_corr")
    )


def get_bad_laps(stints, race_control, pit):
    # numery okrążeń do odrzucenia
    bad = set()

    # out-lap i in-lap każdego stintu
    for row in stints.iter_rows(named=True):
        bad.update([row["lap_start"], row["lap_end"]])

    if not pit.is_empty():
        for lap in pit["lap_number"].drop_nulls().to_list():
            bad.update(range(lap - PIT_BUFFER_LAPS, lap + PIT_BUFFER_LAPS + 1))

    if not race_control.is_empty():
        sc = race_control.filter(
            pl.col("flag").is_in(["SAFETY CAR", "VIRTUAL SAFETY CAR", "YELLOW"])
            | pl.col("category").str.contains("(?i)safety")
        )
        for lap in sc["lap_number"].drop_nulls().to_list():
            bad.update(range(lap - SC_BUFFER_LAPS, lap + SC_BUFFER_LAPS + 1))

    bad.discard(None)
    return bad


def assign_lap_to_window(car, laps):
    # numer okrążenia dla każdej próbki telemetrii (wyszukiwanie binarne po starcie okrążenia)
    bounds = laps.select(
        "lap_number",
        pl.col("date_start").str.to_datetime(format=TS_FORMAT, strict=False).alias("t"),
    ).drop_nulls().sort("t")
    starts, nums = bounds["t"].to_list(), bounds["lap_number"].to_list()

    def find_lap(ts):
        i = bisect.bisect_right(starts, ts) - 1
        return nums[i] if i >= 0 else None

    return car.with_columns(
        pl.col("ts").map_elements(find_lap, return_dtype=pl.Int32).alias("lap_number")
    )


def make_windows(car):
    return (
        car.sort("ts")
        .group_by_dynamic("ts", every=f"{WINDOW_SEC}s", closed="left")
        .agg([
            pl.col("speed").mean().alias("speed_mean"),
            pl.col("speed").std().alias("speed_std"),
            pl.col("speed").max().alias("speed_max"),
            pl.col("rpm").mean().alias("rpm_mean"),
            pl.col("rpm").std().alias("rpm_std"),
            pl.col("throttle").mean().alias("throttle_mean"),
            (pl.col("throttle") > 98).mean().alias("wot_pct"),
            pl.col("brake").mean().alias("brake_mean"),
            pl.col("brake").max().alias("brake_max"),
            pl.col("brake").std().alias("brake_std"),
            pl.col("drs").mean().alias("drs_pct"),
            pl.col("n_gear").mean().alias("gear_mean"),
            pl.col("lap_number").mode().first().alias("lap_number"),
            pl.col("stint_number").mode().first().alias("stint_number"),
            pl.col("compound").mode().first().alias("compound"),
            pl.col("tyre_life").max().alias("tyre_life"),
            pl.len().alias("n_samples"),
        ])
        .filter(pl.col("n_samples") >= 3)
    )


def process_driver(session_key, driver_number, race_control, total_race_laps=None):
    car = get_car_data(session_key, driver_number)
    laps = get_laps(session_key, driver_number)
    stints = get_stints(session_key, driver_number)
    pit = get_pit(session_key, driver_number)
    if car.is_empty() or laps.is_empty() or stints.is_empty():
        return pl.DataFrame()

    laps = build_fuel_correction(laps, total_race_laps)
    bad = get_bad_laps(stints, race_control, pit)

    car = assign_lap_to_window(car, laps)
    car = car.filter(~pl.col("lap_number").is_in(list(bad)))
    if car.is_empty():
        return pl.DataFrame()

    # compound, wiek opony i numer stintu z endpointu stints
    last_lap = laps["lap_number"].max()
    rows = [
        (lap, r["stint_number"], r["compound"], lap - r["lap_start"] + 1)
        for r in stints.iter_rows(named=True)
        for lap in range(r["lap_start"], (r["lap_end"] or last_lap) + 1)
    ]
    info = pl.DataFrame(
        rows, orient="row",
        schema={"lap_number": pl.Int32, "stint_number": pl.Int32,
                "compound": pl.Utf8, "tyre_life": pl.Int32},
    ).unique("lap_number", keep="last")
    car = car.join(info, on="lap_number", how="left")

    windows = make_windows(car)
    if windows.is_empty():
        return pl.DataFrame()

    windows = windows.with_columns(
        pl.lit(session_key).alias("session_key"),
        pl.lit(driver_number).alias("driver_number"),
    )
    return windows.join(laps.select("lap_number", "lap_time_corr", "fuel_mass_kg"),
                        on="lap_number", how="left")