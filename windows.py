import bisect
import polars as pl
from config import (FUEL_START_KG, FUEL_LOSS_S, SC_BUFFER_LAPS, PIT_BUFFER_LAPS,
                    MIN_LAP_SAMPLES, CORNER_SPEED_KMH)
from data_download import get_car_data, get_laps, get_stints, get_pit, TS_FORMAT


def build_fuel_correction(laps, total_race_laps):
    # długość całego wyścigu, nie kierowcy (przy DNF byłaby za krótka)
    burn = FUEL_START_KG / total_race_laps
    return laps.with_columns(
        (FUEL_START_KG - pl.col("lap_number") * burn).clip(0, FUEL_START_KG).alias("fuel_mass_kg")
    ).with_columns(
        (pl.col("lap_duration") - pl.col("fuel_mass_kg") * FUEL_LOSS_S).alias("lap_time_corr")
    )


def get_bad_laps(stints, race_control, pit):
    # numery okrążeń do odrzucenia, pogrupowane wg powodu (kolejność = priorytet przy liczeniu w diagnostyce)
    why = {"out/in-lap": set(), "pit +-buf": set(), "SC/VSC +-buf": set(), "żółta flaga +-buf": set()}
    for row in stints.iter_rows(named=True):
        why["out/in-lap"].update([row["lap_start"], row["lap_end"]])

    if not pit.is_empty():
        for lap in pit["lap_number"].drop_nulls().to_list():
            why["pit +-buf"].update(range(lap - PIT_BUFFER_LAPS, lap + PIT_BUFFER_LAPS + 1))

    if not race_control.is_empty():
        for key, cond in [("SC/VSC +-buf", pl.col("flag").is_in(["SAFETY CAR", "VIRTUAL SAFETY CAR"])
                           | pl.col("category").str.contains("(?i)safety")),
                          ("żółta flaga +-buf", pl.col("flag") == "YELLOW")]:
            for lap in race_control.filter(cond)["lap_number"].drop_nulls().to_list():
                why[key].update(range(lap - SC_BUFFER_LAPS, lap + SC_BUFFER_LAPS + 1))

    for v in why.values():
        v.discard(None)
    return why


def assign_lap_to_samples(car, laps):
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


def stint_info(stints, last_lap):
    # compound, numer stintu i wiek opony dla każdego okrążenia (wiek z uwzględnieniem używanych kompletów)
    rows = []
    for r in stints.iter_rows(named=True):
        age0 = r.get("tyre_age_at_start") or 0
        for lap in range(r["lap_start"], (r["lap_end"] or last_lap) + 1):
            rows.append((lap, r["stint_number"], r["compound"], lap - r["lap_start"] + 1 + age0))
    return pl.DataFrame(
        rows, orient="row",
        schema={"lap_number": pl.Int32, "stint_number": pl.Int32,
                "compound": pl.Utf8, "tyre_life": pl.Int32},
    ).unique("lap_number", keep="last")


def make_laps(car):
    # jedno okrążenie = jeden wiersz; cechy stylu jazdy liczone z próbek tego okrążenia
    thr, br, gear = pl.col("throttle"), pl.col("brake"), pl.col("n_gear")
    corner = pl.col("speed") < CORNER_SPEED_KMH
    return (
        car.sort("ts")
        .group_by("lap_number", maintain_order=True)
        .agg([
            pl.len().alias("n_samples"),
            pl.col("speed").mean().alias("speed_mean"),
            pl.col("speed").std().alias("speed_std"),
            pl.col("speed").max().alias("speed_max"),
            pl.col("speed").quantile(0.1).alias("speed_p10"),
            corner.mean().alias("corner_frac"),
            pl.col("speed").filter(corner).mean().alias("corner_speed"),
            pl.col("rpm").mean().alias("rpm_mean"),
            pl.col("rpm").std().alias("rpm_std"),
            thr.mean().alias("throttle_mean"),
            thr.std().alias("throttle_std"),
            (thr > 98).mean().alias("wot_pct"),
            ((thr > 5) & (thr <= 98)).mean().alias("part_throttle_pct"),
            (br > 0).mean().alias("brake_pct"),
            ((br > 0) & (br.shift(1) <= 0)).sum().alias("brake_zones"),
            (pl.col("drs") >= 10).mean().alias("drs_pct"),
            (gear != gear.shift(1)).sum().alias("gear_changes"),
        ])
        .filter(pl.col("n_samples") >= MIN_LAP_SAMPLES)
    )


DIAG = []  # jeden wiersz na kierowcę i wyścig: ile okrążeń odpadło i dlaczego


def process_driver(session_key, driver_number, race_control, total_race_laps):
    d = dict(session_key=session_key, driver_number=driver_number, laps_api=0, status="ok")
    DIAG.append(d)
    car = get_car_data(session_key, driver_number)
    laps = get_laps(session_key, driver_number)
    stints = get_stints(session_key, driver_number)
    pit = get_pit(session_key, driver_number)
    for name, x in [("car_data", car), ("laps", laps), ("stints", stints)]:
        if x.is_empty():
            d["status"] = f"brak {name}"
            return pl.DataFrame()

    laps = build_fuel_correction(laps, total_race_laps).with_columns(pl.col("lap_number").cast(pl.Int32))
    why = get_bad_laps(stints, race_control, pit)
    left = set(laps["lap_number"].to_list())
    d["laps_api"] = len(left)
    for k, v in why.items():
        d[k] = len(left & v)
        left -= v
    bad = set().union(*why.values())

    car = assign_lap_to_samples(car, laps)
    car = car.filter(~pl.col("lap_number").is_in(list(bad)))
    if car.is_empty():
        d["status"] = "po filtrach brak telemetrii"
        return pl.DataFrame()

    tel = make_laps(car)
    d["telemetria < min"] = len(left - set(tel["lap_number"].to_list()))
    out = (
        tel
        .join(stint_info(stints, laps["lap_number"].max()), on="lap_number", how="inner")
        .join(laps.select("lap_number", "lap_time_corr", "fuel_mass_kg"), on="lap_number", how="inner")
        .drop_nulls("lap_time_corr")
    )
    d["bez stintu/czasu"] = len(left & set(tel["lap_number"].to_list())) - out.height
    d["zostało"] = out.height
    if out.is_empty():
        d["status"] = "po filtrach brak okrążeń"
        return pl.DataFrame()
    return out.with_columns(
        pl.lit(session_key).alias("session_key"),
        pl.lit(driver_number).alias("driver_number"),
    )
