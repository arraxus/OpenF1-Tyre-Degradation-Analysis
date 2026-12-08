import requests
import polars as pl
import json
import time
from config import BASE, RAW, API_RATE_LIMIT_PER_SECOND, API_RATE_LIMIT_PER_MINUTE
from rate_limiter import RateLimiter

_limiter = RateLimiter(API_RATE_LIMIT_PER_SECOND, API_RATE_LIMIT_PER_MINUTE)

TS_FORMAT = "%Y-%m-%dT%H:%M:%S%.f+00:00"


def get(endpoint, params, force=False):
    # pobiera dane z API i cache'uje je w data/raw (przy błędzie zwraca [] i niczego nie zapisuje)
    key = "_".join([endpoint] + [f"{k}-{v}" for k, v in sorted(params.items())])
    cache = RAW / f"{key}.json"
    if cache.exists() and not force:
        return json.loads(cache.read_text())

    for _ in range(5):
        _limiter.wait()
        try:
            r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=30)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 60))
                print(f"429, czekam {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            print(f"błąd {endpoint} {params}: {e}")
            return []
        cache.write_text(json.dumps(data))
        return data
    return []


def get_race_sessions(year=2025):
    data = get("sessions", {"year": year, "session_name": "Race"})
    return pl.DataFrame(data).select([
        "session_key", "location", "country_name",
        "date_start", "date_end", "circuit_short_name", "is_cancelled"
    ]).sort("date_start")


def get_quali_session_key(location, year=2025):
    data = get("sessions", {"year": year, "session_name": "Qualifying",
                            "location": location})
    if not data:
        return None
    # przy weekendzie ze sprintem bierzemy ostatnie kwalifikacje
    return int(pl.DataFrame(data).sort("date_start")["session_key"][-1])


def get_quali_fastest_laps(location, year=2025):
    # najlepszy czas z kwalifikacji dla każdego kierowcy
    empty = pl.DataFrame(schema={"driver_number": pl.Int64,
                                 "quali_best_lap_s": pl.Float64})
    sk = get_quali_session_key(location, year)
    if sk is None:
        print(f"brak kwalifikacji dla {location}")
        return empty

    data = get("laps", {"session_key": sk})
    if not data:
        return empty

    return (
        pl.DataFrame(data)
        .filter(pl.col("lap_duration").is_not_null() & (pl.col("lap_duration") > 0))
        .group_by("driver_number")
        .agg(pl.col("lap_duration").min().alias("quali_best_lap_s"))
        .with_columns(pl.col("driver_number").cast(pl.Int64))
    )


def get_drivers(session_key):
    data = get("drivers", {"session_key": session_key})
    if not data:
        return pl.DataFrame(schema={"driver_number": pl.Int64, "name_acronym": pl.Utf8, "team_name": pl.Utf8})
    return pl.DataFrame(data).select(["driver_number", "name_acronym", "team_name"])


def get_car_data(session_key, driver_number):
    data = get("car_data", {"session_key": session_key, "driver_number": driver_number})
    if not data:
        return pl.DataFrame()
    return (
        pl.DataFrame(data)
        .with_columns(pl.col("date").str.to_datetime(format=TS_FORMAT, strict=False).alias("ts"))
        .sort("ts")
    )


def get_laps(session_key, driver_number):
    data = get("laps", {"session_key": session_key, "driver_number": driver_number})
    return pl.DataFrame(data).sort("lap_number") if data else pl.DataFrame()


def get_stints(session_key, driver_number):
    data = get("stints", {"session_key": session_key, "driver_number": driver_number})
    return pl.DataFrame(data).sort("stint_number") if data else pl.DataFrame()


def get_pit(session_key, driver_number):
    data = get("pit", {"session_key": session_key, "driver_number": driver_number})
    return pl.DataFrame(data).sort("lap_number") if data else pl.DataFrame()


def get_weather(session_key):
    data = get("weather", {"session_key": session_key})
    if not data:
        return pl.DataFrame()
    df = pl.DataFrame(data, infer_schema_length=None)
    return df.with_columns(pl.col("date").str.to_datetime(format=TS_FORMAT, strict=False).alias("ts"))


def get_intervals(session_key, driver_number):
    # odstęp do poprzedzającego [s]; pole bywa tekstem ("+1 LAP") lub puste -> null
    data = get("intervals", {"session_key": session_key, "driver_number": driver_number})
    if not data:
        return pl.DataFrame()

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    df = pl.DataFrame({"date": [r.get("date") for r in data], "interval": [num(r.get("interval")) for r in data]},
                      schema={"date": pl.Utf8, "interval": pl.Float64})
    return df.with_columns(pl.col("date").str.to_datetime(format=TS_FORMAT, strict=False).alias("ts")).drop_nulls("ts").sort("ts")


def get_race_control(session_key):
    # SC, VSC i żółte flagi; rekordy mają różne pola, więc ujednolicamy klucze
    data = get("race_control", {"session_key": session_key})
    if not data:
        return pl.DataFrame()

    keys = {k for rec in data for k in rec}
    rows = []
    for rec in data:
        row = {k: rec.get(k) for k in keys}
        try:
            row["lap_number"] = int(row["lap_number"])
        except (TypeError, ValueError, KeyError):
            row["lap_number"] = None
        rows.append(row)

    df = pl.DataFrame(rows, infer_schema_length=None)
    if "date" in df.columns:
        df = df.with_columns(pl.col("date").str.to_datetime(format=TS_FORMAT, strict=False).alias("ts"))
    return df
