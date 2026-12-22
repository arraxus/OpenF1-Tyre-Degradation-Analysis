import json
import time
import polars as pl
import requests
from config import BASE, RAW, API_RATE_LIMIT_PER_SECOND, API_RATE_LIMIT_PER_MINUTE
from rate_limiter import RateLimiter

_limiter = RateLimiter(API_RATE_LIMIT_PER_SECOND, API_RATE_LIMIT_PER_MINUTE)
TS_FORMAT = "%Y-%m-%dT%H:%M:%S%.f+00:00"


MAX_TRIES = 5


class ApiError(RuntimeError):
    """OpenF1 nie odpowiedziało poprawnie: to awaria, a nie brak danych."""


def retry_after(r):
    # Retry-After bywa datą albo go nie ma; wtedy pełna minuta (limit API jest liczony na minutę)
    try:
        return int(r.headers.get("Retry-After", 60))
    except ValueError:
        return 60


def save_cache(cache, data):
    # zapis przez plik tymczasowy: przerwany przebieg nie zostawia uciętego JSON-a
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(cache)


def get(endpoint, params):
    # zapytanie z cache w data/raw; 404 = API nie ma rekordów (np. kierowca bez pit-stopu) -> [];
    # 429, 5xx, timeout, DNS, ucięty JSON -> ponowienie, po MAX_TRIES próbach ApiError; inne 4xx -> ApiError od razu
    key = "_".join([endpoint] + [f"{k}-{v}" for k, v in sorted(params.items())])
    cache = RAW / f"{key}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    for attempt in range(1, MAX_TRIES + 1):
        _limiter.wait()
        wait = 2 ** attempt
        try:
            r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=30)
            if r.status_code == 404:
                save_cache(cache, [])
                return []
            if r.status_code == 200:
                data = r.json()
                save_cache(cache, data)
                return data
            err = f"HTTP {r.status_code}"
            if r.status_code == 429:
                wait = retry_after(r)
            elif r.status_code < 500:
                raise ApiError(f"{endpoint} {params}: {err}")
        except (requests.RequestException, ValueError) as e:
            err = f"{type(e).__name__}: {e}"
        print(f"próba {attempt}/{MAX_TRIES} nieudana, {endpoint} {params}: {err}")
        if attempt < MAX_TRIES:
            time.sleep(wait)
    raise ApiError(f"{endpoint} {params}: {MAX_TRIES} nieudanych prób, ostatni błąd {err}")


def with_ts(df, col="date"):
    return df.with_columns(pl.col(col).str.to_datetime(format=TS_FORMAT, strict=False).alias("ts"))


def get_race_sessions(year):
    data = get("sessions", {"year": year, "session_name": "Race"})
    return pl.DataFrame(data).select(["session_key", "location", "date_start", "is_cancelled"]).sort("date_start")


def get_drivers(sk):
    data = get("drivers", {"session_key": sk})
    if not data:
        return pl.DataFrame(schema={"driver_number": pl.Int64, "name_acronym": pl.Utf8})
    return pl.DataFrame(data).select(["driver_number", "name_acronym"])


def get_car_data(sk, dn):
    data = get("car_data", {"session_key": sk, "driver_number": dn})
    return with_ts(pl.DataFrame(data)).sort("ts") if data else pl.DataFrame()


def by_driver(endpoint, sort):
    def f(sk, dn):
        data = get(endpoint, {"session_key": sk, "driver_number": dn})
        return pl.DataFrame(data).sort(sort) if data else pl.DataFrame()
    return f


get_laps = by_driver("laps", "lap_number")
get_stints = by_driver("stints", "stint_number")
get_pit = by_driver("pit", "lap_number")


def get_weather(sk):
    data = get("weather", {"session_key": sk})
    return with_ts(pl.DataFrame(data, infer_schema_length=None)) if data else pl.DataFrame()


def get_intervals(sk, dn):
    # odstęp do poprzedzającego [s]; tekst ("+1 LAP") i braki -> null
    data = get("intervals", {"session_key": sk, "driver_number": dn})
    if not data:
        return pl.DataFrame()

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    df = pl.DataFrame({"date": [r.get("date") for r in data], "interval": [num(r.get("interval")) for r in data]},
                      schema={"date": pl.Utf8, "interval": pl.Float64})
    return with_ts(df).drop_nulls("ts").sort("ts")


def get_race_control(sk):
    # komunikaty mają różne pola: ujednolicenie kluczy, lap_number jako int
    data = get("race_control", {"session_key": sk})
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
    return with_ts(df) if "date" in df.columns else df
