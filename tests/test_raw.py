# sprawdzenie cache'u data/raw: czy pliki z API mają pola, których używa pipeline; bez pobranych danych test jest pomijany
import json
import sys
from datetime import datetime
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import RAW

RAW_DIR = RAW if RAW.is_absolute() else ROOT / RAW
FILES = sorted(RAW_DIR.glob("*.json"))

# pola czytane w data_download.py, windows.py i pipeline_full.py
REQUIRED = {
    "sessions": {"session_key", "location", "date_start", "is_cancelled"},
    "drivers": {"driver_number", "name_acronym"},
    "car_data": {"date", "speed", "rpm", "throttle", "brake", "n_gear", "drs"},
    "laps": {"lap_number", "date_start", "lap_duration"},
    "stints": {"stint_number", "compound", "lap_start", "lap_end", "tyre_age_at_start"},
    "pit": {"lap_number"},
    "weather": {"date", "track_temperature", "rainfall"},
    "intervals": {"date", "interval"},
    "race_control": {"date", "lap_number", "category", "message"},
}
DATED = {"car_data", "weather", "intervals", "race_control"}
NUMERIC = {"driver_number", "lap_number", "stint_number"}


def endpoint(path):
    # nazwa cache'u: <endpoint>_<param>-<wartość>_...; najdłuższy pasujący prefiks, bo car_data i race_control mają "_"
    return max((e for e in REQUIRED if path.stem.startswith(e + "_")), key=len, default=None)


def test_raw_not_empty():
    if not FILES:
        pytest.skip(f"brak plików w {RAW_DIR}, najpierw data_download / run_all")
    assert all(endpoint(p) for p in FILES), [p.name for p in FILES if not endpoint(p)][:10]


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_raw_file(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list), "API zwraca listę rekordów"
    if not data:  # np. pit kierowcy bez postoju
        return
    ep = endpoint(path)
    sample = data[:10]
    keys = set().union(*(r.keys() for r in sample))
    # race_control ma różne pola zależnie od typu komunikatu, wystarczy jedno z wymaganych
    if ep == "race_control":
        assert keys & REQUIRED[ep], sorted(keys)
    else:
        assert REQUIRED[ep] <= keys, f"brak {sorted(REQUIRED[ep] - keys)}"
    for r in sample:
        for k in NUMERIC & r.keys():
            assert r[k] is None or isinstance(r[k], (int, float)), f"{k}={r[k]!r}"
        if ep in DATED and r.get("date"):
            datetime.fromisoformat(r["date"])
