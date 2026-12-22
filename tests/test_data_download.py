# testy data_download.get na atrapie requests: brak danych (404) a awaria API, ponowienia, cache
import json
import sys
from pathlib import Path
import polars as pl
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_download as dd
import pipeline_full as PF
import windows as W


class Resp:
    def __init__(self, code, data=None, headers=None):
        self.status_code, self._data, self.headers = code, data, headers or {}

    def json(self):
        if self._data is None:
            raise requests.exceptions.JSONDecodeError("ucięta odpowiedź", "", 0)
        return self._data


@pytest.fixture
def api(monkeypatch, tmp_path):
    # kolejne odpowiedzi z listy (ostatnia powtarza się bez końca); wyjątek na liście = błąd sieci
    calls, sleeps = [], []
    monkeypatch.setattr(dd, "RAW", tmp_path)
    monkeypatch.setattr(dd._limiter, "wait", lambda: None)
    monkeypatch.setattr(dd.time, "sleep", sleeps.append)

    def setup(*answers):
        def fake(url, params, timeout):
            calls.append(url)
            a = answers[min(len(calls), len(answers)) - 1]
            if isinstance(a, Exception):
                raise a
            return a
        monkeypatch.setattr(dd.requests, "get", fake)
        return calls, sleeps, tmp_path
    return setup


P = {"session_key": 1, "driver_number": 44}


def test_404_means_no_data_and_is_cached(api):
    calls, sleeps, raw = api(Resp(404))
    assert dd.get("pit", P) == [] and dd.get("pit", P) == []
    assert len(calls) == 1 and sleeps == []      # bez ponawiania, drugi raz z cache


@pytest.mark.parametrize("bad", [requests.ConnectionError("DNS"), requests.Timeout("timeout"), Resp(503), Resp(200, None)])
def test_transient_failure_is_retried(api, bad):
    calls, sleeps, raw = api(bad, bad, Resp(200, [{"lap_number": 5}]))
    assert dd.get("pit", P) == [{"lap_number": 5}]
    assert len(calls) == 3 and sleeps == [2, 4]  # rosnąca przerwa
    assert [json.loads(f.read_text()) for f in raw.iterdir()] == [[{"lap_number": 5}]]


def test_429_waits_retry_after(api):
    calls, sleeps, _ = api(Resp(429, headers={"Retry-After": "7"}), Resp(429, headers={"Retry-After": "Wed, 21 Oct"}), Resp(200, []))
    assert dd.get("pit", P) == [] and sleeps == [7, 60]


@pytest.mark.parametrize("bad", [requests.ConnectionError("DNS"), Resp(500)])
def test_exhausted_retries_raise_and_leave_no_cache(api, bad):
    calls, sleeps, raw = api(bad)
    with pytest.raises(dd.ApiError):
        dd.get("pit", P)
    assert len(calls) == dd.MAX_TRIES and list(raw.iterdir()) == []


def test_other_4xx_fails_at_once(api):
    calls, sleeps, _ = api(Resp(401))
    with pytest.raises(dd.ApiError):
        dd.get("pit", P)
    assert len(calls) == 1 and sleeps == []


def test_pit_failure_is_not_a_driver_without_pit_stop(monkeypatch, tmp_path):
    # awaria endpointu pit u jednego kierowcy: wpis w diagnostyce, przebieg kończy się błędem, stary parquet zostaje
    monkeypatch.setattr(PF, "PROC", tmp_path)
    monkeypatch.setattr(PF, "FEATURES_FILE", tmp_path / "f.parquet")
    monkeypatch.setattr(PF, "get_race_sessions", lambda y: pl.DataFrame(
        {"session_key": [1], "location": ["X"], "date_start": ["2025-03-16T04:00:00"], "is_cancelled": [False]}))
    monkeypatch.setattr(PF, "get_race_control", lambda sk: pl.DataFrame())
    monkeypatch.setattr(PF, "get_drivers", lambda sk: pl.DataFrame({"driver_number": [44], "name_acronym": ["HAM"]}))
    monkeypatch.setattr(PF, "get_laps", lambda sk, dn: pl.DataFrame({"lap_number": [1, 2], "lap_duration": [90.0, 90.0]}))
    x = pl.DataFrame({"a": [1]})
    for f in ("get_car_data", "get_laps", "get_stints"):
        monkeypatch.setattr(W, f, lambda sk, dn: x)

    def broken(sk, dn):
        raise dd.ApiError("pit")
    monkeypatch.setattr(W, "get_pit", broken)
    W.DIAG.clear()
    with pytest.raises(SystemExit, match="AWARIE API"):
        PF.run_pipeline()
    assert W.DIAG[0]["status"] == "awaria API" and not (tmp_path / "f.parquet").exists()
    assert "awaria API" in (tmp_path / "diag_rejections.csv").read_text(encoding="utf-8")
    W.DIAG.clear()
