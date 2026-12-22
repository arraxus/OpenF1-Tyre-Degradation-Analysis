# testy dodatkowych sprawdzeń: bootstrap po wyścigach, mieszanki i długość toru
import sys
from pathlib import Path
import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import models as M
import sensitivity as S


def test_boot_by_race_resamples_whole_races(monkeypatch):
    monkeypatch.setattr(M, "N_BOOT", 40)
    n = [3, 5, 7]
    df = pl.DataFrame({"race_date": np.repeat(["a", "b", "c"], n), "session_key": 1, "driver_number": range(15), "stint_number": 1})
    y, seen = np.repeat([0.0, 1.0, 2.0], n), []
    M.boot(df, y, {"m": y}, {"rec": lambda yt, p: seen.append(np.bincount(yt.astype(int), minlength=3)) or 0.0}, by=["race_date"])
    assert all((s % n == 0).all() and (s // n).sum() == 3 for s in seen)


def test_track_info_uses_absolute_compound():
    df = pl.DataFrame({"gp_name": ["Shanghai", "Austin", "Austin", "Monaco"], "compound": ["HARD", "HARD", "MEDIUM", "SOFT"]})
    out = S.add_track_info(df)
    assert out["compound_abs"].to_list() == [2, 1, 3, 6] and out["track_km"][3] == 3.337


def test_track_tables_complete_and_ordered():
    assert set(S.PIRELLI) == set(S.TRACK_KM) == set(S.DIST_KM)
    for g, c in S.PIRELLI.items():
        assert 1 <= c[0] < c[1] < c[2] <= 6, g
        # dystans = okrążenia x długość (start przesunięty względem mety o mniej niż 0,5 km)
        laps = S.DIST_KM[g] / S.TRACK_KM[g]
        assert abs(laps - round(laps)) * S.TRACK_KM[g] < 0.5, g


def test_track_info_rejects_unknown_gp():
    with pytest.raises(AssertionError):
        S.add_track_info(pl.DataFrame({"gp_name": ["X"], "compound": ["HARD"]}))
