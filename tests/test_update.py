import base64
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import update as u  # noqa: E402

FIRST = pd.Timestamp(2027, 1, 1)


def test_month_waits_until_every_source_is_past_its_end():
    done = {"no2": pd.Timestamp(2027, 2, 9), "viirs": pd.Timestamp(2027, 2, 1)}
    assert u.late(FIRST, pd.Timestamp(2027, 2, 20), done) == []
    behind = done | {"viirs": pd.Timestamp(2027, 1, 31)}
    assert u.late(FIRST, pd.Timestamp(2027, 2, 20), behind) is None  # wait
    assert u.late(FIRST, pd.Timestamp(2027, 6, 30), behind) == ["viirs"]  # waited long enough: go on, and say so


def test_pack_keeps_missing_apart_from_zero():
    b = np.frombuffer(base64.b64decode(u.pack([np.nan, 0, 250, 500, 900], 500)), "uint8")
    assert b.tolist() == [0, 1, 128, 255, 255]


def test_live_days_leave_out_the_unfinished_day():
    days = u.live_days(pd.Timestamp(2027, 1, 5, 3, 36))
    assert len(days) == u.LIVE_DAYS and days[-1] == pd.Timestamp(2027, 1, 4) and days[0] == pd.Timestamp(2026, 12, 26)


@pytest.mark.skipif(not (u.OUT / "monthly/2025-01.feather").exists(), reason="needs the mapped months")
def test_page_takes_any_later_year(tmp_path, monkeypatch):
    jan = pd.read_feather(u.MONTHLY / "2025-01.feather")
    for name in ("2025-12", "2026-01", "2027-01", "2031-06"):
        jan.to_feather(tmp_path / f"{name}.feather")
    monkeypatch.setattr(u, "MONTHLY", tmp_path)
    monkeypatch.setattr(u, "PAGE", tmp_path / "page.html")
    monkeypatch.setattr(u, "LIVE", tmp_path / "live")
    two = [jan[["lat", "lon"]].assign(date=pd.Timestamp(2026, 12, 31), hcho=np.nan), jan[["lat", "lon"]].assign(date=pd.Timestamp(2027, 1, 1), hcho=170.0)]
    pd.concat(two, ignore_index=True).to_feather(u.LIVE)
    u.build()
    d = json.loads(re.search(r'id="data" type="application/json">(.*?)</script>', (tmp_path / "page.html").read_text("utf-8")).group(1))
    assert [f["id"] for f in d["frames"]][:4] == ["2025-12", "2026-01", "2027-01", "2031-06"]
    live = d["frames"][-1]
    assert live["id"] == "live" and live["span"] == "31 Dec–1 Jan 2027" and "aqi" not in live
    assert set(base64.b64decode(live["hcho"])) == {128}  # a missing day is left out of the mean, not counted as zero
    cell = d["cells"].index(round((28.75 - d["la0"]) * 4) * d["nx"] + round((77.25 - d["lo0"]) * 4))  # Delhi
    got = (base64.b64decode(d["frames"][2]["aqi"])[cell] - 1) / 254 * 500
    assert abs(got - jan[(jan.lat == 28.75) & (jan.lon == 77.25)].aqi.iloc[0]) <= 1


def test_publish_replaces_the_page_and_keeps_one_commit(tmp_path, monkeypatch, capsys):
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True).stdout.decode()
    run("init", "-q", "--bare", "site.git")
    run("init", "-q", "work")
    run("-C", "work", "remote", "add", "origin", str(tmp_path / "site.git"))
    run("-C", "work", "config", "user.name", "Test")
    run("-C", "work", "config", "user.email", "test@example.com")
    monkeypatch.setattr(u, "ROOT", tmp_path / "work")
    monkeypatch.setattr(u, "PAGE", tmp_path / "page.html")
    for text in ("one", "two", "two"):
        u.PAGE.write_text(text)
        assert u.publish() == 0
    assert "already up to date" in capsys.readouterr().out
    assert run("-C", "site.git", "show", "gh-pages:index.html") == "two"
    assert run("-C", "site.git", "rev-list", "--count", "gh-pages").strip() == "1"
    run("-C", "work", "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    assert u.publish() == 1  # reported, not raised
