import json
import sqlite3
import time
from contextlib import closing

import pytest
from aiohttp.test_utils import TestClient, TestServer

from keystone.history import HistoryStore
from keystone.repeat_visitors import DAY_MS, frequent_plates, repeat_plates, tally_plates
from keystone.web_ui import create_status_app

NOW = int(time.time() * 1000)


def _plate_event(plate: str, camera: str = "Driveway", **extra):
    return {
        "kind": "lpr",
        "cameraName": camera,
        "identities": [{"name": plate, "source": "lpr", "kind": "vehicle", "plate": plate}],
        "description": f"read plate {plate}",
        **extra,
    }


def test_tally_counts_distinct_days_and_skips_known():
    rows = [
        (NOW - 3 * DAY_MS, "Driveway", _plate_event("abc123")),
        (NOW - 3 * DAY_MS + 60_000, "Street", _plate_event("ABC123", camera="Street")),
        (NOW - 1 * DAY_MS, "Driveway", _plate_event("ABC123")),
        (NOW - 2 * DAY_MS, "Driveway", _plate_event("MINE1")),
        (NOW - 1 * DAY_MS, "Driveway", _plate_event("MINE1")),
        (NOW - 1 * DAY_MS, "Driveway", _plate_event("ONCE9")),
        (NOW, "Driveway", {"identities": [{"name": "Alice", "source": "face"}]}),
    ]
    visits = tally_plates(rows, {"mine1": "Our car"})
    abc = visits["ABC123"]
    assert (abc.sightings, len(abc.days), sorted(abc.cameras)) == (3, 2, ["Driveway", "Street"])
    assert visits["MINE1"].label == "Our car"
    assert [v.plate for v in repeat_plates(visits)] == ["ABC123"]
    assert [v.plate for v in repeat_plates(visits, include_known=True)] == ["ABC123", "MINE1"]
    assert [v.plate for v in repeat_plates(visits, min_days=1)] == ["ABC123", "ONCE9"]


def test_one_event_with_the_same_plate_twice_counts_once():
    event = _plate_event("XYZ9")
    event["identities"].append(dict(event["identities"][0]))
    assert tally_plates([(NOW, "Driveway", event)], {})["XYZ9"].sightings == 1


@pytest.fixture
def history(tmp_path):
    store = HistoryStore(tmp_path / "activity.sqlite3")
    for offset_days, plate in ((5, "ABC123"), (2, "ABC123"), (1, "MINE1"), (3, "MINE1"), (40, "OLD1"), (39, "OLD1")):
        store.record({**_plate_event(plate), "timestamp": NOW - offset_days * DAY_MS, "cameraId": "cam1"})
    yield store
    store.close()


def test_frequent_plates_reads_the_history_window(history):
    with history.read_connection() as conn:
        plates = frequent_plates(conn, {"MINE1": "Our car"}, days=7, now_ms=NOW)
    assert [p["plate"] for p in plates] == ["ABC123"]
    assert plates[0]["days"] == 2 and plates[0]["known"] is False


async def test_frequent_plates_api(history):
    app = create_status_app(lambda: {}, history=history, known_vehicles={"MINE1": "Our car"})
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/api/plates/frequent?days=7&known=1")
        body = await resp.json()
        assert resp.status == 200
        assert [p["plate"] for p in body["plates"]] == ["MINE1", "ABC123"]  # tie on days: newest first
        assert (await client.get("/api/plates/frequent?days=90")).status == 400


def test_plates_cli(history, tmp_path, capsys):
    pytest.importorskip("fcntl")  # keystone.cli is POSIX-only
    from keystone.cli import main as cli_main

    config = tmp_path / "config.yaml"
    config.write_text(
        f"state_dir: {tmp_path.as_posix()}\ncontroller:\n  host: 192.0.2.10\nvehicles:\n  MINE1: Our car\n",
        encoding="utf-8",
    )
    with closing(sqlite3.connect(tmp_path / "activity.sqlite3")) as conn:
        assert conn.execute("SELECT count(*) FROM activity").fetchone()[0] == 6
    assert cli_main(["plates", "-c", str(config), "--json"]) == 0
    assert [p["plate"] for p in json.loads(capsys.readouterr().out)] == ["ABC123"]
    assert cli_main(["plates", "-c", str(config), "--all"]) == 0
    out = capsys.readouterr().out
    assert "ABC123" in out and "MINE1 (Our car)" in out
