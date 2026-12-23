"""Repeat visitors: plates that keep coming back, from Keystone's activity history.

Every plate read (AI Key captions and AI Port LPR) is stored as an ``identities`` entry with a
``plate`` field. Counting the distinct days each plate appears on, and leaving out the
household's known ``vehicles:``, surfaces cars worth a look: a delivery route, a neighbour's
visitor, or someone casing the street.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

DAY_MS = 86_400_000


@dataclass
class PlateVisits:
    plate: str
    label: str | None = None  # Friendly name from `vehicles:` when the plate is known
    sightings: int = 0
    days: set[str] = field(default_factory=set)
    cameras: set[str] = field(default_factory=set)
    first_ms: int = 0
    last_ms: int = 0

    @property
    def known(self) -> bool:
        return self.label is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plate": self.plate,
            "known": self.known,
            "label": self.label,
            "sightings": self.sightings,
            "days": len(self.days),
            "cameras": sorted(self.cameras),
            "firstSeenMs": self.first_ms,
            "lastSeenMs": self.last_ms,
        }


def _local_day(timestamp_ms: int) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(timestamp_ms / 1000))


def tally_plates(
    rows: Iterable[tuple[int, str, Mapping[str, Any]]],
    known: Mapping[str, str],
) -> dict[str, PlateVisits]:
    """Group (timestamp_ms, camera, payload) activity rows by plate."""
    known_upper = {plate.upper(): label for plate, label in known.items()}
    visits: dict[str, PlateVisits] = {}
    for timestamp_ms, camera, payload in rows:
        seen_in_row: set[str] = set()
        for identity in payload.get("identities") or []:
            plate = str((identity or {}).get("plate") or "").strip().upper()
            if not plate or plate in seen_in_row:
                continue
            seen_in_row.add(plate)
            entry = visits.get(plate)
            if entry is None:
                entry = visits[plate] = PlateVisits(plate, known_upper.get(plate), first_ms=timestamp_ms)
            entry.sightings += 1
            entry.days.add(_local_day(timestamp_ms))
            if camera:
                entry.cameras.add(camera)
            entry.first_ms = min(entry.first_ms, timestamp_ms)
            entry.last_ms = max(entry.last_ms, timestamp_ms)
    return visits


def repeat_plates(
    visits: Mapping[str, PlateVisits], *, min_days: int = 2, include_known: bool = False
) -> list[PlateVisits]:
    """Plates seen on at least ``min_days`` distinct days, most frequent first."""
    chosen = [
        v for v in visits.values() if len(v.days) >= min_days and (include_known or not v.known)
    ]
    return sorted(chosen, key=lambda v: (-len(v.days), -v.sightings, -v.last_ms, v.plate))


def plate_rows(conn: sqlite3.Connection, since_ms: int) -> list[tuple[int, str, dict[str, Any]]]:
    """Activity rows since ``since_ms`` that carry a plate identity."""
    rows: list[tuple[int, str, dict[str, Any]]] = []
    for timestamp, camera_id, payload in conn.execute(
        "SELECT timestamp, camera_id, payload FROM activity WHERE timestamp >= ? AND payload LIKE '%\"plate\"%'",
        (since_ms,),
    ):
        try:
            data = json.loads(payload)
        except ValueError:
            continue
        if isinstance(data, dict):
            rows.append((int(timestamp), str(data.get("cameraName") or camera_id or ""), data))
    return rows


def frequent_plates(
    conn: sqlite3.Connection,
    known: Mapping[str, str],
    *,
    days: int = 7,
    min_days: int = 2,
    include_known: bool = False,
    now_ms: int | None = None,
) -> list[dict[str, Any]]:
    now = int(time.time() * 1000) if now_ms is None else now_ms
    visits = tally_plates(plate_rows(conn, now - days * DAY_MS), known)
    return [v.to_dict() for v in repeat_plates(visits, min_days=min_days, include_known=include_known)]
