"""Canonical .platetrack.json save/load."""

from __future__ import annotations

from pathlib import Path

from ..types import TrackData

EXTENSION = ".platetrack.json"


def save_track(track: TrackData, path: str | Path) -> Path:
    path = Path(path)
    if not path.name.endswith(EXTENSION):
        path = path.with_name(path.stem + EXTENSION)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(track.to_json())
    return path


def load_track(path: str | Path) -> TrackData:
    return TrackData.from_json(Path(path).read_text())
