"""Eigene Videos: die Liste der Videos des Besitzers, die täglich geladen und nachgeladen werden.

Die Liste liegt in der Ablage (`eigene.json`), nicht im Repo. Je Video: seit wann es in der Liste steht, wann zuletzt
geladen wurde und ob eine Auswertung mit dem Modell aussteht (neue Kommentare oder noch keine Zusammenfassung). So
kann der Zeitplan erst ohne Modell laden und das Modell nur starten, wenn es etwas auszuwerten gibt.
"""

from __future__ import annotations

from datetime import UTC, datetime

from .store import Store

NAME = "eigene.json"


def load(store: Store) -> list[dict]:
    return store.read_json(NAME, {"videos": []})["videos"]


def _save(store: Store, videos: list[dict]) -> None:
    store.write_json(NAME, {"videos": videos})


def add(store: Store, vid: str, now: datetime | None = None) -> bool:
    """Trägt ein Video ein; Rückgabe: ob es neu ist. Ob eine Auswertung aussteht, entscheidet das erste Laden."""
    videos = load(store)
    if any(v["id"] == vid for v in videos):
        return False
    videos.append({"id": vid, "seit": (now or datetime.now(UTC)).isoformat(timespec="seconds"), "geladen": "",
                   "auswerten": False})
    _save(store, videos)
    return True


def remove(store: Store, vid: str) -> bool:
    """Nimmt ein Video aus der Liste; die abgeholten Daten bleiben in der Ablage."""
    videos = load(store)
    rest = [v for v in videos if v["id"] != vid]
    _save(store, rest)
    return len(rest) < len(videos)


def mark(store: Store, vid: str, **felder) -> None:
    videos = load(store)
    for v in videos:
        if v["id"] == vid:
            v.update(felder)
    _save(store, videos)


def pending(store: Store) -> list[str]:
    """Videos, bei denen eine Auswertung mit dem Modell aussteht."""
    return [v["id"] for v in load(store) if v.get("auswerten")]
