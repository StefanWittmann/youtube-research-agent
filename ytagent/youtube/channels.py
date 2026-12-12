"""Uploads beobachteter Kanäle: playlistItems.list (1 Einheit je Kanal, die neuesten 50 Videos).

Die Upload-Liste eines Kanals hat die ID des Kanals mit „UU“ statt „UC“ vorn; channels.list ist dafür nicht nötig.
Ablage unter data/beobachtung/uploads/<Tag>_<Kanal>.json; am selben Tag (Pazifik-Zeit) wird nichts zweimal geholt.
"""

from __future__ import annotations

import json
from pathlib import Path

import requests

from .limits import LimitGuard
from .meta import api_get

FOLDER = "beobachtung"
LIST_FILE = "kanaele.json"


def folder(guard: LimitGuard) -> Path:
    d = guard.store.root / FOLDER
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_channels(guard: LimitGuard) -> list[dict]:
    """Die beobachteten Kanäle aus data/beobachtung/kanaele.json: {"kanaele": [{"id", "name", "sprache"}]}."""
    f = folder(guard) / LIST_FILE
    if not f.exists():
        raise FileNotFoundError(f"Keine Kanalliste: {f} fehlt.")
    channels = json.loads(f.read_text(encoding="utf-8")).get("kanaele", [])
    bad = [c.get("id") for c in channels if not str(c.get("id", "")).startswith("UC")]
    if bad:
        raise ValueError(f"Kanal-IDs müssen mit UC beginnen: {bad}")
    return channels


def uploads_file(guard: LimitGuard, channel_id: str) -> Path:
    d = folder(guard) / "uploads"
    d.mkdir(exist_ok=True)
    return d / f"{guard.status()['day']}_{channel_id}.json"


def cost(guard: LimitGuard, channels: list[dict]) -> int:
    """Höchstens so viele Einheiten: je Kanal ohne heutige Ablage 1 für die Uploads und 1 für deren Metadaten."""
    return sum(2 for c in channels if not uploads_file(guard, c["id"]).exists())


def uploads(guard: LimitGuard, channel_id: str, session: requests.Session) -> list[str]:
    """IDs der neuesten bis zu 50 Uploads; aus der Ablage, wenn heute schon geholt."""
    f = uploads_file(guard, channel_id)
    if f.exists():
        data = json.loads(f.read_text(encoding="utf-8"))
    else:
        data = api_get("playlistItems", {"part": "contentDetails", "playlistId": "UU" + channel_id[2:],
                                         "maxResults": 50}, guard, session)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(f)
    return [i["contentDetails"]["videoId"] for i in data.get("items", []) if i.get("contentDetails", {}).get("videoId")]
