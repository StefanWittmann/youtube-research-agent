"""Uploads beobachteter Kanäle: playlistItems.list (1 Einheit je Kanal, die neuesten 50 Videos).

Die Upload-Liste eines Kanals hat die ID des Kanals mit „UU“ statt „UC“ vorn; channels.list ist dafür nicht nötig.
Ablage unter data/beobachtung/uploads/<Tag>_<Kanal>.json; am selben Tag (Pazifik-Zeit) wird nichts zweimal geholt.
"""

from __future__ import annotations

import json
import re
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


def handle_of(text: str) -> str:
    """„@name“, „name“ oder eine Kanal-Adresse wie https://www.youtube.com/@name/videos -> „@name“."""
    m = re.search(r"@([\w.\-]+)", text.strip())
    name = m.group(1) if m else text.strip().strip("/")
    if not re.fullmatch(r"[\w.\-]{3,30}", name):
        raise ValueError(f"Kein gültiger Handle: {text!r}")
    return "@" + name


def add_channel(guard: LimitGuard, text: str, language: str, session: requests.Session) -> tuple[dict, bool]:
    """Trägt einen Kanal über seinen Handle in die Kanalliste ein: channels.list mit forHandle, 1 Einheit.

    Gibt den Eintrag zurück und ob er neu ist. Steht der Handle schon in der Liste, wird nichts abgerufen."""
    handle = handle_of(text)
    f = folder(guard) / LIST_FILE
    data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"kanaele": []}
    entries = data.setdefault("kanaele", [])
    for c in entries:
        if str(c.get("handle", "")).lower() == handle.lower():
            return c, False
    items = api_get("channels", {"part": "snippet", "forHandle": handle}, guard, session).get("items", [])
    if not items:
        raise ValueError(f"YouTube kennt keinen Kanal mit dem Handle {handle}.")
    cid = items[0]["id"]
    for c in entries:
        if c.get("id") == cid:
            c.setdefault("handle", handle)
            entry, new = c, False
            break
    else:
        entry, new = {"id": cid, "name": items[0].get("snippet", {}).get("title", handle), "sprache": language,
                      "handle": handle}, True
        entries.append(entry)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(f)
    return entry, new
