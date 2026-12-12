"""Themensuche bei YouTube: search.list (100 Einheiten je Suche) und videos.list (1 Einheit je 50 Videos).

Alles Geholte liegt unter data/suche/: jede Suche als eigene Datei je Tag (Pazifik-Zeit), Sprache, Zeitraum und
Begriff, die Metadaten in videos.json mit dem Tag des Abrufs. Am selben Tag wird nichts zweimal geholt.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import requests

from ..schemas import SearchTerm
from .limits import LimitGuard
from .meta import api_get

SEARCH_UNITS = 100  # search.list
DETAIL_BATCH = 50  # Videos je videos.list
FOLDER = "suche"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:60] or "leer"


def folder(guard: LimitGuard) -> Path:
    d = guard.store.root / FOLDER
    d.mkdir(parents=True, exist_ok=True)
    return d


def search_file(guard: LimitGuard, term: SearchTerm, days: int) -> Path:
    """Ablage einer Suche: ein Tag, eine Sprache, ein Zeitraum, ein Begriff."""
    day = guard.status()["day"]
    return folder(guard) / f"{day}_{_slug(term.language)}_{days}d_{_slug(term.text)}.json"


def cost(guard: LimitGuard, terms: list[SearchTerm], days: int) -> int:
    """Höchstens so viele Einheiten kostet die Suche: je noch nicht abgelegter Suche 100 für search.list und 1 für
    die Metadaten ihrer bis zu 50 Treffer."""
    return sum(SEARCH_UNITS + 1 for t in terms if not search_file(guard, t, days).exists())


def search_ids(guard: LimitGuard, term: SearchTerm, days: int, session: requests.Session) -> list[str]:
    """Video-IDs zu einem Begriff, nach Relevanz, mit Sprachvorgabe, höchstens days Tage alt; aus der Ablage, wenn
    heute schon gesucht."""
    f = search_file(guard, term, days)
    if f.exists():
        data = json.loads(f.read_text(encoding="utf-8"))
    else:
        guard.spend(SEARCH_UNITS - 1)  # api_get bucht die hundertste Einheit selbst
        after = (guard.now() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        data = api_get("search", {"part": "snippet", "q": term.text, "type": "video", "order": "relevance",
                                  "relevanceLanguage": term.language, "publishedAfter": after, "maxResults": 50},
                       guard, session)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(f)
    return [i["id"]["videoId"] for i in data.get("items", []) if i.get("id", {}).get("videoId")]


def details(guard: LimitGuard, ids: list[str], session: requests.Session) -> dict[str, dict]:
    """Metadaten (snippet, statistics, contentDetails) je ID; heute schon geholte aus der Ablage."""
    f = folder(guard) / "videos.json"
    cache: dict[str, dict] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    day = guard.status()["day"]
    missing = [v for v in dict.fromkeys(ids) if cache.get(v, {}).get("day") != day]
    for start in range(0, len(missing), DETAIL_BATCH):
        data = api_get("videos", {"part": "snippet,statistics,contentDetails",
                                  "id": ",".join(missing[start:start + DETAIL_BATCH])}, guard, session)
        for item in data.get("items", []):
            cache[item["id"]] = {"day": day, "item": item}
    if missing:
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(f)
    return {v: cache[v]["item"] for v in ids if v in cache}


def published(item: dict) -> datetime:
    return datetime.fromisoformat(item["snippet"]["publishedAt"].replace("Z", "+00:00"))
