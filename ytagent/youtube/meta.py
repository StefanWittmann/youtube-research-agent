"""Metadaten eines Videos über videos.list (1 Einheit) und der gemeinsame Abruf an die Data API."""

from __future__ import annotations

from datetime import UTC, datetime

import requests

from ..schemas import Video
from ..store import Store
from .limits import CommentsDisabled, LimitGuard, QuotaExceeded

API = "https://www.googleapis.com/youtube/v3/"


def api_get(resource: str, params: dict, guard: LimitGuard, session: requests.Session) -> dict:
    """Ein Abruf an die Data API: 1 Einheit buchen, drosseln, Fehler übersetzen. Der Schlüssel erscheint nie in Fehlern."""
    key = guard.settings.youtube_api_key
    if not key:
        raise RuntimeError("YOUTUBE_API_KEY fehlt.")
    guard.spend(1)
    guard.throttle("api")
    try:
        r = session.get(API + resource, params={**params, "key": key}, timeout=30)
    except requests.RequestException as e:
        # Die Meldung von requests enthält die Adresse samt Schlüssel, deshalb nur die Art des Fehlers nennen.
        raise RuntimeError(f"Abruf von {resource} fehlgeschlagen: {type(e).__name__}") from None
    if r.status_code == 200:
        return r.json()
    try:
        error = r.json().get("error", {})
    except ValueError:
        error = {}
    reason = (error.get("errors") or [{}])[0].get("reason", "")
    if r.status_code == 403 and reason == "quotaExceeded":
        raise QuotaExceeded("Tageskontingent der YouTube Data API verbraucht.")
    if r.status_code == 403 and reason == "commentsDisabled":
        raise CommentsDisabled("Kommentare sind am Video abgeschaltet.")
    message = str(error.get("message", "")).replace(key, "***")
    raise RuntimeError(f"YouTube Data API {resource}: HTTP {r.status_code} {reason} {message}".strip())


def fetch_video(
    vid: str, store: Store, guard: LimitGuard, session: requests.Session | None = None, force: bool = False
) -> Video:
    """Metadaten aus der Ablage, sonst von der API. force holt neu. Fehlt in der Ablage noch die Beschreibung
    (Videos von vor dem 10.12.2026), werden die Metadaten einmal nachgeholt; das kostet eine Einheit."""
    if not force and (cached := store.load_video(vid)) and cached.description is not None:
        return cached
    data = api_get("videos", {"part": "snippet,statistics,contentDetails", "id": vid}, guard, session or requests.Session())
    if not data.get("items"):
        raise LookupError(f"Video nicht gefunden: {vid}")
    item = data["items"][0]
    sn, st = item["snippet"], item.get("statistics", {})
    video = Video(
        id=vid,
        title=sn["title"],
        channel=sn.get("channelTitle", ""),
        channel_id=sn["channelId"],
        published_at=sn["publishedAt"],
        duration=item.get("contentDetails", {}).get("duration", ""),
        language=sn.get("defaultAudioLanguage") or sn.get("defaultLanguage"),
        view_count=int(st.get("viewCount", 0)),
        comment_count=int(st.get("commentCount", 0)),  # fehlt, wenn Kommentare abgeschaltet sind
        description=sn.get("description", ""),
        fetched_at=datetime.now(UTC),
    )
    store.save_video(video)
    return video
