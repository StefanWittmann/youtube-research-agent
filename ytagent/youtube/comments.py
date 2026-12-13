"""Kommentare über commentThreads.list, fehlende Antworten über comments.list. Seitenweise in die Ablage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

import requests

from ..schemas import Comment, Video
from ..store import Store
from .limits import CommentsDisabled, LimitGuard
from .meta import api_get, fetch_video

PAGE = 100
REPLY_SHARE = 50  # Annahme für den Voranschlag: ein Antwort-Abruf je 50 Kommentare


def estimate_units(video: Video) -> int:
    """Voranschlag in API-Einheiten: Seiten zu 100 plus Zuschlag für Antwort-Abrufe."""
    return max(1, math.ceil(video.comment_count / PAGE)) + math.ceil(video.comment_count / REPLY_SHARE)


def _comment(item: dict, vid: str, owner: str, parent_id: str | None = None, reply_count: int = 0) -> Comment:
    sn = item["snippet"]
    author_id = (sn.get("authorChannelId") or {}).get("value")
    return Comment(
        id=item["id"],
        video_id=vid,
        parent_id=parent_id,
        author=sn.get("authorDisplayName", ""),
        author_channel_id=author_id,
        is_owner=author_id is not None and author_id == owner,
        text=sn.get("textDisplay", ""),
        likes=int(sn.get("likeCount", 0)),
        reply_count=reply_count,
        published_at=sn["publishedAt"],
    )


def _all_replies(parent_id: str, guard: LimitGuard, session: requests.Session) -> list[dict]:
    """Alle Antworten eines Threads über comments.list, mit Seiten."""
    items: list[dict] = []
    token: str | None = None
    while True:
        params = {"part": "snippet", "parentId": parent_id, "maxResults": PAGE, "textFormat": "plainText"}
        if token:
            params["pageToken"] = token
        data = api_get("comments", params, guard, session)
        items += data.get("items", [])
        token = data.get("nextPageToken")
        if not token:
            return items


def _page(vid: str, owner: str, token: str | None, guard: LimitGuard, session: requests.Session) -> tuple[list[Comment], str | None]:
    """Eine Seite commentThreads.list samt aller Antworten. Rückgabe: Kommentare und Token der nächsten Seite."""
    params = {
        "part": "snippet,replies",
        "videoId": vid,
        "maxResults": PAGE,
        "textFormat": "plainText",
        "order": "time",
    }
    if token:
        params["pageToken"] = token
    data = api_get("commentThreads", params, guard, session)
    page: list[Comment] = []
    for thread in data.get("items", []):
        top = thread["snippet"]["topLevelComment"]
        total = int(thread["snippet"].get("totalReplyCount", 0))
        page.append(_comment(top, vid, owner, reply_count=total))
        replies = thread.get("replies", {}).get("comments", [])
        if total > len(replies):
            replies = _all_replies(top["id"], guard, session)
        page += [_comment(r, vid, owner, parent_id=top["id"]) for r in replies]
    return page, data.get("nextPageToken")


def fetch_comments(
    vid: str, store: Store, guard: LimitGuard, video: Video | None = None, session: requests.Session | None = None
) -> list[Comment]:
    """Alle Kommentare eines Videos. Vollständig abgeholt: nur Ablage. Sonst ab der gespeicherten Seite fortsetzen."""
    state = store.load_comment_state(vid)
    if state.complete:
        return store.load_comments(vid)
    if state.disabled:
        return []
    session = session or requests.Session()
    owner = (video or fetch_video(vid, store, guard, session)).channel_id
    while not state.complete:
        try:
            page, token = _page(vid, owner, state.next_page_token, guard, session)
        except CommentsDisabled:
            state.disabled = True
            store.save_comment_state(state)
            return []
        # Erst Kommentare, dann Stand: Nach einem Abbruch dazwischen kommt die Seite doppelt, die Ablage entfernt Dubletten.
        store.append_comments(vid, page)
        state.next_page_token = token
        state.pages += 1
        state.complete = not token
        store.save_comment_state(state)
    return store.load_comments(vid)


@dataclass
class Refresh:
    """Ergebnis von refresh_comments; alle Zahlen aus Code."""

    before: int  # Kommentare in der Ablage vorher
    after: int  # Kommentare in der Ablage nachher (gelöschte bleiben drin)
    new: int  # von YouTube neu geliefert
    changed: int  # schon da, aber Likes, Antwortzahl oder Text geändert
    missing: int  # in der Ablage, von YouTube nicht mehr geliefert (gelöscht oder ausgeblendet)
    units: int  # verbrauchte Einheiten
    api_count: int  # Kommentarzahl laut neuen Metadaten
    disabled: bool = False  # Kommentare inzwischen abgeschaltet; Ablage bleibt

    @property
    def any_change(self) -> bool:
        return bool(self.new or self.changed)


def estimate_refresh(video: Video) -> int:
    """Voranschlag fürs Nachladen: neue Metadaten (1) plus ein vollständiges Abholen."""
    return 1 + estimate_units(video)


def _differs(a: Comment, b: Comment) -> bool:
    return (a.likes, a.reply_count, a.text) != (b.likes, b.reply_count, b.text)


def refresh_comments(vid: str, store: Store, guard: LimitGuard, session: requests.Session | None = None) -> Refresh:
    """Holt Metadaten und alle Kommentare eines schon abgeholten Videos neu, damit neue Kommentare und neue Likes
    zählen. Angehängt wird nur, was neu ist oder sich geändert hat; die Ablage liest die letzte Zeile je ID.
    Rohzeilen werden nie geändert, verschwundene Kommentare bleiben stehen. Bricht der Lauf ab, sind die schon
    geholten Seiten gespeichert; ein neuer Lauf beginnt wieder vorn und hängt nichts doppelt an."""
    session = session or requests.Session()
    used = guard.status()["used"]
    stored = {c.id: c for c in store.load_comments(vid)}
    video = fetch_video(vid, store, guard, session, force=True)
    state = store.load_comment_state(vid)
    seen: set[str] = set()
    new = changed = 0
    token: str | None = None
    disabled = False
    while True:
        try:
            page, token = _page(vid, video.channel_id, token, guard, session)
        except CommentsDisabled:
            disabled = True
            break
        fresh = []
        for c in page:
            if c.id in seen:
                continue
            seen.add(c.id)
            old = stored.get(c.id)
            if old is None:
                new += 1
                fresh.append(c)
            elif _differs(old, c):
                changed += 1
                fresh.append(c)
        store.append_comments(vid, fresh)
        if not token:
            break
    state.next_page_token, state.complete, state.disabled = None, True, disabled
    state.refreshed_at = datetime.now(UTC)
    store.save_comment_state(state)
    return Refresh(
        before=len(stored),
        after=len(store.load_comments(vid)),
        new=new,
        changed=changed,
        missing=0 if disabled else len(set(stored) - seen),
        units=max(0, guard.status()["used"] - used),  # über einen Tageswechsel ungenau
        api_count=video.comment_count,
        disabled=disabled,
    )
