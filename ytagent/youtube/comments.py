"""Kommentare über commentThreads.list, fehlende Antworten über comments.list. Seitenweise in die Ablage."""

from __future__ import annotations

import math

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
        params = {
            "part": "snippet,replies",
            "videoId": vid,
            "maxResults": PAGE,
            "textFormat": "plainText",
            "order": "time",
        }
        if state.next_page_token:
            params["pageToken"] = state.next_page_token
        try:
            data = api_get("commentThreads", params, guard, session)
        except CommentsDisabled:
            state.disabled = True
            store.save_comment_state(state)
            return []
        page: list[Comment] = []
        for thread in data.get("items", []):
            top = thread["snippet"]["topLevelComment"]
            total = int(thread["snippet"].get("totalReplyCount", 0))
            page.append(_comment(top, vid, owner, reply_count=total))
            replies = thread.get("replies", {}).get("comments", [])
            if total > len(replies):
                replies = _all_replies(top["id"], guard, session)
            page += [_comment(r, vid, owner, parent_id=top["id"]) for r in replies]
        # Erst Kommentare, dann Stand: Nach einem Abbruch dazwischen kommt die Seite doppelt, die Ablage entfernt Dubletten.
        store.append_comments(vid, page)
        state.next_page_token = data.get("nextPageToken")
        state.pages += 1
        state.complete = not state.next_page_token
        store.save_comment_state(state)
    return store.load_comments(vid)
