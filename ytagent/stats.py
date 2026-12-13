"""Statistik zu einem Video. Alle Zahlen kommen aus Kommentaren und Labels, nie aus einem Modell."""

from __future__ import annotations

from datetime import datetime, timezone

from .rules import author_names, extract_links, strip_mentions
from .schemas import Analysis, Category, CategoryCount, Comment, Label, Quote, Video, VideoStats
from .store import comment_url

_NO_LINKS = {Category.KANAL, Category.LEER, Category.SPAM, Category.DANK_LOB}


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _quote_text(text: str, names: frozenset[str] = frozenset()) -> str:
    """Eine Zeile, ohne Erwähnungen (keine Namen im Bericht). Vollständig: der Besitzer will ganze Kommentare lesen."""
    return _one_line(strip_mentions(text, names))


def full_quotes(analysis: Analysis, comments: list[Comment]) -> Analysis:
    """Setzt in jedem Zitat der Analyse den Text frisch aus dem Kommentar (vollständig, ohne Erwähnungen).
    Ein Kommentar, der nicht mehr in der Ablage liegt, behält seinen gespeicherten Text."""
    by_id, names = {c.id: c for c in comments}, author_names(comments)
    for t in analysis.question_topics + analysis.wish_topics:
        for q in t.quotes:
            if c := by_id.get(q.comment_id):
                q.text = _quote_text(c.text, names)
    return analysis


def _top_quotes(
    video: Video, comments: list[Comment], top_n: int, names: frozenset[str] = frozenset()
) -> list[Quote]:
    """Die top_n nach Likes, bei Gleichstand der ältere zuerst; derselbe Text vom selben Absender nur einmal.
    names sind die Absender aller Kommentare des Videos (author_names), damit Erwähnungen sauber wegfallen."""
    quotes: list[Quote] = []
    seen: set[tuple[str, str]] = set()
    for c in sorted(comments, key=lambda c: (-c.likes, c.published_at)):
        if len(quotes) >= top_n:
            break
        if c.author_channel_id:
            key = (c.author_channel_id, _one_line(c.text))
            if key in seen:
                continue
            seen.add(key)
        quotes.append(
            Quote(comment_id=c.id, text=_quote_text(c.text, names), likes=c.likes, url=comment_url(video.id, c.id))
        )
    return quotes


def compute_stats(
    video: Video,
    comments: list[Comment],
    labels: dict[str, Label],
    top_n: int = 10,
    now: datetime | None = None,
) -> VideoStats:
    """Zählungen, Zitat-Listen und Links zu einem Video."""
    names = author_names(comments)
    by_cat: dict[Category, list[Comment]] = {}
    unlabeled: list[Comment] = []
    for c in comments:
        label = labels.get(c.id)
        if label is None:
            unlabeled.append(c)
        else:
            by_cat.setdefault(label.category, []).append(c)

    counts = [
        CategoryCount(
            category=cat,
            total=len(cs),
            top_level=sum(not c.is_reply for c in cs),
            replies=sum(c.is_reply for c in cs),
            likes=sum(c.likes for c in cs),
        )
        for cat, cs in by_cat.items()
    ]
    counts.sort(key=lambda cc: (-cc.total, cc.category.value))

    links: dict[str, None] = {}  # behält die Reihenfolge des ersten Auftretens
    for c in comments:
        label = labels.get(c.id)
        if c.is_owner or (label is not None and label.category != Category.BEITRAG):
            continue
        for link in extract_links(c.text):
            links.setdefault(link)

    return VideoStats(
        video_id=video.id,
        comments_total=len(comments),
        top_level=sum(not c.is_reply for c in comments),
        replies=sum(c.is_reply for c in comments),
        owner_comments=sum(c.is_owner for c in comments),
        unlabeled=len(unlabeled),
        excluded_dank_lob=len(by_cat.get(Category.DANK_LOB, [])),
        by_category=counts,
        top_questions=_top_quotes(video, by_cat.get(Category.FRAGE, []), top_n, names),
        top_contributions=_top_quotes(video, by_cat.get(Category.BEITRAG, []), top_n, names),
        topic_wishes=_top_quotes(video, by_cat.get(Category.THEMENWUNSCH, []), top_n, names),
        links=list(links),
        created_at=now or datetime.now(timezone.utc),
    )
