"""Themensuche: Videos zu einem Thema finden, die brauchbar und nicht zu alt sind.

Zwei Achsen: Relevanz (ist das Thema das Hauptthema? urteilt der Relevanz-Agent) und Resonanz (reagieren Leute?
zählt Code). Ablauf: Suchen (je Begriff 100 Einheiten) -> Metadaten -> Code-Filter (Alter, Dauer, Kommentare) ->
Urteil des Modells -> Code-Auswahl (Thema „ja“, Sachvideo, Sprache passt, ein Video je Kanal, nach Kommentaren pro
Tag). Ergebnis in data/suche/ergebnis_<Zeit>_<Thema>.json.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import requests

from .agents.summary import duration_seconds
from .schemas import FoundVideo, Relevance, SearchTerm, TopicSearch
from .youtube import search as yt
from .youtube.limits import LimitGuard, QuotaStop

MAX_TERMS = 8  # höchstens so viele Suchbegriffe je Themensuche (800 Einheiten)

Progress = Callable[[str], None]


@dataclass(frozen=True)
class Criteria:
    languages: tuple[str, ...] = ("en", "de")
    days: int = 90
    min_seconds: int = 240  # keine Shorts
    max_seconds: int = 3600  # keine stundenlangen Kurse
    min_comments: int = 20


def estimate(guard: LimitGuard, terms: list[SearchTerm], criteria: Criteria = Criteria()) -> dict:
    """Kostenvoranschlag, ohne Abruf: Einheiten der Suche, heute verbraucht, eigene Schwelle."""
    st = guard.status()
    units = yt.cost(guard, terms, criteria.days)
    return {"einheiten": units, "heute_verbraucht": st["used"], "schwelle": st["stop_at"],
            "passt_ins_budget": st["used"] + units <= st["stop_at"]}


def found(vid: str, item: dict, terms: list[str], now: datetime) -> FoundVideo:
    """Metadaten von videos.list -> FoundVideo; Alter und Resonanz rechnet Code."""
    sn, st = item["snippet"], item.get("statistics", {})
    views, comments = int(st.get("viewCount", 0)), int(st.get("commentCount", 0))
    age = max((now - yt.published(item)).total_seconds() / 86400, 0.0)
    return FoundVideo(
        id=vid, title=sn.get("title", ""), channel=sn.get("channelTitle", ""), channel_id=sn.get("channelId", ""),
        published_at=yt.published(item), seconds=int(duration_seconds(item.get("contentDetails", {}).get("duration", ""))),
        language=sn.get("defaultAudioLanguage") or sn.get("defaultLanguage"), view_count=views, comment_count=comments,
        description=sn.get("description", ""), terms=terms, age_days=round(age, 1),
        comments_per_day=round(comments / max(age, 1.0), 2),
        comments_per_1000_views=round(1000 * comments / views, 2) if views else 0.0,
    )


def language_fits(v: FoundVideo, languages: tuple[str, ...]) -> bool:
    """Die Sprache des Modells muss passen; hat YouTube eine Angabe, muss auch sie passen (fängt z. B. ein
    türkisches Video, das das Modell für deutsch hielt)."""
    langs = {lang.lower()[:2] for lang in languages}
    if not v.spoken_language or v.spoken_language[:2] not in langs:
        return False
    return v.language is None or v.language.lower()[:2] in langs


def select(judged: list[FoundVideo], criteria: Criteria) -> list[FoundVideo]:
    """Thema „ja“, Sachvideo, Sprache passt; je Kanal das Video mit den meisten Kommentaren pro Tag; absteigend."""
    ok = [v for v in judged if v.relevance == Relevance.JA and v.factual and language_fits(v, criteria.languages)]
    best: dict[str, FoundVideo] = {}
    for v in sorted(ok, key=lambda v: -v.comments_per_day):
        best.setdefault(v.channel_id, v)
    return sorted(best.values(), key=lambda v: -v.comments_per_day)


def run_search(topic: str, terms: list[SearchTerm], guard: LimitGuard, criteria: Criteria = Criteria(),
               model: Any = None, session: requests.Session | None = None,
               progress: Progress | None = None) -> TopicSearch:
    """Die ganze Themensuche. Prüft das Budget vorher; ein Abbruch durch die Schwelle kommt als QuotaStop."""
    if not terms:
        raise ValueError("Mindestens ein Suchbegriff ist nötig.")
    if len(terms) > MAX_TERMS:
        raise ValueError(f"Höchstens {MAX_TERMS} Suchbegriffe je Themensuche, nicht {len(terms)}.")
    say = progress or (lambda _text: None)
    est = estimate(guard, terms, criteria)
    if not est["passt_ins_budget"]:
        raise QuotaStop(f"Die Suche kostet bis zu {est['einheiten']} Einheiten; heute verbraucht "
                        f"{est['heute_verbraucht']} von {est['schwelle']}.")
    used_before = guard.status()["used"]
    session = session or requests.Session()

    hits: dict[str, list[str]] = {}
    for t in terms:
        ids = yt.search_ids(guard, t, criteria.days, session)
        say(f"Suche {t.language} „{t.text}“: {len(ids)} Treffer")
        for vid in ids:
            hits.setdefault(vid, []).append(f"{t.language}: {t.text}")
    items = yt.details(guard, list(hits), session)
    now = guard.now()
    videos = [found(vid, items[vid], hits[vid], now) for vid in hits if vid in items]

    funnel = {"Treffer": sum(len(v) for v in hits.values()), "verschiedene Videos": len(videos)}
    step = [v for v in videos if v.age_days <= criteria.days]
    funnel[f"höchstens {criteria.days} Tage alt"] = len(step)
    step = [v for v in step if criteria.min_seconds <= v.seconds <= criteria.max_seconds]
    funnel[f"{criteria.min_seconds // 60} bis {criteria.max_seconds // 60} Minuten"] = len(step)
    step = [v for v in step if v.comment_count >= criteria.min_comments]
    funnel[f"ab {criteria.min_comments} Kommentaren"] = len(step)

    from .agents import relevance  # lädt pydantic-ai erst hier

    say(f"Relevanz-Agent beurteilt {len(step)} Videos")
    judged = relevance.judge(topic, step, model=model)
    funnel["vom Modell nicht beurteilt"] = sum(1 for v in judged if v.relevance is None)
    funnel["Hauptthema (ja)"] = sum(1 for v in judged if v.relevance == Relevance.JA)
    funnel["ja, Sachvideo, Sprache passt"] = sum(1 for v in judged if v.relevance == Relevance.JA and v.factual
                                                 and language_fits(v, criteria.languages))
    selected = select(judged, criteria)
    funnel["ein Video je Kanal"] = len(selected)

    result = TopicSearch(
        topic=topic, terms=terms, languages=list(criteria.languages), days=criteria.days,
        min_seconds=criteria.min_seconds, max_seconds=criteria.max_seconds, min_comments=criteria.min_comments,
        units=guard.status()["used"] - used_before, funnel=funnel, judged=judged, selected=selected, created_at=now,
    )
    name = f"ergebnis_{now.strftime('%Y-%m-%dT%H%M%S')}_{yt._slug(topic)}.json"
    (yt.folder(guard) / name).write_text(result.model_dump_json(indent=1), encoding="utf-8")
    return result
