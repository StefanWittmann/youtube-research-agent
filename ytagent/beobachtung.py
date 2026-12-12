"""Kanal-Beobachtung: Welche Themen laufen gerade? Kanäle bleiben, Themen wechseln.

Ablauf: Uploads der beobachteten Kanäle (1 Einheit je Kanal) -> Metadaten (1 Einheit je 50 Videos) -> Code misst
Schwung: Aufrufe und Kommentare eines neuen Videos geteilt durch den Median der älteren Videos desselben Kanals ->
Ausreißer -> Themen-Agent bündelt deren Titel -> Code zählt je Thema Videos, Kanäle, besten Faktor, Kommentare.
Ein Thema mit Ausreißern auf mehreren Kanälen ist eher ein Zug als ein einzelner Treffer.

Ein junges Video wird mit der ganzen Laufzeit älterer Videos verglichen; der Faktor unterschätzt es also eher.
Ergebnis in data/beobachtung/lauf_<Zeit>.json.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from .agents.summary import duration_seconds
from .schemas import ChannelWatch, TrendTopic, WatchedVideo
from .youtube import channels as ch
from .youtube import search as yt
from .youtube.limits import LimitGuard, QuotaStop

Progress = Callable[[str], None]


@dataclass(frozen=True)
class WatchCriteria:
    new_days: int = 14  # als neu gilt, was höchstens so alt ist
    factor: float = 2.0  # Ausreißer ab diesem Vielfachen des Kanal-Medians (Aufrufe oder Kommentare)
    min_seconds: int = 240  # Shorts zählen weder als Ausreißer noch im Normalwert
    baseline_min_days: int = 14  # Normalwert aus Videos, die mindestens so alt sind ...
    baseline_max_days: int = 365  # ... und höchstens so alt
    baseline_min_videos: int = 5  # weniger ältere Videos: kein Normalwert
    min_comments: int = 20  # Ausreißer nur mit so vielen Kommentaren: kleine Kanäle mit niedrigem Median, aber
    # ohne Resonanz, sollen nicht oben stehen (erster Lauf: 49-fach bei den Aufrufen, kaum Kommentare)


def latest(root: Path) -> ChannelWatch | None:
    """Der letzte Beobachtungslauf aus der Ablage (Dateinamen tragen die Zeit, also reicht Sortieren)."""
    files = sorted((root / ch.FOLDER).glob("lauf_*.json"))
    return ChannelWatch.model_validate_json(files[-1].read_text(encoding="utf-8")) if files else None


def estimate(guard: LimitGuard, channels: list[dict]) -> dict:
    st = guard.status()
    units = ch.cost(guard, channels)
    return {"einheiten": units, "heute_verbraucht": st["used"], "schwelle": st["stop_at"],
            "passt_ins_budget": st["used"] + units <= st["stop_at"]}


def watched(vid: str, item: dict, now: datetime) -> WatchedVideo:
    sn, st = item["snippet"], item.get("statistics", {})
    return WatchedVideo(
        id=vid, title=sn.get("title", ""), channel=sn.get("channelTitle", ""), channel_id=sn.get("channelId", ""),
        published_at=yt.published(item), seconds=int(duration_seconds(item.get("contentDetails", {}).get("duration", ""))),
        age_days=round(max((now - yt.published(item)).total_seconds() / 86400, 0.0), 1),
        view_count=int(st.get("viewCount", 0)), comment_count=int(st.get("commentCount", 0)),
    )


def outliers(videos: list[WatchedVideo], c: WatchCriteria) -> tuple[list[WatchedVideo], bool]:
    """Ausreißer eines Kanals und ob es einen Normalwert gab."""
    long = [v for v in videos if v.seconds >= c.min_seconds]
    base = [v for v in long if c.baseline_min_days <= v.age_days <= c.baseline_max_days]
    if len(base) < c.baseline_min_videos:
        return [], False
    med_views = statistics.median(v.view_count for v in base)
    med_comments = statistics.median(v.comment_count for v in base)
    out = []
    for v in long:
        if v.age_days > c.new_days or v.comment_count < c.min_comments:
            continue
        v = v.model_copy(update={
            "views_factor": round(v.view_count / med_views, 2) if med_views else None,
            "comments_factor": round(v.comment_count / med_comments, 2) if med_comments else None,
        })
        if v.best_factor() >= c.factor:
            out.append(v)
    return out, True


def topics(found: list[WatchedVideo], groups: list[tuple[str, list[int]]] | None) -> list[TrendTopic]:
    """Zahlen je Thema; ohne Bündelung wird jedes Video ein eigenes Thema mit seinem Titel."""
    groups = groups if groups is not None else [(v.title, [i]) for i, v in enumerate(found)]
    out = []
    for title, idx in groups:
        vs = [found[i] for i in idx]
        out.append(TrendTopic(title=title, video_ids=[v.id for v in vs], videos=len(vs),
                              channels=len({v.channel_id for v in vs}),
                              best_factor=max(v.best_factor() for v in vs),
                              comments=sum(v.comment_count for v in vs)))
    return sorted(out, key=lambda t: (-t.channels, -t.best_factor))


def run_watch(guard: LimitGuard, criteria: WatchCriteria = WatchCriteria(), model: Any = None,
              session: requests.Session | None = None, progress: Progress | None = None) -> ChannelWatch:
    """Der ganze Beobachtungslauf. Prüft das Budget vorher; ein Abbruch durch die Schwelle kommt als QuotaStop."""
    say = progress or (lambda _text: None)
    channels = ch.load_channels(guard)
    est = estimate(guard, channels)
    if not est["passt_ins_budget"]:
        raise QuotaStop(f"Die Beobachtung kostet bis zu {est['einheiten']} Einheiten; heute verbraucht "
                        f"{est['heute_verbraucht']} von {est['schwelle']}.")
    used_before = guard.status()["used"]
    session = session or requests.Session()
    now = guard.now()

    per_channel: dict[str, list[str]] = {}
    failed = []
    for c in channels:
        try:
            per_channel[c["id"]] = ch.uploads(guard, c["id"], session)
        except RuntimeError as e:  # z. B. Kanal gelöscht; QuotaExceeded und QuotaStop gehen durch
            failed.append(f"{c.get('name', c['id'])}: {e}")
    items = yt.details(guard, [v for ids in per_channel.values() for v in ids], session)
    say(f"{len(per_channel)} Kanäle, {len(items)} Videos")

    found: list[WatchedVideo] = []
    no_baseline = []
    for c in channels:
        vs = [watched(v, items[v], now) for v in per_channel.get(c["id"], []) if v in items]
        out, ok = outliers(vs, criteria)
        if c["id"] in per_channel and not ok:
            no_baseline.append(c.get("name", c["id"]))
        found += out
    found.sort(key=lambda v: -v.best_factor())

    groups: list[tuple[str, list[int]]] | None = []
    if found:
        from .agents import trends  # lädt pydantic-ai erst hier

        say(f"Themen-Agent bündelt {len(found)} Ausreißer")
        groups = trends.group([v.title for v in found], model=model)

    result = ChannelWatch(
        channels=len(channels), units=guard.status()["used"] - used_before, videos_checked=len(items),
        new_days=criteria.new_days, factor=criteria.factor, min_comments=criteria.min_comments, no_baseline=no_baseline, failed=failed,
        outliers=found, topics=topics(found, groups), grouped=groups is not None, created_at=now,
    )
    (ch.folder(guard) / f"lauf_{now.strftime('%Y-%m-%dT%H%M%S')}.json").write_text(
        result.model_dump_json(indent=1), encoding="utf-8")
    return result
