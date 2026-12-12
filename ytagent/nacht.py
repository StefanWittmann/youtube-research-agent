"""Nachtlauf: Kanal-Beobachtung, die stärksten Themen auswerten, eine Übersicht und eine Mail am Morgen.

Fester Ablauf in Code: Modell-Server prüfen -> Beobachtung (ytagent.beobachtung) -> je Top-Thema das Video mit den
meisten Kommentaren durch die ganze Kette (ytagent.pipeline) -> Übersicht als Markdown mit offenen Fragen und
Wünschen je Video -> eine Mail (mail.send_digest). Titel von Themen kommen vom Modell, jede Zahl von Code; Zitate
und Namen stehen nicht in der Übersicht. Scheitert ein Video, steht das in der Übersicht und der Lauf geht weiter;
bei Budget-Schwelle, Kontingent-Ende oder IP-Sperre wird nicht weiter ausgewertet, die Übersicht kommt trotzdem.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .beobachtung import WatchCriteria, run_watch
from .schemas import Analysis, Answered, ChannelWatch, TrendTopic, WatchedVideo
from .store import Store
from .youtube.channels import FOLDER
from .youtube.limits import IpBlocked, LimitGuard, QuotaExceeded, QuotaStop

Progress = Callable[[str], None]
URL = "https://www.youtube.com/watch?v="


@dataclass(frozen=True)
class NightPlan:
    topics: int = 3  # so viele Themen bekommen ein ausgewertetes Video
    watch: WatchCriteria = field(default_factory=WatchCriteria)


@dataclass
class Evaluated:
    topic: TrendTopic
    video: WatchedVideo
    analysis: Analysis | None = None
    comments: int = 0
    error: str = ""


def pick(watch: ChannelWatch, topics: int) -> list[tuple[TrendTopic, WatchedVideo]]:
    """Je Thema (in der Reihenfolge der Beobachtung) das Video mit den meisten Kommentaren."""
    by_id = {v.id: v for v in watch.outliers}
    out = []
    for t in watch.topics[:topics]:
        vs = [by_id[i] for i in t.video_ids if i in by_id]
        if vs:
            out.append((t, max(vs, key=lambda v: v.comment_count)))
    return out


def _n(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _fach(f: float | None, what: str) -> str:
    return f"{what} ohne Normalwert" if f is None else f"{f:g}-fach {what}"


def _factor(v: WatchedVideo) -> str:
    return f"{_fach(v.views_factor, 'Aufrufe')}, {_fach(v.comments_factor, 'Kommentare')}, {v.age_days:.0f} Tage alt"


def render(watch: ChannelWatch, done: list[Evaluated], day: str, stopped: str = "") -> str:
    """Die Übersicht als Markdown, nur in den Formen, die mail.to_html kennt."""
    lines = [f"# Themen der Nacht, {day}", "",
             f"{watch.channels} Kanäle beobachtet, {watch.videos_checked} Videos geprüft, {len(watch.outliers)} "
             f"laufen deutlich besser als sonst (ab {watch.factor:g}-fach, höchstens {watch.new_days} Tage alt, ab "
             f"{watch.min_comments} Kommentaren). Verbraucht: {watch.units} Einheiten für die Beobachtung.", ""]
    if stopped:
        lines += [f"> Auswertung vorzeitig beendet: {stopped}", ""]
    if not watch.topics:
        lines += ["Heute läuft auf den beobachteten Kanälen nichts deutlich besser als sonst.", ""]
    by_id = {v.id: v for v in watch.outliers}

    def topic_lines(t: TrendTopic, head: str) -> list[str]:
        out = [f"{head} {t.title}", "",
               f"**{_n(t.videos, 'Video', 'Videos')} auf {_n(t.channels, 'Kanal', 'Kanälen')}**, bis {t.best_factor:g}-fach, "
               f"{_n(t.comments, 'Kommentar', 'Kommentare')}.", ""]
        out += [f"- [{by_id[i].channel}: {by_id[i].title}]({URL}{i}), {_factor(by_id[i])}" for i in t.video_ids]
        return out + [""]

    for e in done:  # die ausgewerteten sind die ersten Themen
        lines += topic_lines(e.topic, "##")
        lines += [f"### Ausgewertet: {e.video.title}", ""]
        if e.error:
            lines += [f"Nicht ausgewertet: {e.error}", ""]
            continue
        a = e.analysis
        open_q = [q for q in (a.question_topics if a else []) if not q.misc and q.answered != Answered.JA]
        wishes = [w for w in (a.wish_topics if a else []) if not w.misc]
        lines += [f"{e.comments} Kommentare ausgewertet.", ""]
        if open_q:
            lines += ["**Offene Fragen** (vom Video nicht oder nur teilweise beantwortet):", ""]
            lines += [f"- {q.title} ({_n(q.count, 'Kommentar', 'Kommentare')}, {_n(q.likes, 'Like', 'Likes')}; "
                      f"{q.answered or 'nicht geprüft'})"
                      for q in open_q[:6]]
            lines.append("")
        if wishes:
            lines += ["**Themenwünsche:**", ""]
            lines += [f"- {w.title} ({_n(w.count, 'Kommentar', 'Kommentare')}, {_n(w.likes, 'Like', 'Likes')})" for w in wishes[:5]]
            lines.append("")
        if not open_q and not wishes:
            lines += ["Keine offenen Fragen und keine Themenwünsche.", ""]
    rest = watch.topics[len(done):]
    if rest:
        lines += ["## Weitere Themen", ""]
        for t in rest:
            lines += topic_lines(t, "###")
    if watch.no_baseline:
        lines += ["Ohne Normalwert (zu wenig ältere Videos): " + ", ".join(watch.no_baseline) + ".", ""]
    if watch.failed:
        lines += ["Nicht abrufbar: " + "; ".join(watch.failed) + ".", ""]
    return "\n".join(lines).rstrip() + "\n"


def latest_digest(root: Path) -> tuple[str, str] | None:
    """Tag und Text der letzten Übersicht aus der Ablage, oder None."""
    files = sorted((root / FOLDER).glob("nacht_*.md"))
    if not files:
        return None
    return files[-1].stem.removeprefix("nacht_"), files[-1].read_text(encoding="utf-8")


def digest_file(guard: LimitGuard):
    from .youtube.channels import folder

    return folder(guard) / f"nacht_{guard.status()['day']}.md"


def run_night(store: Store, guard: LimitGuard, plan: NightPlan = NightPlan(), model: Any = None,
              pipeline: Callable[..., dict] | None = None, progress: Progress | None = None) -> tuple[str, ChannelWatch, list[Evaluated]]:
    """Beobachtung und Auswertung; gibt die Übersicht (Markdown) zurück und legt sie in data/beobachtung/ ab."""
    say = progress or (lambda _text: None)
    if pipeline is None:
        from .pipeline import run_pipeline as pipeline
    watch = run_watch(guard, plan.watch, model=model, progress=say)
    done: list[Evaluated] = []
    stopped = ""
    for topic, video in pick(watch, plan.topics):
        e = Evaluated(topic, video)
        done.append(e)
        if stopped:
            e.error = "nicht mehr versucht"
            continue
        say(f"Werte aus: {video.title}")
        try:
            r = pipeline(video.id, store, guard, model=model)
            e.analysis, e.comments = store.load_analysis(video.id), r.get("kommentare", 0)
        except (QuotaStop, QuotaExceeded, IpBlocked) as ex:
            stopped = e.error = f"{type(ex).__name__}: {ex}"
        except Exception as ex:  # noqa: BLE001 - ein Video darf die Nacht nicht beenden
            e.error = f"{type(ex).__name__}: {ex}"[:300]
    text = render(watch, done, guard.status()["day"], stopped)
    digest_file(guard).write_text(text, encoding="utf-8")
    return text, watch, done


def figures(watch: ChannelWatch, done: list[Evaluated]) -> list[tuple[str, int]]:
    return [("Kanäle", watch.channels), ("Videos geprüft", watch.videos_checked), ("Ausreißer", len(watch.outliers)),
            ("Themen", len(watch.topics)), ("ausgewertet", sum(1 for e in done if not e.error))]
