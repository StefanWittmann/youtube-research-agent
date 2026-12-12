"""Zusammenfassungs-Agent: Transkript zu Kurzfassung, Kernaussagen und Kapiteln.

Das Modell schreibt nur den Text. Teilen langer Transkripte, Zeitmarken, Sortieren und die Prüfung der Ausgabe
(fremde Schriftzeichen, Kapitelzeiten, Zahl der Kernaussagen) sind Code.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from .. import chapters, config
from ..schemas import Chapter, Summary, Transcript, TranscriptSegment, Video
from ..store import Store

SPLIT_FROM = 50_000  # ab dieser Zeichenzahl wird das Transkript geteilt
CHUNK_CHARS = 40_000
OVERLAP_CHARS = 2_000
MARK_EVERY_SECONDS = 30  # Abstand der Zeitmarken im Text an das Modell
MAX_KEY_POINTS = 6
RETRIES = 3

INSTRUCTIONS = """\
Du fasst das Transkript eines YouTube-Videos zusammen.

Regeln:
- Antworte auf Deutsch, auch wenn das Transkript englisch ist.
- Verwende nur, was im Transkript steht. Ergänze kein eigenes Wissen.
- Erfinde keine Namen. Nenne Personen, Firmen und Produkte nur, wenn sie im Transkript vorkommen.
- summary: 5 bis 7 Sätze.
- key_points: höchstens 6 Kernaussagen, je ein Satz mit Punkt am Ende. Zitate stehen in „ und “, nie in geraden Anführungszeichen.
- chapters: die Abschnitte des Videos in der Reihenfolge des Videos, je ein kurzer Titel.
  Im Text stehen Zeitmarken der Form [mm:ss | N s]. start ist die Sekundenzahl N der Marke,
  an der das Kapitel beginnt. Übernimm die Zahl aus der Marke, rechne nicht selbst.
"""


class ChapterOut(BaseModel):
    start: float = Field(description="Beginn in Sekunden, aus der Zeitmarke übernommen")
    title: str = Field(description="Kurzer Titel des Kapitels")


class SummaryOut(BaseModel):
    """Ausgabe des Modells; video_id, model und created_at setzt der Code."""

    summary: str = Field(description="Zusammenfassung in 5 bis 7 Sätzen")
    key_points: list[str] = Field(description="Höchstens 6 Kernaussagen")
    chapters: list[ChapterOut] = Field(description="Kapitel mit Beginn in Sekunden und Titel")


# deps = Videolänge in Sekunden
agent: Agent[float, SummaryOut] = Agent(
    output_type=SummaryOut, instructions=INSTRUCTIONS, deps_type=float, retries=RETRIES, defer_model_check=True
)

_ALLOWED_SCRIPTS = ("LATIN", "GREEK", "MICRO")  # Griechisch wegen Formelzeichen wie β oder µ


def foreign_chars(text: str) -> str:
    """Buchstaben, die nicht zur lateinischen Schrift gehören (CJK, Kyrillisch usw.), in der Reihenfolge im Text.

    Die Schrift steht im Unicode-Namen des Zeichens. Ziffern, Satzzeichen und Emojis sind keine Buchstaben
    und bleiben erlaubt.
    """
    return "".join(
        ch for ch in text if ch.isalpha() and not unicodedata.name(ch, "").startswith(_ALLOWED_SCRIPTS)
    )


_SENTENCE_END = (".", "!", "?", "…")
_CLOSING = "“”\"»«’')] "


def cut_off(out: SummaryOut) -> list[str]:
    """Texte, die mitten im Satz enden. Das passiert, wenn das Modell in seiner JSON-Ausgabe ein Anführungszeichen
    nicht maskiert: Der Text bricht dort ab und alles danach fehlt. Erkannt an der Form, nicht am Inhalt: Eine
    Kurzfassung oder Kernaussage ohne Satzzeichen am Ende, oder ein „ ohne schließendes Zeichen."""
    bad = [t for t in (out.summary, *out.key_points) if not t.rstrip(_CLOSING).endswith(_SENTENCE_END)]
    for t in (out.summary, *out.key_points, *(c.title for c in out.chapters)):
        if t.count("„") > sum(t.count(ch) for ch in "“”\"") and t not in bad:
            bad.append(t)
    return bad


@agent.output_validator
def check_output(ctx: RunContext[float], out: SummaryOut) -> SummaryOut:
    """Prüfungen per Code; bei Verstoß schreibt das Modell neu."""
    out.chapters.sort(key=lambda c: c.start)
    text = " ".join([out.summary, *out.key_points, *(c.title for c in out.chapters)])
    foreign = foreign_chars(text)
    if foreign:
        raise ModelRetry(
            f"Die Ausgabe enthält fremde Schriftzeichen: {foreign!r}. "
            "Schreibe die betroffenen Stellen auf Deutsch in lateinischer Schrift neu."
        )
    if broken := cut_off(out):
        raise ModelRetry(
            "Diese Texte brechen mitten im Satz ab: " + "; ".join(repr(t[-60:]) for t in broken) + ". "
            "Schreibe die ganze Ausgabe neu. Jede Kernaussage und die Kurzfassung enden mit einem Satzzeichen. "
            "Für Zitate nimm „ und “, nie das gerade Anführungszeichen."
        )
    if not 1 <= len(out.key_points) <= MAX_KEY_POINTS:
        raise ModelRetry(
            f"key_points hat {len(out.key_points)} Einträge. Erlaubt sind 1 bis {MAX_KEY_POINTS}."
        )
    if not out.chapters:
        raise ModelRetry("chapters ist leer. Nenne mindestens ein Kapitel.")
    outside = [c.start for c in out.chapters if not 0 <= c.start <= ctx.deps]
    if outside:
        raise ModelRetry(
            f"Kapitel-Startzeiten außerhalb des Videos (0 bis {ctx.deps:.0f} Sekunden): {outside}. "
            "Übernimm die Sekundenzahl aus den Zeitmarken im Text."
        )
    starts = [c.start for c in out.chapters]
    if len(set(starts)) < len(starts):
        raise ModelRetry("Mehrere Kapitel haben dieselbe Startzeit. Jedes Kapitel braucht eine eigene Startzeit.")
    return out


# -- Code-Teile: Dauer, Zeitmarken, Teilen ---------------------------------------------------------------------------

_DURATION = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")


def duration_seconds(iso: str) -> float:
    """ISO-8601-Dauer (PT12M26S) in Sekunden; 0 bei leerer oder unlesbarer Angabe."""
    m = _DURATION.fullmatch(iso or "")
    if not m:
        return 0.0
    d, h, mi, s = (int(g or 0) for g in m.groups())
    return float(((d * 24 + h) * 60 + mi) * 60 + s)


def mark(seconds: float) -> str:
    s = int(seconds)
    return f"[{s // 60:02d}:{s % 60:02d} | {s} s]"


def render(segments: list[TranscriptSegment]) -> str:
    """Text mit Zeitmarken: eine am Anfang, danach etwa alle MARK_EVERY_SECONDS Sekunden."""
    parts: list[str] = []
    last: float | None = None
    for seg in segments:
        if last is None or seg.start - last >= MARK_EVERY_SECONDS:
            parts.append(("\n" if parts else "") + mark(seg.start))
            last = seg.start
        parts.append(seg.text)
    return " ".join(parts)


def split_segments(segments: list[TranscriptSegment]) -> list[list[TranscriptSegment]]:
    """Kurze Transkripte bleiben ganz. Lange werden an Segmentgrenzen in Stücke von etwa CHUNK_CHARS geteilt;
    jedes Stück beginnt mit den letzten etwa OVERLAP_CHARS des vorigen."""
    sizes = [len(s.text) + 1 for s in segments]
    if sum(sizes) <= SPLIT_FROM:
        return [segments]
    chunks: list[list[TranscriptSegment]] = []
    start = 0
    while True:
        end, size = start, 0
        while end < len(segments) and (end == start or size + sizes[end] <= CHUNK_CHARS):
            size += sizes[end]
            end += 1
        chunks.append(segments[start:end])
        if end == len(segments):
            return chunks
        nxt, overlap = end, 0
        while nxt - 1 > start and overlap + sizes[nxt - 1] <= OVERLAP_CHARS:
            nxt -= 1
            overlap += sizes[nxt]
        start = nxt


def _head(video: Video) -> str:
    return f"Video: {video.title}\nKanal: {video.channel}"


def _part_text(number: int, part: SummaryOut) -> str:
    lines = [f"Teil {number}", part.summary, "Kernaussagen:", *(f"- {p}" for p in part.key_points), "Kapitel:"]
    lines += [f"{mark(c.start)} {c.title}" for c in part.chapters]
    return "\n".join(lines)


# -- Ablauf ----------------------------------------------------------------------------------------------------------


async def summarize_async(
    video: Video,
    transcript: Transcript,
    model: Any = None,
    store: Store | None = None,
    force: bool = False,
) -> Summary:
    """Fasst ein Transkript zusammen. Mit store: vorhandene Zusammenfassung wiederverwenden (außer bei force)
    und das Ergebnis ablegen."""
    if store and not force:
        cached = store.load_summary(video.id)
        if cached:
            return video_chapters(video, cached, store)
    if not transcript.segments:
        raise ValueError(f"Transkript von {video.id} ist leer.")
    model = model or config.make_model()
    settings = config.model_settings()
    # Ohne Dauer in den Metadaten gilt der Beginn des letzten Segments als Obergrenze.
    length = duration_seconds(video.duration) or transcript.segments[-1].start

    async def run(prompt: str) -> SummaryOut:
        result = await agent.run(prompt, model=model, deps=length, model_settings=settings)
        return result.output

    chunks = split_segments(transcript.segments)
    if len(chunks) == 1:
        out = await run(f"{_head(video)}\n\nTranskript:\n{render(chunks[0])}")
    else:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                await run(
                    f"{_head(video)}\n\nDas Transkript ist lang und in {len(chunks)} Teile geteilt. "
                    f"Fasse nur diesen Teil {i} zusammen.\n\nTranskript, Teil {i}:\n{render(chunk)}"
                )
            )
        joined = "\n\n".join(_part_text(i, p) for i, p in enumerate(parts, 1))
        out = await run(
            f"{_head(video)}\n\nDas Transkript wurde in {len(parts)} Teilen zusammengefasst; die Teile überlappen "
            "sich leicht. Verdichte die Teil-Zusammenfassungen zu einer Zusammenfassung des ganzen Videos. "
            "Fasse doppelte Kapitel zusammen und behalte ihre Zeitmarken.\n\n" + joined
        )

    summary = Summary(
        video_id=video.id,
        summary=out.summary.strip(),
        key_points=[p.strip() for p in out.key_points],
        chapters=[Chapter(start=c.start, title=c.title.strip()) for c in out.chapters],
        model=model if isinstance(model, str) else getattr(model, "model_name", type(model).__name__),
        created_at=datetime.now(UTC),
    )
    if store:
        store.save_summary(summary)
    return video_chapters(video, summary, store)


def video_chapters(video: Video, summary: Summary, store: Store | None = None) -> Summary:
    """Hat das Video eigene Kapitel in der Beschreibung, ersetzen sie die des Modells. Reiner Code, deshalb auch
    für eine Zusammenfassung aus der Ablage: Kommt die Beschreibung später dazu, braucht es keinen Modell-Lauf."""
    own = chapters.from_description(video.description, duration_seconds(video.duration))
    if not own or (summary.chapters_from_video and summary.chapters == own):
        return summary
    summary = summary.model_copy(update={"chapters": own, "chapters_from_video": True})
    if store:
        store.save_summary(summary)
    return summary


def summarize(
    video: Video,
    transcript: Transcript,
    model: Any = None,
    store: Store | None = None,
    force: bool = False,
) -> Summary:
    """Synchrone Hülle um summarize_async."""
    return asyncio.run(summarize_async(video, transcript, model=model, store=store, force=force))
