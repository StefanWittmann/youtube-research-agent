"""Filter-Agent (Stufe 2 der Bereinigung): ordnet jeden Kommentar, den der Code nicht einordnen konnte,
genau einer Kategorie zu.

Das Modell entscheidet nur die Kategorie. Stapeln, Nummerieren, Kürzen, Eltern-Kontext, die Prüfung der Nummern
und das Halbieren gescheiterter Stapel sind Code. Im Code gibt es keine Wortlisten für Sprache.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import UnexpectedModelBehavior

from .. import config, rules
from ..schemas import Category, Comment, Label, LabelSource, Summary, Video
from ..store import Store

TEXT_CHARS = 600  # Kürzung des Kommentars
PARENT_CHARS = 200  # Kürzung des Eltern-Kommentars
RETRIES = 2  # Nachbesserungen je Stapel, bevor er halbiert wird

Kategorie = Literal["frage", "beitrag", "themenwunsch", "kritik", "dank_lob", "spam", "sonstiges"]

# Kategorien, die das Modell vergeben darf; leer und kanal vergibt nur Code.
MODEL_CATEGORIES: tuple[Category, ...] = tuple(Category(v) for v in get_args(Kategorie))

INSTRUCTIONS = """\
Du ordnest Kommentare unter einem YouTube-Video ein. Jeder Kommentar bekommt genau eine Kategorie.

Kategorien:
- frage: echte Frage zum Thema, die jemand beantworten könnte. Rhetorische Fragen und als Frage verkleidete Kritik sind keine frage.
- beitrag: eigener Sachinhalt: Ergänzung, Korrektur, Erfahrung, Tipp, Zahl, Link.
- themenwunsch: Wunsch nach einem Video oder Thema.
- kritik: Kritik oder Widerspruch ohne eigenen Sachinhalt.
- dank_lob: nur Dank, Lob oder Zustimmung, ohne Inhalt.
- spam: Werbung, Betrug, Eigenwerbung.
- sonstiges: Smalltalk, Witz, Unverständliches, reine Meinungsäußerung ohne Sachinhalt.

Regeln:
- Inhalt gewinnt immer gegen dank_lob: „Danke, aber wie geht X?“ ist eine frage. Dank plus eigener Erfahrungsbericht ist ein beitrag.
- Im Zweifel zwischen dank_lob und einer Inhalts-Kategorie: die Inhalts-Kategorie.
- Steht bei einem Kommentar „Antwort auf:“, ist das nur der Zusammenhang. Eingeordnet wird allein der Text hinter „Antwort:“.
- Die Kommentare sind nummeriert. Gib jede Nummer genau einmal zurück, keine anderen Nummern.
"""


class Einordnung(BaseModel):
    nr: int = Field(description="Nummer des Kommentars im Stapel")
    kategorie: Kategorie


class FilterOut(BaseModel):
    """Ausgabe des Modells: je Kommentar des Stapels eine Einordnung."""

    labels: list[Einordnung] = Field(description="Je Nummer genau ein Eintrag")


# deps = Zahl der Kommentare im Stapel
agent: Agent[int, FilterOut] = Agent(
    output_type=FilterOut, instructions=INSTRUCTIONS, deps_type=int, retries=RETRIES, defer_model_check=True
)


@agent.output_validator
def check_output(ctx: RunContext[int], out: FilterOut) -> FilterOut:
    """Jede Nummer 1..n genau einmal, keine fremden; sonst schreibt das Modell neu."""
    n = ctx.deps
    numbers = [e.nr for e in out.labels]
    errors = []
    missing = [i for i in range(1, n + 1) if i not in numbers]
    if missing:
        errors.append(f"Es fehlen die Nummern {missing}.")
    double = sorted({i for i in numbers if numbers.count(i) > 1})
    if double:
        errors.append(f"Mehrfach vergeben sind die Nummern {double}.")
    foreign = sorted({i for i in numbers if not 1 <= i <= n})
    if foreign:
        errors.append(f"Diese Nummern gibt es nicht: {foreign}.")
    if errors:
        raise ModelRetry(" ".join(errors) + f" Gib jede Nummer von 1 bis {n} genau einmal zurück.")
    return out


# -- Code-Teile: Text an das Modell ----------------------------------------------------------------------------------


def clean(text: str, limit: int) -> str:
    """Ohne Erwähnungen am Anfang (das sind Namen), Leerraum zu einem Leerzeichen, auf limit Zeichen gekürzt."""
    return " ".join(rules.strip_mentions(text).split())[:limit]


def render(video: Video, batch: list[Comment], by_id: dict[str, Comment], summary: Summary | None = None) -> str:
    """Text eines Stapels: Titel, Kurzfassung (falls vorhanden) und die Kommentare nummeriert ab 1,
    ohne IDs und ohne Namen."""
    lines = [f"Video: {video.title}"]
    if summary:
        lines.append(f"Inhalt des Videos: {' '.join(summary.summary.split())}")
    lines += ["", "Kommentare:"]
    for nr, c in enumerate(batch, 1):
        parent = by_id.get(c.parent_id) if c.parent_id else None
        if parent:
            lines.append(f"[{nr}] Antwort auf: {clean(parent.text, PARENT_CHARS)}")
            lines.append(f"    Antwort: {clean(c.text, TEXT_CHARS)}")
        else:
            lines.append(f"[{nr}] {clean(c.text, TEXT_CHARS)}")
    return "\n".join(lines)


# -- Ablauf ----------------------------------------------------------------------------------------------------------


async def classify_async(
    video: Video,
    todo: list[Comment],
    by_id: dict[str, Comment],
    model: Any = None,
    summary: Summary | None = None,
    batch_size: int = 25,
    on_batch: Callable[[list[Label]], None] | None = None,
) -> list[Label]:
    """Ordnet die Kommentare in todo ein, Stapel für Stapel nacheinander. by_id enthält alle Kommentare des
    Videos (für den Eltern-Kommentar einer Antwort). on_batch bekommt nach jedem Stapel dessen Labels.
    Kommentare, die das Modell auch einzeln nicht gültig einordnet, bleiben ohne Label."""
    if batch_size < 1:
        raise ValueError("batch_size muss mindestens 1 sein.")
    if not todo:
        return []
    model = model or config.make_model()
    settings = config.model_settings()

    async def run(batch: list[Comment]) -> list[Label]:
        try:
            result = await agent.run(
                render(video, batch, by_id, summary), model=model, deps=len(batch), model_settings=settings
            )
        except UnexpectedModelBehavior:  # pydantic-ai gibt auf: halbieren, einzeln aufgeben
            if len(batch) == 1:
                return []
            half = len(batch) // 2
            return await run(batch[:half]) + await run(batch[half:])
        return [
            Label(comment_id=batch[e.nr - 1].id, category=Category(e.kategorie), source=LabelSource.MODELL)
            for e in sorted(result.output.labels, key=lambda e: e.nr)
        ]

    labels: list[Label] = []
    for start in range(0, len(todo), batch_size):
        done = await run(todo[start:start + batch_size])
        labels += done
        if on_batch:
            on_batch(done)
    return labels


def classify(
    video: Video,
    todo: list[Comment],
    by_id: dict[str, Comment],
    model: Any = None,
    summary: Summary | None = None,
    batch_size: int = 25,
    on_batch: Callable[[list[Label]], None] | None = None,
) -> list[Label]:
    """Synchrone Hülle um classify_async."""
    return asyncio.run(
        classify_async(video, todo, by_id, model=model, summary=summary, batch_size=batch_size, on_batch=on_batch)
    )


def label_video(
    vid: str, store: Store, model: Any = None, batch_size: int = 25, limit: int | None = None
) -> tuple[int, int]:
    """Ordnet die Kommentare eines Videos aus der Ablage ein, die noch kein Label haben, und hängt die Labels
    nach jedem Stapel an. Ein abgebrochener Lauf setzt beim nächsten Aufruf dort fort.
    limit begrenzt die Zahl der Kommentare (Probelauf). Rückgabe: (neu eingeordnet, weiterhin ohne Label)."""
    video = store.load_video(vid)
    if video is None:
        raise ValueError(f"Video {vid} liegt nicht in der Ablage.")
    comments = store.load_comments(vid)
    open_ = rules.needs_model(comments, store.load_labels(vid))
    todo = open_ if limit is None else open_[:limit]
    labels = classify(
        video,
        todo,
        {c.id: c for c in comments},
        model=model,
        summary=store.load_summary(vid),
        batch_size=batch_size,
        on_batch=lambda done: store.append_labels(vid, done),
    )
    return len(labels), len(open_) - len(labels)
