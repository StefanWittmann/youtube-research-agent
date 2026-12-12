"""Analyse-Agent: bündelt Fragen und Themenwünsche zu Themen und prüft, ob das Video die Fragen beantwortet.

Das Modell liefert nur Titel, Zuordnung der Nummern und das Urteil je Fragen-Thema. Nummerieren, Kürzen, Stücke,
Prüfen der Nummern, Zusammenführen, Zählen, Likes, Zitate und Sortierung sind Code. Keine Wortlisten für Sprache.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import UnexpectedModelBehavior

from .. import config
from ..schemas import Analysis, Answered, Category, Comment, Label, Summary, Topic, Transcript, Video
from ..rules import author_names
from ..stats import _top_quotes
from ..store import Store
from .filter import clean
from .summary import foreign_chars, mark, render

CHUNK = 60  # Kommentare je Aufruf beim Bündeln
MAX_TOPICS = 12  # Themen je Kategorie
TEXT_CHARS = 300  # Kürzung eines Kommentars
EXAMPLES = 5  # Beispiel-Fragen je Thema in Schritt 2
TRANSCRIPT_MAX = 40_000  # bis zu dieser Zeichenzahl geht das Transkript in Schritt 2, sonst die Summary
QUOTES = 3  # Zitate je Thema
RETRIES = 2  # Nachbesserungen je Aufruf

BUNDLE_INSTRUCTIONS = """\
Du bündelst Kommentare unter einem YouTube-Video zu Themen. Die Kommentare sind entweder Fragen der Zuschauer
oder Wünsche nach Videos und Themen; welche Art es ist, steht im Text.

Regeln:
- Ein Thema fasst die Kommentare zusammen, die dasselbe wissen oder sehen wollen.
- titel: kurzer deutscher Titel, der sagt, worum es geht. Auch bei fremdsprachigen Kommentaren deutsch.
- nummern: die Nummern der Kommentare dieses Themas.
- Höchstens 12 Themen.
- Die Kommentare sind nummeriert. Jede Nummer steht in genau einem Thema, keine anderen Nummern.
- Kommentare, die zu keinem anderen passen, kommen gemeinsam in ein Thema mit einem Sammeltitel wie
  „Einzelne Fragen“ oder „Einzelne Wünsche“; nur dieses Thema bekommt sammelthema = true.
- Stehen im Text „Vorhandene Themen“, verwende deren Titel wörtlich wieder, wo sie passen, und lege nur sonst
  ein neues Thema an.
- Der Titel beschreibt nur, was in den Kommentaren steht. Erfinde nichts dazu.
"""

ANSWER_INSTRUCTIONS = """\
Du prüfst, ob ein YouTube-Video die Fragen seiner Zuschauer beantwortet. Du bekommst den Inhalt des Videos und
nummerierte Themen mit Beispiel-Fragen.

Je Thema:
- nummer: die Nummer des Themas.
- beantwortet: ja, teilweise oder nein.
  - ja: nur, wenn das Video die Fragen dieses Themas inhaltlich beantwortet. Dass das Thema im Video vorkommt,
    reicht nicht.
  - teilweise: das Video beantwortet nur einen Teil der Fragen oder streift das Thema nur.
  - nein: das Video beantwortet die Fragen nicht.
  - Im Zweifel teilweise oder nein.
- hinweis: ein Satz auf Deutsch: wo das Video das Thema behandelt oder was fehlt.

Regeln:
- Urteile nur nach dem Videoinhalt, der im Text steht. Ergänze kein eigenes Wissen und erfinde nichts, was dort
  nicht steht.
- Gib jede Themen-Nummer genau einmal zurück, keine anderen Nummern.
"""


class Thema(BaseModel):
    titel: str = Field(description="Kurzer deutscher Titel des Themas")
    nummern: list[int] = Field(description="Nummern der Kommentare dieses Themas")
    sammelthema: bool = Field(default=False, description="true nur für das eine Sammelthema mit Einzelfällen")


class BundleOut(BaseModel):
    """Ausgabe beim Bündeln: die Themen eines Stücks."""

    themen: list[Thema] = Field(description="Höchstens 12 Themen; jede Nummer in genau einem Thema")


class Urteil(BaseModel):
    nummer: int = Field(description="Nummer des Themas")
    beantwortet: Literal["ja", "teilweise", "nein"]
    hinweis: str = Field(description="Ein Satz: wo das Video es behandelt oder was fehlt")


class AnswerOut(BaseModel):
    """Ausgabe von Schritt 2: je Thema ein Urteil."""

    urteile: list[Urteil] = Field(description="Je Themen-Nummer genau ein Eintrag")


@dataclass
class BundleDeps:
    n: int  # Zahl der Kommentare im Stück
    known: set[str]  # Schlüssel der Titel aus früheren Stücken


bundle_agent: Agent[BundleDeps, BundleOut] = Agent(
    output_type=BundleOut, instructions=BUNDLE_INSTRUCTIONS, deps_type=BundleDeps, retries=RETRIES,
    defer_model_check=True,
)

# deps = Zahl der Themen
answer_agent: Agent[int, AnswerOut] = Agent(
    output_type=AnswerOut, instructions=ANSWER_INSTRUCTIONS, deps_type=int, retries=RETRIES, defer_model_check=True
)


SAMMEL = "\x00sammelthema"  # Schlüssel des Sammelthemas; kann kein Titel sein


def _key(title: str) -> str:
    """Schlüssel zum Zusammenführen: ohne Rücksicht auf Groß/Klein und Leerraum."""
    return " ".join(title.split()).casefold()


def _number_errors(numbers: list[int], n: int) -> list[str]:
    """Jede Nummer 1..n genau einmal, keine fremden."""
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
        errors.append(f"Gib jede Nummer von 1 bis {n} genau einmal zurück.")
    return errors


def _script_errors(texts: list[str]) -> list[str]:
    foreign = foreign_chars(" ".join(texts))
    if not foreign:
        return []
    return [
        f"Die Ausgabe enthält fremde Schriftzeichen: {foreign!r}. "
        "Schreibe die betroffenen Stellen auf Deutsch in lateinischer Schrift neu."
    ]


@bundle_agent.output_validator
def check_bundle(ctx: RunContext[BundleDeps], out: BundleOut) -> BundleOut:
    """Nummern, Zahl der Themen, Titel; sonst schreibt das Modell neu."""
    errors = _number_errors([nr for t in out.themen for nr in t.nummern], ctx.deps.n)
    keys = {_key(t.titel) for t in out.themen}
    if "" in keys:
        errors.append("Mindestens ein Thema hat keinen Titel.")
    if len(keys) > MAX_TOPICS:  # über mehrere Stücke hinweg kürzt Code (siehe _bundle), nicht das Modell
        errors.append(f"Das sind {len(keys)} Themen. Erlaubt sind höchstens {MAX_TOPICS}; fasse Themen zusammen.")
    errors += _script_errors([t.titel for t in out.themen])
    if errors:
        raise ModelRetry(" ".join(errors))
    return out


@answer_agent.output_validator
def check_answer(ctx: RunContext[int], out: AnswerOut) -> AnswerOut:
    """Jede Themen-Nummer genau einmal, Hinweise in lateinischer Schrift; sonst schreibt das Modell neu."""
    errors = _number_errors([u.nummer for u in out.urteile], ctx.deps)
    errors += _script_errors([u.hinweis for u in out.urteile])
    if errors:
        raise ModelRetry(" ".join(errors))
    return out


# -- Code-Teile: Texte an das Modell ---------------------------------------------------------------------------------


def bundle_prompt(video: Video, kind: str, batch: list[Comment], titles: list[str]) -> str:
    """Text eines Stücks: Titel des Videos, Art, bisherige Themen-Titel und die Kommentare nummeriert ab 1,
    ohne IDs und ohne Namen."""
    lines = [f"Video: {video.title}", f"Art der Kommentare: {kind}", ""]
    if titles:
        lines.append(
            "Vorhandene Themen (Titel wörtlich wiederverwenden, wo sie passen; nur sonst ein neues Thema anlegen; "
            f"zusammen höchstens {MAX_TOPICS} Themen):"
        )
        lines += [f"- {t}" for t in titles] + [""]
    lines.append("Kommentare:")
    lines += [f"[{nr}] {clean(c.text, TEXT_CHARS)}" for nr, c in enumerate(batch, 1)]
    return "\n".join(lines)


def video_content(transcript: Transcript | None, summary: Summary | None) -> str | None:
    """Inhalt des Videos für Schritt 2: das Transkript mit Zeitmarken, wenn es kurz genug ist, sonst die Summary.
    None, wenn beides fehlt."""
    if transcript and transcript.segments:
        text = render(transcript.segments)
        if len(text) <= TRANSCRIPT_MAX:
            return f"Inhalt des Videos (Transkript mit Zeitmarken):\n{text}"
    if summary:
        lines = ["Inhalt des Videos (Zusammenfassung):", " ".join(summary.summary.split())]
        if summary.key_points:
            lines += ["Kernaussagen:", *(f"- {p}" for p in summary.key_points)]
        if summary.chapters:
            lines += ["Kapitel:", *(f"{mark(ch.start)} {ch.title}" for ch in summary.chapters)]
        return "\n".join(lines)
    return None


def answer_prompt(video: Video, content: str, topics: list[Topic], by_id: dict[str, Comment]) -> str:
    """Text für Schritt 2: Videoinhalt, dann je Thema Titel und bis zu EXAMPLES Fragen (die mit den meisten Likes)."""
    lines = [f"Video: {video.title}", "", content, "", "Themen:"]
    for nr, t in enumerate(topics, 1):
        lines.append(f"[{nr}] {t.title}")
        top = sorted((by_id[i] for i in t.comment_ids), key=lambda c: (-c.likes, c.published_at))[:EXAMPLES]
        lines += [f"    - {clean(c.text, TEXT_CHARS)}" for c in top]
    return "\n".join(lines)


# -- Ablauf ----------------------------------------------------------------------------------------------------------


async def _bundle(
    video: Video, kind: str, comments: list[Comment], model: Any, settings: Any, names: frozenset[str] = frozenset()
) -> list[Topic]:
    """Bündelt die Kommentare einer Kategorie in Stücken von CHUNK; Themen mit gleichem Titel werden
    zusammengeführt. Zahlen, Zitate und Sortierung kommen aus Code."""
    titles: dict[str, str] = {}  # Schlüssel -> Titel, wie er zuerst kam
    members: dict[str, list[Comment]] = {}
    for start in range(0, len(comments), CHUNK):
        batch = comments[start:start + CHUNK]
        result = await bundle_agent.run(
            bundle_prompt(video, kind, batch, list(titles.values())),
            model=model,
            deps=BundleDeps(n=len(batch), known=set(titles)),
            model_settings=settings,
        )
        for t in result.output.themen:
            if not t.nummern:
                continue
            key = SAMMEL if t.sammelthema else _key(t.titel)  # alle Sammelthemen laufen zusammen
            titles.setdefault(key, " ".join(t.titel.split()))
            members.setdefault(key, []).extend(batch[nr - 1] for nr in sorted(t.nummern))
    # Mehr als MAX_TOPICS über alle Stücke: Code legt die kleinsten Themen ins Sammelthema.
    regular = sorted((k for k in members if k != SAMMEL), key=lambda k: (-len(members[k]), -sum(c.likes for c in members[k])))
    if len(members) > MAX_TOPICS:
        for key in regular[MAX_TOPICS - 1:]:
            members.setdefault(SAMMEL, []).extend(members.pop(key))
        titles.setdefault(SAMMEL, f"Einzelne {kind}")
    topics = [
        Topic(
            title=titles[key],
            comment_ids=[c.id for c in cs],
            count=len(cs),
            likes=sum(c.likes for c in cs),
            quotes=_top_quotes(video, cs, QUOTES, names),
            misc=key == SAMMEL,
        )
        for key, cs in members.items()
    ]
    topics.sort(key=lambda t: (t.misc, -t.count, -t.likes, t.title))  # Sammelthema ans Ende
    return topics


async def analyze_async(
    video: Video,
    comments: list[Comment],
    labels: dict[str, Label],
    transcript: Transcript | None = None,
    summary: Summary | None = None,
    model: Any = None,
    store: Store | None = None,
    force: bool = False,
) -> Analysis:
    """Bündelt Fragen und Themenwünsche zu Themen und prüft je Fragen-Thema, ob das Video es beantwortet.
    Mit store: vorhandene Analyse wiederverwenden (außer bei force) und das Ergebnis ablegen."""
    if store and not force:
        cached = store.load_analysis(video.id)
        if cached:
            return cached

    def of(category: Category) -> list[Comment]:
        return [c for c in comments if c.id in labels and labels[c.id].category == category]

    questions, wishes = of(Category.FRAGE), of(Category.THEMENWUNSCH)
    names = author_names(comments)  # damit Zitate keine Erwähnungen anderer Kommentierender tragen
    used = ""
    question_topics: list[Topic] = []
    wish_topics: list[Topic] = []
    if questions or wishes:
        model = model or config.make_model()
        settings = config.model_settings()
        used = model if isinstance(model, str) else getattr(model, "model_name", type(model).__name__)
        if questions:
            question_topics = await _bundle(video, "Fragen", questions, model, settings, names)
        if wishes:
            wish_topics = await _bundle(video, "Themenwünsche", wishes, model, settings, names)
        content = video_content(transcript, summary)
        checkable = [t for t in question_topics if not t.misc]  # ein Sammelthema hat keine gemeinsame Antwort
        if checkable and content:
            try:
                result = await answer_agent.run(
                    answer_prompt(video, content, checkable, {c.id: c for c in questions}),
                    model=model,
                    deps=len(checkable),
                    model_settings=settings,
                )
            except UnexpectedModelBehavior:  # Schritt 2 gescheitert: answered bleibt None
                pass
            else:
                for u in result.output.urteile:
                    topic = checkable[u.nummer - 1]
                    topic.answered = Answered(u.beantwortet)
                    topic.answer_note = " ".join(u.hinweis.split())

    analysis = Analysis(
        video_id=video.id,
        question_topics=question_topics,
        wish_topics=wish_topics,
        model=used,
        created_at=datetime.now(UTC),
    )
    if store:
        store.save_analysis(analysis)
    return analysis


def analyze(
    video: Video,
    comments: list[Comment],
    labels: dict[str, Label],
    transcript: Transcript | None = None,
    summary: Summary | None = None,
    model: Any = None,
    store: Store | None = None,
    force: bool = False,
) -> Analysis:
    """Synchrone Hülle um analyze_async."""
    return asyncio.run(
        analyze_async(video, comments, labels, transcript=transcript, summary=summary, model=model, store=store,
                      force=force)
    )
