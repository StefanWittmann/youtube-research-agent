"""Relevanz-Agent der Themensuche: beurteilt ein Video nur nach Kanal, Titel, Beschreibung und Sprachangabe.

Das Modell urteilt über Thema, Art und gesprochene Sprache. Zählen, Filtern nach Dauer, Alter und Kommentaren, die
Sprachregel und die Auswahl je Kanal sind Code (ytagent.themensuche). Scheitert das Urteil, bleibt das Video
unbeurteilt und fällt heraus; geraten wird nicht.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.exceptions import UnexpectedModelBehavior

from .. import config
from ..schemas import FoundVideo, Relevance

DESCRIPTION_CHARS = 1500

INSTRUCTIONS = """\
Du beurteilst ein YouTube-Video nur nach Kanal, Titel, Beschreibung und Sprachangabe, für eine Themensuche.

thema: Ist das Thema der Suche das Hauptthema des ganzen Videos?
- ja: Das Video dreht sich darum (z. B. ein gezielter Vergleich oder eine Entscheidungshilfe genau dazu).
- teilweise: ein Abschnitt in einem breiteren Video, Kurs oder Tutorial.
- nein: nur ein Stichwort, ein Nachbarthema oder gar nicht.
sachvideo: true bei einem erklärenden, vergleichenden oder praktischen Sachvideo; false bei Werbung, Musik,
Unterhaltung, Gaming oder einer reinen Produktvorstellung.
sprache: gesprochene Sprache des Videos als ISO-Code mit zwei Buchstaben (de, en, hi, tr, ...). Die Sprachangabe von
YouTube kann falsch sein. Achte auf Titel und Beschreibung, auch auf Hindi oder andere Sprachen in lateinischer
Schrift.
begruendung: ein Satz auf Deutsch.
"""


class Urteil(BaseModel):
    thema: Literal["ja", "teilweise", "nein"]
    sachvideo: bool
    sprache: str = Field(description="ISO-Code mit zwei Buchstaben, klein")
    begruendung: str


agent: Agent[None, Urteil] = Agent(output_type=Urteil, instructions=INSTRUCTIONS, retries=2, defer_model_check=True)


@agent.output_validator
def check(out: Urteil) -> Urteil:
    code = out.sprache.strip().lower()
    if not re.fullmatch(r"[a-z]{2}", code):
        raise ModelRetry(f"sprache muss ein ISO-Code mit zwei kleinen Buchstaben sein, nicht {out.sprache!r}.")
    return out.model_copy(update={"sprache": code})


def render(topic: str, v: FoundVideo) -> str:
    """Text an das Modell: Thema der Suche und die Angaben des Videos, ohne Zahlen."""
    return (f"Thema der Suche: {topic}\n\nKanal: {v.channel}\nTitel: {v.title}\n"
            f"Sprachangabe von YouTube: {v.language or 'keine'}\nBeschreibung:\n{v.description[:DESCRIPTION_CHARS]}")


async def judge_async(topic: str, videos: list[FoundVideo], model: Any = None,
                      on_video: Callable[[int, int], None] | None = None) -> list[FoundVideo]:
    """Beurteilt die Videos nacheinander. Rückgabe: dieselben Videos mit Urteil; gescheiterte ohne."""
    model = model or config.make_model()
    settings = config.model_settings()
    out = []
    for n, v in enumerate(videos, 1):
        try:
            u = (await agent.run(render(topic, v), model=model, model_settings=settings)).output
            v = v.model_copy(update={"relevance": Relevance(u.thema), "factual": u.sachvideo,
                                     "spoken_language": u.sprache, "reason": u.begruendung})
        except UnexpectedModelBehavior:
            pass
        out.append(v)
        if on_video:
            on_video(n, len(videos))
    return out


def judge(topic: str, videos: list[FoundVideo], model: Any = None,
          on_video: Callable[[int, int], None] | None = None) -> list[FoundVideo]:
    """Synchrone Hülle um judge_async."""
    return asyncio.run(judge_async(topic, videos, model=model, on_video=on_video))
