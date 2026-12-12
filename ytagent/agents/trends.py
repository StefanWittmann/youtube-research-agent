"""Themen-Agent der Kanal-Beobachtung: bündelt die Titel der Ausreißer zu Themen.

Das Modell sieht nur nummerierte Titel, keine Zahlen und keine Kanäle. Code prüft, dass jede Nummer genau einmal
vorkommt, und rechnet alles Weitere (ytagent.beobachtung). Scheitert die Bündelung, bleiben die Ausreißer
ungebündelt; geraten wird nicht.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import UnexpectedModelBehavior

from .. import config

INSTRUCTIONS = """\
Du bekommst nummerierte Titel von YouTube-Videos, die auf ihrem Kanal gerade deutlich besser laufen als sonst.
Bündle sie nach dem konkreten Gegenstand: dasselbe Produkt, Modell, Werkzeug, dieselbe Technik oder dieselbe Frage.
Bündle nicht nach breiten Feldern wie „KI“, „lokale KI“ oder „Programmieren“. Ein Video, das zu keinem anderen
passt, bekommt ein eigenes Thema. Jede Nummer kommt in genau einem Thema vor.
titel: kurz, auf Deutsch, nennt den Gegenstand (z. B. „Claude Code ohne Abo mit kostenlosen Modellen“).
"""


class Thema(BaseModel):
    titel: str
    nummern: list[int]


class Buendel(BaseModel):
    themen: list[Thema]


agent: Agent[int, Buendel] = Agent(output_type=Buendel, deps_type=int, instructions=INSTRUCTIONS, retries=2,
                                   defer_model_check=True)


@agent.output_validator
def check(ctx: RunContext[int], out: Buendel) -> Buendel:
    seen = [n for t in out.themen for n in t.nummern]
    want = set(range(1, ctx.deps + 1))
    missing, extra = sorted(want - set(seen)), sorted(set(seen) - want)
    twice = sorted({n for n in seen if seen.count(n) > 1})
    if missing or extra or twice or any(not t.nummern or not t.titel.strip() for t in out.themen):
        raise ModelRetry(f"Jede Nummer von 1 bis {ctx.deps} genau einmal, jedes Thema mit Titel und Nummern. "
                         f"Fehlend: {missing}; unbekannt: {extra}; doppelt: {twice}.")
    return out


def render(titles: list[str]) -> str:
    return "\n".join(f"{n}. {t}" for n, t in enumerate(titles, 1))


def group(titles: list[str], model: Any = None) -> list[tuple[str, list[int]]] | None:
    """Themen als (Titel, Indizes ab 0); None, wenn das Modell keine gültige Bündelung liefert."""
    if not titles:
        return []
    try:
        out = agent.run_sync(render(titles), deps=len(titles), model=model or config.make_model(),
                             model_settings=config.model_settings()).output
    except UnexpectedModelBehavior:
        return None
    return [(t.titel.strip(), [n - 1 for n in t.nummern]) for t in out.themen]
