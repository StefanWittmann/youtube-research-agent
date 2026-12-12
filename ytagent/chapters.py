"""Kapitel aus der Videobeschreibung lesen. Kein Modell: YouTube selbst baut die Kapitel eines Videos aus den
Zeitmarken in der Beschreibung („0:00 Einstieg“), und hier gelten dieselben Regeln. Hat ein Video solche Kapitel,
übernimmt der Bericht sie, statt das Modell welche schreiben zu lassen; so sind sie bei jedem Lauf gleich.
"""

from __future__ import annotations

import re

from .schemas import Chapter

MIN_CHAPTERS = 3  # Regeln von YouTube: mindestens drei Marken, die erste bei 0:00, aufsteigend, je 10 Sekunden lang
MIN_SECONDS = 10

_TIME = r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})"
_EDGE = " \t-–—:|•*·.()[]"
_START = re.compile(rf"^[^\w\n]{{0,4}}{_TIME}(?![\d:])(.*)$")
_END = re.compile(rf"^(.*?)(?<![\d:]){_TIME}[^\w\n]{{0,2}}$")


def _seconds(h: str | None, m: str, s: str) -> float:
    return float(int(h or 0) * 3600 + int(m) * 60 + int(s))


def from_description(description: str | None, length: float = 0.0) -> list[Chapter]:
    """Die Kapitel aus der Beschreibung, oder eine leere Liste, wenn sie keine gültigen enthält.

    Gelesen werden Zeilen mit einer Zeitmarke am Anfang oder am Ende; der Rest der Zeile ist der Titel.
    length ist die Videolänge in Sekunden (0 = unbekannt); eine Marke dahinter macht die Liste ungültig.
    """
    found: list[Chapter] = []
    for line in (description or "").splitlines():
        line = line.strip()
        if m := _START.match(line):
            start, title = _seconds(m[1], m[2], m[3]), m[4]
        elif m := _END.match(line):
            start, title = _seconds(m[2], m[3], m[4]), m[1]
        else:
            continue
        title = title.strip(_EDGE)
        if title:
            found.append(Chapter(start=start, title=title))
    starts = [c.start for c in found]
    valid = (
        len(found) >= MIN_CHAPTERS
        and starts[0] == 0
        and all(b - a >= MIN_SECONDS for a, b in zip(starts, starts[1:]))
        and (not length or starts[-1] < length)
    )
    return found if valid else []
