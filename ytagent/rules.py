"""Einordnung ohne Modell: nur, was sich an der Form eines Kommentars sicher erkennen lässt.

Ob ein Kommentar Dank, Frage oder Beitrag ist, entscheidet der Filter-Agent. Hier gibt es keine Wortlisten.
"""

from __future__ import annotations

import re

from .schemas import Category, Comment, Label, LabelSource

# Erwähnung: "@name". Davor darf kein Wortzeichen stehen, sonst wäre es eine Mail-Adresse.
_MENTION = re.compile(r"(?<![\w@])@([\w.\-·]+)")
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))  # YouTube setzt sie vor Erwähnungen
_LINK = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_LINK_END = ".,;:!?)]}>\"'»“”…"  # Satzzeichen, die am Ende an der Adresse kleben


def author_names(comments: list[Comment]) -> frozenset[str]:
    """Die Absender-Namen in Kleinbuchstaben und ohne "@", als Vorlage für strip_mentions."""
    return frozenset(n for c in comments if (n := c.author.strip().lstrip("@").lower()))


def strip_mentions(text: str, names: frozenset[str] = frozenset()) -> str:
    """Text ohne Erwähnungen ("@name"), gleich an welcher Stelle. Absender-Namen gehören nicht in Berichte.

    YouTube klebt das folgende Wort manchmal an den Namen ("@namehabe ich auch"). Mit names (aus author_names)
    fällt dann nur der bekannte Name weg, bei mehreren Wörtern auch der ganze Name; sonst fällt das ganze
    Wort hinter dem "@" weg.
    """
    text = text.translate(_INVISIBLE)
    for name in sorted((n for n in names if " " in n), key=len, reverse=True):  # Namen aus mehreren Wörtern
        text = re.sub("@" + re.escape(name), " ", text, flags=re.IGNORECASE)

    def drop(m: re.Match) -> str:
        token = m.group(1)
        for n in range(len(token) - 1, 0, -1):  # längster bekannter Name am Anfang, der Rest bleibt
            if token[:n].lower() in names:
                return " " + token[n:]
        return " "

    return _MENTION.sub(drop, text).strip()


def is_empty(text: str) -> bool:
    """Wahr, wenn ohne Erwähnungen kein Buchstabe und keine Ziffer bleibt (leer, nur Emojis, nur Satzzeichen)."""
    return not any(ch.isalnum() for ch in strip_mentions(text))


def code_labels(comments: list[Comment]) -> list[Label]:
    """Labels für Kanal-Kommentare und leere Kommentare. Alle anderen bleiben ohne Label."""
    labels: list[Label] = []
    for c in comments:
        if c.is_owner:
            category, reason = Category.KANAL, "is_owner"
        elif is_empty(c.text):
            category, reason = Category.LEER, "is_empty"
        else:
            continue
        labels.append(Label(comment_id=c.id, category=category, source=LabelSource.CODE, reason=reason))
    return labels


def needs_model(comments: list[Comment], labels: dict[str, Label]) -> list[Comment]:
    """Kommentare ohne Label; die gehen an den Filter-Agenten."""
    return [c for c in comments if c.id not in labels]


def extract_links(text: str) -> list[str]:
    """Web-Adressen im Text (http://, https:// oder www.), in der Reihenfolge des Auftretens."""
    links = []
    for m in _LINK.finditer(text):
        link = m.group(0).rstrip(_LINK_END)
        if "." in link:
            links.append(link)
    return links
