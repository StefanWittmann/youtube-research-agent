"""Eigene Videos: die Liste der Videos des Besitzers, die täglich geladen und nachgeladen werden.

Die Liste liegt in der Ablage (`eigene.json`), nicht im Repo. Je Video: seit wann es in der Liste steht, wann zuletzt
geladen wurde und ob eine Auswertung mit dem Modell aussteht (neue Kommentare oder noch keine Zusammenfassung). So
kann der Zeitplan erst ohne Modell laden und das Modell nur starten, wenn es etwas auszuwerten gibt.
"""

from __future__ import annotations

from datetime import UTC, datetime

from .store import Store

NAME = "eigene.json"


def load(store: Store) -> list[dict]:
    return store.read_json(NAME, {"videos": []})["videos"]


def _save(store: Store, videos: list[dict]) -> None:
    store.write_json(NAME, {"videos": videos})


def add(store: Store, vid: str, now: datetime | None = None) -> bool:
    """Trägt ein Video ein; Rückgabe: ob es neu ist. Ob eine Auswertung aussteht, entscheidet das erste Laden."""
    videos = load(store)
    if any(v["id"] == vid for v in videos):
        return False
    videos.append({"id": vid, "seit": (now or datetime.now(UTC)).isoformat(timespec="seconds"), "geladen": "",
                   "auswerten": False})
    _save(store, videos)
    return True


def remove(store: Store, vid: str) -> bool:
    """Nimmt ein Video aus der Liste; die abgeholten Daten bleiben in der Ablage."""
    videos = load(store)
    rest = [v for v in videos if v["id"] != vid]
    _save(store, rest)
    return len(rest) < len(videos)


def mark(store: Store, vid: str, **felder) -> None:
    videos = load(store)
    for v in videos:
        if v["id"] == vid:
            v.update(felder)
    _save(store, videos)


def pending(store: Store) -> list[str]:
    """Videos, bei denen eine Auswertung mit dem Modell aussteht."""
    return [v["id"] for v in load(store) if v.get("auswerten")]


def note(store: Store, vid: str, views: int, comments: int, day: str) -> None:
    """Hält den Tagesstand eines Videos fest (ein Eintrag je Tag; ein zweiter Lauf am selben Tag ersetzt ihn)."""
    videos = load(store)
    for v in videos:
        if v["id"] == vid:
            rest = [e for e in v.get("verlauf", []) if e["tag"] != day]
            v["verlauf"] = rest + [{"tag": day, "aufrufe": views, "kommentare": comments}]
    _save(store, videos)


def _delta(n: int) -> str:
    return f"+{n}" if n > 0 else str(n) if n < 0 else "±0"


def stand(store: Store) -> tuple[str, str, list[tuple[str, int]]]:
    """Der Stand aller eigenen Videos: Betreff, Text und Zahlen-Kästen. Zuwachs gegen den Eintrag des Tages davor.
    Alle Zahlen kommen aus den Metadaten in der Ablage."""
    rows, views, comments, more = [], 0, 0, 0
    for v in load(store):
        video, log = store.load_video(v["id"]), v.get("verlauf", [])
        if not video or not log:
            continue
        now, before = log[-1], log[-2] if len(log) > 1 else None
        views, comments = views + now["aufrufe"], comments + now["kommentare"]
        more += now["aufrufe"] - before["aufrufe"] if before else 0
        since = f"seit {before['tag'][8:]}.{before['tag'][5:7]}." if before else "erster Stand"
        # Eine Zeile je Video statt einer breiten Tabelle: auf dem Telefon wurde die Titelspalte unlesbar schmal.
        views_txt = f"{now['aufrufe']} {'Aufruf' if now['aufrufe'] == 1 else 'Aufrufe'}"
        comments_txt = f"{now['kommentare']} {'Kommentar' if now['kommentare'] == 1 else 'Kommentare'}"
        if before:
            views_txt += f" ({_delta(now['aufrufe'] - before['aufrufe'])} {since})"
            comments_txt += f" ({_delta(now['kommentare'] - before['kommentare'])})"
        else:
            comments_txt += f" ({since})"
        rows.append(f"- [{video.title}](https://www.youtube.com/watch?v={video.id}): {views_txt}, {comments_txt}")
    text = "\n".join(["# Eigene Videos: Stand", "", *rows, ""])
    subject = f"Eigene Videos: {views} Aufrufe ({_delta(more)}), {comments} Kommentare"
    return subject, text, [("Videos", len(rows)), ("Aufrufe", views), ("Zuwachs Aufrufe", more), ("Kommentare", comments)]
