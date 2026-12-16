"""Bericht per E-Mail versenden: eine Mail je Video, der Bericht steht als HTML im Text (kein Anhang), daneben
als reiner Text für Programme ohne HTML. Der Versand verlässt den Prozess; wer ihn auslöst, entscheidet der
Aufrufer: Wo ein Mensch am Terminal sitzt, wird vorher gefragt. Ohne Mensch (Auftrag über die Schnittstelle, Lauf
ohne Terminal) entscheidet MAIL_AUTO. Jeder Versand und jeder Fehlschlag steht in data/mail.jsonl.
"""

from __future__ import annotations

import html
import json
import re
import smtplib
from collections.abc import Callable
from datetime import UTC, datetime
from email.message import EmailMessage
from typing import Any

from .config import Settings
from .report import render_report
from .schemas import Category
from .stats import compute_stats
from .store import Store


class MailError(RuntimeError):
    """Versand nicht möglich: nicht eingerichtet, kein Bericht oder Fehler des Mail-Servers."""


def missing(settings: Settings) -> list[str]:
    """Die Umgebungsvariablen, die für den Versand noch fehlen."""
    need = {"MAIL_TO": settings.mail_to, "MAIL_USER": settings.mail_user, "MAIL_PASSWORD": settings.mail_password}
    return [name for name, value in need.items() if not value]


def ready(settings: Settings) -> bool:
    return not missing(settings)


# Mail-Programme lesen kaum Stylesheets, deshalb steht die Gestaltung an jedem Element selbst.
_FONT = "font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
_LINK = "color:#1a5fb4;text-decoration:underline"
_STYLE = {
    "h1": "font-size:22px;line-height:1.3;margin:0 0 8px;color:#111111",
    "h2": "font-size:18px;line-height:1.3;margin:32px 0 10px;padding-bottom:6px;border-bottom:1px solid #d9dde3;"
          "color:#111111",
    "h3": "font-size:15px;line-height:1.35;margin:22px 0 6px;color:#111111",
    "p": "margin:0 0 12px",
    "ul": "margin:0 0 14px;padding-left:20px",
    "li": "margin:0 0 7px",
    "note": "margin:0 0 16px;padding:10px 14px;background:#fff4d6;border-left:4px solid #c98a00;color:#3d2c00",
    "table": "border-collapse:collapse;margin:0 0 14px;font-size:14px",
    "th": "padding:6px 10px;border-bottom:2px solid #c3c9d1;color:#555b63;font-weight:600",
    "td": "padding:6px 10px;border-bottom:1px solid #e3e6ea",
}
_INLINE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)|&lt;(https?://\S+?)&gt;|\*\*(.+?)\*\*")


def _inline(text: str) -> str:
    """Eine Zeile des Berichts: Sonderzeichen entschärfen, dann Links und Fettdruck umsetzen."""

    def sub(m: re.Match[str]) -> str:
        if m[4] is not None:
            return f"<strong>{m[4]}</strong>"
        url = (m[2] or m[3]).replace('"', "%22")
        return f'<a href="{url}" style="{_LINK}">{m[1] or url}</a>'

    return _INLINE.sub(sub, html.escape(text, quote=False))


def to_html(markdown: str) -> str:
    """Setzt den Bericht in HTML um. Kennt genau die Formen, die report.py schreibt: Überschriften, Absätze,
    Listen, die Zahlentabelle, den Hinweis-Kasten, Links und Fettdruck. Alles andere bleibt ein Absatz."""
    out: list[str] = []
    block = ""  # die offene Liste oder Tabelle

    def close() -> None:
        nonlocal block
        if block:
            out.append(f"</{block}>")
            block = ""

    def open_(tag: str) -> None:
        nonlocal block
        if block != tag:
            close()
            out.append(f'<{tag} style="{_STYLE[tag]}">')
            block = tag

    for line in markdown.splitlines():
        if not line.strip():
            close()
        elif line.startswith("- "):
            open_("ul")
            out.append(f'<li style="{_STYLE["li"]}">{_inline(line[2:])}</li>')
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(c and not c.strip("-:") for c in cells):
                continue  # die Trennzeile unter dem Tabellenkopf
            tag = "td" if block == "table" else "th"
            open_("table")
            out.append("<tr>" + "".join(
                f'<{tag} style="{_STYLE[tag]};text-align:{"right" if i else "left"}">{_inline(c)}</{tag}>'
                for i, c in enumerate(cells)) + "</tr>")
        else:
            close()
            level = len(line) - len(line.lstrip("#"))
            if 1 <= level <= 3 and line[level:level + 1] == " ":
                out.append(f'<h{level} style="{_STYLE[f"h{level}"]}">{_inline(line[level + 1:])}</h{level}>')
            elif line.startswith("> "):
                out.append(f'<div style="{_STYLE["note"]}">{_inline(line[2:])}</div>')
            else:
                out.append(f'<p style="{_STYLE["p"]}">{_inline(line)}</p>')
    close()
    return "\n".join(out)


def _tiles(figures: list[tuple[str, int]]) -> str:
    """Die wichtigsten Zahlen als Reihe von Kästen; die Werte kommen aus stats.py."""
    # Kästen als inline-block: auf schmalen Bildschirmen brechen sie in die nächste Zeile um, statt über den Rand
    # zu laufen (eine Tabellenzeile tat das auf dem iPhone).
    box = ("display:inline-block;box-sizing:border-box;min-width:120px;margin:0 6px 6px 0;padding:10px 14px;"
           "background:#f3f5f8;border:1px solid #e3e6ea;text-align:center;vertical-align:top")
    boxes = "".join(
        f'<div style="{box}"><div style="font-size:20px;font-weight:700;color:#111111">'
        f'{f"{n:,}".replace(",", ".")}</div><div style="font-size:12px;color:#555b63">{html.escape(name)}</div></div>'
        for name, n in figures)
    return f'<div style="margin:14px 0 6px">{boxes}</div>'


def _page(title: str, report: str, figures: list[tuple[str, int]]) -> str:
    """Die ganze HTML-Mail: Titel und Kopfzeile des Berichts, die Zahlen-Kästen, dann der Rest des Berichts."""
    lines = report.splitlines()
    cut = next((i for i, line in enumerate(lines) if line.startswith(("## ", "> "))), len(lines))
    body = to_html("\n".join(lines[:cut])) + "\n" + _tiles(figures) + "\n" + to_html("\n".join(lines[cut:]))
    return (f'<!DOCTYPE html>\n<html lang="de"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{html.escape(title)}</title></head>\n"
            f'<body style="margin:0;padding:0;background:#ffffff">\n'
            f'<div style="max-width:720px;margin:0 auto;padding:20px 16px;{_FONT};font-size:15px;line-height:1.55;'
            f'color:#222222">\n{body}\n'
            f'<p style="margin:32px 0 0;padding-top:10px;border-top:1px solid #d9dde3;font-size:12px;color:#777d85">'
            f"Erstellt vom YouTube-Research-Agent. Alle Zahlen sind gezählt, nicht geschätzt.</p>\n"
            f"</div>\n</body></html>\n")


def build(store: Store, vid: str, settings: Settings) -> EmailMessage:
    """Die Mail zu einem Video: der Bericht als HTML, davor die wichtigsten Zahlen aus Code. Für Programme ohne
    HTML liegt derselbe Bericht als reiner Text bei. Kein Anhang."""
    video, comments = store.load_video(vid), store.load_comments(vid)
    if not video or not (comments or store.load_summary(vid)):  # ohne Kommentare trägt die Zusammenfassung den Bericht
        raise MailError("Zu diesem Video liegen weder Kommentare noch eine Zusammenfassung in der Ablage.")
    stats = compute_stats(video, comments, store.load_labels(vid))
    report = render_report(video, stats, store.load_summary(vid), store.load_analysis(vid))
    by = {c.category: c.total for c in stats.by_category}
    figures = [("Kommentare", stats.comments_total), ("Fragen", by.get(Category.FRAGE, 0)),
               ("Beiträge", by.get(Category.BEITRAG, 0)), ("Themenwünsche", by.get(Category.THEMENWUNSCH, 0)),
               ("Dank und Lob, nicht mitgezählt", stats.excluded_dank_lob)]
    if stats.unlabeled:
        figures.append(("ohne Einordnung", stats.unlabeled))
    head = (f"{video.channel}: {video.title}\nhttps://www.youtube.com/watch?v={video.id}\n\n"
            + " | ".join(f"{n} {name}" for name, n in figures) + "\n\n" + "-" * 60 + "\n\n")
    m = EmailMessage()
    m["From"] = f"{settings.mail_from_name} <{settings.mail_user}>" if settings.mail_from_name else settings.mail_user
    m["To"] = settings.mail_to
    m["Subject"] = f"YouTube-Bericht: {video.title}"[:200]
    m.set_content(head + report)
    m.add_alternative(_page(video.title, report, figures), subtype="html")
    return m


def _log(store: Store, vid: str, to: str, error: str = "") -> None:
    line = {"zeit": datetime.now(UTC).isoformat(timespec="seconds"), "video_id": vid, "an": to, "ok": not error}
    if error:
        line["fehler"] = error
    store.root.mkdir(parents=True, exist_ok=True)
    with (store.root / "mail.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def _send(store: Store, message: EmailMessage, log_id: str, settings: Settings, smtp: Callable[..., Any] | None) -> str:
    try:
        with (smtp or smtplib.SMTP)(settings.mail_host, settings.mail_port, timeout=60) as server:
            server.starttls()
            server.login(settings.mail_user, settings.mail_password)
            server.send_message(message)
    except (smtplib.SMTPException, OSError) as e:
        error = f"{type(e).__name__}: {e}"[:300].replace(settings.mail_password, "***")
        _log(store, log_id, settings.mail_to, error)
        raise MailError(f"Mail-Server meldet einen Fehler: {error}") from None
    _log(store, log_id, settings.mail_to)
    return settings.mail_to


def send_report(store: Store, vid: str, settings: Settings, smtp: Callable[..., Any] | None = None) -> str:
    """Sendet den Bericht an MAIL_TO und gibt die Empfänger-Adresse zurück. smtp nimmt in Tests eine Attrappe."""
    if miss := missing(settings):
        raise MailError("Mail-Versand ist nicht eingerichtet, es fehlt: " + ", ".join(miss))
    return _send(store, build(store, vid, settings), vid, settings, smtp)


def send_digest(store: Store, subject: str, markdown: str, figures: list[tuple[str, int]], settings: Settings,
                smtp: Callable[..., Any] | None = None, log_id: str = "nacht") -> str:
    """Sendet eine Übersicht (z. B. die Themen der Nacht) als HTML mit Zahlen-Kästen und als reinen Text."""
    if miss := missing(settings):
        raise MailError("Mail-Versand ist nicht eingerichtet, es fehlt: " + ", ".join(miss))
    m = EmailMessage()
    m["From"] = f"{settings.mail_from_name} <{settings.mail_user}>" if settings.mail_from_name else settings.mail_user
    m["To"] = settings.mail_to
    m["Subject"] = subject[:200]
    m.set_content(markdown)
    m.add_alternative(_page(subject, markdown, figures), subtype="html")
    return _send(store, m, log_id, settings, smtp)
