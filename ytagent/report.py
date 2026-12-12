"""Bericht als Markdown. Reine Formatierung von Video, Statistik, Zusammenfassung und Analyse; kein Modell."""

from __future__ import annotations

from .schemas import Analysis, Answered, Category, Quote, Summary, Topic, Video, VideoStats

_NAMES = {
    Category.FRAGE: "Fragen",
    Category.BEITRAG: "Beiträge",
    Category.THEMENWUNSCH: "Themenwünsche",
    Category.KRITIK: "Kritik",
    Category.DANK_LOB: "Danke und Lob",
    Category.SPAM: "Spam",
    Category.SONSTIGES: "Sonstiges",
    Category.LEER: "Leer oder nur Emojis",
    Category.KANAL: "Kommentare des Kanals",
}


def _num(n: int) -> str:
    """Ganze Zahl mit Tausenderpunkt."""
    return f"{n:,}".replace(",", ".")


def _pct(part: int, total: int) -> str:
    """Anteil in Prozent mit Komma."""
    share = 100 * part / total if total else 0.0
    return f"{share:.1f}".replace(".", ",") + " %"


def _time(seconds: float) -> str:
    s = int(seconds)
    h, m, s = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _quotes(quotes: list[Quote], empty: str) -> list[str]:
    if not quotes:
        return [empty]
    return [f"- „{q.text}“ ({_num(q.likes)} Likes, [zum Kommentar]({q.url}))" for q in quotes]


def _count(n: int, one: str, many: str) -> str:
    return f"{_num(n)} {one if n == 1 else many}"


def _topic(t: Topic, one: str, many: str, status: str = "") -> list[str]:
    """Ein Thema ausführlich: Titel, Zahl und Likes, Stand und Hinweis, Zitate mit Link."""
    facts = [_count(t.count, one, many), _count(t.likes, "Like", "Likes")] + ([status] if status else [])
    out = [f"### {t.title}", "", " · ".join(facts), ""]
    if t.answer_note:
        out += [t.answer_note, ""]
    return out + _quotes(t.quotes, "Keine Zitate.") + [""]


_OPEN_STATUS = {
    Answered.NEIN: "vom Video nicht beantwortet",
    Answered.TEILWEISE: "vom Video teilweise beantwortet",
    None: "nicht geprüft, ob das Video das beantwortet",
}


def _analysis(a: Analysis) -> list[str]:
    """Offene Fragen, beantwortete Fragen und Themenwünsche, je zu Themen gebündelt."""
    open_ = [t for t in a.question_topics if t.answered != Answered.JA]
    done = [t for t in a.question_topics if t.answered == Answered.JA]
    out = ["## Offene Fragen", ""]
    if not a.question_topics:
        out += ["Unter den eingeordneten Kommentaren sind keine Fragen.", ""]
    elif not open_:
        out += ["Das Video beantwortet alle Themen, zu denen gefragt wurde.", ""]
    for t in open_:
        out += _topic(t, "Frage", "Fragen", "Einzelfälle, nicht gegen das Video geprüft" if t.misc
                      else _OPEN_STATUS[t.answered])
    out += ["## Vom Video beantwortete Fragen", ""]
    if done:
        for t in done:
            note = f": {t.answer_note}" if t.answer_note else ""
            out.append(f"- **{t.title}** ({_count(t.count, 'Frage', 'Fragen')}){note}")
        out.append("")
    else:
        out += ["Kein Thema, zu dem gefragt wurde, ist als vom Video beantwortet eingestuft.", ""]
    out += ["## Themenwünsche", ""]
    if not a.wish_topics:
        out += ["Unter den eingeordneten Kommentaren sind keine Themenwünsche.", ""]
    for t in a.wish_topics:
        out += _topic(t, "Wunsch", "Wünsche")
    return out


def render_report(
    video: Video, stats: VideoStats, summary: Summary | None = None, analysis: Analysis | None = None
) -> str:
    """Bericht zu einem Video auf Deutsch, ohne Namen von Kommentierenden. Mit analysis stehen nach den Zahlen
    die gebündelten Themen statt der einzelnen Fragen und Themenwünsche."""
    url = f"https://www.youtube.com/watch?v={video.id}"
    total = stats.comments_total
    out: list[str] = [
        f"# {video.title}",
        "",
        f"Kanal: {video.channel} · Veröffentlicht: {video.published_at:%d.%m.%Y} · "
        f"Aufrufe: {_num(video.view_count)} · [Zum Video]({url})",
        "",
    ]

    if stats.unlabeled:
        out += [
            f"> **Achtung:** {_num(stats.unlabeled)} von {_num(total)} Kommentaren sind noch nicht eingeordnet. "
            "Die Zahlen je Kategorie und die Listen unten sind deshalb unvollständig.",
            "",
        ]

    out += ["## Zusammenfassung", ""]
    if summary is None:
        out += ["Für dieses Video liegt noch keine Zusammenfassung vor.", ""]
    else:
        out += [summary.summary, ""]
        if summary.key_points:
            out += ["### Kernaussagen", ""] + [f"- {p}" for p in summary.key_points] + [""]
        if summary.chapters:
            out += ["### Kapitel des Videos" if summary.chapters_from_video else "### Kapitel", ""]
            out += [f"- [{_time(ch.start)}]({url}&t={int(ch.start)}s) {ch.title}" for ch in summary.chapters]
            out += [""]

    out += [
        "## Zahlen",
        "",
        f"{_num(total)} Kommentare, davon {_num(stats.top_level)} oberste Kommentare und "
        f"{_num(stats.replies)} Antworten.",
        "",
    ]
    if stats.by_category or stats.unlabeled:
        out += [
            "| Kategorie | gesamt | oberste | Antworten | Likes | Anteil |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for cc in stats.by_category:
            out.append(
                f"| {_NAMES[cc.category]} | {_num(cc.total)} | {_num(cc.top_level)} | {_num(cc.replies)} "
                f"| {_num(cc.likes)} | {_pct(cc.total, total)} |"
            )
        if stats.unlabeled:
            out.append(
                f"| Noch nicht eingeordnet | {_num(stats.unlabeled)} | | | | {_pct(stats.unlabeled, total)} |"
            )
        out.append("")
    else:
        out += ["Es gibt keine Kommentare.", ""]

    empty = next((cc.total for cc in stats.by_category if cc.category == Category.LEER), 0)
    out += [
        f"- Nicht berücksichtigt, reine Danke- und Lob-Kommentare: {_num(stats.excluded_dank_lob)} "
        f"({_pct(stats.excluded_dank_lob, total)}).",
        f"- Nicht berücksichtigt, leere Kommentare (ohne Text oder nur Emojis und Zeichen): {_num(empty)}.",
        f"- Nicht berücksichtigt, Kommentare des Kanals selbst: {_num(stats.owner_comments)}.",
        "",
    ]

    if analysis is not None:
        out += _analysis(analysis)
    else:
        out += ["## Fragen", ""]
        out += _quotes(stats.top_questions, "Unter den eingeordneten Kommentaren sind keine Fragen.") + [""]
        out += ["## Themenwünsche", ""]
        out += _quotes(stats.topic_wishes, "Unter den eingeordneten Kommentaren sind keine Themenwünsche.") + [""]
    out += ["## Brauchbare Beiträge", ""]
    out += _quotes(stats.top_contributions, "Unter den eingeordneten Kommentaren sind keine brauchbaren Beiträge.") + [""]
    out += ["## Genannte Links", ""]
    out += [f"- <{link}>" for link in stats.links] or ["In den Kommentaren wurden keine Links genannt."]
    return "\n".join(out) + "\n"
