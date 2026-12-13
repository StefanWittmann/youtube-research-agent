"""Tests für rules, stats und report. Alle Testdaten sind erfunden."""

from datetime import datetime, timedelta, timezone

from ytagent.report import render_report
from ytagent.rules import code_labels, extract_links, needs_model
from ytagent.schemas import (
    Analysis, Answered, Category, Chapter, Comment, Label, LabelSource, Quote, Summary, Topic, Video,
)
from ytagent.stats import compute_stats

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
VID = "abcdefghijk"

VIDEO = Video(
    id=VID,
    title="Testvideo",
    channel="Testkanal",
    channel_id="UCkanal",
    published_at=T0,
    view_count=1234567,
    fetched_at=T0,
)


def comment(cid, text, *, likes=0, parent=None, owner=False, author="Zuschauer", channel=None, minutes=0):
    return Comment(
        id=cid,
        video_id=VID,
        parent_id=parent,
        author=author,
        author_channel_id=channel or f"UC{cid}",
        is_owner=owner,
        text=text,
        likes=likes,
        published_at=T0 + timedelta(minutes=minutes),
    )


def label(cid, category):
    return Label(comment_id=cid, category=category, source=LabelSource.MODELL)


# -- rules -------------------------------------------------------------------------------------------------------------


def test_code_labels_leer():
    comments = [
        comment("a", "🔥🔥🔥"),
        comment("b", "@irgendwer 👍", parent="a"),
        comment("c", ""),
        comment("d", "  !!! ... ???  "),
        comment("e", "@eins @zwei ❤️", parent="a"),
    ]
    labels = code_labels(comments)
    assert [lb.comment_id for lb in labels] == ["a", "b", "c", "d", "e"]
    assert all(lb.category == Category.LEER and lb.source == LabelSource.CODE and lb.reason for lb in labels)


def test_code_labels_text_bleibt_ohne_label():
    comments = [
        comment("a", "k"),
        comment("b", "7"),
        comment("c", "👍 ok"),
        comment("d", "@irgendwer ja", parent="a"),
        comment("e", "Ä"),
        comment("f", "谢谢"),
    ]
    assert code_labels(comments) == []


def test_code_labels_kanal():
    comments = [comment("a", "Gern geschehen", owner=True), comment("b", "", owner=True)]
    labels = code_labels(comments)
    assert [lb.category for lb in labels] == [Category.KANAL, Category.KANAL]
    assert all(lb.source == LabelSource.CODE and lb.reason for lb in labels)
    assert labels[0].reason != code_labels([comment("x", "")])[0].reason


def test_needs_model():
    comments = [comment("a", "🙈"), comment("b", "Wie lange dauert das?"), comment("c", "Hallo", owner=True)]
    labels = {lb.comment_id: lb for lb in code_labels(comments)}
    assert [c.id for c in needs_model(comments, labels)] == ["b"]


def test_extract_links():
    text = "Siehe https://example.org/seite?x=1, und (www.example.com/a). Kein Link: beispiel punkt de"
    assert extract_links(text) == ["https://example.org/seite?x=1", "www.example.com/a"]
    assert extract_links("ohne Adresse") == []


# -- stats -------------------------------------------------------------------------------------------------------------


def test_zaehlungen():
    comments = [
        comment("f1", "Frage eins", likes=3),
        comment("f2", "Frage zwei", likes=2, parent="f1"),
        comment("f3", "Frage drei", likes=1, parent="f1"),
        comment("b1", "Beitrag", likes=10),
        comment("d1", "Dank eins"),
        comment("d2", "Dank zwei", parent="b1"),
        comment("k1", "Antwort vom Kanal", parent="f1", owner=True),
        comment("l1", "🎉"),
        comment("u1", "noch offen"),
        comment("u2", "auch noch offen", parent="b1"),
    ]
    labels = {lb.comment_id: lb for lb in code_labels(comments)}
    for cid, cat in [
        ("f1", Category.FRAGE),
        ("f2", Category.FRAGE),
        ("f3", Category.FRAGE),
        ("b1", Category.BEITRAG),
        ("d1", Category.DANK_LOB),
        ("d2", Category.DANK_LOB),
    ]:
        labels[cid] = label(cid, cat)
    labels["fremd"] = label("fremd", Category.FRAGE)  # Label ohne Kommentar zählt nicht

    stats = compute_stats(VIDEO, comments, labels, now=T0)

    assert stats.video_id == VID
    assert stats.created_at == T0
    assert (stats.comments_total, stats.top_level, stats.replies) == (10, 5, 5)
    assert stats.owner_comments == 1
    assert stats.unlabeled == 2
    assert stats.excluded_dank_lob == 2

    assert [cc.category for cc in stats.by_category][:2] == [Category.FRAGE, Category.DANK_LOB]
    assert [cc.total for cc in stats.by_category] == sorted((cc.total for cc in stats.by_category), reverse=True)
    by = {cc.category: cc for cc in stats.by_category}
    assert set(by) == {Category.FRAGE, Category.BEITRAG, Category.DANK_LOB, Category.KANAL, Category.LEER}
    assert (by[Category.FRAGE].total, by[Category.FRAGE].top_level, by[Category.FRAGE].replies) == (3, 1, 2)
    assert by[Category.FRAGE].likes == 6
    assert (by[Category.DANK_LOB].top_level, by[Category.DANK_LOB].replies) == (1, 1)
    assert by[Category.BEITRAG].likes == 10
    assert sum(cc.total for cc in stats.by_category) + stats.unlabeled == stats.comments_total


def test_zitate_reihenfolge_und_volle_laenge():
    comments = [
        comment("neu", "gleich viele Likes, neuer", likes=5, minutes=10),
        comment("alt", "gleich viele Likes, älter", likes=5, minutes=1),
        comment("top", "x" * 600, likes=9),
        comment("zeilen", "erste Zeile\n\nzweite\tZeile", likes=1),
        comment("antwort", "@jemand und wie geht das?", likes=0, parent="top"),
    ]
    labels = {c.id: label(c.id, Category.FRAGE) for c in comments}
    stats = compute_stats(VIDEO, comments, labels)

    assert [q.comment_id for q in stats.top_questions] == ["top", "alt", "neu", "zeilen", "antwort"]
    top = stats.top_questions[0]
    assert top.text == "x" * 600  # nicht gekürzt
    assert top.likes == 9
    assert top.url == f"https://www.youtube.com/watch?v={VID}&lc=top"
    assert stats.top_questions[3].text == "erste Zeile zweite Zeile"
    assert stats.top_questions[4].text == "und wie geht das?"

    assert [q.comment_id for q in compute_stats(VIDEO, comments, labels, top_n=2).top_questions] == ["top", "alt"]


def test_zitate_je_kategorie():
    comments = [comment("f", "Frage"), comment("b", "Beitrag"), comment("w", "Wunsch"), comment("k", "Kritik")]
    cats = [Category.FRAGE, Category.BEITRAG, Category.THEMENWUNSCH, Category.KRITIK]
    labels = {c.id: label(c.id, cat) for c, cat in zip(comments, cats)}
    stats = compute_stats(VIDEO, comments, labels)
    assert [q.comment_id for q in stats.top_questions] == ["f"]
    assert [q.comment_id for q in stats.top_contributions] == ["b"]
    assert [q.comment_id for q in stats.topic_wishes] == ["w"]


def test_zitate_dubletten():
    comments = [
        comment("a1", "Kommt ein zweiter Teil?", likes=1, channel="UCa"),
        comment("a2", "Kommt ein  zweiter Teil?\n", likes=4, channel="UCa"),
        comment("b1", "Kommt ein zweiter Teil?", likes=2, channel="UCb"),
    ]
    labels = {c.id: label(c.id, Category.FRAGE) for c in comments}
    stats = compute_stats(VIDEO, comments, labels)
    assert [q.comment_id for q in stats.top_questions] == ["a2", "b1"]
    assert stats.by_category[0].total == 3  # gezählt wird jeder Kommentar


def test_links():
    comments = [
        comment("b1", "Quelle: https://example.org/a und https://example.org/b"),
        comment("u1", "nochmal https://example.org/a, dazu www.example.net"),
        comment("s1", "Gewinn unter https://spam.example/jetzt"),
        comment("d1", "Danke! https://dank.example"),
        comment("k1", "Mehr dazu: https://kanal.example", owner=True),
        comment("k2", "ohne Label: https://kanal.example/zwei", owner=True),
        comment("f1", "Stimmt https://frage.example noch?"),
    ]
    labels = {
        "b1": label("b1", Category.BEITRAG),
        "s1": label("s1", Category.SPAM),
        "d1": label("d1", Category.DANK_LOB),
        "k1": label("k1", Category.KANAL),
        "f1": label("f1", Category.FRAGE),
    }
    stats = compute_stats(VIDEO, comments, labels)
    assert stats.links == ["https://example.org/a", "https://example.org/b", "www.example.net"]


def test_ohne_kommentare():
    stats = compute_stats(VIDEO, [], {})
    assert stats.comments_total == 0
    assert stats.by_category == []
    assert stats.links == []


# -- report ------------------------------------------------------------------------------------------------------------


def _beispiel():
    comments = [
        comment("f1", "Geht das auch offline?", likes=1500, author="Erika Musterfrau"),
        comment("w1", "@OttoNormal Bitte ein Video zu Backups", parent="f1", author="Hans Beispiel"),
        comment("b1", "Bei mir lief es erst nach einem Neustart, siehe https://example.org/tipp", author="Lieschen"),
        comment("d1", "Danke!", author="Dankbarer"),
        comment("d2", "Tolles Video", author="Lobender"),
        comment("d3", "Super", author="Dritter"),
        comment("l1", "👏👏", author="Klatscher"),
        comment("k1", "Gern!", parent="d1", owner=True, author="Testkanal-Team"),
        comment("u1", "noch nicht eingeordnet", author="Unbekannte"),
    ]
    labels = {lb.comment_id: lb for lb in code_labels(comments)}
    for cid, cat in [
        ("f1", Category.FRAGE),
        ("w1", Category.THEMENWUNSCH),
        ("b1", Category.BEITRAG),
        ("d1", Category.DANK_LOB),
        ("d2", Category.DANK_LOB),
        ("d3", Category.DANK_LOB),
    ]:
        labels[cid] = label(cid, cat)
    return comments, labels


def test_bericht_ohne_summary():
    comments, labels = _beispiel()
    stats = compute_stats(VIDEO, comments, labels)
    text = render_report(VIDEO, stats)

    assert text.startswith("# Testvideo\n")
    assert "Testkanal" in text and "01.01.2026" in text and "1.234.567" in text
    assert f"https://www.youtube.com/watch?v={VID}" in text
    assert "keine Zusammenfassung" in text
    for heading in ["## Zusammenfassung", "## Zahlen", "## Fragen", "## Themenwünsche", "## Brauchbare Beiträge"]:
        assert heading in text
    assert "## Genannte Links" in text and "https://example.org/tipp" in text

    # Hinweis auf nicht eingeordnete Kommentare, vor den Zahlen
    assert "1 von 9 Kommentaren sind noch nicht eingeordnet" in text
    assert "unvollständig" in text
    assert text.index("noch nicht eingeordnet") < text.index("## Zahlen")

    # Danke-Zahl, leere und Kanal-Kommentare
    assert "reine Danke- und Lob-Kommentare: 3 (33,3 %)" in text
    assert "nur Emojis und Zeichen): 1." in text
    assert "Kommentare des Kanals selbst: 1." in text
    assert "| Fragen | 1 | 1 | 0 | 1.500 | 11,1 % |" in text
    assert "| Themenwünsche | 1 | 0 | 1 | 0 | 11,1 % |" in text

    # Zitate mit Link, aber ohne Namen
    assert "„Geht das auch offline?“ (1.500 Likes" in text
    assert f"watch?v={VID}&lc=f1" in text
    assert "„Bitte ein Video zu Backups“" in text
    for c in comments:
        assert c.author not in text
    assert "OttoNormal" not in text


def test_bericht_mit_summary_und_ohne_hinweis():
    comments, labels = _beispiel()
    labels["u1"] = label("u1", Category.SONSTIGES)
    stats = compute_stats(VIDEO, comments, labels)
    summary = Summary(
        video_id=VID,
        summary="Das Video zeigt den Aufbau in drei Schritten.",
        key_points=["Erster Punkt", "Zweiter Punkt"],
        chapters=[Chapter(start=0, title="Einstieg"), Chapter(start=3725, title="Fazit")],
        created_at=T0,
    )
    text = render_report(VIDEO, stats, summary)
    assert "noch nicht eingeordnet" not in text
    assert "Das Video zeigt den Aufbau in drei Schritten." in text
    assert "- Erster Punkt" in text
    assert "[0:00]" in text and "[1:02:05]" in text and "Fazit" in text
    assert "keine Zusammenfassung" not in text


def test_bericht_leere_abschnitte():
    text = render_report(VIDEO, compute_stats(VIDEO, [], {}))
    assert "Es gibt keine Kommentare." in text
    assert "keine Fragen" in text
    assert "keine Themenwünsche" in text
    assert "keine brauchbaren Beiträge" in text
    assert "keine Links" in text
    assert "reine Danke- und Lob-Kommentare: 0 (0,0 %)" in text


def _thema(titel, ids, likes, answered=None, note=""):
    quotes = [Quote(comment_id=i, text=f"Zitat {i}", likes=likes, url=f"https://www.youtube.com/watch?v={VID}&lc={i}")
              for i in ids[:3]]
    return Topic(title=titel, comment_ids=ids, count=len(ids), likes=likes, answered=answered, answer_note=note,
                 quotes=quotes)


def test_bericht_mit_analyse():
    comments, labels = _beispiel()
    stats = compute_stats(VIDEO, comments, labels)
    analysis = Analysis(
        video_id=VID,
        question_topics=[
            _thema("Betrieb ohne Netz", ["f1", "f2", "f3"], 1500, Answered.NEIN, "Das Video nennt nur den Online-Betrieb."),
            _thema("Kosten", ["f4", "f5"], 7, Answered.JA, "Ab 2:10 nennt das Video die Preise."),
            _thema("Updates", ["f6"], 1, Answered.TEILWEISE, "Updates werden nur kurz erwähnt."),
            _thema("Einzelne Fragen", ["f7"], 0),
        ],
        wish_topics=[_thema("Backups", ["w1", "w2"], 12)],
        created_at=T0,
    )
    text = render_report(VIDEO, stats, None, analysis)

    order = ["## Zusammenfassung", "## Zahlen", "## Offene Fragen", "## Vom Video beantwortete Fragen",
             "## Themenwünsche", "## Brauchbare Beiträge", "## Genannte Links"]
    assert [text.index(h) for h in order] == sorted(text.index(h) for h in order)
    assert "## Fragen" not in text  # die Liste einzelner Zitate entfällt
    assert "„Geht das auch offline?“" not in text and "„Bitte ein Video zu Backups“" not in text
    assert text.count("## Themenwünsche") == 1

    offen = text[text.index("## Offene Fragen"):text.index("## Vom Video beantwortete Fragen")]
    assert "### Betrieb ohne Netz\n\n3 Fragen · 1.500 Likes · vom Video nicht beantwortet\n" in offen
    assert "Das Video nennt nur den Online-Betrieb." in offen
    assert f"- „Zitat f1“ (1.500 Likes, [zum Kommentar](https://www.youtube.com/watch?v={VID}&lc=f1))" in offen
    assert "### Updates\n\n1 Frage · 1 Like · vom Video teilweise beantwortet\n" in offen
    assert "### Einzelne Fragen\n\n1 Frage · 0 Likes · nicht geprüft, ob das Video das beantwortet\n" in offen
    assert "Kosten" not in offen

    beantwortet = text[text.index("## Vom Video beantwortete Fragen"):text.index("## Themenwünsche")]
    assert "- **Kosten** (2 Fragen): Ab 2:10 nennt das Video die Preise." in beantwortet
    assert "Zitat" not in beantwortet and "Betrieb ohne Netz" not in beantwortet

    wuensche = text[text.index("## Themenwünsche"):text.index("## Brauchbare Beiträge")]
    assert "### Backups\n\n2 Wünsche · 12 Likes\n" in wuensche
    assert "- „Zitat w1“ (12 Likes" in wuensche and "&lc=w2" in wuensche

    for c in comments:
        assert c.author not in text
    # der Rest des Berichts bleibt
    assert "| Fragen | 1 | 1 | 0 | 1.500 | 11,1 % |" in text and "https://example.org/tipp" in text


def test_bericht_mit_leerer_analyse():
    stats = compute_stats(VIDEO, [], {})
    text = render_report(VIDEO, stats, analysis=Analysis(video_id=VID, created_at=T0))
    assert "## Offene Fragen\n\nUnter den eingeordneten Kommentaren sind keine Fragen.\n" in text
    assert "## Vom Video beantwortete Fragen\n\nKein Thema" in text
    assert "## Themenwünsche\n\nUnter den eingeordneten Kommentaren sind keine Themenwünsche.\n" in text

    alles = Analysis(video_id=VID, question_topics=[_thema("Kosten", ["f4"], 0, Answered.JA, "Steht im Video.")],
                     created_at=T0)
    text = render_report(VIDEO, stats, analysis=alles)
    assert "## Offene Fragen\n\nDas Video beantwortet alle Themen, zu denen gefragt wurde.\n" in text
    assert "- **Kosten** (1 Frage): Steht im Video." in text


def test_analyse_zitate_kommen_vollstaendig_aus_der_ablage(tmp_path):
    from ytagent.store import Store

    store = Store(tmp_path)
    lang = "Ein langer Beitrag, " * 40  # über die frühere Grenze von 500 Zeichen
    store.append_comments(VID, [comment("f1", f"@Zuschauer {lang}", likes=3), comment("f2", "kurz", likes=1)])
    gekuerzt = _thema("Thema", ["f1", "f2", "weg"], 3)
    gekuerzt.quotes[0].text = lang[:499] + "…"
    store.save_analysis(Analysis(video_id=VID, question_topics=[gekuerzt], created_at=datetime(2026, 12, 13, tzinfo=timezone.utc)))

    quotes = store.load_analysis(VID).question_topics[0].quotes
    assert quotes[0].text == lang.strip()  # vollständig, Erwähnung entfernt
    assert quotes[1].text == "kurz"
    assert quotes[2].text == "Zitat weg"  # nicht mehr in der Ablage: gespeicherter Text bleibt
