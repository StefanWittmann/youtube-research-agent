"""Tests für den Analyse-Agenten. Kein echtes Modell: nur FunctionModel. Alle Testdaten sind erfunden."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pydantic_ai.models
import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ytagent import config
from ytagent.agents import analysis as mod
from ytagent.schemas import (
    Answered, Category, Chapter, Comment, Label, LabelSource, Summary, Transcript, TranscriptSegment, Video,
)
from ytagent.store import Store

pydantic_ai.models.ALLOW_MODEL_REQUESTS = False

NOW = datetime(2026, 12, 9, tzinfo=UTC)
VID = "abcdefghijk"


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch):
    """Ein Test ohne model-Argument darf nie ein echtes Modell bauen."""

    def fail(*a, **k):
        raise AssertionError("make_model darf im Test nicht aufgerufen werden")

    monkeypatch.setattr(config, "make_model", fail)
    monkeypatch.setattr(config, "model_settings", lambda *a, **k: {"temperature": 0.0})


def video() -> Video:
    return Video(id=VID, title="Brot backen ohne Hefe", channel="Backkanal", channel_id="UC1", published_at=NOW,
                 fetched_at=NOW)


def comment(i: int, text: str | None = None, likes: int = 0, parent: str | None = None) -> Comment:
    return Comment(id=f"Ugx{i:04d}", video_id=VID, parent_id=parent, author=f"@Autorin{i}",
                   author_channel_id=f"UCautor{i}", text=text or f"Erfundene Frage Nummer {i}?", likes=likes,
                   published_at=NOW + timedelta(minutes=i))


def labelled(cs: list[Comment], category: Category = Category.FRAGE) -> dict[str, Label]:
    return {c.id: Label(comment_id=c.id, category=category, source=LabelSource.MODELL) for c in cs}


def transcript(text: str = "Der Teig ruht zwölf Stunden im Kühlschrank.") -> Transcript:
    return Transcript(video_id=VID, language="de", generated=False, fetched_at=NOW,
                      segments=[TranscriptSegment(start=0, text="Willkommen."), TranscriptSegment(start=45, text=text)])


def numbers(prompt: str) -> list[int]:
    """Nummern der Kommentare oder Themen im Text an das Modell."""
    return [int(m) for m in re.findall(r"^\[(\d+)\]", prompt, flags=re.MULTILINE)]


def one_topic(prompt: str, call: int) -> list[dict]:
    return [{"titel": "Alles", "nummern": numbers(prompt)}]


def all_no(prompt: str, call: int) -> list[dict]:
    return [{"nummer": n, "beantwortet": "nein", "hinweis": "Das Video sagt dazu nichts."} for n in numbers(prompt)]


class Fake:
    """Zählt Aufrufe. bundle und answer bekommen (Text an das Modell, Nummer des Aufrufs ab 0) und liefern die
    Einträge der Ausgabe für Schritt 1 und Schritt 2."""

    def __init__(self, bundle: Callable[[str, int], list[dict]] = one_topic,
                 answer: Callable[[str, int], list[dict]] = all_no):
        self.bundle, self.answer = bundle, answer
        self.calls: list[list[ModelMessage]] = []
        self.kinds: list[str] = []  # je Aufruf: "bundle" oder "answer"
        self.model = FunctionModel(self._respond, model_name="fake-modell")

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls.append(messages)
        call = len(self.calls) - 1
        tool = info.output_tools[0]
        if "themen" in tool.parameters_json_schema["properties"]:
            self.kinds.append("bundle")
            args = {"themen": self.bundle(self.prompt(call), call)}
        else:
            self.kinds.append("answer")
            args = {"urteile": self.answer(self.prompt(call), call)}
        return ModelResponse(parts=[ToolCallPart(tool.name, args)])

    def prompt(self, call: int) -> str:
        return next(p.content for p in self.calls[call][0].parts if isinstance(p, UserPromptPart))

    def retry_text(self, call: int) -> str:
        """Nachbesserungs-Hinweis, der mit diesem Aufruf an das Modell ging."""
        part = next(p for p in self.calls[call][-1].parts if isinstance(p, ToolReturnPart))
        assert part.outcome == "retried"
        return str(part.content)


# -- Schritt 1: Bündeln ----------------------------------------------------------------------------------------------


def test_buendeln_zahlen_likes_zitate_aus_code():
    cs = [
        comment(1, "Wie lange muss der Teig ruhen?", likes=4),
        comment(2, "Geht das auch mit Dinkel?", likes=9),
        comment(3, "Reichen zwei Stunden Ruhezeit?", likes=1),
        comment(4, "Und über Nacht im Kühlschrank?", likes=7),
        comment(5, "Wie lange ruht er bei Kälte?", likes=2),
        comment(6, "Bitte ein Video zu Sauerteig"),
        comment(7, "Kein Label, zählt nicht"),
    ]
    labels = labelled(cs[:5]) | labelled(cs[5:6], Category.THEMENWUNSCH)

    def bundle(prompt: str, call: int) -> list[dict]:
        if "Art der Kommentare: Themenwünsche" in prompt:
            return [{"titel": "Sauerteig", "nummern": [1]}]
        return [{"titel": "Mehlsorten", "nummern": [2]}, {"titel": "  Ruhezeit  des Teigs ", "nummern": [5, 1, 4, 3]}]

    fake = Fake(bundle)
    a = mod.analyze(video(), cs, labels, model=fake.model)

    assert fake.kinds == ["bundle", "bundle"]  # ohne Transkript und Summary kein Schritt 2
    assert numbers(fake.prompt(0)) == [1, 2, 3, 4, 5]
    assert "Art der Kommentare: Fragen" in fake.prompt(0)
    assert [t.title for t in a.question_topics] == ["Ruhezeit des Teigs", "Mehlsorten"]  # count absteigend
    ruhe = a.question_topics[0]
    assert ruhe.comment_ids == ["Ugx0001", "Ugx0003", "Ugx0004", "Ugx0005"]
    assert (ruhe.count, ruhe.likes) == (4, 14)
    assert [q.comment_id for q in ruhe.quotes] == ["Ugx0004", "Ugx0001", "Ugx0005"]  # die 3 mit den meisten Likes
    assert ruhe.quotes[0].text == "Und über Nacht im Kühlschrank?"
    assert ruhe.quotes[0].url == f"https://www.youtube.com/watch?v={VID}&lc=Ugx0004"
    assert ruhe.answered is None and ruhe.answer_note == ""
    assert [(t.title, t.count, t.comment_ids) for t in a.wish_topics] == [("Sauerteig", 1, ["Ugx0006"])]
    assert (a.video_id, a.model) == (VID, "fake-modell")
    assert a.created_at.tzinfo is not None


def test_sortierung_count_dann_likes_dann_titel():
    cs = [comment(1, likes=1), comment(2, likes=5), comment(3, likes=1), comment(4), comment(5)]
    fake = Fake(lambda p, c: [{"titel": "Zucker", "nummern": [1]}, {"titel": "Butter", "nummern": [3]},
                              {"titel": "Mehl", "nummern": [2]}, {"titel": "Salz", "nummern": [4, 5]}])
    a = mod.analyze(video(), cs, labelled(cs), model=fake.model)
    assert [t.title for t in a.question_topics] == ["Salz", "Mehl", "Butter", "Zucker"]


def test_fehlende_und_doppelte_nummer_loesen_nachbesserung_aus():
    cs = [comment(i) for i in range(1, 5)]
    answers = [
        [{"titel": "A", "nummern": [1, 2]}, {"titel": "B", "nummern": [3]}],  # 4 fehlt
        [{"titel": "A", "nummern": [1, 2, 3]}, {"titel": "B", "nummern": [3, 4, 9]}],  # 3 doppelt, 9 fremd
        [{"titel": "A", "nummern": [1, 2]}, {"titel": "B", "nummern": [3, 4]}],
    ]
    fake = Fake(lambda p, c: answers[c])
    a = mod.analyze(video(), cs, labelled(cs), model=fake.model)
    assert len(fake.calls) == 3
    assert "Es fehlen die Nummern [4]" in fake.retry_text(1)
    assert "Mehrfach vergeben sind die Nummern [3]" in fake.retry_text(2)
    assert "Diese Nummern gibt es nicht: [9]" in fake.retry_text(2)
    assert [t.count for t in a.question_topics] == [2, 2]


def test_mehr_als_12_themen_loest_nachbesserung_aus():
    cs = [comment(i) for i in range(1, 14)]
    fake = Fake(lambda p, c: [{"titel": f"Thema {n}", "nummern": [n]} for n in numbers(p)] if c == 0
                else one_topic(p, c))
    a = mod.analyze(video(), cs, labelled(cs), model=fake.model)
    assert len(fake.calls) == 2
    assert "13 Themen" in fake.retry_text(1) and "höchstens 12" in fake.retry_text(1)
    assert [t.count for t in a.question_topics] == [13]


def test_fremde_schriftzeichen_im_titel_loesen_nachbesserung_aus():
    cs = [comment(1), comment(2)]
    fake = Fake(lambda p, c: [{"titel": "Ruhezeit 时间" if c == 0 else "Ruhezeit", "nummern": [1, 2]}])
    a = mod.analyze(video(), cs, labelled(cs), model=fake.model)
    assert len(fake.calls) == 2
    assert "fremde Schriftzeichen" in fake.retry_text(1) and "时间" in fake.retry_text(1)
    assert a.question_topics[0].title == "Ruhezeit"


def test_stuecke_mit_wiederverwendung_und_zusammenfuehren():
    cs = [comment(i, likes=i) for i in range(1, 131)]

    def bundle(prompt: str, call: int) -> list[dict]:
        ns = numbers(prompt)
        if call == 0:
            return [{"titel": "Ruhezeit", "nummern": ns[:40]}, {"titel": "Mehlsorten", "nummern": ns[40:]}]
        if call == 1:  # anders geschrieben, dazu ein neues Thema
            return [{"titel": " ruhezeit ", "nummern": ns[:50]}, {"titel": "Backofen", "nummern": ns[50:]}]
        return [{"titel": "MEHLSORTEN", "nummern": ns}]

    fake = Fake(bundle)
    a = mod.analyze(video(), cs, labelled(cs), model=fake.model)

    assert fake.kinds == ["bundle"] * 3
    assert [len(numbers(fake.prompt(i))) for i in range(3)] == [60, 60, 10]
    assert "Vorhandene Themen" not in fake.prompt(0)
    assert "Vorhandene Themen" in fake.prompt(1) and "wörtlich" in fake.prompt(1)
    assert "- Ruhezeit\n- Mehlsorten\n" in fake.prompt(1)
    assert "- Ruhezeit\n- Mehlsorten\n- Backofen\n" in fake.prompt(2)
    assert [(t.title, t.count) for t in a.question_topics] == [("Ruhezeit", 90), ("Mehlsorten", 30), ("Backofen", 10)]
    assert sum(t.count for t in a.question_topics) == 130
    assert a.question_topics[1].comment_ids == [c.id for c in cs[40:60] + cs[120:]]
    assert a.question_topics[0].likes == sum(range(1, 41)) + sum(range(61, 111))
    assert [q.comment_id for q in a.question_topics[0].quotes] == ["Ugx0110", "Ugx0109", "Ugx0108"]


def test_stuecke_zusammen_hoechstens_12_themen():
    cs = [comment(i) for i in range(1, 63)]

    def bundle(prompt: str, call: int) -> list[dict]:
        ns = numbers(prompt)
        if call == 0:  # 12 Themen aus dem ersten Stück
            return [{"titel": f"Thema {k}", "nummern": ns[k * 5:k * 5 + 5]} for k in range(12)]
        return [{"titel": "Dreizehntes", "nummern": ns}]  # 2 Kommentare: das kleinste Thema

    fake = Fake(bundle)
    a = mod.analyze(video(), cs, labelled(cs), model=fake.model)
    assert len(fake.calls) == 2  # keine Nachbesserung: Code kürzt auf 12
    assert len(a.question_topics) == 12 and sum(t.count for t in a.question_topics) == 62
    last = a.question_topics[-1]  # die zwei kleinsten Themen liegen im Sammelthema am Ende
    assert last.misc and last.title == "Einzelne Fragen" and last.count == 7 and last.answered is None


def test_sammelthema_steht_am_ende_und_wird_nicht_geprueft():
    cs = [comment(i) for i in range(1, 11)]

    def bundle(prompt: str, call: int) -> list[dict]:
        ns = numbers(prompt)
        return [{"titel": "Vermischtes", "nummern": ns[:7], "sammelthema": True}, {"titel": "Thema A", "nummern": ns[7:]}]

    fake = Fake(bundle)
    a = mod.analyze(video(), cs, labelled(cs), transcript=transcript(), model=fake.model)
    assert [(t.title, t.misc) for t in a.question_topics] == [("Thema A", False), ("Vermischtes", True)]
    assert a.question_topics[0].answered is not None and a.question_topics[1].answered is None


def test_keine_fragen_und_wuensche_kein_aufruf():
    cs = [comment(1), comment(2)]
    a = mod.analyze(video(), cs, labelled(cs, Category.BEITRAG), transcript=transcript())  # make_model würde scheitern
    assert a.question_topics == [] and a.wish_topics == [] and a.model == ""


def test_nur_wuensche_kein_aufruf_fuer_fragen_und_kein_schritt_2():
    cs = [comment(1, "Bitte mehr zu Vollkorn")]
    fake = Fake()
    a = mod.analyze(video(), cs, labelled(cs, Category.THEMENWUNSCH), transcript=transcript(), model=fake.model)
    assert fake.kinds == ["bundle"]
    assert "Art der Kommentare: Themenwünsche" in fake.prompt(0)
    assert a.question_topics == [] and a.wish_topics[0].answered is None


def test_buendeln_scheitert_endgueltig_nichts_gespeichert(tmp_path):
    cs = [comment(1), comment(2)]
    store = Store(tmp_path)
    fake = Fake(lambda p, c: [{"titel": "Halb", "nummern": [1]}])
    with pytest.raises(UnexpectedModelBehavior):
        mod.analyze(video(), cs, labelled(cs), model=fake.model, store=store)
    assert len(fake.calls) == mod.RETRIES + 1
    assert store.load_analysis(VID) is None


def test_keine_ids_und_namen_im_text_und_kuerzung():
    cs = [
        comment(1, "@Autorin2   Wie lange\n\nmuss der Teig ruhen?", likes=3),
        comment(2, "z" * 299 + " " + "q" * 400, parent="Ugx0001"),
    ]
    fake = Fake()
    mod.analyze(video(), cs, labelled(cs), transcript=transcript(), model=fake.model)
    assert fake.kinds == ["bundle", "answer"]
    assert "[1] Wie lange muss der Teig ruhen?" in fake.prompt(0).splitlines()
    assert f"[2] {'z' * 299} " in fake.prompt(0).splitlines()  # 300 Zeichen: 299 z und ein Leerzeichen
    for i in range(2):
        prompt = fake.prompt(i)
        assert "q" not in prompt.split("zzz")[-1]
        for c in cs:
            assert c.id not in prompt
            assert c.author not in prompt and c.author.lstrip("@") not in prompt
            assert c.author_channel_id not in prompt
        assert VID not in prompt and "Backkanal" not in prompt and "UC1" not in prompt


# -- Schritt 2: Beantwortet das Video das? ---------------------------------------------------------------------------


def two_topics(prompt: str, call: int) -> list[dict]:
    ns = numbers(prompt)
    return [{"titel": "Ruhezeit", "nummern": ns[:-1]}, {"titel": "Mehlsorten", "nummern": ns[-1:]}]


def test_schritt_2_mit_transkript():
    cs = [comment(i, f"Frage {i} zur Ruhezeit?", likes=i) for i in range(1, 8)] + [comment(8, "Geht Dinkel?")]
    wish = comment(9, "Bitte ein Video zu Brötchen")
    answer = lambda p, c: [  # noqa: E731
        {"nummer": 2, "beantwortet": "nein", "hinweis": "Mehlsorten kommen  nicht vor."},
        {"nummer": 1, "beantwortet": "ja", "hinweis": "Ab 0:45 nennt das Video zwölf Stunden."},
    ]
    fake = Fake(two_topics, answer)
    a = mod.analyze(video(), cs + [wish], labelled(cs) | labelled([wish], Category.THEMENWUNSCH),
                    transcript=transcript(), summary=Summary(video_id=VID, summary="Kurzfassung.", created_at=NOW),
                    model=fake.model)

    assert fake.kinds == ["bundle", "bundle", "answer"]  # ein Aufruf für alle Themen
    prompt = fake.prompt(2)
    assert "Transkript mit Zeitmarken" in prompt and "Kurzfassung." not in prompt
    assert "[00:00 | 0 s] Willkommen." in prompt and "[00:45 | 45 s] Der Teig ruht zwölf Stunden" in prompt
    assert "[1] Ruhezeit" in prompt.splitlines() and "[2] Mehlsorten" in prompt.splitlines()
    # höchstens 5 Beispiel-Fragen je Thema, die mit den meisten Likes
    assert re.findall(r"^    - Frage (\d)", prompt, flags=re.MULTILINE) == ["7", "6", "5", "4", "3"]
    assert "    - Geht Dinkel?" in prompt.splitlines()
    assert "Brötchen" not in prompt  # Wünsche gehen nicht in Schritt 2

    ruhe, mehl = a.question_topics
    assert (ruhe.answered, ruhe.answer_note) == (Answered.JA, "Ab 0:45 nennt das Video zwölf Stunden.")
    assert (mehl.answered, mehl.answer_note) == (Answered.NEIN, "Mehlsorten kommen nicht vor.")
    assert a.wish_topics[0].answered is None


def test_schritt_2_mit_summary_statt_langem_transkript():
    cs = [comment(1), comment(2)]
    s = Summary(video_id=VID, summary="Das Video zeigt ein Brot\nmit Backpulver.", key_points=["Backpulver statt Hefe"],
                chapters=[Chapter(start=0, title="Zutaten"), Chapter(start=95, title="Backen")], created_at=NOW)
    fake = Fake()
    a = mod.analyze(video(), cs, labelled(cs), transcript=transcript("lang " * 9000), summary=s, model=fake.model)
    prompt = fake.prompt(1)
    assert "Transkript" not in prompt and "lang lang" not in prompt
    assert "Das Video zeigt ein Brot mit Backpulver." in prompt
    assert "- Backpulver statt Hefe" in prompt and "[01:35 | 95 s] Backen" in prompt
    assert a.question_topics[0].answered is Answered.NEIN

    # kurzes Transkript fehlt, Summary da: ebenfalls die Summary
    other = Fake()
    mod.analyze(video(), cs, labelled(cs), summary=s, model=other.model)
    assert "Zusammenfassung" in other.prompt(1)


def test_schritt_2_entfaellt_ohne_transkript_und_summary():
    cs = [comment(1), comment(2)]
    for t in (None, transcript("lang " * 9000)):  # zu langes Transkript ohne Summary zählt wie keines
        fake = Fake()
        a = mod.analyze(video(), cs, labelled(cs), transcript=t, model=fake.model)
        assert fake.kinds == ["bundle"]
        assert a.question_topics[0].answered is None


def test_schritt_2_nachbesserung_bei_nummern_und_schriftzeichen():
    cs = [comment(1), comment(2)]
    answers = [
        [{"nummer": 1, "beantwortet": "ja", "hinweis": "Steht im Video."}],  # 2 fehlt
        [{"nummer": 1, "beantwortet": "ja", "hinweis": "Steht im Видео."},
         {"nummer": 2, "beantwortet": "teilweise", "hinweis": "Nur gestreift."}],
        [{"nummer": 1, "beantwortet": "ja", "hinweis": "Steht im Video."},
         {"nummer": 2, "beantwortet": "teilweise", "hinweis": "Nur gestreift."}],
    ]
    fake = Fake(two_topics, lambda p, c: answers[c - 1])
    a = mod.analyze(video(), cs, labelled(cs), transcript=transcript(), model=fake.model)
    assert fake.kinds == ["bundle", "answer", "answer", "answer"]
    assert "Es fehlen die Nummern [2]" in fake.retry_text(2)
    assert "fremde Schriftzeichen" in fake.retry_text(3)
    assert {t.answered for t in a.question_topics} == {Answered.JA, Answered.TEILWEISE}


def test_schritt_2_scheitert_answered_bleibt_none(tmp_path):
    cs = [comment(1), comment(2)]
    store = Store(tmp_path)
    fake = Fake(two_topics, lambda p, c: [{"nummer": 1, "beantwortet": "ja", "hinweis": "Steht im Video."}])
    a = mod.analyze(video(), cs, labelled(cs), transcript=transcript(), model=fake.model, store=store)
    assert fake.kinds == ["bundle"] + ["answer"] * (mod.RETRIES + 1)
    assert [t.title for t in a.question_topics] == ["Mehlsorten", "Ruhezeit"]
    assert all(t.answered is None and t.answer_note == "" for t in a.question_topics)
    assert store.load_analysis(VID) == a  # die Analyse wird trotzdem geliefert und abgelegt


def test_unbekanntes_urteil_ist_ungueltig():
    cs = [comment(1)]
    fake = Fake(answer=lambda p, c: [{"nummer": 1, "beantwortet": "vielleicht", "hinweis": "Unklar."}])
    a = mod.analyze(video(), cs, labelled(cs), transcript=transcript(), model=fake.model)
    assert a.question_topics[0].answered is None


# -- Ablage ----------------------------------------------------------------------------------------------------------


def test_ablage_und_force(tmp_path):
    cs = [comment(1), comment(2)]
    store = Store(tmp_path)
    fake = Fake()
    first = mod.analyze(video(), cs, labelled(cs), transcript=transcript(), model=fake.model, store=store)
    assert len(fake.calls) == 2
    assert store.load_analysis(VID) == first

    again = mod.analyze(video(), cs, labelled(cs), transcript=transcript(), store=store)  # ohne Modell: aus Ablage
    assert again == first and len(fake.calls) == 2

    other = Fake(lambda p, c: [{"titel": "Neu gebündelt", "nummern": numbers(p)}])
    forced = mod.analyze(video(), cs, labelled(cs), transcript=transcript(), model=other.model, store=store,
                         force=True)
    assert len(other.calls) == 2
    assert forced.question_topics[0].title == "Neu gebündelt"
    assert store.load_analysis(VID) == forced


def test_anleitungen():
    assert "Höchstens 12 Themen" in mod.BUNDLE_INSTRUCTIONS and mod.MAX_TOPICS == 12
    assert "wörtlich" in mod.BUNDLE_INSTRUCTIONS
    for word in ("ja: nur, wenn", "Im Zweifel teilweise oder nein", "erfinde nichts"):
        assert word in mod.ANSWER_INSTRUCTIONS
