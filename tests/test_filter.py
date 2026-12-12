"""Tests für den Filter-Agenten. Kein echtes Modell: nur FunctionModel."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime

import pydantic_ai.models
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ytagent import config
from ytagent.agents import filter as mod
from ytagent.schemas import Category, Comment, Label, LabelSource, Summary, Video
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


def comment(i: int, text: str | None = None, parent: str | None = None) -> Comment:
    return Comment(id=f"Ugx{i:04d}", video_id=VID, parent_id=parent, author=f"@Autorin{i}",
                   author_channel_id=f"UCautor{i}", text=text or f"Erfundener Kommentar Nummer {i}",
                   published_at=NOW)


def comments(n: int) -> list[Comment]:
    return [comment(i) for i in range(n)]


def index(cs: list[Comment]) -> dict[str, Comment]:
    return {c.id: c for c in cs}


def numbers(prompt: str) -> list[int]:
    """Nummern der Kommentare im Text an das Modell."""
    return [int(m) for m in re.findall(r"^\[(\d+)\]", prompt, flags=re.MULTILINE)]


def all_frage(prompt: str, call: int) -> list[dict]:
    return [{"nr": n, "kategorie": "frage"} for n in numbers(prompt)]


class Fake:
    """Zählt Aufrufe; answer(Text des Stapels, Nummer des Aufrufs ab 0) liefert die Einträge der Ausgabe."""

    def __init__(self, answer: Callable[[str, int], list[dict]] = all_frage):
        self.answer = answer
        self.calls: list[list[ModelMessage]] = []
        self.model = FunctionModel(self._respond, model_name="fake-modell")

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls.append(messages)
        call = len(self.calls) - 1
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"labels": self.answer(self.prompt(call), call)})])

    def prompt(self, call: int) -> str:
        """Text des Nutzers im Aufruf mit dieser Nummer (ab 0)."""
        return next(p.content for p in self.calls[call][0].parts if isinstance(p, UserPromptPart))

    def retry_text(self, call: int) -> str:
        """Nachbesserungs-Hinweis, der mit diesem Aufruf an das Modell ging."""
        part = next(p for p in self.calls[call][-1].parts if isinstance(p, ToolReturnPart))
        assert part.outcome == "retried"
        return str(part.content)


def test_modell_kategorien():
    assert len(mod.MODEL_CATEGORIES) == 7
    assert set(mod.MODEL_CATEGORIES) == set(Category) - {Category.LEER, Category.KANAL}
    for c in mod.MODEL_CATEGORIES:  # eine Zeile je Kategorie in der Anleitung
        assert f"\n- {c.value}: " in mod.INSTRUCTIONS


def test_stapelung_und_labels():
    cs = comments(60)
    fake = Fake(lambda prompt, call: [{"nr": n, "kategorie": "beitrag" if n % 2 else "dank_lob"}
                                      for n in reversed(numbers(prompt))])
    seen: list[list[Label]] = []
    labels = mod.classify(video(), cs, index(cs), model=fake.model, on_batch=seen.append)
    assert len(fake.calls) == 3
    assert [numbers(fake.prompt(i)) for i in range(3)] == [list(range(1, 26)), list(range(1, 26)), list(range(1, 11))]
    assert [len(b) for b in seen] == [25, 25, 10]
    assert [lb.comment_id for lb in labels] == [c.id for c in cs]  # Nummer zurück auf die ID, Reihenfolge bleibt
    assert labels[0].category is Category.BEITRAG and labels[1].category is Category.DANK_LOB
    assert labels[25].category is Category.BEITRAG  # Nummer 1 des zweiten Stapels
    assert all(lb.source is LabelSource.MODELL and lb.reason == "" for lb in labels)


def test_nichts_zu_tun_ohne_modell():
    assert mod.classify(video(), [], {}) == []  # make_model würde den Test scheitern lassen


def test_eltern_kontext_nur_bei_antworten():
    top = comment(1, "Mein Sauerteig geht im Winter kaum auf.")
    reply = comment(2, "@Autorin1   Stell ihn\n\nauf die Heizung.", parent=top.id)
    orphan = comment(3, "Bei mir auch nicht.", parent="Ugx9999")  # Eltern-Kommentar nicht abgelegt
    fake = Fake()
    mod.classify(video(), [top, reply, orphan], index([top, reply, orphan]), model=fake.model)
    lines = fake.prompt(0).splitlines()
    assert "[1] Mein Sauerteig geht im Winter kaum auf." in lines
    assert "[2] Antwort auf: Mein Sauerteig geht im Winter kaum auf." in lines
    assert "    Antwort: Stell ihn auf die Heizung." in lines  # Leerraum zu einem Leerzeichen, Erwähnung weg
    assert "[3] Bei mir auch nicht." in lines
    assert fake.prompt(0).count("Antwort auf:") == 1


def test_eltern_kommentar_wird_auf_200_zeichen_gekuerzt():
    top = comment(1, "e" * 500)
    reply = comment(2, "Stimmt das wirklich?", parent=top.id)
    fake = Fake()
    mod.classify(video(), [reply], index([top, reply]), model=fake.model)
    assert numbers(fake.prompt(0)) == [1]  # nur die Antwort wird eingeordnet
    assert max(re.findall(r"e+", fake.prompt(0)), key=len) == "e" * 200


def test_keine_ids_und_namen_im_text():
    top = comment(1, "Wie lange muss der Teig ruhen?")
    reply = comment(2, "@Autorin1 Zwölf Stunden reichen.", parent=top.id)
    fake = Fake()
    mod.classify(video(), [top, reply], index([top, reply]), model=fake.model)
    prompt = fake.prompt(0)
    for c in (top, reply):
        assert c.id not in prompt
        assert c.author not in prompt and c.author.lstrip("@") not in prompt
        assert c.author_channel_id not in prompt
    assert VID not in prompt and "Backkanal" not in prompt and "UC1" not in prompt


def test_kuerzung_auf_600_zeichen():
    c = comment(1, "z" * 599 + " " + "q" * 400)
    fake = Fake()
    mod.classify(video(), [c], index([c]), model=fake.model)
    prompt = fake.prompt(0)
    assert f"[1] {'z' * 599} " in prompt
    assert "q" not in prompt.split("[1] ")[1]


def test_titel_und_kurzfassung_einmal_je_stapel():
    cs = comments(3)
    s = Summary(video_id=VID, summary="Das Video zeigt ein Brot\nmit Backpulver.", created_at=NOW)
    fake = Fake()
    mod.classify(video(), cs, index(cs), model=fake.model, summary=s, batch_size=2)
    for i in range(2):
        assert fake.prompt(i).count("Video: Brot backen ohne Hefe") == 1
        assert fake.prompt(i).count("Inhalt des Videos: Das Video zeigt ein Brot mit Backpulver.") == 1
    other = Fake()
    mod.classify(video(), cs, index(cs), model=other.model)
    assert "Inhalt des Videos" not in other.prompt(0)


def test_fehlende_nummer_loest_nachbesserung_aus():
    cs = comments(4)
    fake = Fake(lambda prompt, call: all_frage(prompt, call)[:3] if call == 0 else all_frage(prompt, call))
    labels = mod.classify(video(), cs, index(cs), model=fake.model)
    assert len(fake.calls) == 2
    assert "fehlen die Nummern [4]" in fake.retry_text(1)
    assert len(labels) == 4


def test_doppelte_nummer_loest_nachbesserung_aus():
    cs = comments(3)
    twice = [{"nr": 1, "kategorie": "frage"}, {"nr": 2, "kategorie": "kritik"}, {"nr": 2, "kategorie": "spam"},
             {"nr": 3, "kategorie": "frage"}]
    fake = Fake(lambda prompt, call: twice if call == 0 else all_frage(prompt, call))
    labels = mod.classify(video(), cs, index(cs), model=fake.model)
    assert len(fake.calls) == 2
    assert "Mehrfach vergeben sind die Nummern [2]" in fake.retry_text(1)
    assert [lb.category for lb in labels] == [Category.FRAGE] * 3


def test_fremde_nummer_loest_nachbesserung_aus():
    cs = comments(2)
    fake = Fake(lambda prompt, call: [*all_frage(prompt, call), {"nr": 7, "kategorie": "spam"}] if call == 0
                else all_frage(prompt, call))
    labels = mod.classify(video(), cs, index(cs), model=fake.model)
    assert len(fake.calls) == 2
    assert "Diese Nummern gibt es nicht: [7]" in fake.retry_text(1)
    assert len(labels) == 2


def without_broken(prompt: str, call: int) -> list[dict]:
    """Lässt immer den Kommentar aus, in dessen Zeile KAPUTT steht."""
    bad = [int(m) for m in re.findall(r"^\[(\d+)\] .*KAPUTT", prompt, flags=re.MULTILINE)]
    return [e for e in all_frage(prompt, call) if e["nr"] not in bad]


def test_endgueltiges_scheitern_halbiert_bis_zum_einzelnen_kommentar():
    cs = comments(8)
    cs[5] = comment(5, "KAPUTT dieser Kommentar bringt das Modell aus dem Tritt")
    fake = Fake(without_broken)
    seen: list[list[Label]] = []
    labels = mod.classify(video(), cs, index(cs), model=fake.model, on_batch=seen.append)
    assert [lb.comment_id for lb in labels] == [c.id for i, c in enumerate(cs) if i != 5]
    assert seen == [labels]  # ein Stapel, auch wenn er intern halbiert wurde
    tries = mod.RETRIES + 1
    # 8 scheitert, [0..3] gelingt, [4..7] scheitert, [4,5] scheitert, [4] gelingt, [5] scheitert, [6,7] gelingt
    assert len(fake.calls) == 4 * tries + 3
    assert [len(numbers(fake.prompt(i))) for i in (0, tries, tries + 1)] == [8, 4, 4]


def test_leer_und_kanal_kann_das_modell_nicht_vergeben():
    cs = comments(2)
    for bad in ("leer", "kanal", "unsinn"):
        fake = Fake(lambda prompt, call, bad=bad: [{"nr": n, "kategorie": bad} for n in numbers(prompt)])
        assert mod.classify(video(), cs, index(cs), model=fake.model) == []  # nie raten, keine Vorgabe-Kategorie
        assert len(fake.calls) == 3 * (mod.RETRIES + 1)  # Stapel und beide Hälften


def test_einstellungen_gehen_an_das_modell(monkeypatch):
    monkeypatch.setattr(config, "model_settings", lambda *a, **k: {"temperature": 0.0, "max_tokens": 123})
    seen = {}

    def respond(messages, info):
        seen.update(info.model_settings or {})
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"labels": [{"nr": 1, "kategorie": "spam"}]})])

    cs = comments(1)
    mod.classify(video(), cs, index(cs), model=FunctionModel(respond))
    assert seen["max_tokens"] == 123


# -- label_video -----------------------------------------------------------------------------------------------------


def filled_store(tmp_path, n: int = 10) -> tuple[Store, list[Comment]]:
    store = Store(tmp_path)
    store.save_video(video())
    cs = comments(n)
    store.append_comments(VID, cs)
    # zwei hat der Code schon eingeordnet
    store.append_labels(VID, [
        Label(comment_id=cs[0].id, category=Category.KANAL, source=LabelSource.CODE, reason="is_owner"),
        Label(comment_id=cs[1].id, category=Category.LEER, source=LabelSource.CODE, reason="is_empty"),
    ])
    return store, cs


def test_label_video_speichert_und_zaehlt(tmp_path):
    store, cs = filled_store(tmp_path)
    store.save_summary(Summary(video_id=VID, summary="Kurzfassung aus der Ablage.", created_at=NOW))
    fake = Fake()
    assert mod.label_video(VID, store, model=fake.model, batch_size=3) == (8, 0)
    assert [numbers(fake.prompt(i)) for i in range(3)] == [[1, 2, 3], [1, 2, 3], [1, 2]]
    assert "Kurzfassung aus der Ablage." in fake.prompt(0)
    labels = store.load_labels(VID)
    assert len(labels) == 10
    assert labels[cs[0].id].category is Category.KANAL  # Code-Labels bleiben
    assert all(labels[c.id].source is LabelSource.MODELL for c in cs[2:])
    again = Fake()
    assert mod.label_video(VID, store, model=again.model) == (0, 0)
    assert again.calls == []


def test_label_video_setzt_nach_abbruch_fort(tmp_path):
    store, cs = filled_store(tmp_path)

    def crash_on_third(prompt: str, call: int) -> list[dict]:
        if call == 2:
            raise RuntimeError("Verbindung weg")
        return all_frage(prompt, call)

    with pytest.raises(RuntimeError):
        mod.label_video(VID, store, model=Fake(crash_on_third).model, batch_size=3)
    assert set(store.load_labels(VID)) == {c.id for c in cs[:8]}  # zwei Stapel waren schon gespeichert
    fake = Fake(lambda prompt, call: [{"nr": n, "kategorie": "kritik"} for n in numbers(prompt)])
    assert mod.label_video(VID, store, model=fake.model, batch_size=3) == (2, 0)
    assert len(fake.calls) == 1 and numbers(fake.prompt(0)) == [1, 2]  # nur der Rest geht ans Modell
    labels = store.load_labels(VID)
    assert [labels[c.id].category for c in cs[2:]] == [Category.FRAGE] * 6 + [Category.KRITIK] * 2


def test_label_video_limit(tmp_path):
    store, cs = filled_store(tmp_path)
    fake = Fake()
    assert mod.label_video(VID, store, model=fake.model, limit=3) == (3, 5)
    assert len(fake.calls) == 1 and numbers(fake.prompt(0)) == [1, 2, 3]
    assert set(store.load_labels(VID)) == {c.id for c in cs[:5]}


def test_label_video_kaputter_kommentar_bleibt_ohne_label(tmp_path):
    store, cs = filled_store(tmp_path, n=6)
    broken = comment(99, "KAPUTT")
    store.append_comments(VID, [broken])
    assert mod.label_video(VID, store, model=Fake(without_broken).model) == (4, 1)
    assert broken.id not in store.load_labels(VID)


def test_label_video_ohne_video(tmp_path):
    with pytest.raises(ValueError):
        mod.label_video(VID, Store(tmp_path), model=Fake().model)
