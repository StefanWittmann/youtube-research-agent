"""Tests für den Zusammenfassungs-Agenten. Kein echtes Modell: nur FunctionModel."""

from __future__ import annotations

import re
from datetime import UTC, datetime

import pydantic_ai.models
import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ytagent import config
from ytagent.agents import summary as mod
from ytagent.schemas import Transcript, TranscriptSegment, Video
from ytagent.store import Store

pydantic_ai.models.ALLOW_MODEL_REQUESTS = False

NOW = datetime(2026, 12, 9, tzinfo=UTC)
GOOD = {
    "summary": "Das Video erklärt drei Käufe. " * 5,
    "key_points": ["Erste Aussage mit „Zitat“ und 10 % 🙂.", "Zweite Aussage."],
    "chapters": [{"start": 60, "title": "Zweiter Teil"}, {"start": 0, "title": "Einstieg"}],
}


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch):
    """Ein Test ohne model-Argument darf nie ein echtes Modell bauen."""

    def fail(*a, **k):
        raise AssertionError("make_model darf im Test nicht aufgerufen werden")

    monkeypatch.setattr(config, "make_model", fail)
    monkeypatch.setattr(config, "model_settings", lambda *a, **k: {"temperature": 0.0})


def video(duration: str = "PT10M") -> Video:
    return Video(id="abcdefghijk", title="Testvideo", channel="Kanal", channel_id="UC1", published_at=NOW,
                 duration=duration, fetched_at=NOW)


def transcript(n: int = 60, chars: int = 20, step: float = 5.0) -> Transcript:
    segs = [TranscriptSegment(start=i * step, text=f"s{i:05d} ".ljust(chars, "x")) for i in range(n)]
    return Transcript(video_id="abcdefghijk", language="de", generated=True, segments=segs, fetched_at=NOW)


class Fake:
    """Zählt Aufrufe und gibt die Antworten der Reihe nach zurück; die letzte gilt für alle weiteren."""

    def __init__(self, *answers: dict):
        self.answers = list(answers) or [GOOD]
        self.calls: list[list[ModelMessage]] = []
        self.model = FunctionModel(self._respond, model_name="fake-modell")

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls.append(messages)
        answer = self.answers[min(len(self.calls), len(self.answers)) - 1]
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    def prompt(self, call: int) -> str:
        """Text des Nutzers im Aufruf mit dieser Nummer (ab 0)."""
        return next(p.content for p in self.calls[call][0].parts if isinstance(p, UserPromptPart))

    def retry_text(self, call: int) -> str:
        """Nachbesserungs-Hinweis, der mit diesem Aufruf an das Modell ging."""
        # pydantic-ai 2.80: ModelRetry aus dem Prüfer kommt als ToolReturnPart mit outcome="retried" an
        part = next(p for p in self.calls[call][-1].parts if isinstance(p, ToolReturnPart))
        assert part.outcome == "retried"
        return str(part.content)


def test_kurzes_transkript_ein_aufruf():
    fake = Fake()
    before = datetime.now(UTC)
    s = mod.summarize(video(), transcript(), model=fake.model)
    assert len(fake.calls) == 1
    assert s.video_id == "abcdefghijk"
    assert s.model == "fake-modell"
    assert before <= s.created_at <= datetime.now(UTC)
    assert s.key_points == GOOD["key_points"]
    assert [(c.start, c.title) for c in s.chapters] == [(0, "Einstieg"), (60, "Zweiter Teil")]  # per Code sortiert


def test_zeitmarken_und_anleitung_im_text():
    fake = Fake()
    mod.summarize(video(), transcript(), model=fake.model)
    prompt = fake.prompt(0)
    assert prompt.count("[") == 10  # 60 Segmente zu 5 s, Marke alle 30 s
    assert "[00:00 | 0 s] s00000" in prompt
    assert "[01:30 | 90 s] s00018" in prompt
    assert "Testvideo" in prompt
    assert "Antworte auf Deutsch" in mod.INSTRUCTIONS and "Erfinde keine Namen" in mod.INSTRUCTIONS


def test_langes_transkript_stuecke_und_verdichtung():
    t = transcript(n=1000, chars=99, step=3.0)  # 100.000 Zeichen
    chunks = mod.split_segments(t.segments)
    assert len(chunks) == 3
    fake = Fake()
    s = mod.summarize(video("PT50M"), t, model=fake.model)
    assert len(fake.calls) == len(chunks) + 1
    assert "Teil 1" in fake.prompt(0) and "s00000" in fake.prompt(0)
    last = fake.prompt(3)
    assert "Verdichte" in last and "Teil 3" in last and "[01:00 | 60 s] Zweiter Teil" in last
    assert "s00000" not in last  # die Verdichtung bekommt kein Transkript mehr
    assert s.summary == GOOD["summary"].strip()


def test_stuecke_ueberlappen_und_schneiden_an_segmentgrenzen():
    segs = transcript(n=1000, chars=99).segments
    chunks = mod.split_segments(segs)
    pos = 0
    for i, chunk in enumerate(chunks):
        size = sum(len(s.text) + 1 for s in chunk)
        assert size <= mod.CHUNK_CHARS
        first = segs.index(chunk[0])
        assert chunk == segs[first:first + len(chunk)]  # ganze Segmente, lückenlos
        if i:
            overlap = sum(len(s.text) + 1 for s in segs[first:pos])
            assert 0 < overlap <= mod.OVERLAP_CHARS
            assert overlap > mod.OVERLAP_CHARS - 200
        pos = first + len(chunk)
    assert pos == len(segs)
    assert mod.split_segments(transcript(n=400, chars=99).segments) == [transcript(n=400, chars=99).segments]


def test_fremde_schriftzeichen_loesen_nachbesserung_aus():
    bad = {**GOOD, "summary": "Er hat die Aktie mit etwa 1 % Gewichtung持有 hält."}
    fake = Fake(bad, GOOD)
    s = mod.summarize(video(), transcript(), model=fake.model)
    assert len(fake.calls) == 2
    assert "持有" in fake.retry_text(1)
    assert not mod.foreign_chars(s.summary)


def test_fremde_schriftzeichen_erkennung():
    assert mod.foreign_chars("Größe „Zitat“ – 10 % ’s 🙂👍 Café naïve β-Blocker 5 µg") == ""
    assert mod.foreign_chars("Привет und 持有 und こんにちは und مرحبا") == "Привет持有こんにちはمرحبا"


def test_kapitel_ausserhalb_der_videolaenge_loest_nachbesserung_aus():
    bad = {**GOOD, "chapters": [{"start": 0, "title": "Einstieg"}, {"start": 601, "title": "Zu spät"}]}
    fake = Fake(bad, GOOD)
    s = mod.summarize(video("PT10M"), transcript(), model=fake.model)
    assert len(fake.calls) == 2
    assert "601" in fake.retry_text(1)
    assert all(c.start <= 600 for c in s.chapters)


def test_ohne_dauer_gilt_das_letzte_segment():
    bad = {**GOOD, "chapters": [{"start": 296, "title": "Zu spät"}]}  # letztes Segment beginnt bei 295 s
    fake = Fake(bad, GOOD)
    mod.summarize(video(""), transcript(), model=fake.model)
    assert len(fake.calls) == 2


@pytest.mark.parametrize("patch", [
    {"key_points": [f"Aussage {i}." for i in range(7)]},
    {"key_points": ["Im Test mit dem Kontakt „Chef"]},  # so brach eine echte Ausgabe ab
    {"key_points": ["Ein Satz ohne Ende"]},
    {"chapters": [{"start": 0, "title": "Test mit „Chef"}]},
    {"key_points": []},
    {"chapters": []},
    {"chapters": [{"start": 30, "title": "A"}, {"start": 30, "title": "B"}]},
    {"chapters": [{"start": -5, "title": "A"}]},
])
def test_weitere_pruefungen_loesen_nachbesserung_aus(patch):
    fake = Fake({**GOOD, **patch}, GOOD)
    mod.summarize(video(), transcript(), model=fake.model)
    assert len(fake.calls) == 2


def test_dauerhaft_falsche_ausgabe_bricht_ab():
    fake = Fake({**GOOD, "summary": "Только кириллица."})
    with pytest.raises(UnexpectedModelBehavior):
        mod.summarize(video(), transcript(), model=fake.model)
    assert len(fake.calls) == mod.RETRIES + 1


def test_ablage_zweiter_aufruf_ohne_modell_und_force(tmp_path):
    store = Store(tmp_path)
    fake = Fake()
    first = mod.summarize(video(), transcript(), model=fake.model, store=store)
    assert store.load_summary("abcdefghijk") == first
    # Zweiter Aufruf: weder das übergebene Modell noch make_model (siehe Fixture) wird benutzt.
    assert mod.summarize(video(), transcript(), model=fake.model, store=store) == first
    assert mod.summarize(video(), transcript(), store=store) == first
    assert len(fake.calls) == 1
    other = Fake({**GOOD, "summary": "Neu geschrieben."})
    forced = mod.summarize(video(), transcript(), model=other.model, store=store, force=True)
    assert len(other.calls) == 1
    assert forced.summary == "Neu geschrieben."
    assert store.load_summary("abcdefghijk") == forced


def test_einstellungen_gehen_an_das_modell(monkeypatch):
    monkeypatch.setattr(config, "model_settings", lambda *a, **k: {"temperature": 0.0, "max_tokens": 123})
    seen = {}

    def respond(messages, info):
        seen.update(info.model_settings or {})
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, GOOD)])

    mod.summarize(video(), transcript(), model=FunctionModel(respond))
    assert seen["max_tokens"] == 123


def test_dauer_und_marke():
    assert mod.duration_seconds("PT12M26S") == 746
    assert mod.duration_seconds("PT1H2M3S") == 3723
    assert mod.duration_seconds("P1DT1S") == 86401
    assert mod.duration_seconds("") == 0
    assert mod.mark(125.7) == "[02:05 | 125 s]"
    assert re.fullmatch(r"\[\d+:\d\d \| \d+ s\]", mod.mark(4000))


def test_leeres_transkript():
    t = transcript(n=0)
    with pytest.raises(ValueError):
        mod.summarize(video(), t, model=Fake().model)


OWN = "0:00 Einstieg\n2:00 Hauptteil\n8:00 Schluss"


def test_kapitel_des_videos_ersetzen_die_des_modells(tmp_path):
    store = Store(tmp_path)
    v = video().model_copy(update={"description": OWN})
    s = mod.summarize(v, transcript(), model=Fake().model, store=store)
    assert [(c.start, c.title) for c in s.chapters] == [(0, "Einstieg"), (120, "Hauptteil"), (480, "Schluss")]
    assert s.chapters_from_video and store.load_summary(v.id) == s and s.key_points == GOOD["key_points"]


def test_beschreibung_kommt_spaeter_dann_kapitel_ohne_modell_lauf(tmp_path):
    store = Store(tmp_path)
    fake = Fake()
    first = mod.summarize(video(), transcript(), model=fake.model, store=store)  # noch ohne Beschreibung
    assert not first.chapters_from_video and len(first.chapters) == 2
    later = mod.summarize(video().model_copy(update={"description": OWN}), transcript(), store=store)
    assert later.chapters_from_video and len(later.chapters) == 3 and later.summary == first.summary
    assert len(fake.calls) == 1 and store.load_summary("abcdefghijk") == later


def test_beschreibung_ohne_gueltige_kapitel_laesst_die_des_modells(tmp_path):
    v = video().model_copy(update={"description": "Schaut auch bei 3:15 rein.\n0:00 Einstieg"})
    s = mod.summarize(v, transcript(), model=Fake().model, store=Store(tmp_path))
    assert not s.chapters_from_video and [c.title for c in s.chapters] == ["Einstieg", "Zweiter Teil"]
