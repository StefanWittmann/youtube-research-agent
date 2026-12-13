"""Themensuche: Suche, Ablage, Budget, Code-Filter, Relevanz-Agent, Auswahl, CLI und Chat-Werkzeug.

Alles offline: gefälschte Session für YouTube, FunctionModel für den Relevanz-Agenten. Videos sind erfunden.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pydantic_ai.models
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ytagent import cli, config, themensuche
from ytagent.agents import chat
from ytagent.config import Settings
from ytagent.schemas import FoundVideo, Relevance, SearchTerm
from ytagent.store import Store
from ytagent.youtube.limits import LimitGuard, QuotaStop

pydantic_ai.models.ALLOW_MODEL_REQUESTS = False

NOW = datetime(2026, 12, 12, 18, 0, tzinfo=UTC)
KEY = "geheimer-schluessel"


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("make_model darf im Test nicht aufgerufen werden")

    monkeypatch.setattr(config, "make_model", fail)
    monkeypatch.setattr(config, "model_settings", lambda *a, **k: {"temperature": 0.0})


def make_item(vid: str, *, title: str = "", channel: str = "UCa", days: float = 10, minutes: int = 12,
              comments: int = 50, views: int = 5000, lang: str | None = None) -> dict:
    sn = {"title": title or f"Erfundenes Video {vid}", "channelTitle": f"Kanal {channel}", "channelId": channel,
          "publishedAt": (NOW - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ"), "description": "Beschreibung"}
    if lang:
        sn["defaultAudioLanguage"] = lang
    return {"id": vid, "snippet": sn, "contentDetails": {"duration": f"PT{minutes}M"},
            "statistics": {"commentCount": str(comments), "viewCount": str(views)}}


class Response:
    def __init__(self, data: dict):
        self.status_code, self._data = 200, data

    def json(self) -> dict:
        return self._data


class YouTube:
    """Gefälschte Session: results[Suchbegriff] = IDs, items[ID] = Metadaten. Schreibt jeden Abruf mit."""

    def __init__(self, results: dict[str, list[str]], items: dict[str, dict]):
        self.results, self.items = results, items
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None):
        resource = url.rsplit("/", 1)[1]
        self.calls.append((resource, dict(params)))
        if resource == "search":
            return Response({"items": [{"id": {"videoId": v}} for v in self.results.get(params["q"], [])]})
        ids = params["id"].split(",")
        return Response({"items": [self.items[v] for v in ids if v in self.items]})

    def count(self, resource: str) -> int:
        return sum(1 for r, _ in self.calls if r == resource)


def judge_by_title(prompt: str) -> dict:
    """Urteil aus Markern im erfundenen Titel: HAUPT -> ja, KURS -> teilweise, sonst nein; SPRACHE_xx setzt die
    gesprochene Sprache (Vorgabe en)."""
    title = next(line for line in prompt.splitlines() if line.startswith("Titel: "))
    lang = title.split("SPRACHE_")[1][:2] if "SPRACHE_" in title else "en"
    thema = "ja" if "HAUPT" in title else "teilweise" if "KURS" in title else "nein"
    return {"thema": thema, "sachvideo": "WERBUNG" not in title, "sprache": lang, "begruendung": "Erfunden."}


class Fake:
    def __init__(self, answer=judge_by_title):
        self.answer, self.calls = answer, []
        self.model = FunctionModel(self._respond, model_name="fake-modell")

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls.append(messages)
        prompt = next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, self.answer(prompt))])


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def guard(store: Store, **settings) -> LimitGuard:
    s = Settings(data_dir=store.root, youtube_api_key=KEY, **settings)
    return LimitGuard(store, s, sleep=lambda _s: None, now=lambda: NOW)


def used(store: Store) -> int:
    return guard(store).status()["used"]


TERMS = [SearchTerm(text="rag vs fine tuning", language="en"), SearchTerm(text="rag oder fine-tuning", language="de")]


def world() -> YouTube:
    items = {
        "haupt000001": make_item("haupt000001", title="HAUPT Vergleich", channel="UC1", comments=80, days=8),
        "haupt000002": make_item("haupt000002", title="HAUPT Vergleich zwei", channel="UC1", comments=30, days=8),
        "haupt000003": make_item("haupt000003", title="HAUPT drittes", channel="UC2", comments=40, days=4),
        "kurs0000001": make_item("kurs0000001", title="KURS acht Stunden", channel="UC3", minutes=59, comments=500),
        "lang0000001": make_item("lang0000001", title="HAUPT aber zu lang", channel="UC4", minutes=300, comments=900),
        "kurz0000001": make_item("kurz0000001", title="HAUPT aber Short", channel="UC5", minutes=1, comments=90),
        "leise000001": make_item("leise000001", title="HAUPT ohne Resonanz", channel="UC6", comments=3),
        "alt00000001": make_item("alt00000001", title="HAUPT zu alt", channel="UC7", days=200, comments=99),
        "werbung0001": make_item("werbung0001", title="HAUPT WERBUNG", channel="UC8", comments=60),
        "hindi000001": make_item("hindi000001", title="HAUPT SPRACHE_hi", channel="UC9", comments=60, lang="en"),
        "tuerk000001": make_item("tuerk000001", title="HAUPT SPRACHE_de", channel="UC10", comments=60, lang="tr"),
    }
    return YouTube({"rag vs fine tuning": list(items)[:6], "rag oder fine-tuning": list(items)[4:]}, items)


def test_ganze_suche_mit_trichter_und_auswahl(store):
    yt, fake = world(), Fake()
    r = themensuche.run_search("RAG oder Fine-Tuning", TERMS, guard(store), model=fake.model, session=yt)
    assert yt.count("search") == 2 and yt.count("videos") == 1
    assert r.units == used(store) == 2 * 100 + 1
    f = r.funnel
    assert f["Treffer"] == 13 and f["verschiedene Videos"] == 11
    assert f["höchstens 90 Tage alt"] == 10
    assert f["4 bis 60 Minuten"] == 8  # zu lang und Short fallen raus
    assert f["ab 20 Kommentaren"] == 7  # ohne Resonanz fällt raus
    assert len(fake.calls) == 7  # nur was den Code-Filter übersteht, geht an das Modell
    assert f["Hauptthema (ja)"] == 6
    assert f["ja, Sachvideo, Sprache passt"] == 3  # Werbung, Hindi und das „deutsche“ mit YouTube-Angabe tr fallen raus
    assert [v.id for v in r.selected] == ["haupt000001", "haupt000003"]  # je Kanal eines, nach Kommentaren pro Tag
    assert r.funnel["ein Video je Kanal"] == 2
    saved = list((store.root / "suche").glob("ergebnis_*.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text())["topic"] == "RAG oder Fine-Tuning"


def test_resonanz_rechnet_code(store):
    v = themensuche.found("abcdefghijk", make_item("abcdefghijk", days=10, comments=50, views=5000), ["en: x"], NOW)
    assert v.age_days == 10.0 and v.comments_per_day == 5.0 and v.comments_per_1000_views == 10.0
    assert v.seconds == 12 * 60
    young = themensuche.found("abcdefghijk", make_item("abcdefghijk", days=0.2, comments=6, views=0), [], NOW)
    assert young.comments_per_day == 6.0 and young.comments_per_1000_views == 0.0  # unter einem Tag zählt als ein Tag


def test_am_selben_tag_nichts_zweimal_holen(store):
    yt = world()
    g = guard(store)
    assert themensuche.estimate(g, TERMS)["einheiten"] == 202
    themensuche.run_search("x", TERMS, g, model=Fake().model, session=yt)
    assert themensuche.estimate(g, TERMS)["einheiten"] == 0
    themensuche.run_search("x", TERMS, g, model=Fake().model, session=yt)
    assert yt.count("search") == 2 and yt.count("videos") == 1
    assert used(store) == 201


def test_budget_wird_vorher_geprueft(store):
    yt = world()
    g = guard(store, quota_per_day=1000, quota_stop_share=0.1)  # Schwelle 100: eine Suche kostet 101
    with pytest.raises(QuotaStop):
        themensuche.run_search("x", TERMS[:1], g, model=Fake().model, session=yt)
    assert yt.calls == [] and used(store) == 0


def test_grenzen_der_begriffe(store):
    with pytest.raises(ValueError):
        themensuche.run_search("x", [], guard(store), model=Fake().model, session=world())
    many = [SearchTerm(text=f"b{i}", language="en") for i in range(themensuche.MAX_TERMS + 1)]
    with pytest.raises(ValueError):
        themensuche.run_search("x", many, guard(store), model=Fake().model, session=world())


def test_gescheitertes_urteil_wird_nicht_geraten(store):
    fake = Fake(lambda prompt: {"thema": "ja", "sachvideo": True, "sprache": "Englisch", "begruendung": "x"})
    r = themensuche.run_search("x", TERMS, guard(store), model=fake.model, session=world())
    assert r.funnel["vom Modell nicht beurteilt"] == 7 and r.selected == []
    assert all(v.relevance is None for v in r.judged)


def test_sprachregel():
    v = FoundVideo(id="a" * 11, title="t", channel="c", channel_id="UC", published_at=NOW, spoken_language="de")
    assert themensuche.language_fits(v, ("en", "de"))
    assert themensuche.language_fits(v.model_copy(update={"language": "de-DE"}), ("en", "de"))
    assert not themensuche.language_fits(v.model_copy(update={"language": "tr"}), ("en", "de"))
    assert not themensuche.language_fits(v.model_copy(update={"spoken_language": "hi"}), ("en", "de"))
    assert not themensuche.language_fits(v.model_copy(update={"spoken_language": None}), ("en", "de"))


def test_prompt_zeigt_keine_zahlen():
    from ytagent.agents import relevance

    v = themensuche.found("abcdefghijk", make_item("abcdefghijk", comments=4321, views=98765), [], NOW)
    text = relevance.render("RAG", v)
    assert "Thema der Suche: RAG" in text and "4321" not in text and "98765" not in text


# -- CLI -------------------------------------------------------------------------------------------------------------


def args(**kw) -> argparse.Namespace:
    base = dict(thema="RAG", en=["rag vs fine tuning"], de=[], tage=90, min_kommentare=20, ja=False)
    return argparse.Namespace(**{**base, **kw})


def test_cli_fragt_vor_der_suche(store, monkeypatch):
    s = Settings(data_dir=store.root, youtube_api_key=KEY)
    monkeypatch.setattr(themensuche, "run_search", lambda *a, **k: pytest.fail("sucht ohne Zustimmung"))
    with pytest.raises(SystemExit, match="Nicht gesucht"):
        cli.cmd_suche(store, s, args(), ask=lambda p: "n", tty=True)
    with pytest.raises(SystemExit, match="--ja"):
        cli.cmd_suche(store, s, args(), ask=lambda p: pytest.fail("fragt ohne Terminal"), tty=False)
    with pytest.raises(SystemExit, match="Suchbegriff"):
        cli.cmd_suche(store, s, args(en=[]), tty=True)


# -- Chat-Werkzeug ---------------------------------------------------------------------------------------------------


class Jobs:
    def __init__(self, statuses=()):
        self.statuses = statuses

    def list(self):
        return [SimpleNamespace(status=s) for s in self.statuses]


def ctx(store, suche=None, jobs=()):
    deps = chat.ChatDeps(store=store, jobs=Jobs(jobs), settings=Settings(data_dir=store.root, youtube_api_key=KEY),
                         suche=suche)
    return SimpleNamespace(deps=deps)


BEGRIFFE = [chat.Suchbegriff(text="rag vs fine tuning", sprache="en")]


def test_chat_nennt_erst_die_kosten(store):
    out = chat.videos_suchen(ctx(store, suche=lambda *a: pytest.fail("sucht ohne Bestätigung")), "RAG", BEGRIFFE)
    assert out["gesucht"] is False and out["kostenvoranschlag"]["einheiten"] == 101


def test_chat_sucht_nach_bestaetigung(store):
    seen = []

    def suche(topic, terms, criteria):
        seen.append((topic, terms, criteria))
        v = themensuche.found("haupt000001", make_item("haupt000001", title="Vergleich"), ["en: x"], NOW)
        v = v.model_copy(update={"relevance": Relevance.JA, "factual": True, "spoken_language": "en", "reason": "r"})
        return SimpleNamespace(units=101, funnel={"Treffer": 1}, selected=[v])

    out = chat.videos_suchen(ctx(store, suche=suche), "RAG", BEGRIFFE, bestaetigt=True)
    assert out["gesucht"] is True and out["verbrauchte_einheiten"] == 101
    assert seen[0][1] == [SearchTerm(text="rag vs fine tuning", language="en")]
    assert out["videos"][0]["adresse"].endswith("haupt000001") and "kanal" in out["videos"][0]


def test_chat_sucht_nicht_waehrend_eines_auftrags(store):
    out = chat.videos_suchen(ctx(store, suche=lambda *a: pytest.fail("sucht"), jobs=["läuft"]), "RAG", BEGRIFFE,
                             bestaetigt=True)
    assert out["gesucht"] is False and "Auftrag" in out["grund"]


def test_chat_grenzen(store):
    out = chat.videos_suchen(ctx(store), "RAG", [], bestaetigt=True)
    assert "fehler" in out


def test_chat_kriterien(store):
    seen = []

    def suche(topic, terms, criteria):
        seen.append(criteria)
        return SimpleNamespace(units=0, funnel={}, selected=[])

    chat.videos_suchen(ctx(store, suche=suche), "RAG", BEGRIFFE, bestaetigt=True, min_kommentare=5)
    assert seen[0] == themensuche.Criteria(days=90, min_comments=5)
    assert "fehler" in chat.videos_suchen(ctx(store, suche=suche), "RAG", BEGRIFFE, bestaetigt=True, tage=0)
    out = chat.videos_suchen(ctx(store), "RAG", BEGRIFFE, tage=180)
    assert out["kostenvoranschlag"]["einheiten"] == 101  # anderer Zeitraum ist eine neue Suche


def test_chat_kostenlos_ohne_rueckfrage(store):
    calls = []
    suche = lambda *a: calls.append(a) or SimpleNamespace(units=0, funnel={}, selected=[])  # noqa: E731
    # Dieselbe Uhr wie das Chat-Werkzeug (echte Zeit); mit der festen Test-Uhr läge die Datei unter einem anderen Tag.
    g = LimitGuard(store, Settings(data_dir=store.root, youtube_api_key=KEY))
    for t in BEGRIFFE:  # Suche schon abgelegt: kostet nichts
        from ytagent.youtube import search as yt
        yt.search_file(g, SearchTerm(text=t.text, language=t.sprache), 90).write_text('{"items": []}')
    out = chat.videos_suchen(ctx(store, suche=suche), "RAG", BEGRIFFE, min_kommentare=5)
    assert out["gesucht"] is True and len(calls) == 1


def test_groesster_verlust():
    f = {"Treffer": 150, "verschiedene Videos": 112, "höchstens 90 Tage alt": 112, "4 bis 60 Minuten": 26,
         "ab 20 Kommentaren": 2, "vom Modell nicht beurteilt": 0, "Hauptthema (ja)": 1}
    assert chat.biggest_drop(f) == {"schritt": "4 bis 60 Minuten", "vorher": 112, "nachher": 26, "weggefallen": 86}
    assert chat.biggest_drop({"Treffer": 0, "verschiedene Videos": 0}) is None
