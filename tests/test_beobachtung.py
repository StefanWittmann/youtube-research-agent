"""Kanal-Beobachtung: Uploads, Ablage, Budget, Schwung gegen den Kanal-Median, Themen-Agent, CLI.

Alles offline: gefälschte Session für YouTube, FunctionModel für den Themen-Agenten. Kanäle und Videos sind erfunden.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta

import pydantic_ai.models
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ytagent import beobachtung, cli, config
from ytagent.config import Settings
from ytagent.store import Store
from ytagent.youtube import channels as ch
from ytagent.youtube.limits import LimitGuard, QuotaStop

pydantic_ai.models.ALLOW_MODEL_REQUESTS = False

NOW = datetime(2026, 12, 12, 18, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("make_model darf im Test nicht aufgerufen werden")

    monkeypatch.setattr(config, "make_model", fail)
    monkeypatch.setattr(config, "model_settings", lambda *a, **k: {"temperature": 0.0})


def item(vid, channel, *, days, views, comments=10, minutes=12, title=""):
    return {"id": vid, "snippet": {"title": title or f"Erfunden {vid}", "channelTitle": f"Kanal {channel}",
                                   "channelId": channel, "publishedAt": (NOW - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")},
            "contentDetails": {"duration": f"PT{minutes}M"},
            "statistics": {"viewCount": str(views), "commentCount": str(comments)}}


class Response:
    def __init__(self, data, status=200):
        self.status_code, self._data = status, data

    def json(self):
        return self._data


class YouTube:
    def __init__(self, uploads: dict[str, list[str]], items: dict[str, dict]):
        self.uploads, self.items, self.calls = uploads, items, []

    def get(self, url, params=None, timeout=None):
        resource = url.rsplit("/", 1)[1]
        self.calls.append(resource)
        if resource == "playlistItems":
            pl = params["playlistId"]
            if pl not in self.uploads:
                return Response({"error": {"errors": [{"reason": "playlistNotFound"}], "message": "weg"}}, 404)
            return Response({"items": [{"contentDetails": {"videoId": v}} for v in self.uploads[pl]]})
        return Response({"items": [self.items[v] for v in params["id"].split(",") if v in self.items]})


def world():
    """Kanal UCa: Normalwert 1000 Aufrufe, ein neues Video mit 5000 (Ausreißer), ein neues normales, ein Short.
    Kanal UCb: Normalwert 200, neues Video mit 100 Kommentaren statt 10. Kanal UCc: zu wenig ältere Videos."""
    items = {}
    for i in range(6):
        items[f"a_alt{i}"] = item(f"a_alt{i}", "UCa", days=30 + i * 10, views=1000)
        items[f"b_alt{i}"] = item(f"b_alt{i}", "UCb", days=30 + i * 10, views=200)
    items["a_neu_hit"] = item("a_neu_hit", "UCa", days=3, views=5000, comments=30, title="HIT Mac Mini lokal")
    items["a_leise"] = item("a_leise", "UCa", days=4, views=8000, comments=5)  # viele Aufrufe, kaum Kommentare
    items["a_neu_ok"] = item("a_neu_ok", "UCa", days=2, views=900)
    items["a_short"] = item("a_short", "UCa", days=1, views=90000, minutes=0)
    items["a_zu_alt"] = item("a_zu_alt", "UCa", days=20, views=9000)
    items["b_neu_hit"] = item("b_neu_hit", "UCb", days=5, views=250, comments=100, title="HIT Mac Mini Test")
    items["c_neu"] = item("c_neu", "UCc", days=2, views=99999)
    up = {"UUa": [k for k in items if k.startswith("a_")], "UUb": [k for k in items if k.startswith("b_")],
          "UUc": ["c_neu"]}
    return YouTube(up, items)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    (tmp_path / "beobachtung").mkdir()
    (tmp_path / "beobachtung" / "kanaele.json").write_text(json.dumps({"kanaele": [
        {"id": "UCa", "name": "Kanal A"}, {"id": "UCb", "name": "Kanal B"}, {"id": "UCc", "name": "Kanal C"}]}))
    return s


def guard(store):
    return LimitGuard(store, Settings(data_dir=store.root, youtube_api_key="k"), sleep=lambda _s: None, now=lambda: NOW)


class Fake:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []
        self.model = FunctionModel(self._respond, model_name="fake")

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart))
        self.prompts.append(prompt)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, self.answer(prompt))])


def all_in_one(prompt):
    n = len(prompt.splitlines())
    return {"themen": [{"titel": "Mac Mini für lokale KI", "nummern": list(range(1, n + 1))}]}


def test_ganzer_lauf(store):
    yt, fake = world(), Fake(all_in_one)
    r = beobachtung.run_watch(guard(store), model=fake.model, session=yt)
    assert yt.calls.count("playlistItems") == 3 and yt.calls.count("videos") == 1
    assert r.units == 4 and r.videos_checked == 19
    assert [v.id for v in r.outliers] == ["b_neu_hit", "a_neu_hit"]  # 10-fach Kommentare vor 5-fach Aufrufe
    assert r.outliers[1].views_factor == 5.0 and r.outliers[0].comments_factor == 10.0
    assert r.no_baseline == ["Kanal C"]
    t = r.topics[0]
    assert (t.title, t.videos, t.channels, t.best_factor, t.comments) == ("Mac Mini für lokale KI", 2, 2, 10.0, 130)
    assert "Kanal" not in fake.prompts[0] and "5000" not in fake.prompts[0]  # nur Titel, keine Zahlen
    assert list((store.root / "beobachtung").glob("lauf_*.json"))


def test_selber_tag_kostet_nichts(store):
    yt = world()
    beobachtung.run_watch(guard(store), model=Fake(all_in_one).model, session=yt)
    assert beobachtung.estimate(guard(store), ch.load_channels(guard(store)))["einheiten"] == 0
    beobachtung.run_watch(guard(store), model=Fake(all_in_one).model, session=yt)
    assert yt.calls.count("playlistItems") == 3


def test_budget_vorher(store):
    g = guard(store)
    g.spend(g.stop_at - 1)
    with pytest.raises(QuotaStop):
        beobachtung.run_watch(g, model=Fake(all_in_one).model, session=world())


def test_kanal_weg_wird_gemeldet(store):
    yt = world()
    del yt.uploads["UUb"]
    r = beobachtung.run_watch(guard(store), model=Fake(all_in_one).model, session=yt)
    assert len(r.failed) == 1 and r.failed[0].startswith("Kanal B")
    assert [v.id for v in r.outliers] == ["a_neu_hit"]


def test_buendelung_scheitert_nicht_geraten(store):
    r = beobachtung.run_watch(guard(store), model=Fake(lambda p: {"themen": [{"titel": "x", "nummern": [1]}]}).model,
                              session=world())
    assert not r.grouped and [t.videos for t in r.topics] == [1, 1]
    assert {t.title for t in r.topics} == {"HIT Mac Mini lokal", "HIT Mac Mini Test"}


def test_ohne_ausreisser_kein_modell(store):
    yt = world()
    for k in ("a_neu_hit", "b_neu_hit"):
        yt.items.pop(k)
    r = beobachtung.run_watch(guard(store), model=Fake(lambda p: pytest.fail("Modell gerufen")).model, session=yt)
    assert r.outliers == [] and r.topics == [] and r.grouped


def test_mehr_kanaele_zuerst():
    from ytagent.schemas import WatchedVideo

    def v(i, c, f):
        return WatchedVideo(id=i, title=i, channel=c, channel_id=c, published_at=NOW, views_factor=f)
    found = [v("x", "UC1", 9.0), v("y", "UC1", 3.0), v("z", "UC2", 2.5)]
    t = beobachtung.topics(found, [("einzeln stark", [0]), ("zwei Kanäle", [1, 2])])
    assert [x.title for x in t] == ["zwei Kanäle", "einzeln stark"]


def test_median_null_kein_normalwert():
    """Kanal ohne Kommentare in den älteren Videos: kein Kommentar-Faktor statt „0-fach“, die Aufrufe entscheiden."""
    from ytagent import nacht

    now = NOW
    old = [beobachtung.watched(f"a{i}", item(f"a{i}", "UC1", days=30 + i, views=800, comments=0), now) for i in range(5)]
    new = beobachtung.watched("n1", item("n1", "UC1", days=1, views=40_000, comments=24), now)
    out, ok = beobachtung.outliers(old + [new], beobachtung.WatchCriteria())
    assert ok and [v.id for v in out] == ["n1"]
    assert out[0].views_factor == 50.0 and out[0].comments_factor is None
    assert out[0].best_factor() == 50.0
    assert nacht._factor(out[0]) == "50-fach Aufrufe, Kommentare ohne Normalwert, 1 Tage alt"


def test_kanalliste_pruefen(store):
    (store.root / "beobachtung" / "kanaele.json").write_text(json.dumps({"kanaele": [{"id": "PLfalsch"}]}))
    with pytest.raises(ValueError):
        ch.load_channels(guard(store))


def test_cli_fragt_vorher(store, monkeypatch):
    monkeypatch.setattr(cli, "LimitGuard", lambda s, st: guard(store))
    a = argparse.Namespace(tage=14, faktor=2.0, min_kommentare=20, ja=False)
    with pytest.raises(SystemExit, match="Nicht beobachtet"):
        cli.cmd_beobachten(store, None, a, ask=lambda _q: "n", tty=True)
    with pytest.raises(SystemExit, match="--ja"):
        cli.cmd_beobachten(store, None, a, tty=False)
    assert guard(store).status()["used"] == 0
