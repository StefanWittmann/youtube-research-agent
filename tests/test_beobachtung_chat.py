"""Kanäle per Handle eintragen, Beobachtung und Nachtbericht im Chat und im Backend.

Alles offline: gefälschte Session für channels.list, gefälschte Beobachtung. Kanäle und Videos sind erfunden.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from ytagent import cli, config
from ytagent.agents import chat
from ytagent.api.app import create_app
from ytagent.config import Settings
from ytagent.schemas import ChannelWatch, TrendTopic, WatchedVideo
from ytagent.store import Store
from ytagent.youtube import channels as ch
from ytagent.youtube.limits import LimitGuard

NOW = datetime(2026, 12, 12, 18, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("make_model darf im Test nicht aufgerufen werden")

    monkeypatch.setattr(config, "make_model", fail)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    (tmp_path / "beobachtung").mkdir()
    (tmp_path / "beobachtung" / "kanaele.json").write_text(json.dumps({"kanaele": [
        {"id": "UCalt00000000000000000aa", "name": "Kanal Alt", "sprache": "de"}]}))
    return s


def settings(store):
    return Settings(data_dir=store.root, youtube_api_key="k")


def guard(store):
    return LimitGuard(store, settings(store), sleep=lambda _s: None)


def used(store) -> int:
    return guard(store).status()["used"]


class Response:
    def __init__(self, data, status=200):
        self.status_code, self._data = status, data

    def json(self):
        return self._data


class YouTube:
    """channels.list mit forHandle; kennt nur die Handles aus known."""

    def __init__(self, known: dict[str, tuple[str, str]]):
        self.known, self.calls = known, []

    def get(self, url, params=None, timeout=None):
        assert url.endswith("/channels") and params["part"] == "snippet"
        self.calls.append(params["forHandle"])
        hit = self.known.get(params["forHandle"].lower())
        items = [{"id": hit[0], "snippet": {"title": hit[1]}}] if hit else []
        return Response({"kind": "youtube#channelListResponse", "items": items})


def kanaele(store) -> list[dict]:
    return json.loads((store.root / "beobachtung" / "kanaele.json").read_text())["kanaele"]


@pytest.mark.parametrize("text", ["@Neu.Kanal", "Neu.Kanal", "https://www.youtube.com/@Neu.Kanal/videos"])
def test_handle_aus_text(text):
    assert ch.handle_of(text) == "@Neu.Kanal"


def test_ungueltiger_handle():
    with pytest.raises(ValueError):
        ch.handle_of("https://www.youtube.com/watch?v=abc")


def test_kanal_eintragen_kostet_eine_einheit(store):
    yt = YouTube({"@neukanal": ("UCneu00000000000000000aa", "Neuer Kanal")})
    entry, new = ch.add_channel(guard(store), "@NeuKanal", "en", yt)
    assert new and entry == {"id": "UCneu00000000000000000aa", "name": "Neuer Kanal", "sprache": "en", "handle": "@NeuKanal"}
    assert kanaele(store)[-1] == entry and used(store) == 1
    entry, new = ch.add_channel(guard(store), "@neukanal", "en", yt)  # schon da: kein zweiter Abruf
    assert not new and yt.calls == ["@NeuKanal"] and used(store) == 1 and len(kanaele(store)) == 2


def test_unbekannter_handle(store):
    with pytest.raises(ValueError, match="keinen Kanal"):
        ch.add_channel(guard(store), "@gibtsnicht", "en", YouTube({}))
    assert len(kanaele(store)) == 1


def test_kanal_mit_bekannter_id_nicht_doppelt(store):
    yt = YouTube({"@alt": ("UCalt00000000000000000aa", "Kanal Alt")})
    entry, new = ch.add_channel(guard(store), "@alt", "en", yt)
    assert not new and len(kanaele(store)) == 1 and entry["handle"] == "@alt" and entry["sprache"] == "de"


def test_cli_kanal(store, capsys):
    yt = YouTube({"@neukanal": ("UCneu00000000000000000aa", "Neuer Kanal")})
    a = argparse.Namespace(handles=["@neukanal", "@gibtsnicht"], sprache="en")
    with pytest.raises(SystemExit):
        cli.cmd_kanal(store, Settings(data_dir=store.root, youtube_api_key="k", api_gap=(0, 0)), a, session=yt)
    out = capsys.readouterr().out
    assert "Eingetragen: Neuer Kanal" in out and "Nicht eingetragen" in out and "verbraucht: 2" in out


def watch() -> ChannelWatch:
    v = WatchedVideo(id="vid00000001", title="Erfunden: neues Modell lokal", channel="Kanal Alt",
                     channel_id="UCalt00000000000000000aa", published_at=NOW, age_days=2, view_count=40_000,
                     comment_count=24, views_factor=50.0, comments_factor=None)
    return ChannelWatch(channels=1, units=2, videos_checked=6, new_days=14, factor=2.0, min_comments=20,
                        no_baseline=[], failed=[], outliers=[v], grouped=True, created_at=NOW,
                        topics=[TrendTopic(title="Neues Modell lokal", video_ids=[v.id], videos=1, channels=1,
                                           best_factor=50.0, comments=24)])


def save(store, w: ChannelWatch, name="lauf_2026-12-12T180000.json"):
    (store.root / "beobachtung" / name).write_text(w.model_dump_json())


class Jobs:
    def __init__(self, statuses=()):
        self.statuses = statuses

    def list(self):
        return [SimpleNamespace(status=s) for s in self.statuses]


def ctx(store, beobachten=None, jobs=()):
    return SimpleNamespace(deps=chat.ChatDeps(store=store, jobs=Jobs(jobs), settings=settings(store),
                                              beobachten=beobachten))


def test_chat_beobachtung_ohne_lauf(store):
    assert chat.beobachtung(ctx(store))["vorhanden"] is False


def test_chat_beobachtung_letzter_lauf(store):
    old = watch().model_copy(update={"topics": []})
    save(store, old, "lauf_2026-12-11T030000.json")
    save(store, watch())
    out = chat.beobachtung(ctx(store))
    t = out["themen"][0]
    assert out["vorhanden"] and out["ausreisser"] == 1 and t["titel"] == "Neues Modell lokal"
    assert t["beispiele"][0]["faktor_aufrufe"] == 50.0 and t["beispiele"][0]["faktor_kommentare"] is None
    assert t["beispiele"][0]["adresse"].endswith("vid00000001")


def test_chat_nachtbericht_geht_woertlich_an_den_nutzer(store):
    c = ctx(store)
    assert "noch keine" in chat.nachtbericht(c)
    (store.root / "beobachtung" / "nacht_2026-12-11.md").write_text("# Alt")
    (store.root / "beobachtung" / "nacht_2026-12-12.md").write_text("# Was läuft\n\nText")
    note = chat.nachtbericht(c)
    assert c.deps.ausgabe == ["# Was läuft\n\nText"] and "2026-12-12" in note and "Text" not in note


def test_chat_beobachtung_starten_nennt_erst_die_kosten(store):
    out = chat.beobachtung_starten(ctx(store, beobachten=lambda: pytest.fail("startet ohne Bestätigung")))
    assert out["gestartet"] is False and out["kostenvoranschlag"]["einheiten"] == 2


def test_chat_beobachtung_starten_nach_bestaetigung(store):
    out = chat.beobachtung_starten(ctx(store, beobachten=watch), bestaetigt=True)
    assert out["gestartet"] and out["verbrauchte_einheiten"] == 2 and out["themen"][0]["kanaele"] == 1


def test_chat_beobachtung_nicht_waehrend_eines_auftrags(store):
    out = chat.beobachtung_starten(ctx(store, beobachten=lambda: pytest.fail("startet"), jobs=["läuft"]),
                                   bestaetigt=True)
    assert out["gestartet"] is False and "Auftrag" in out["grund"]


def test_backend_beobachtung_und_nacht(store):
    c = TestClient(create_app(store, config.Settings(data_dir=store.root)))
    assert c.get("/beobachtung").status_code == 404 and c.get("/nacht").status_code == 404
    save(store, watch())
    (store.root / "beobachtung" / "nacht_2026-12-12.md").write_text("# Was läuft")
    assert c.get("/beobachtung").json()["topics"][0]["title"] == "Neues Modell lokal"
    assert c.get("/nacht").text == "# Was läuft"
