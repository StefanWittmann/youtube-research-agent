"""Kommentare nachladen: neue Kommentare und neue Likes eines schon abgeholten Videos. Nur Attrappen, kein Netz."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import pytest

from ytagent import cli
from ytagent.config import Settings
from ytagent.store import Store
from ytagent.youtube.comments import estimate_refresh, fetch_comments, refresh_comments
from ytagent.youtube.limits import LimitGuard
from ytagent.youtube.meta import fetch_video

VID = "abcdefghijk"
T0 = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


class Response:
    def __init__(self, data: dict, status: int = 200):
        self.status_code, self._data = status, data

    def json(self) -> dict:
        return self._data


class Session:
    """Gefälschte Session: liefert, was in self.threads steht; zählt die Abrufe."""

    def __init__(self, threads: list[dict], comment_count: int | None = None, disabled: bool = False):
        self.threads, self.disabled = threads, disabled
        self.comment_count = len(threads) if comment_count is None else comment_count
        self.calls: list[str] = []

    def get(self, url, params=None, timeout=None):
        resource = url.rsplit("/", 1)[1]
        self.calls.append(resource)
        if resource == "videos":
            return Response({"items": [{
                "snippet": {"title": "T", "channelTitle": "Kanal", "channelId": "UCowner", "publishedAt": "2026-12-01T10:00:00Z",
                            "description": ""},
                "statistics": {"viewCount": "100", "commentCount": str(self.comment_count)},
                "contentDetails": {"duration": "PT10M"}}]})
        if self.disabled:
            return Response({"error": {"code": 403, "message": "aus", "errors": [{"reason": "commentsDisabled"}]}}, 403)
        return Response({"items": self.threads})


def item(cid: str, likes: int = 0, text: str = "Text") -> dict:
    return {"id": cid, "snippet": {"textDisplay": text, "likeCount": likes, "publishedAt": "2026-12-01T10:00:00Z",
                                   "authorDisplayName": "Name", "authorChannelId": {"value": "UCx"}}}


def thread(cid: str, likes: int = 0, replies: list[dict] | None = None, text: str = "Text") -> dict:
    t = {"snippet": {"topLevelComment": item(cid, likes, text), "totalReplyCount": len(replies or [])}}
    if replies:
        t["replies"] = {"comments": replies}
    return t


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


@pytest.fixture
def guard(store):
    s = Settings(data_dir=store.root, youtube_api_key="k")
    return LimitGuard(store, s, sleep=lambda s: None, now=lambda: T0)


def first_fetch(store, guard):
    """Erstes Abholen: zwei Kommentare, einer mit Antwort."""
    s = Session([thread("c1"), thread("c2", replies=[item("c2.r1")])])
    return fetch_comments(VID, store, guard, fetch_video(VID, store, guard, s), s)


def test_nachladen_haengt_nur_neues_und_geaendertes_an(store, guard):
    first_fetch(store, guard)
    lines_before = store.path(VID, "comments.jsonl").read_text().splitlines()

    session = Session([thread("c0", text="neu"), thread("c1", likes=5), thread("c2", replies=[item("c2.r1")])])
    r = refresh_comments(VID, store, guard, session)

    assert (r.before, r.after, r.new, r.changed, r.missing) == (3, 4, 1, 1, 0)
    assert r.units == 2 and session.calls == ["videos", "commentThreads"]
    assert r.any_change
    lines = store.path(VID, "comments.jsonl").read_text().splitlines()
    assert lines[: len(lines_before)] == lines_before and len(lines) == len(lines_before) + 2  # nichts überschrieben
    by_id = {c.id: c for c in store.load_comments(VID)}
    assert by_id["c1"].likes == 5 and by_id["c0"].text == "neu"
    state = store.load_comment_state(VID)
    assert state.complete and state.refreshed_at is not None
    assert store.load_video(VID).comment_count == 3  # Metadaten neu geholt


def test_nachladen_ohne_aenderung_haengt_nichts_an(store, guard):
    first_fetch(store, guard)
    before = store.path(VID, "comments.jsonl").read_text()
    r = refresh_comments(VID, store, guard, Session([thread("c1"), thread("c2", replies=[item("c2.r1")])]))
    assert not r.any_change and (r.new, r.changed) == (0, 0)
    assert store.path(VID, "comments.jsonl").read_text() == before


def test_verschwundene_kommentare_bleiben_und_werden_gezaehlt(store, guard):
    first_fetch(store, guard)
    r = refresh_comments(VID, store, guard, Session([thread("c1")]))
    assert r.missing == 2 and r.after == 3
    assert {c.id for c in store.load_comments(VID)} == {"c1", "c2", "c2.r1"}


def test_kommentare_inzwischen_abgeschaltet(store, guard):
    first_fetch(store, guard)
    r = refresh_comments(VID, store, guard, Session([], disabled=True))
    assert r.disabled and r.missing == 0 and r.after == 3
    assert store.load_comment_state(VID).disabled


def test_voranschlag_nachladen(store, guard):
    first_fetch(store, guard)
    assert estimate_refresh(store.load_video(VID)) == 1 + 1 + 1  # Metadaten, eine Seite, Antwort-Zuschlag


# -- Befehlszeile ----------------------------------------------------------------------------------------------------
def args(**kw) -> argparse.Namespace:
    return argparse.Namespace(**{"ja": False, **kw})


def test_cli_fragt_und_laedt_nur_mit_ja(store, guard, monkeypatch):
    first_fetch(store, guard)
    calls = []
    monkeypatch.setattr(cli, "refresh_comments", lambda *a: calls.append(a) or pytest.fail("ohne Ja nachgeladen"))
    s = Settings(data_dir=store.root, youtube_api_key="k")
    with pytest.raises(SystemExit, match="Nicht nachgeladen"):
        cli.cmd_nachladen(VID, store, s, args(), ask=lambda p: "n", tty=True)
    with pytest.raises(SystemExit, match="--ja"):
        cli.cmd_nachladen(VID, store, s, args(), ask=lambda p: pytest.fail("fragt ohne Terminal"), tty=False)
    assert not calls


def test_cli_ohne_abgeholtes_video(store):
    with pytest.raises(SystemExit, match="zuerst"):
        cli.cmd_nachladen(VID, store, Settings(data_dir=store.root), args(ja=True), tty=False)


def test_cli_mit_ja_meldet_zahlen(store, guard, monkeypatch, capsys):
    first_fetch(store, guard)
    from ytagent.youtube.comments import Refresh

    monkeypatch.setattr(cli, "refresh_comments",
                        lambda *a: Refresh(before=3, after=4, new=1, changed=1, missing=0, units=2, api_count=4))
    assert cli.cmd_nachladen(VID, store, Settings(data_dir=store.root), args(ja=True), tty=False)
    out = capsys.readouterr().out
    assert "vorher 3, jetzt 4" in out and "Neu: 1" in out and "Verbraucht: 2 Einheiten" in out


@pytest.mark.parametrize("changed, force", [(True, True), (False, False)])
def test_run_mit_nachladen_rechnet_analyse_nur_nach_aenderung_neu(store, guard, monkeypatch, changed, force):
    first_fetch(store, guard)
    seen = {}
    monkeypatch.setattr(cli, "cmd_nachladen", lambda *a, **k: changed)
    for name in ("cmd_fetch", "cmd_filter", "cmd_report", "mail_after_run"):
        monkeypatch.setattr(cli, name, lambda *a, **k: None)
    monkeypatch.setattr(cli, "cmd_analyze", lambda vid, st, s, a: seen.setdefault("force", a.force))
    a = argparse.Namespace(nachladen=True, ja=True, summary=False, model=True, force=False, mail=False, no_mail=True)
    cli.cmd_run(VID, store, Settings(data_dir=store.root), a)
    assert seen["force"] is force and a.force is False
