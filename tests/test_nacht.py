"""Nachtlauf: Auswahl je Thema, Übersicht, Fehler einzelner Videos, Budget-Stopp, Mail und CLI.

Offline: Beobachtung und Kette sind Attrappen, die Mail geht an eine SMTP-Attrappe. Alles erfunden.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import pytest

from ytagent import cli, mail, nacht
from ytagent.config import Settings
from ytagent.schemas import Analysis, ChannelWatch, Topic, TrendTopic, WatchedVideo
from ytagent.store import Store
from ytagent.youtube.limits import LimitGuard, QuotaStop

NOW = datetime(2026, 12, 12, 3, 0, tzinfo=UTC)


def video(i, channel, comments, f=3.0):
    return WatchedVideo(id=i, title=f"Titel {i}", channel=f"Kanal {channel}", channel_id=channel, published_at=NOW,
                        age_days=2, view_count=1000, comment_count=comments, views_factor=f, comments_factor=f)


def watch():
    vs = [video("v1", "UC1", 40), video("v2", "UC2", 90), video("v3", "UC3", 25), video("v4", "UC4", 30)]
    topics = [TrendTopic(title="Thema Eins", video_ids=["v1", "v2"], videos=2, channels=2, best_factor=3, comments=130),
              TrendTopic(title="Thema Zwei", video_ids=["v3"], videos=1, channels=1, best_factor=3, comments=25),
              TrendTopic(title="Thema Drei", video_ids=["v4"], videos=1, channels=1, best_factor=3, comments=30)]
    return ChannelWatch(channels=4, units=8, videos_checked=200, new_days=14, factor=2, min_comments=20, no_baseline=[],
                        failed=[], outliers=vs, topics=topics, grouped=True, created_at=NOW)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def guard(store):
    return LimitGuard(store, Settings(data_dir=store.root, youtube_api_key="k"), sleep=lambda _s: None, now=lambda: NOW)


def fake_pipeline(store, fail=None):
    calls = []

    def run(vid, st, g, model=None):
        calls.append(vid)
        if fail and vid in fail:
            raise fail[vid]
        store.save_analysis(Analysis(video_id=vid, created_at=NOW, question_topics=[
            Topic(title="Offene Frage", comment_ids=["c1"], count=4, likes=7, answered="nein"),
            Topic(title="Beantwortet", comment_ids=["c2"], count=3, likes=1, answered="ja"),
            Topic(title="Einzelne Fragen", comment_ids=["c3"], count=2, likes=0, misc=True)],
            wish_topics=[Topic(title="Ein Wunsch", comment_ids=["c4"], count=2, likes=5)]))
        return {"kommentare": 55}
    run.calls = calls
    return run


def test_auswahl_je_thema_meiste_kommentare():
    assert [(t.title, v.id) for t, v in nacht.pick(watch(), 2)] == [("Thema Eins", "v2"), ("Thema Zwei", "v3")]


def test_nacht_uebersicht(store, monkeypatch):
    monkeypatch.setattr(nacht, "run_watch", lambda *a, **k: watch())
    run = fake_pipeline(store)
    text, w, done = nacht.run_night(store, guard(store), nacht.NightPlan(topics=2), pipeline=run)
    assert run.calls == ["v2", "v3"]
    assert "## Thema Eins" in text and "### Ausgewertet: Titel v2" in text
    assert "- Offene Frage (4 Kommentare, 7 Likes; nein)" in text
    assert "**1 Video auf 1 Kanal**" in text
    assert "Beantwortet" not in text and "Einzelne Fragen" not in text  # beantwortet und Sammelthema fehlen
    assert "- Ein Wunsch (2 Kommentare, 5 Likes)" in text
    assert "## Weitere Themen" in text and "### Thema Drei" in text
    assert (store.root / "beobachtung" / "nacht_2026-12-11.md").read_text() == text
    assert "<h2" in mail.to_html(text) and "<ul" in mail.to_html(text)


def test_fehler_eines_videos_und_budget(store, monkeypatch):
    monkeypatch.setattr(nacht, "run_watch", lambda *a, **k: watch())
    run = fake_pipeline(store, fail={"v2": RuntimeError("Kommentare abgeschaltet"), "v3": QuotaStop("Schwelle")})
    text, _, done = nacht.run_night(store, guard(store), nacht.NightPlan(topics=3), pipeline=run)
    assert run.calls == ["v2", "v3"]  # nach dem Budget-Stopp kein weiteres Video
    assert [bool(e.error) for e in done] == [True, True, True]
    assert "Auswertung vorzeitig beendet" in text and "Kommentare abgeschaltet" in text


class SMTP:
    sent: list = []

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        pass

    def login(self, *a):
        pass

    def send_message(self, m):
        SMTP.sent.append(m)


def args(**k):
    return argparse.Namespace(**{"themen": 2, "min_kommentare": 20, "ja": True, "mail": False, "no_mail": False, "erneut": False, **k})


def settings(store, **k):
    return Settings(data_dir=store.root, youtube_api_key="k", mail_to="an@example.invalid",
                    mail_user="von@example.invalid", mail_password="pw", **k)


def ok_probe(url, key):
    from ytagent import config
    return [config.ENDPOINTS[Settings().endpoint]["model"]]


@pytest.fixture
def night(store, monkeypatch):
    monkeypatch.setattr(nacht, "run_watch", lambda *a, **k: watch())
    monkeypatch.setattr(cli, "LimitGuard", lambda s, st: guard(store))
    monkeypatch.setattr("ytagent.pipeline.run_pipeline", fake_pipeline(store))
    store.root.joinpath("beobachtung").mkdir(parents=True, exist_ok=True)
    store.root.joinpath("beobachtung", "kanaele.json").write_text('{"kanaele": [{"id": "UC1"}]}')
    SMTP.sent = []


def test_cli_ohne_terminal_mailt_nach_mail_auto(store, night):
    cli.cmd_nacht(store, settings(store, mail_auto=True), args(), tty=False, probe=ok_probe, smtp=SMTP)
    assert len(SMTP.sent) == 1 and SMTP.sent[0]["Subject"] == "Themen der Nacht: Thema Eins"
    cli.cmd_nacht(store, settings(store, mail_auto=True), args(), tty=False, probe=ok_probe, smtp=SMTP)
    assert len(SMTP.sent) == 1  # derselbe Tag: übersprungen, keine zweite Mail
    cli.cmd_nacht(store, settings(store, mail_auto=False), args(erneut=True), tty=False, probe=ok_probe, smtp=SMTP)
    assert len(SMTP.sent) == 1
    log = (store.root / "nacht.jsonl").read_text().splitlines()
    assert len(log) == 3 and '"gemailt": true' in log[0] and "uebersprungen" in log[1]


def test_cli_ohne_modell_startet_nicht(store, night):
    def down(url, key):
        raise ConnectionError("aus")
    with pytest.raises(SystemExit, match="nicht gestartet"):
        cli.cmd_nacht(store, settings(store), args(), tty=False, probe=down, smtp=SMTP)
    assert SMTP.sent == [] and '"ok": false' in (store.root / "nacht.jsonl").read_text()


def test_cli_ohne_ja_und_ohne_terminal(store, night):
    with pytest.raises(SystemExit, match="--ja"):
        cli.cmd_nacht(store, settings(store), args(ja=False), tty=False, probe=ok_probe, smtp=SMTP)
